"""复用已冻结AI选择与生产MA5规则，回放收盘确认后的下一早盘退出。"""
import argparse
import datetime as dt
import html
import json
import math
from pathlib import Path
import subprocess

from paired_backtest import RUNNER, code_for, digest, load, save, sessions_for, validate_decision


def prepare(root):
    target = root / "ma5_exit_plan.json"
    if target.exists(): return load(target)
    selection = load(root / "plan.json")
    first = root / selection["folds"][0]["decision_date"] / "rules_history.json"
    if not first.exists(): raise ValueError("需要prepare-rules生成的真实历史背景")
    background = load(first)["stocks"]
    references = load(root / "execution_reference.json")
    combined = []
    for item in background:
        symbol = item["stock"]["symbol"]
        history = {b["date"]: b for b in item["bars"]}
        for day, bar in references[symbol].items():
            if day in history and any(history[day][k] != bar[k] for k in ["open", "high", "low", "close", "volume", "amount", "change"]):
                raise ValueError("真实日线背景与冻结执行基准不一致")
            history[day] = bar
        combined.append({"stock": item["stock"], "bars": [history[d] for d in sorted(history)]})
    data_file = root / "ma5_exit_history.json"; save(data_file, {"stocks": combined})
    dates = [f["decision_date"] for f in selection["folds"]] + [selection["folds"][-1]["exit_date"]]
    folder = root / "ma5_close_signals"; folder.mkdir(exist_ok=True)
    hashes = {}
    for day in dates:
        path = folder / f"{day}.json"
        subprocess.run([str(RUNNER), "setups", str(data_file), day, str(path)], check=True, capture_output=True)
        report = load(path)
        if report["policy_hash"] != selection["policy_sha256"]:
            raise ValueError("运行程序与冻结策略说明不一致")
        hashes[day] = digest(path)
    plan = {"version": "ma5-close-exit-replay-v1", "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "selection_plan_sha256": digest(root / "plan.json"), "calendar": dates,
            "entry": "仅在空仓时按已冻结AI首选于14:55分钟收盘价代理买入，不递补",
            "exit": "持仓股票完整日线收盘低于当日MA5，下一交易日09:40代理退出；T+1，不用当天收盘信号回填当天成交",
            "end_of_window": "未触发退出或下一可卖时点超出窗口时保留持仓，按末日收盘估值，不强制卖出",
            "history_sha256": digest(data_file), "closing_signal_hashes": hashes,
            "initial_capital": selection["initial_capital"], "exit_time": "09:40:00",
            "mode": "offline_replay_only", "changes_live_positions": False}
    save(target, plan)
    return plan


def settle(budget, entry, exit_price):
    return json.loads(subprocess.check_output([str(RUNNER), "settle", str(budget), str(entry), str(exit_price)], text=True))


def evaluate(root):
    policy = load(root / "ma5_exit_plan.json"); selection = load(root / "plan.json")
    if digest(root / "plan.json") != policy["selection_plan_sha256"]:
        raise ValueError("选股实验已经改变")
    if digest(root / "ma5_exit_history.json") != policy["history_sha256"]:
        raise ValueError("冻结的MA5日线背景已经改变")
    if digest(root / "execution_reference.json") != selection["execution_reference_sha256"]:
        raise ValueError("冻结的执行基准已经改变")
    for code, expected in selection["source_files"].items():
        if digest(root / "source" / f"{code}.json") != expected["normalized_sha256"]:
            raise ValueError("冻结的分钟成交数据已经改变")
    if len(load(root / "progress.json")) != len(selection["arms"]) * selection["days"]:
        raise ValueError("AI选择尚未全部冻结，不能提前结算")
    references = load(root / "execution_reference.json")
    inverse = {v:k for k,v in selection["aliases"].items()}
    names = {s["symbol"]:s["name"] for s in selection["pool"]}
    minutes = {s["symbol"]: sessions_for(load(root / "source" / f"{code_for(s)}.json")) for s in selection["pool"]}
    signals = {}
    for day, expected in policy["closing_signal_hashes"].items():
        path = root / "ma5_close_signals" / f"{day}.json"
        if digest(path) != expected: raise ValueError("收盘信号归档已改变")
        signals[day] = {r["stock"]["symbol"]: next(s for s in r["rules"]["signals"] if s["id"] == "ma5_cross_ma10") for r in load(path)["records"]}
    decision_days = {f["decision_date"] for f in selection["folds"]}
    reports = []
    for arm in selection["arms"]:
        cash = policy["initial_capital"]; position = None; pending = None
        trades = []; events = []; equity = [{"at": "initial", "equity": cash}]
        invalid = None
        for day in policy["calendar"]:
            if position:
                reference = references[position["symbol"]][day]
                prior = reference["close"] - reference["change"]
                if abs(prior / position["last_close"] - 1) > .005:
                    invalid = "持仓期间价格基准变化，未解析公司行动"; break
            for bar in minutes[selection["pool"][0]["symbol"]][day]:
                clock = bar["day"][11:]
                if position:
                    row = next(r for r in minutes[position["symbol"]][day] if r["day"][11:] == clock)
                    price = float(row["close"])
                    if pending and day > pending["signal_date"] and clock == policy["exit_time"]:
                        reference = references[position["symbol"]][day]
                        lower = math.floor((reference["close"] - reference["change"]) * .9 * 100 + .5) / 100
                        if price > lower + .005 and float(row["volume"]) > 0 and float(row["amount"]) > 0:
                            actual = settle(position["budget"], position["entry_price"], price)
                            if actual["shares"] != position["quantity"]: raise ValueError("退出股数与建仓不一致")
                            cash += actual["proceeds"]
                            trades.append({**position, "exit_date": day, "exit_time": clock, "exit_price": price,
                                           "sell_costs": actual["sell_costs"], "net_pnl": actual["net_pnl"], "exit_signal": pending})
                            position = None; pending = None
                        else:
                            events.append({"date": day, "action": "exit_unfilled", "symbol": position["symbol"]})
                    if position:
                        equity.append({"at": day + " " + clock, "equity": cash + position["quantity"] * price})
                    else:
                        equity.append({"at": day + " " + clock, "equity": cash})
                if clock == selection["entry_minute"] and day in decision_days:
                    path = root / day / arm / "reply.json"
                    if not path.exists(): events.append({"date": day, "action": "model_failed"}); continue
                    reply = load(path)
                    choice = validate_decision(reply, inverse)
                    if reply["elapsed_seconds"] > 600: events.append({"date": day, "action": "late_decision"}); continue
                    if position:
                        events.append({"date": day, "action": "holding_skip_new_entry", "symbol": position["symbol"]}); continue
                    if choice["decision"] == "cash": events.append({"date": day, "action": "cash"}); continue
                    symbol = inverse[choice["symbol"]]
                    row = next(r for r in minutes[symbol][day] if r["day"][11:] == clock)
                    reference = references[symbol][day]
                    upper = math.floor((reference["close"] - reference["change"]) * 1.1 * 100 + .5) / 100
                    price = float(row["close"])
                    if price >= upper - .005 or float(row["volume"]) <= 0 or float(row["amount"]) <= 0:
                        events.append({"date": day, "action": "entry_unfilled", "symbol": symbol}); continue
                    budget = min(cash, policy["initial_capital"])
                    # 同价参数仅用于取得生产函数的建仓股数和买入费用，不记录任何卖出。
                    sizing = settle(budget, price, price)
                    if sizing["shares"] == 0: events.append({"date": day, "action": "insufficient_cash"}); continue
                    cash -= sizing["outlay"]
                    position = {"symbol": symbol, "name": names[symbol], "entry_date": day, "entry_time": clock,
                                "entry_price": price, "quantity": sizing["shares"], "buy_costs": sizing["buy_costs"],
                                "outlay": sizing["outlay"], "budget": budget, "last_close": price, "last_close_date": day}
                    events.append({"date": day, "action": "buy", "symbol": symbol})
                    equity.append({"at": day + " " + clock, "equity": cash + position["quantity"] * price})
            if position:
                symbol = position["symbol"]
                position["last_close"] = float(minutes[symbol][day][-1]["close"])
                position["last_close_date"] = day
                signal = signals[day][symbol]
                if signal["observed_at"] != day or "close_below_ma5" not in signal["facts"]:
                    invalid = "持仓缺少对应日期的完整MA5退出事实"; break
                if pending is None and signal["facts"]["close_below_ma5"]:
                    pending = {"signal_date": day, "available_after": day + " 15:00:00",
                               "close": signal["facts"]["close"], "ma5": signal["facts"]["ma5"],
                               "rule": "daily_close_below_ma5"}
                    events.append({"date": day, "action": "exit_signal_confirmed_after_close", "symbol": symbol})
            equity.append({"at": day + " close", "equity": cash + (position["quantity"] * position["last_close"] if position else 0)})
        end_equity = equity[-1]["equity"]
        peak = policy["initial_capital"]; drawdown = 0.0
        for row in equity:
            peak = max(peak, row["equity"]); drawdown = max(drawdown, 1 - row["equity"] / peak)
        realized = sum(t["net_pnl"] for t in trades)
        unrealized = position["quantity"] * position["last_close"] - position["outlay"] if position else 0.0
        if invalid is None and abs(end_equity - policy["initial_capital"] - realized - unrealized) > 1e-7:
            raise ValueError("波段账本资金无法核对")
        reports.append({"arm": arm, "closed_trades": len(trades), "wins": sum(t["net_pnl"] > 0 for t in trades),
                        "realized_net_pnl": realized, "unrealized_pnl": unrealized if invalid is None else None,
                        "end_equity": end_equity if invalid is None else None,
                        "total_return": end_equity / policy["initial_capital"] - 1 if invalid is None else None,
                        "sampled_max_drawdown": drawdown if invalid is None else None,
                        "open_position": position, "pending_exit": pending, "invalid_reason": invalid,
                        "trades": trades, "events": events, "equity": equity})
    result = {"policy": policy, "strategies": reports,
              "limitation": "这是同一AI选股序列的退出方式对照，未限定只在MA5新金叉时买入，不能据此评价完整的金叉买入/跌破卖出策略。未平仓按末日收盘估值，尚未扣除未来卖出费用，不视为已实现利润；不修改实时模拟持仓。"}
    save(root / "ma5_results.json", result)
    labels = selection.get("arm_labels", {a:a for a in selection["arms"]})
    lines = []
    for r in reports:
        values = [labels[r["arm"]], r["closed_trades"], f"{r['realized_net_pnl']:.2f}", f"{r['unrealized_pnl']:.2f}" if r["unrealized_pnl"] is not None else "无法核实",
                  f"{r['total_return']*100:.2f}%" if r["total_return"] is not None else "数据待核实",
                  r["open_position"]["name"] if r["open_position"] else "无"]
        lines.append("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in values)+"</tr>")
    (root / "ma5_report.html").write_text("<!doctype html><html lang=zh-CN><meta charset=utf-8><title>MA5退出方式对照</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto}td,th{padding:10px;border-bottom:1px solid #ddd}</style><h1>同一AI选股序列：收盘跌破MA5后退出</h1><p>下一交易日09:40代理退出，持仓未退出时不买入新标的；T+1，样本末不强制平仓。</p><table><tr><th>选股规则</th><th>已平仓</th><th>已实现净盈亏</th><th>未实现盈亏</th><th>含持仓估值收益率</th><th>剩余持仓</th></tr>"+"".join(lines)+"</table><p>"+result["limitation"]+"</p><p><a href=ma5_results.json>完整成交与退出信号</a> · <a href=report.html>固定隔夜退出对照</a></p></html>")
    print(json.dumps({"strategies":[{k:r[k] for k in ["arm","closed_trades","realized_net_pnl","unrealized_pnl","total_return","invalid_reason"]} for r in reports]},ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","evaluate"])
    parser.add_argument("--experiment",required=True,type=Path)
    args=parser.parse_args();root=args.experiment.resolve()
    if args.action=="prepare":
        plan=prepare(root);print(json.dumps({"prepared_close_signal_days":len(plan["calendar"]),"exit_policy":plan["exit"],"changes_live_positions":False},ensure_ascii=False))
    else:evaluate(root)


if __name__=="__main__":main()
