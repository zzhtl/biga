"""冻结少量候选规则，复用生产量价计算与费用入口研究最多三日持仓；不修改实时交易。"""
import argparse
import datetime as dt
import html
import json
from pathlib import Path
import subprocess

from paired_backtest import AUDITOR, RUNNER, code_for, database, digest, load, save, sessions_for
from screening_backtest import tradable


ENTRIES = {
    "fresh_daily": "前日三日量价/日线二次回踩/金叉任一新触发，盘中站上VWAP且尾段上涨",
    "trend_pullback": "前日MA5>MA10且两线向上，前日缩量下跌，盘中重回VWAP且尾段上涨",
    "intraday_retest": "盘中二次回踩突破有效，现价高于前日MA10及VWAP，尾段上涨",
}
EXITS = {
    "overnight": "买入后的下一交易日09:40退出",
    "atr_3d": "T+1起按已完成5分钟收盘触发1倍历史ATR止损/2倍ATR止盈，下一根开盘执行；最迟买入日起第3交易日14:55退出",
}


def prepare(root):
    if (root / "research-plan.json").exists():
        raise ValueError("研究方案已冻结；不要在已看过结果的实验中修改规则")
    source = load(root / "plan.json")
    calendar = [f["decision_date"] for f in source["folds"]] + [source["folds"][-1]["exit_date"]]
    calendar = calendar[-30:]
    if len(calendar) != 30:
        raise ValueError("需要30个完整交易日")
    conn = database()
    history = []
    for stock in source["pool"]:
        bars = [dict(row) for row in conn.execute(
            "SELECT * FROM historical_data WHERE symbol=? AND date<=? ORDER BY date DESC LIMIT 180",
            (stock["symbol"], calendar[-1]))][::-1]
        history.append({"stock": stock, "bars": bars})
    conn.close()
    history_path = root / "research-history.json"
    save(history_path, {"stocks": history})
    folder = root / "research-daily"
    folder.mkdir(exist_ok=True)
    hashes = {}
    for fold in source["folds"]:
        if fold["decision_date"] not in calendar:
            continue
        day = fold["previous_date"]
        path = folder / f"{day}.json"
        subprocess.run([str(RUNNER), "setups", str(history_path), day, str(path)], check=True, capture_output=True)
        hashes[day] = digest(path)
    plan = {
        "version": "short-horizon-research-v1", "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "calendar": calendar, "capital": 50000.0, "max_positions": 1,
        "entry_time": "14:55:00", "decision_cutoff": "14:40:00", "max_holding_sessions_including_entry": 3,
        "entry_rules": ENTRIES, "exit_rules": EXITS,
        "market_filter": "决策时上证与深证指数相对各自前收盘的涨幅均值>0；否则空仓",
        "ranking": "候选按14:40可见累计成交额降序，代码升序；仅第一名，不递补",
        "atr": "生产three_session_rise.facts.prior_atr14；其计算窗口排除最近三根完整日线，入场时冻结",
        "end_of_sample": "最后两个交易日不再新开仓，给三日上限留出完整退出窗口；无法退出仍保留并判定不符合持仓上限",
        "variants": [{"entry": e, "exit": x} for e in ENTRIES for x in EXITS],
        "selection_plan_sha256": digest(root / "plan.json"), "history_sha256": digest(history_path),
        "daily_signal_hashes": hashes,
        "intraday_signal_hashes": {f["decision_date"]: digest(root / f["decision_date"] / "tool_analysis.json")
                                   for f in source["folds"] if f["decision_date"] in calendar},
        "runner_sha256": digest(RUNNER), "auditor_sha256": digest(AUDITOR),
        "research_script_sha256": digest(Path(__file__)),
        "reconciliation_sha256": digest(root / "reconciliation.json"),
        "scope": "纯规则候选研究，不是重新运行30天AI，也不是已经接入应用的自动策略",
        "limitations": ["当前固定10股主题池，存在选池及存活者偏差", "本轮含此前已经研究过的10日，整体为研发样本，不是独立样本外验证",
                        "分钟开收盘价格仅是成交代理；不承诺实盘成交", "卖出遇到跌停/无量会延期，三日退出目标无法保证",
                        "费用沿用生产函数：佣金双边万三最低5元、过户费双边万分之0.1、卖出印花税万分之5、每边滑点10bp"],
    }
    save(root / "research-plan.json", plan)
    print(json.dumps({"prepared": True, "calendar": [calendar[0], calendar[-1]], "sessions": 30, "variants": len(plan["variants"])}, ensure_ascii=False))


def inputs(root):
    plan = load(root / "research-plan.json")
    source = load(root / "plan.json")
    checks = [(root / "plan.json", plan["selection_plan_sha256"]),
              (root / "research-history.json", plan["history_sha256"]),
              (RUNNER, plan["runner_sha256"]), (AUDITOR, plan["auditor_sha256"]),
              (Path(__file__), plan["research_script_sha256"]),
              (root / "reconciliation.json", plan["reconciliation_sha256"]),
              (root / "execution_reference.json", source["execution_reference_sha256"])]
    checks += [(root / "research-daily" / f"{day}.json", expected) for day, expected in plan["daily_signal_hashes"].items()]
    checks += [(root / day / "tool_analysis.json", expected) for day, expected in plan["intraday_signal_hashes"].items()]
    checks += [(root / "source" / f"{code}.json", expected["normalized_sha256"]) for code, expected in source["source_files"].items()]
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError(f"冻结输入或计算入口改变：{path}")
    minute = {s["symbol"]: sessions_for(load(root / "source" / f"{code_for(s)}.json")) for s in source["pool"]}
    reference = load(root / "execution_reference.json")
    histories = {r["stock"]["symbol"]: r["bars"] for r in load(root / "research-history.json")["stocks"]}
    decisions = {entry: {} for entry in ENTRIES}
    for fold in source["folds"]:
        day, previous = fold["decision_date"], fold["previous_date"]
        if day not in plan["calendar"]:
            continue
        intraday = {r["symbol"]: r["evidence"] for r in load(root / day / "tool_analysis.json")["records"]}
        daily = {r["stock"]["symbol"]: r["rules"] for r in load(root / "research-daily" / f"{previous}.json")["records"]}
        market = sum(intraday[code]["current"]["change_pct"] for code in ["sh000001", "sz399001"]) / 2
        picks = {entry: [] for entry in ENTRIES}
        for stock in source["pool"]:
            symbol = stock["symbol"]
            current = intraday[code_for(stock)]["current"]
            rules = daily[symbol]
            if current["through"] != "1440" or current["missing_bars"] or rules["as_of"] != previous:
                raise ValueError("决策时点或信号完整性不符")
            signals = {s["id"]: s for s in rules["signals"]}
            ma = signals["ma5_cross_ma10"]["facts"]
            atr = signals["three_session_rise"]["facts"].get("prior_atr14")
            if not atr or atr <= 0 or "ma10" not in ma:
                continue
            if market <= 0 or current["last"] <= current["vwap"] or current["last_30_minutes"]["change_pct"] <= 0:
                continue
            known = [b for b in histories[symbol] if b["date"] <= previous]
            fresh = any(s["state"] == "triggered" and s["triggered_at"] == previous for s in signals.values())
            pullback = (ma["ma5"] > ma["ma10"] and ma["ma5_change_pct"] > 0 and ma["ma10_change_pct"] > 0
                        and known[-1]["close"] < known[-2]["close"] and known[-1]["volume"] < known[-2]["volume"])
            retest = current["second_retest"]["state"] in ["triggered", "active"] and current["last"] > ma["ma10"]
            for entry, eligible in [("fresh_daily", fresh), ("trend_pullback", pullback), ("intraday_retest", retest)]:
                if eligible:
                    picks[entry].append({"symbol": symbol, "name": stock["name"], "atr": atr,
                                         "amount": current["amount"], "visible_last": current["last"],
                                         "observed_at": day + " 14:40:00", "daily_as_of": previous})
        for entry in ENTRIES:
            ranked = sorted(picks[entry], key=lambda p: (-p["amount"], p["symbol"]))
            decisions[entry][day] = {"market_change_pct": market, "ranked": ranked, "pick": ranked[0] if ranked else None}
    save(root / "research-decisions.json", decisions)
    return plan, minute, reference, decisions


def settle(budget, entry, exit_price):
    return json.loads(subprocess.check_output([str(RUNNER), "settle", str(budget), str(entry), str(exit_price)], text=True))


def evaluate(plan, minute, reference, decisions, variant):
    cash = plan["capital"]
    position = pending = None
    trades, events, equity, daily_equity = [], [], [], []
    invalid = None
    calendar = plan["calendar"]
    indexed = {s: {d: {b["day"][11:]: b for b in bars} for d, bars in days.items()} for s, days in minute.items()}
    names = list(minute)
    for day_index, day in enumerate(calendar):
        if position:
            bar = reference[position["symbol"]][day]
            if abs((bar["close"] - bar["change"]) / position["last_close"] - 1) > .005:
                invalid = "持仓期间价格基准变化，未解析公司行动"
                break
        for clock in sorted(indexed[names[0]][day]):
            stamp = day + " " + clock
            if position:
                symbol = position["symbol"]
                row = indexed[symbol][day][clock]
                price = float(row["close"])
                deadline = (day_index > position["deadline_index"]
                            or day_index == position["deadline_index"] and clock >= position["deadline_time"])
                due = deadline or (pending and stamp > pending["at"])
                if due:
                    execution_price = float(row["open"]) if pending else price
                    bar = {**reference[symbol][day], "volume": float(row["volume"]), "amount": float(row["amount"])}
                    if tradable(bar, symbol, "sell", execution_price):
                        actual = settle(position["budget"], position["entry_price"], execution_price)
                        if actual["shares"] != position["quantity"]:
                            raise ValueError("建仓与平仓股数不一致")
                        cash += actual["proceeds"]
                        trades.append({**position, "exit_date": day, "exit_time": clock, "exit_price": execution_price,
                                       "sell_costs": actual["sell_costs"], "net_pnl": actual["net_pnl"],
                                       "holding_sessions": day_index - position["entry_index"] + 1,
                                       "exit_signal": pending or {"reason": "time_limit"}})
                        position = pending = None
                    else:
                        events.append({"at": stamp, "action": "exit_unfilled", "symbol": symbol})
                if position and variant["exit"] == "atr_3d" and day_index > position["entry_index"] and pending is None:
                    if price <= position["stop"] or price >= position["target"]:
                        pending = {"at": stamp, "reason": "atr_stop" if price <= position["stop"] else "atr_target",
                                   "observed_close": price}
            if clock == plan["entry_time"] and day_index <= len(calendar) - 3:
                decision = decisions[variant["entry"]][day]
                pick = decision["pick"]
                if position:
                    events.append({"at": stamp, "action": "holding_skip_entry"})
                elif pick:
                    symbol = pick["symbol"]
                    row = indexed[symbol][day][clock]
                    bar = {**reference[symbol][day], "volume": float(row["volume"]), "amount": float(row["amount"])}
                    price = float(row["close"])
                    previous_close = next(bars[-1]["close"] for d, bars in minute[symbol].items()
                                          if d == sorted(d for d in minute[symbol] if d < day)[-1])
                    if abs((bar["close"] - bar["change"]) / float(previous_close) - 1) > .005:
                        events.append({"at": stamp, "action": "entry_basis_changed", "symbol": symbol})
                    elif not tradable(bar, symbol, "buy", price):
                        events.append({"at": stamp, "action": "entry_unfilled", "symbol": symbol})
                    else:
                        budget = min(cash, plan["capital"])
                        actual = settle(budget, price, price)
                        if actual["shares"]:
                            cash -= actual["outlay"]
                            position = {**pick, "entry_date": day, "entry_time": clock, "entry_index": day_index,
                                        "entry_price": price, "quantity": actual["shares"], "outlay": actual["outlay"],
                                        "buy_costs": actual["buy_costs"], "budget": budget,
                                        "deadline_index": day_index + (1 if variant["exit"] == "overnight" else 2),
                                        "deadline_time": "09:40:00" if variant["exit"] == "overnight" else "14:55:00",
                                        "stop": max(.01, price - pick["atr"]), "target": price + 2 * pick["atr"], "last_close": price}
                        else:
                            events.append({"at": stamp, "action": "insufficient_cash", "symbol": symbol})
                else:
                    events.append({"at": stamp, "action": "cash"})
            value = cash + (position["quantity"] * float(indexed[position["symbol"]][day][clock]["close"]) if position else 0)
            equity.append({"at": stamp, "equity": value})
        if position:
            position["last_close"] = float(indexed[position["symbol"]][day]["15:00:00"]["close"])
        daily_equity.append({"date": day, "equity": equity[-1]["equity"], "cash": cash})
    peak, drawdown = plan["capital"], 0.0
    for point in equity:
        peak = max(peak, point["equity"])
        drawdown = max(drawdown, 1 - point["equity"] / peak)
    end_equity = equity[-1]["equity"]
    realized = sum(t["net_pnl"] for t in trades)
    unrealized = position["quantity"] * position["last_close"] - position["outlay"] if position else 0.0
    if invalid is None and abs(end_equity - plan["capital"] - realized - unrealized) > 1e-7:
        raise ValueError("资金曲线和成交账本不一致")
    eligible = invalid is None and position is None and all(t["holding_sessions"] <= 3 for t in trades)
    blocks = []
    for begin in range(0, len(daily_equity), 10):
        end = min(begin + 9, len(daily_equity) - 1)
        initial = daily_equity[begin - 1]["equity"] if begin else plan["capital"]
        blocks.append({"start": daily_equity[begin]["date"], "end": daily_equity[end]["date"],
                       "net_return": daily_equity[end]["equity"] / initial - 1})
    return {"variant": variant, "qualifies_holding_and_data": eligible, "invalid_reason": invalid,
            "net_return": end_equity / plan["capital"] - 1 if invalid is None else None,
            "net_pnl": end_equity - plan["capital"] if invalid is None else None,
            "closed_trades": len(trades), "wins": sum(t["net_pnl"] > 0 for t in trades),
            "max_drawdown": drawdown, "realized_net_pnl": realized, "unrealized_pnl": unrealized,
            "total_costs": sum(t["buy_costs"] + t["sell_costs"] for t in trades),
            "net_pnl_without_best_trade": realized - max((t["net_pnl"] for t in trades), default=0),
            "longest_holding_sessions": max((t["holding_sessions"] for t in trades), default=0),
            "open_position": position, "non_overlapping_10d_blocks": blocks,
            "trailing_windows": {str(n): end_equity / (daily_equity[-n - 1]["equity"] if n < len(daily_equity) else plan["capital"]) - 1
                                 for n in [10, 20, 30] if n <= len(daily_equity)},
            "trades": trades, "events": events, "daily_equity": daily_equity, "equity": equity}


def run(root):
    plan, minute, reference, decisions = inputs(root)
    results = []
    for variant in plan["variants"]:
        result = evaluate(plan, minute, reference, decisions, variant)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k not in ["trades", "events", "equity", "daily_equity"]}, ensure_ascii=False), flush=True)
    save(root / "research-results.json", {"plan": plan, "results": results})
    rows = []
    for result in results:
        variant = result["variant"]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in [
            ENTRIES[variant["entry"]], EXITS[variant["exit"]], result["closed_trades"],
            f"{result['net_pnl']:.2f}元" if result["net_pnl"] is not None else "不可核实",
            f"{result['net_return']:.2%}" if result["net_return"] is not None else "不可核实",
            f"{result['max_drawdown']:.2%}", f"{result['net_pnl_without_best_trade']:.2f}元",
            result["longest_holding_sessions"], result["qualifies_holding_and_data"]]) + "</tr>")
    page = ("<!doctype html><html lang=zh-CN><meta charset=utf-8><title>30日短持仓研究</title>"
            "<style>body{font:16px/1.7 system-ui;max-width:1500px;margin:30px auto;padding:20px}td,th{padding:10px;border-bottom:1px solid #ccc}table{border-collapse:collapse}</style>"
            f"<h1>30日短持仓研究：{plan['calendar'][0]} 至 {plan['calendar'][-1]}</h1>"
            "<p>本金5万元，最多一只；14:40数据决策、14:55代理买入。买入日计第1天，最迟第3交易日退出。固定6组候选，先冻结再结算，亏损组完整保留。</p>"
            "<p>纯规则候选研究，不是30天AI业绩，也未接入实时程序。最后两个交易日停止新开仓，所有组使用相同窗口。</p>"
            "<table><tr><th>入场</th><th>退出</th><th>交易</th><th>净盈亏</th><th>30日净收益</th><th>采样最大回撤</th><th>去掉最佳单笔盈亏</th><th>最长持有</th><th>数据与持仓约束满足</th></tr>"
            + "".join(rows) + "</table><p>10/20/30日尾部窗口重叠，不相加；另列三个不重叠10日区间，可按资金曲线复核。</p><ul>"
            + "".join(f"<li>{html.escape(v)}</li>" for v in plan["limitations"])
            + "</ul><p><a href=research-plan.json>冻结规则</a> · <a href=research-results.json>逐笔及曲线</a> · <a href=research-decisions.json>逐日候选</a> · <a href=reconciliation.json>行情核对来源</a></p></html>")
    (root / "research-report.html").write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--experiment", required=True, type=Path)
    args = parser.parse_args()
    root = args.experiment.resolve()
    if args.action == "prepare":
        prepare(root)
    else:
        run(root)


if __name__ == "__main__":
    main()
