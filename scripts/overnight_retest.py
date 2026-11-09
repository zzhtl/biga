"""冻结股票池与规则，复用生产量价和费用入口回放20次尾买早卖决策。"""
import argparse
import datetime as dt
import html
import json
from pathlib import Path
import subprocess

from paired_backtest import AUDITOR, RUNNER, code_for, digest, load, save, sessions_for
from screening_backtest import tradable
from short_horizon_research import settle


def prepare(root):
    target = root / "prepared.json"
    if target.exists():
        raise ValueError("数据和计算入口已经冻结，请直接run；新方案另用目录")
    plan = load(root / "protocol.json")
    for path, expected in plan["source_hashes"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"原规则或股票池已经改变：{path}")
    audit = load(root / "data-audit.json")
    if audit["problems"] or audit["stock_day_checks"] != len(plan["pool"]) * (len(plan["buy_dates"]) + 2):
        raise ValueError("真实行情完整性或交叉核验尚未通过")
    histories = []
    inputs = {}
    for stock in plan["pool"]:
        path = root / "data" / f"history-{stock['symbol']}.json"
        downloaded = load(path)
        for source in downloaded["sources"]:
            if digest(root / "data" / source["raw_file"]) != source["sha256"]:
                raise ValueError("原始日线指纹不符")
        histories.append({"stock": stock, "bars": downloaded["bars"]})
        inputs[str(path.relative_to(root))] = digest(path)
    history_path = root / "history-input.json"
    save(history_path, {"stocks": histories})
    inputs[history_path.name] = digest(history_path)
    codes = [code_for(stock) for stock in plan["pool"]] + ["sh000001", "sz399001"]
    minute = {}
    for code in codes:
        raw = root / "source" / f"{code}.raw"
        metadata = load(root / "source" / f"{code}.metadata.json")
        if digest(raw) != metadata["raw_sha256"]:
            raise ValueError("原始分钟行情指纹不符")
        path = root / "source" / f"{code}.json"
        inputs[str(path.relative_to(root))] = digest(path)
        minute[code] = sessions_for(load(path))
    previous = plan["previous_context_date"]
    features = {}
    for day in plan["buy_dates"]:
        folder = root / "features" / day
        visible = folder / "visible"
        visible.mkdir(parents=True, exist_ok=True)
        for code in codes:
            rows = minute[code][previous] + [row for row in minute[code][day] if row["day"][11:] <= plan["visible_through"]]
            save(visible / f"{code}.json", rows)
        daily_path, intraday_path = folder / "daily.json", folder / "intraday.json"
        subprocess.run([str(RUNNER), "setups", str(history_path), previous, str(daily_path)], check=True, capture_output=True)
        subprocess.run([str(AUDITOR), str(visible), day + "T" + plan["decision_at"] + "+08:00", str(intraday_path), "5"], check=True, capture_output=True)
        features[day] = {"previous": previous, "daily_sha256": digest(daily_path), "intraday_sha256": digest(intraday_path)}
        previous = day
    prefix_audit = root / "production-rule-audit.json"
    subprocess.run([str(RUNNER), "audit-setups", str(history_path), str(prefix_audit)], check=True, capture_output=True)
    save(target, {"prepared_at": dt.datetime.now(dt.timezone.utc).isoformat(), "protocol_sha256": digest(root / "protocol.json"),
                  "script_sha256": digest(Path(__file__)), "runner_sha256": digest(RUNNER), "auditor_sha256": digest(AUDITOR),
                  "inputs": inputs, "features": features, "data_audit_sha256": digest(root / "data-audit.json"),
                  "production_audit_sha256": digest(prefix_audit)})
    print(json.dumps({"prepared_decision_days": len(features), "pool": len(plan["pool"]), "future_data_excluded": True}, ensure_ascii=False))


def read_inputs(root):
    plan, prepared = load(root / "protocol.json"), load(root / "prepared.json")
    checks = [(root / "protocol.json", prepared["protocol_sha256"]), (Path(__file__), prepared["script_sha256"]),
              (RUNNER, prepared["runner_sha256"]), (AUDITOR, prepared["auditor_sha256"]),
              (root / "data-audit.json", prepared["data_audit_sha256"])]
    checks += [(Path(path), expected) for path, expected in plan["source_hashes"].items()]
    checks += [(root / path, expected) for path, expected in prepared["inputs"].items()]
    for day, entry in prepared["features"].items():
        checks.extend([(root / "features" / day / "daily.json", entry["daily_sha256"]),
                       (root / "features" / day / "intraday.json", entry["intraday_sha256"])])
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError(f"冻结内容改变：{path}")
    histories = {stock["symbol"]: {bar["date"]: bar for bar in load(root / "data" / f"history-{stock['symbol']}.json")["bars"]}
                 for stock in plan["pool"]}
    minutes = {stock["symbol"]: sessions_for(load(root / "source" / f"{code_for(stock)}.json")) for stock in plan["pool"]}
    return plan, prepared, histories, minutes


def choose(root, plan, prepared):
    decisions = {variant["id"]: {} for variant in plan["variants"]}
    coverage = []
    for day in plan["buy_dates"]:
        previous = prepared["features"][day]["previous"]
        intraday = {row["symbol"]: row["evidence"] for row in load(root / "features" / day / "intraday.json")["records"]}
        daily = {row["stock"]["symbol"]: row["rules"] for row in load(root / "features" / day / "daily.json")["records"]}
        valid, exclusions = [], []
        for stock in plan["pool"]:
            symbol = stock["symbol"]
            current = intraday[code_for(stock)]["current"]
            rules = daily[symbol]
            if current["through"] != "1440" or current["missing_bars"] or not intraday[code_for(stock)]["previous"]["complete"]:
                raise ValueError("分钟截点或完整性不符，不能当作空仓")
            signals = {signal["id"]: signal for signal in rules["signals"]}
            ma = signals["ma5_cross_ma10"]["facts"]
            atr = signals["three_session_rise"]["facts"].get("prior_atr14")
            if rules["as_of"] != previous or not atr or atr <= 0 or "ma10" not in ma:
                exclusions.append({"symbol": symbol, "reason": "前日有效指标窗口不足", "warnings": rules["warnings"]})
                continue
            valid.append({"stock": stock, "current": current, "ma": ma, "atr": atr, "role": plan["roles"][symbol]})
        growth = [row for row in valid if row["role"] == "growth"]
        defensive_limit = len(growth) // 4
        defensive_count = 0
        retained = []
        for row in valid:
            if row["role"] == "defensive":
                if defensive_count >= defensive_limit:
                    exclusions.append({"symbol": row["stock"]["symbol"], "reason": "防御占比20%上限"})
                    continue
                defensive_count += 1
            retained.append(row)
        if not growth or defensive_count * 5 > len(retained):
            raise ValueError("有效科技候选不足，不能把数据缺口当作策略空仓")
        market = sum(intraday[code]["current"]["change_pct"] for code in ["sh000001", "sz399001"]) / 2
        advancing = sum(row["current"]["change_pct"] > 0 for row in growth)
        defensive_environment = market < 0 and advancing * 2 < len(growth)
        pool_info = {"date": day, "growth": len(growth), "defensive": defensive_count, "total": len(retained),
                     "index_mean_change_pct": market, "growth_advancing": advancing,
                     "defensive_environment": defensive_environment, "excluded": exclusions}
        coverage.append(pool_info)
        ranked = {"intraday_flush_reclaim": [], "trend_repair": []}
        for row in retained:
            current, ma = row["current"], row["ma"]
            if row["role"] == "defensive" and not (defensive_environment and current["change_pct"] > market):
                continue
            if current["last"] <= current["vwap"] or current["last_30_minutes"]["change_pct"] <= 0:
                continue
            conditions = {"intraday_flush_reclaim": current["last"] < current["previous_close"] - row["atr"],
                          "trend_repair": ma["close"] > ma["ma10"] and ma["ma10_change_pct"] > 0 and current["change_pct"] < 0}
            for rule, eligible in conditions.items():
                if eligible:
                    rank = current["change_pct"] if rule == "intraday_flush_reclaim" else abs(current["last"] / ma["ma10"] - 1)
                    ranked[rule].append({**row["stock"], "role": row["role"], "entry_rule": rule, "rank_value": rank,
                                         "amount": current["amount"], "visible_last": current["last"], "vwap": current["vwap"],
                                         "daily_as_of": previous, "observed_at": day + " " + plan["visible_through"],
                                         "atr": row["atr"], "defensive_environment": defensive_environment})
        for rows in ranked.values():
            rows.sort(key=lambda row: (row["rank_value"], -row["amount"], row["symbol"]))
        for variant in plan["variants"]:
            if variant["entry_rule"] == "trend_then_flush":
                candidates = [row for role in ["growth", "defensive"] for rule in ["trend_repair", "intraday_flush_reclaim"]
                              for row in ranked[rule] if row["role"] == role]
                seen = set()
                unique = []
                for row in candidates:
                    if row["symbol"] not in seen:
                        seen.add(row["symbol"])
                        unique.append(row)
                candidates = unique
            else:
                candidates = ranked[variant["entry_rule"]]
            decisions[variant["id"]][day] = {"pick": candidates[0] if candidates else None, "ranked": candidates, "pool": pool_info}
    return decisions, coverage


def evaluate(plan, prepared, histories, minutes, decisions, variant):
    cash = plan["capital"]
    trades, days, curve = [], [], [{"at": "initial", "equity": cash}]
    unresolved = None
    exits = plan["buy_dates"][1:] + [plan["final_exit_date"]]
    for day, exit_day in zip(plan["buy_dates"], exits):
        choice = decisions[variant["id"]][day]["pick"]
        row = {"date": day, "exit_date": exit_day, "equity_before": cash, "pick": choice}
        days.append(row)
        if unresolved:
            row.update(status="blocked_by_unresolved_position", equity_after=None)
            continue
        if choice is None:
            row.update(status="cash", net_pnl=0.0, equity_after=cash)
            curve.append({"at": day + " " + plan["entry_time"], "equity": cash})
            continue
        symbol = choice["symbol"]
        bar = histories[symbol][day]
        entry = next((minute for minute in minutes[symbol][day] if minute["day"][11:] == plan["entry_time"]), None)
        if entry is None:
            raise ValueError("选中标的缺少买入分钟，不能省略该次决策")
        price = float(entry["close"])
        prior = histories[symbol][prepared["features"][day]["previous"]]["close"]
        if abs((bar["close"] - bar["change"]) / prior - 1) > .005:
            row.update(status="entry_basis_changed", net_pnl=0.0, equity_after=cash)
            continue
        execution = {**bar, "volume": float(entry["volume"]), "amount": float(entry["amount"])}
        if not tradable(execution, symbol, "buy", price):
            row.update(status="entry_unfilled", net_pnl=0.0, equity_after=cash)
            continue
        budget = min(cash, plan["capital"])
        sizing = settle(budget, price, price)
        if sizing["shares"] == 0:
            row.update(status="insufficient_cash", net_pnl=0.0, equity_after=cash)
            continue
        remaining = cash - sizing["outlay"]
        curve.append({"at": day + " " + plan["entry_time"], "equity": remaining + sizing["shares"] * price})
        sell = next((minute for minute in minutes[symbol].get(exit_day, []) if minute["day"][11:] == plan["exit_time"]), None)
        sell_daily = histories[symbol].get(exit_day)
        reason = None
        if sell is None or sell_daily is None:
            reason = "缺少固定09:40退出数据"
        elif abs((sell_daily["close"] - sell_daily["change"]) / bar["close"] - 1) > .005:
            reason = "持仓期间价格基准变化，未解析公司行动"
        elif not tradable({**sell_daily, "volume": float(sell["volume"]), "amount": float(sell["amount"])}, symbol, "sell", float(sell["close"])):
            reason = "09:40跌停或无量，未假定成交"
        if reason:
            unresolved = {"symbol": symbol, "entry_date": day, "entry_price": price, "quantity": sizing["shares"],
                          "outlay": sizing["outlay"], "planned_exit": exit_day + " " + plan["exit_time"], "reason": reason}
            cash = remaining
            row.update(status="unresolved_exit", net_pnl=None, equity_after=None, reason=reason)
            continue
        actual = settle(budget, price, float(sell["close"]))
        if actual["shares"] != sizing["shares"]:
            raise ValueError("生产函数建仓与退出股数不一致")
        for minute in minutes[symbol][exit_day]:
            if minute["day"][11:] <= plan["exit_time"]:
                curve.append({"at": minute["day"], "equity": remaining + actual["shares"] * float(minute["close"])})
        cash = remaining + actual["proceeds"]
        curve.append({"at": exit_day + " " + plan["exit_time"] + " after costs", "equity": cash})
        trade = {**choice, "entry_date": day, "entry_time": plan["entry_time"], "entry_price": price,
                 "exit_date": exit_day, "exit_time": plan["exit_time"], "exit_price": float(sell["close"]), **actual}
        trades.append(trade)
        row.update(status="filled_proxy", net_pnl=actual["net_pnl"], equity_after=cash)
    realized = sum(trade["net_pnl"] for trade in trades)
    if unresolved is None and abs(cash - plan["capital"] - realized) > 1e-7:
        raise ValueError("账户资金与逐笔盈亏不一致")
    peak, drawdown = plan["capital"], 0.0
    for point in curve:
        peak = max(peak, point["equity"])
        drawdown = max(drawdown, 1 - point["equity"] / peak)
    return {"variant": variant, "valid": unresolved is None, "decision_days": len(days), "closed_trades": len(trades),
            "cash_days": sum(row["status"] == "cash" for row in days), "unfilled_days": sum(row["status"] in ["entry_unfilled", "entry_basis_changed", "insufficient_cash", "unresolved_exit"] for row in days),
            "wins": sum(trade["net_pnl"] > 0 for trade in trades), "net_pnl": realized if unresolved is None else None,
            "net_return": cash / plan["capital"] - 1 if unresolved is None else None,
            "end_equity": cash if unresolved is None else None, "sampled_max_drawdown": drawdown if unresolved is None else None,
            "total_costs": sum(trade["buy_costs"] + trade["sell_costs"] for trade in trades),
            "net_pnl_without_best_trade": realized - max((trade["net_pnl"] for trade in trades), default=0) if unresolved is None else None,
            "worst_trade": min((trade["net_pnl"] for trade in trades), default=None), "unresolved": unresolved,
            "trades": trades, "days": days, "equity": curve}


def run(root):
    plan, prepared, histories, minutes = read_inputs(root)
    decisions, coverage = choose(root, plan, prepared)
    save(root / "decisions.json", decisions)
    save(root / "daily-pool-coverage.json", coverage)
    results = [evaluate(plan, prepared, histories, minutes, decisions, variant) for variant in plan["variants"]]
    save(root / "results.json", {"protocol": plan, "results": results})
    labels = {"flush_1500": "急跌后均价上方修复", "trend_1500": "上升背景内回落修复", "tech_priority_1500": "科技优先：趋势回落→急跌修复"}
    rows = []
    for result in results:
        print(json.dumps({key: value for key, value in result.items() if key not in ["trades", "days", "equity"]}, ensure_ascii=False))
        cells = [labels[result["variant"]["id"]], result["closed_trades"], result["cash_days"], result["wins"],
                 f"{result['net_pnl']:.2f}元" if result["valid"] else "有未解决持仓",
                 f"{result['net_return']:.2%}" if result["valid"] else "不报告完整收益",
                 f"{result['sampled_max_drawdown']:.2%}" if result["valid"] else "不完整",
                 f"{result['net_pnl_without_best_trade']:.2f}元" if result["valid"] else "不完整"]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in cells) + "</tr>")
    (root / "report.html").write_text(
        "<!doctype html><html lang=zh-CN><meta charset=utf-8><title>20日15:00买09:40卖复测</title>"
        "<style>body{font:16px/1.7 system-ui;max-width:1250px;margin:30px auto;padding:20px}td,th{padding:10px;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}</style>"
        "<h1>20日选股复测：15:00买入，次日09:40退出</h1>"
        f"<p>20个买入决策日：{plan['buy_dates'][0]} 至 {plan['buy_dates'][-1]}；最后退出：{plan['final_exit_date']} 09:40。</p>"
        "<p>本金5万元，最多一只，100股整手；先冻结规则再结算，允许空仓。74只科技、18只防御候选；逐日有效池防御不超过20%，且只有固定防御环境条件成立才可入选。决策只看14:40及以前，不用15:00收盘选股。</p>"
        "<p>佣金双边万三、最低5元；过户费双边万分之0.1；卖出印花税万分之5；滑点每边10bp。分钟收盘是成交代理。未解决退出或公司行动不报告完整收益。</p>"
        "<table><tr><th>方案</th><th>交易</th><th>空仓日</th><th>盈利笔数</th><th>净盈亏</th><th>累计净收益</th><th>采样回撤</th><th>去掉最佳单笔</th></tr>"
        + "".join(rows) + "</table><p>这是固定规则研究回放，未重新调用20日AI，也没有实际下单。扩池和15:00买入是新版本，原版+3.43%不直接沿用。</p><ul>"
        + "".join(f"<li>{html.escape(value)}</li>" for value in plan["limitations"])
        + "</ul><p><a href=results.json>逐笔与资金曲线</a> · <a href=decisions.json>每日候选和选择</a> · <a href=protocol.json>事前冻结规则</a> · <a href=data-audit.json>行情核对</a> · <a href=daily-pool-coverage.json>每日候选比例</a></p></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment.resolve()
    if args.action == "prepare":
        prepare(root)
    else:
        run(root)


if __name__ == "__main__":
    main()
