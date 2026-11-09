"""固定股票组跨时间复测：复用已冻结的选股、结算实现，不把成分缺口包装成无偏业绩。"""
import argparse
import copy
import html
import json
from pathlib import Path
import subprocess

from paired_backtest import AUDITOR, RUNNER, code_for, digest, load, save, sessions_for, timeline
from overnight_retest import choose, evaluate


def source_inputs(root):
    master = load(root / "protocol.json")
    base_path = Path(master["baseline_protocol_path"])
    if digest(base_path) != master["baseline_protocol_sha256"] or digest(Path(master["rule_engine"])) != master["rule_engine_sha256"]:
        raise ValueError("原规则或原20日方案已经改变")
    plan = load(base_path)
    original = base_path.parent
    original_prepared = load(original / "prepared.json")
    if digest(original / "history-input.json") != original_prepared["inputs"]["history-input.json"]:
        raise ValueError("原日线计算输入已改变")
    histories, minutes, statuses, hashes = {}, {}, {}, {}
    for stock in plan["pool"]:
        symbol = stock["symbol"]
        folder = root / "stocks" / symbol
        metadata_path = folder / "metadata.json"
        if not metadata_path.exists():
            raise ValueError(f"{symbol} 的原定数据未完整取得，不换股凑样本")
        metadata = load(metadata_path)
        for item in metadata["sources"]:
            if digest(root / item["path"]) != item["sha256"]:
                raise ValueError("下载接口字段归档已改变")
        for name, key in [("history.json", "daily_sha256"), ("minute.json", "minute_sha256")]:
            path = folder / name
            if digest(path) != metadata[key]:
                raise ValueError("真实行情规范化文件已改变")
            hashes[str(path.relative_to(root))] = digest(path)
        reference = original / "data" / f"history-{symbol}.json"
        histories[symbol] = {bar["date"]: bar for bar in load(reference)["bars"]}
        hashes[str(reference.resolve())] = digest(reference)
        statuses[symbol] = load(folder / "history.json")["status"]
        minutes[symbol] = sessions_for(load(folder / "minute.json"))
    indices = {}
    for code in ["sh000001", "sz399001"]:
        path = root / "indices" / code / "minute.json"
        metadata = load(path.with_name("metadata.json"))
        if digest(path) != metadata["minute_sha256"]:
            raise ValueError("指数价格归档已经改变")
        for item in metadata["pages"]:
            if digest(root / item["path"]) != item["sha256"]:
                raise ValueError("指数原始分页已改变")
        indices[code] = sessions_for(load(path))
        hashes[str(path.relative_to(root))] = digest(path)
    return master, plan, histories, minutes, statuses, indices, hashes


def audit(root):
    master, plan, histories, minutes, statuses, indices, hashes = source_inputs(root)
    all_days = sorted({day for window in master["windows"] for day in
                       [window["previous_context_date"], *window["buy_dates"], window["final_exit_date"]]})
    for code, days in indices.items():
        if sorted(days) != all_days:
            raise ValueError(f"预定日期与{code}真实交易日历不一致；需先核实，不自行删日")
    quality, problems, checks = {}, [], []
    for day in all_days:
        quality[day] = {}
        for stock in plan["pool"]:
            symbol = stock["symbol"]
            status = statuses[symbol].get(day)
            rows = minutes[symbol].get(day, [])
            reference = histories[symbol].get(day)
            if status and (status["tradestatus"] == "0" or status["isST"] == "1"):
                quality[day][symbol] = {"status": "known_untradeable", "evidence": status}
                continue
            if not reference or not status or [row["day"][11:] for row in rows] != timeline(5):
                issue = {"date": day, "symbol": symbol, "reason": "数据缺失或分钟不完整", "minute_rows": len(rows), "daily_status": status}
                problems.append(issue)
                quality[day][symbol] = {"status": "data_error", "evidence": issue}
                continue
            volume = sum(float(row["volume"]) for row in rows)
            amount = sum(float(row["amount"]) for row in rows)
            check = {"date": day, "symbol": symbol, "close_difference": float(rows[-1]["close"]) - reference["close"],
                     "volume_difference": volume / reference["volume"] - 1 if reference["volume"] else None,
                     "amount_difference": amount / reference["amount"] - 1 if reference["amount"] else None}
            checks.append(check)
            bad = (abs(check["close_difference"]) > .011 or volume <= 0 or amount <= 0
                   or any(check[key] is None or abs(check[key]) > .02 for key in ["volume_difference", "amount_difference"]))
            quality[day][symbol] = {"status": "data_error" if bad else "ok", "evidence": check}
            if bad:
                problems.append({**check, "reason": "分钟与独立日线口径差异超限"})
        for code, data in indices.items():
            if [row["day"][11:] for row in data[day]] != timeline(5):
                problems.append({"date": day, "symbol": code, "reason": "指数分钟不完整"})
    save(root / "data-audit.json", {"days": all_days, "stock_day_checks": len(checks), "quality": quality,
                                    "problems": problems, "input_hashes": hashes})
    print(json.dumps({"days": len(all_days), "stock_day_checks": len(checks), "problem_count": len(problems), "problems": problems[:20]}, ensure_ascii=False))


def prepare(root):
    target = root / "prepared.json"
    if target.exists():
        raise ValueError("已经冻结计算结果，不覆盖")
    master, plan, histories, minutes, statuses, indices, hashes = source_inputs(root)
    audit_data = load(root / "data-audit.json")
    if hashes != audit_data["input_hashes"]:
        raise ValueError("行情在审计后发生改变")
    original = Path(master["baseline_protocol_path"]).parent
    history_path = original / "history-input.json"
    all_days = audit_data["days"]
    previous = dict(zip(all_days[1:], all_days[:-1]))
    decision_days = sorted({day for window in master["windows"] for day in window["buy_dates"]})
    features = {}
    for day in decision_days:
        prior = previous[day]
        day_errors = [item for item in audit_data["problems"] if item["date"] in [prior, day]]
        if day_errors:
            features[day] = {"previous": prior, "data_errors": day_errors}
            continue
        usable, excluded = [], []
        for stock in plan["pool"]:
            symbol = stock["symbol"]
            if all(audit_data["quality"][date][symbol]["status"] == "ok" for date in [prior, day]):
                usable.append(stock)
            else:
                excluded.append({"symbol": symbol, "reason": "已核实停牌/风险警示或前日量价不可用",
                                 "previous": audit_data["quality"][prior][symbol], "current": audit_data["quality"][day][symbol]})
        folder = root / "features" / day
        visible = folder / "visible"
        visible.mkdir(parents=True, exist_ok=True)
        for stock in usable:
            symbol = stock["symbol"]
            rows = minutes[symbol][prior] + [row for row in minutes[symbol][day] if row["day"][11:] <= plan["visible_through"]]
            save(visible / f"{code_for(stock)}.json", rows)
        daily_path, intraday_path = folder / "daily.json", folder / "intraday.json"
        subprocess.run([str(RUNNER), "setups", str(history_path), prior, str(daily_path)], check=True, capture_output=True)
        subprocess.run([str(AUDITOR), str(visible), day + "T" + plan["decision_at"] + "+08:00", str(intraday_path), "5"], check=True, capture_output=True)
        facts = load(intraday_path)
        for code, data in indices.items():
            current_rows = [row for row in data[day] if row["day"][11:] <= plan["visible_through"]]
            if current_rows[-1]["day"][11:] != plan["visible_through"]:
                raise ValueError("指数价格未覆盖决策截点")
            close, last = float(data[prior][-1]["close"]), float(current_rows[-1]["close"])
            facts["records"].append({"symbol": code, "evidence": {
                "source_format": "actual_index_prices_without_amount", "amount_available": False,
                "previous": {"date": prior, "through": "1500", "last": close},
                "current": {"date": day, "through": "1440", "last": last, "previous_close": close,
                            "change_pct": (last / close - 1) * 100},
                "derivation": "仅从已归档真实前收与14:40价格计算涨幅，不补造指数成交额或VWAP"}})
        save(intraday_path, facts)
        features[day] = {"previous": prior, "pool": usable, "known_exclusions": excluded,
                         "daily_sha256": digest(daily_path), "intraday_sha256": digest(intraday_path)}
        print(json.dumps({"prepared_day": day, "usable": len(usable)}), flush=True)
    save(target, {"master_sha256": digest(root / "protocol.json"), "data_contract_sha256": digest(root / "data-contract.json"),
                  "audit_sha256": digest(root / "data-audit.json"), "script_sha256": digest(Path(__file__)),
                  "runner_sha256": digest(RUNNER), "auditor_sha256": digest(AUDITOR), "features": features,
                  "input_hashes": hashes, "history_input_sha256": digest(history_path)})


def run(root):
    master, baseline, histories, minutes, statuses, indices, hashes = source_inputs(root)
    prepared = load(root / "prepared.json")
    checks = [(root / "protocol.json", prepared["master_sha256"]), (root / "data-contract.json", prepared["data_contract_sha256"]),
              (root / "data-audit.json", prepared["audit_sha256"]), (Path(__file__), prepared["script_sha256"]),
              (RUNNER, prepared["runner_sha256"]), (AUDITOR, prepared["auditor_sha256"])]
    for day, feature in prepared["features"].items():
        if "data_errors" not in feature:
            checks.extend([(root / "features" / day / "daily.json", feature["daily_sha256"]),
                           (root / "features" / day / "intraday.json", feature["intraday_sha256"])])
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError(f"冻结依据改变：{path}")
    if hashes != prepared["input_hashes"]:
        raise ValueError("已冻结行情改变")
    decisions = {variant["id"]: {} for variant in baseline["variants"]}
    coverage = []
    for day, feature in prepared["features"].items():
        if "data_errors" in feature:
            continue
        day_plan = {**baseline, "buy_dates": [day], "pool": feature["pool"]}
        chosen, covered = choose(root, day_plan, prepared)
        for variant in baseline["variants"]:
            decisions[variant["id"]].update(chosen[variant["id"]])
        coverage.extend(covered)
    save(root / "decisions.json", decisions)
    save(root / "daily-pool-coverage.json", coverage)
    windows = []
    for window in reversed(master["windows"]):
        missing = [day for day in window["buy_dates"] if "data_errors" in prepared["features"][day]]
        if missing:
            windows.append({"window": window, "price_replay_complete": False, "missing_days": missing,
                            "strict_historical_universe_verified": False, "results": []})
            continue
        plan = {**baseline, **{key: window[key] for key in ["buy_dates", "previous_context_date", "final_exit_date"]}}
        values = [evaluate(plan, prepared, histories, minutes, decisions, variant) for variant in plan["variants"]]
        item = {"window": window, "price_replay_complete": True, "strict_historical_universe_verified": False, "results": values}
        windows.append(item)
        print(json.dumps({"window": window["id"], "from": window["buy_dates"][0], "through": window["buy_dates"][-1],
                          "results": [{key: result[key] for key in ["variant", "valid", "net_pnl", "net_return", "closed_trades", "cash_days", "unresolved"]} for result in values]}, ensure_ascii=False), flush=True)
    continuous = []
    if all(item["price_replay_complete"] for item in windows):
        dates = [day for item in windows for day in item["window"]["buy_dates"]]
        plan = {**baseline, "buy_dates": dates, "previous_context_date": windows[0]["window"]["previous_context_date"],
                "final_exit_date": windows[-1]["window"]["final_exit_date"]}
        continuous = [evaluate(plan, prepared, histories, minutes, decisions, variant) for variant in plan["variants"]]
    summary = []
    for variant in baseline["variants"]:
        additional = [result for item in windows if item["window"]["id"] != "window_0"
                      for result in item["results"] if result["variant"]["id"] == variant["id"] and result["valid"]]
        summary.append({"variant": variant, "additional_valid_windows": len(additional),
                        "additional_profitable_windows": sum(result["net_pnl"] > 0 for result in additional),
                        "additional_independent_starting_capital_pnl_sum": sum(result["net_pnl"] for result in additional),
                        "additional_closed_trades": sum(result["closed_trades"] for result in additional),
                        "note": "分段各从5万元开始，仅作分段统计；连续账户业绩另列。历史成分缺口仍存在。"})
    save(root / "results.json", {"master": master, "data_contract": load(root / "data-contract.json"),
                                 "windows": windows, "summary": summary, "continuous_results": continuous})
    labels = {"flush_1500": "急跌后均价上方修复", "trend_1500": "上升背景内回落修复", "tech_priority_1500": "科技优先组合"}
    rows = []
    for item in windows:
        w = item["window"]
        cells = [w["buy_dates"][0] + " 至 " + w["buy_dates"][-1], "原研发窗口" if w["id"] == "window_0" else "新增回放窗口"]
        for variant in baseline["variants"]:
            result = next((r for r in item["results"] if r["variant"] == variant), None)
            cells.append(f"{result['net_return']:.2%} / {result['closed_trades']}笔" if result and result["valid"] else "数据或持仓未解决，不报完整收益")
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in cells) + "</tr>")
    totals = "".join(f"<li>{labels[r['variant']['id']]}：连续账户净收益{r['net_return']:.2%}，净盈亏{r['net_pnl']:.2f}元，成交{r['closed_trades']}笔。</li>"
                     if r["valid"] else f"<li>{labels[r['variant']['id']]}：存在未解决持仓，不能报告完整连续收益。</li>" for r in continuous)
    (root / "report.html").write_text(
        "<!doctype html><html lang=zh-CN><meta charset=utf-8><title>固定股票组多窗口复测</title>"
        "<style>body{font:16px/1.7 system-ui;max-width:1400px;margin:30px auto;padding:20px}td,th{padding:10px;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}.limit{background:#fff0d8;padding:15px}</style>"
        "<h1>同一固定股票组：六个20日窗口复测</h1><p class=limit><strong>真实行情诊断，不是已排除偏差的历史选股业绩。</strong>股票组沿用当前冻结92股，历史逐日成分未完整核实，仍有未来成分和幸存者偏差。未把回放冒充前向预测，也未真实下单。</p>"
        "<p>规则、排序、费用均保持原版；15:00代理买入、下一交易日09:40代理卖出。六个买入日期窗口互不重叠，每段各从5万元开始，原研发窗口单列。只有真实报价和已完成14:40以前的分钟进入决策；防御候选不超过20%。</p>"
        "<table><tr><th>20个买入决策日</th><th>用途</th><th>急跌修复：收益/笔数</th><th>趋势回落：收益/笔数</th><th>科技优先：收益/笔数</th></tr>"
        + "".join(rows) + "</table><h2>连续120次决策的同一账户</h2><ul>" + totals
        + "</ul><p>各窗口独立从5万元开始，不能直接相加当作连续账户收益。只有覆盖完整数据后才能报告连续回放；停牌、跌停、公司行动或缺数据保留，未解决则不报告完整收益。</p>"
        "<p>股票分钟来自BaoStock不复权历史，按独立东方财富日线核对；指数来自腾讯历史价格，缺少成交额如实记录，不造VWAP。采样回撤只覆盖5分钟收盘点，不能当作完整盘中回撤或未来损失上限。</p>"
        "<p><a href=results.json>全部逐笔及连续账本</a> · <a href=protocol.json>事前固定窗口</a> · <a href=data-contract.json>数据边界</a> · <a href=data-audit.json>真实行情审计</a> · <a href=decisions.json>每次选择及空仓</a></p></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "prepare", "run"])
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    {"audit": audit, "prepare": prepare, "run": run}[args.action](args.root.resolve())


if __name__ == "__main__":
    main()
