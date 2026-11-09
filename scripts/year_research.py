"""全年固定科技组研究：真实生产量价、分段/连续账本和预先冻结的有限对照。"""
import argparse
import datetime as dt
import html
import math
from pathlib import Path
import subprocess

from paired_backtest import AUDITOR, RUNNER, code_for, digest, load, save, timeline
from multiwindow_retest import source_inputs
from overnight_retest import choose
from screening_backtest import fee, tradable
from short_horizon_research import settle


def inputs(root):
    plan, baseline, histories, minutes, statuses, indices, hashes = source_inputs(root)
    addendum = load(root / "tech-only-addendum.json")
    if digest(root / "protocol.json") != addendum["protocol_sha256"]:
        raise ValueError("事前方案改变")
    setups = load(root / "daily-setups-addendum.json")
    if setups["protocol_sha256"] != digest(root / "protocol.json"):
        raise ValueError("日线结构对照方案改变")
    plan["variants"] = plan["variants"] + setups["variants"]
    for path, expected in plan["source_hashes"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"冻结生产入口改变：{path}")
    return plan, baseline, histories, minutes, statuses, indices, hashes


def audit(root):
    plan, baseline, histories, minutes, statuses, indices, hashes = inputs(root)
    quality, problems = {}, []
    for day in plan["calendar"]:
        quality[day] = {}
        for stock in baseline["pool"]:
            symbol = stock["symbol"]
            rows, reference, status = minutes[symbol].get(day, []), histories[symbol].get(day), statuses[symbol].get(day)
            if status and (status["tradestatus"] == "0" or status["isST"] == "1"):
                quality[day][symbol] = {"status": "known_untradeable", "evidence": status}
                continue
            reason, check = None, {}
            if not reference or not status or [row["day"][11:] for row in rows] != timeline(5):
                reason = "数据缺失或分钟时间不完整"
            else:
                volume, amount = sum(float(r["volume"]) for r in rows), sum(float(r["amount"]) for r in rows)
                check = {"close_difference": float(rows[-1]["close"]) - reference["close"],
                         "volume_difference": volume / reference["volume"] - 1 if reference["volume"] else None,
                         "amount_difference": amount / reference["amount"] - 1 if reference["amount"] else None}
                if abs(check["close_difference"]) > .011 or any(check[k] is None or abs(check[k]) > .02 for k in ["volume_difference", "amount_difference"]):
                    reason = "分钟与独立日线口径差异超限"
                if any(float(r["low"]) <= 0 or float(r["low"]) > min(float(r["open"]), float(r["close"]))
                       or float(r["high"]) < max(float(r["open"]), float(r["close"]))
                       or float(r["volume"]) < 0 or float(r["amount"]) < 0 for r in rows):
                    reason = "分钟OHLC或量额无效"
            evidence = {"date": day, "symbol": symbol, "reason": reason, **check}
            quality[day][symbol] = {"status": "data_error" if reason else "ok", "evidence": evidence}
            if reason:
                problems.append(evidence)
    save(root / "data-audit.json", {"quality": quality, "problems": problems, "input_hashes": hashes,
                                    "calendar_days": len(plan["calendar"]), "stock_day_checks": len(quality) * len(baseline["pool"]),
                                    "indices_first_day": {k: min(v) for k, v in indices.items()}})
    print({"stock_day_checks": len(quality) * len(baseline["pool"]), "problems": problems}, flush=True)


def growth_choice(root, day, prior, baseline, usable):
    daily = {r["stock"]["symbol"]: r["rules"] for r in load(root / "features" / day / "daily.json")["records"]}
    intraday = {r["symbol"]: r["evidence"] for r in load(root / "features" / day / "intraday.json")["records"]}
    daily_types = ["three_session_rise", "second_retest", "ma5_cross_ma10"]
    ranked = {k: [] for k in ["intraday_flush_reclaim", "trend_repair", *["daily_" + s for s in daily_types]]}
    valid = []
    for stock in usable:
        symbol = stock["symbol"]
        if baseline["roles"][symbol] != "growth":
            continue
        rules, facts = daily[symbol], intraday[code_for(stock)]
        current = facts["current"]
        if rules["as_of"] != prior or current["through"] != "1440" or current["missing_bars"] or not facts["previous"]["complete"]:
            raise ValueError("生产量价截点或完整性不符")
        signals = {s["id"]: s for s in rules["signals"]}
        ma, atr = signals["ma5_cross_ma10"]["facts"], signals["three_session_rise"]["facts"].get("prior_atr14")
        if not atr or atr <= 0 or "ma10" not in ma:
            continue
        valid.append(symbol)
        if current["last"] <= current["vwap"] or current["last_30_minutes"]["change_pct"] <= 0:
            continue
        conditions = {"intraday_flush_reclaim": current["last"] < current["previous_close"] - atr,
                      "trend_repair": ma["close"] > ma["ma10"] and ma["ma10_change_pct"] > 0 and current["change_pct"] < 0}
        conditions.update({"daily_" + s: signals[s]["state"] == "triggered" and signals[s]["triggered_at"] == prior for s in daily_types})
        for rule, passes in conditions.items():
            if passes:
                rank = current["change_pct"] if rule == "intraday_flush_reclaim" else abs(current["last"] / ma["ma10"] - 1)
                if rule.startswith("daily_"):
                    rank = -current["amount"]
                ranked[rule].append({**stock, "role": "growth", "entry_rule": rule, "rank_value": rank,
                                     "amount": current["amount"], "visible_last": current["last"], "vwap": current["vwap"],
                                     "daily_as_of": prior, "observed_at": day + " 14:40:00", "atr": atr})
    if not valid:
        raise ValueError("无有效科技数据，不作为主动空仓")
    for rows in ranked.values():
        rows.sort(key=lambda r: (r["rank_value"], -r["amount"], r["symbol"]))
    result = {}
    for variant in baseline["variants"] + [{"id": "daily_" + s, "entry_rule": "daily_" + s} for s in daily_types]:
        candidates = ranked[variant["entry_rule"]] if variant["entry_rule"] != "trend_then_flush" else ranked["trend_repair"] + ranked["intraday_flush_reclaim"]
        unique = {r["symbol"]: r for r in reversed(candidates)}
        candidates = [unique.pop(r["symbol"]) for r in candidates if r["symbol"] in unique]
        result[variant["id"]] = {"pick": candidates[0] if candidates else None, "ranked": candidates,
                                 "pool": {"growth": len(valid), "defensive": 0, "total": len(valid)}}
    return result


def prepare(root):
    if (root / "prepared.json").exists():
        raise ValueError("已冻结，请直接run；不覆盖已完成研究")
    plan, baseline, histories, minutes, statuses, indices, hashes = inputs(root)
    audit_data = load(root / "data-audit.json")
    if hashes != audit_data["input_hashes"]:
        raise ValueError("审计后行情改变")
    original = Path(plan["baseline_protocol_path"]).parent
    full_history = load(original / "history-input.json")
    features, decisions, original_decisions, matched = {}, {}, {}, []
    for day in plan["buy_dates"]:
        prior = plan["calendar"][plan["calendar"].index(day) - 1]
        errors = [p for p in audit_data["problems"] if p["date"] in [prior, day]]
        growth_errors = [p for p in errors if baseline["roles"][p["symbol"]] == "growth"]
        features[day] = {"previous": prior, "growth_errors": growth_errors, "all_errors": errors}
        if growth_errors:
            continue
        usable = [s for s in baseline["pool"] if all(audit_data["quality"][d][s["symbol"]]["status"] == "ok" for d in [prior, day])]
        folder = root / "features" / day
        visible = folder / "visible"
        visible.mkdir(parents=True, exist_ok=True)
        for stock in usable:
            symbol = stock["symbol"]
            rows = minutes[symbol][prior] + [r for r in minutes[symbol][day] if r["day"][11:] <= baseline["visible_through"]]
            if max(r["day"] for r in rows) != day + " 14:40:00":
                raise ValueError("分钟可见边界错误")
            save(visible / f"{code_for(stock)}.json", rows)
        historical = {"stocks": [{**s, "bars": [b for b in s["bars"] if b["date"] <= prior]} for s in full_history["stocks"]]}
        history_path = folder / "history-visible.json"
        save(history_path, historical)
        daily_path, intraday_path = folder / "daily.json", folder / "intraday.json"
        subprocess.run([str(RUNNER), "setups", str(history_path), prior, str(daily_path)], check=True, capture_output=True)
        subprocess.run([str(AUDITOR), str(visible), day + "T14:45:00+08:00", str(intraday_path), "5"], check=True, capture_output=True)
        facts = load(intraday_path)
        index_available = all(prior in data and day in data and [r["day"][11:] for r in data[day]] == timeline(5) for data in indices.values())
        if index_available:
            for code, data in indices.items():
                previous_close = float(data[prior][-1]["close"])
                current_rows = [r for r in data[day] if r["day"][11:] <= "14:40:00"]
                last = float(current_rows[-1]["close"])
                facts["records"].append({"symbol": code, "evidence": {
                    "source_format": "actual_index_prices_without_amount", "amount_available": False,
                    "previous": {"date": prior, "through": "1500", "last": previous_close},
                    "current": {"date": day, "through": "1440", "last": last, "previous_close": previous_close,
                                "change_pct": (last / previous_close - 1) * 100}}})
            save(intraday_path, facts)
        selected = growth_choice(root, day, prior, baseline, usable)
        for variant, decision in selected.items():
            decisions.setdefault(variant, {})[day] = decision
        if index_available:
            growth_plan = {**baseline, "buy_dates": [day], "pool": [s for s in usable if baseline["roles"][s["symbol"]] == "growth"]}
            existing, _ = choose(root, growth_plan, {"features": features})
            for variant, decision in selected.items():
                if variant not in existing:
                    continue
                fields = ["symbol", "entry_rule", "rank_value", "visible_last", "vwap", "amount", "atr"]
                expected = [{k: r[k] for k in fields} for r in existing[variant][day]["ranked"]]
                actual = [{k: r[k] for k in fields} for r in decision["ranked"]]
                if expected != actual:
                    raise ValueError(f"真实日期{day}新科技入口与既有选择入口不一致")
            matched.append(day)
            if not errors:
                existing_all, _ = choose(root, {**baseline, "buy_dates": [day], "pool": usable}, {"features": features})
                for variant in existing_all:
                    original_decisions.setdefault(variant, {})[day] = existing_all[variant][day]
        features[day].update(daily_sha256=digest(daily_path), intraday_sha256=digest(intraday_path),
                             history_sha256=digest(history_path), index_available=index_available)
        print({"prepared": day, "usable": len(usable), "index_available": index_available}, flush=True)
    save(root / "decisions-growth.json", decisions)
    save(root / "decisions-original.json", original_decisions)
    save(root / "prepared.json", {"features": features, "input_hashes": hashes, "protocol_sha256": digest(root / "protocol.json"),
                                   "script_sha256": digest(Path(__file__)), "audit_sha256": digest(root / "data-audit.json"),
                                   "addendum_sha256": digest(root / "tech-only-addendum.json"),
                                   "daily_setups_sha256": digest(root / "daily-setups-addendum.json"),
                                   "decision_hashes": {n: digest(root / n) for n in ["decisions-growth.json", "decisions-original.json"]},
                                   "existing_selector_matched_days": matched, "future_input_excluded": True})


def evaluate(plan, baseline, prepared, audit_data, histories, indexed, decisions, variant, buy_dates, extra_cost=0):
    capital, cash, position = 50000.0, 50000.0, None
    trades, events, curve, daily_curve = [], [], [], []
    calendar = plan["calendar"]
    first, final = calendar.index(buy_dates[0]), calendar.index(buy_dates[-1]) + variant["lag"]
    settings = {"commission_min": 5.0, "commission_rate": .0003, "transfer_rate": .00001,
                "slippage_cost_rate": .001 + extra_cost, "stamp_sell_rate": .0005}
    invalid = None
    for i in range(first, final + 1):
        day = calendar[i]
        if day in buy_dates and day not in decisions[variant["base"]]:
            invalid = {"date": day, "reason": "选股所需行情未通过完整性/交叉核验"}
            break
        if position:
            symbol = position["symbol"]
            bar = histories[symbol].get(day)
            previous_bar = histories[symbol].get(calendar[i - 1])
            if (not bar or not previous_bar or audit_data["quality"][day][symbol]["status"] != "ok"
                    or abs(bar["close"] - bar["change"] - previous_bar["close"]) > .011):
                invalid = {"date": day, "symbol": symbol, "reason": "持仓价格、交易状态或公司行动未解决"}
                break
            exit_today = i == position["exit_index"]
            for clock, row in indexed[symbol][day].items():
                if not exit_today or clock <= "09:40:00":
                    curve.append({"at": row["day"], "equity": cash + position["shares"] * float(row["close"])})
            if exit_today:
                row = indexed[symbol][day].get("09:40:00")
                if not row or not tradable({**bar, "volume": float(row["volume"]), "amount": float(row["amount"])}, symbol, "sell", float(row["close"])):
                    invalid = {"date": day, "symbol": symbol, "reason": "09:40缺价、无量或跌停，不能假定卖出"}
                    break
                price, quantity = float(row["close"]), position["shares"]
                sell_costs = fee(quantity * price, "sell", settings)
                proceeds = quantity * price - sell_costs
                cash += proceeds
                trade = {**position, "exit_date": day, "exit_time": "09:40:00", "exit_price": price,
                         "sell_costs": sell_costs, "net_pnl": proceeds - position["outlay"],
                         "holding_lag_sessions": variant["lag"],
                         "calendar_days": (dt.date.fromisoformat(day) - dt.date.fromisoformat(position["entry_date"])).days}
                trades.append(trade)
                if extra_cost == 0:
                    production = settle(position["outlay"] + 1e-6, position["entry_price"], price)
                    if production["shares"] != quantity or abs(production["net_pnl"] - trade["net_pnl"]) > 1e-7:
                        raise ValueError("真实交易结算与生产费用入口不一致")
                position = None
                curve.append({"at": day + " 09:40:00 after costs", "equity": cash})
        if day in buy_dates:
            candidates = decisions[variant["base"]][day]["ranked"]
            if variant["margin"]:
                candidates = [r for r in candidates if r["visible_last"] - r["vwap"] >= max(.02, .001 * r["vwap"])]
            pick = candidates[0] if candidates else None
            event = {"date": day, "pick": pick["symbol"] if pick else None}
            events.append(event)
            if position:
                event["status"] = "holding_skip_opportunity" if pick else "holding_no_signal"
            elif not pick:
                event["status"] = "cash_no_signal"
            else:
                symbol = pick["symbol"]
                exit_day = calendar[i + variant["lag"]]
                gap = (dt.date.fromisoformat(exit_day) - dt.date.fromisoformat(day)).days
                bar, previous_bar = histories[symbol][day], histories[symbol][calendar[i - 1]]
                row = indexed[symbol][day]["15:00:00"]
                price = float(row["close"])
                cap = math.floor(pick["visible_last"] * 1.01 * 100 + 1e-8) / 100 if variant["presize"] else price
                if variant["calendar_guard"] and gap > 3:
                    event["status"] = "calendar_guard"
                elif abs(bar["close"] - bar["change"] - previous_bar["close"]) > .011:
                    event["status"] = "entry_basis_changed"
                elif not tradable({**bar, "volume": float(row["volume"]), "amount": float(row["amount"])}, symbol, "buy", price):
                    event["status"] = "entry_unfilled"
                elif price > cap + 1e-8:
                    event["status"] = "entry_above_prespecified_limit"
                else:
                    budget = min(cash, capital)
                    quantity = math.floor(budget / cap / 100) * 100
                    while quantity and quantity * cap + fee(quantity * cap, "buy", settings) > budget:
                        quantity -= 100
                    if not quantity:
                        event["status"] = "insufficient_cash"
                    else:
                        buy_costs = fee(quantity * price, "buy", settings)
                        outlay = quantity * price + buy_costs
                        if outlay > budget + 1e-7:
                            raise ValueError("订单超预算")
                        if extra_cost == 0:
                            actual = settle(budget, cap, cap)
                            if actual["shares"] != quantity or abs(actual["buy_costs"] - fee(quantity * cap, "buy", settings)) > 1e-7:
                                raise ValueError("真实生产费用/整手函数与账本不一致")
                        cash -= outlay
                        position = {**pick, "entry_date": day, "entry_time": "15:00:00", "entry_price": price,
                                    "limit_price": cap if variant["presize"] else None, "shares": quantity,
                                    "buy_costs": buy_costs, "outlay": outlay, "exit_index": i + variant["lag"]}
                        event["status"] = "filled_proxy"
                        curve.append({"at": day + " 15:00:00", "equity": cash + quantity * price})
        equity = cash + (position["shares"] * histories[position["symbol"]][day]["close"] if position else 0)
        daily_curve.append({"date": day, "equity": equity, "cash": cash})
        curve.append({"at": day + " 15:00:00 close", "equity": equity})
    realized = sum(t["net_pnl"] for t in trades)
    valid = invalid is None and position is None
    if valid and abs(cash - capital - realized) > 1e-6:
        raise ValueError("资金守恒错误")
    peak, drawdown = capital, 0.0
    for point in curve:
        peak = max(peak, point["equity"])
        drawdown = max(drawdown, 1 - point["equity"] / peak)
    profits = sorted((t["net_pnl"] for t in trades), reverse=True)
    return {"variant": variant["id"], "extra_slippage_per_side": extra_cost, "valid": valid,
            "net_pnl": realized if valid else None, "net_return": cash / capital - 1 if valid else None,
            "sampled_max_drawdown": drawdown if valid else None, "closed_trades": len(trades),
            "wins": sum(t["net_pnl"] > 0 for t in trades), "total_costs": sum(t["buy_costs"] + t["sell_costs"] for t in trades),
            "net_pnl_without_best_trade": realized - max(profits, default=0) if valid else None,
            "net_pnl_without_top3": realized - sum(profits[:3]) if valid else None,
            "worst_trade": min(profits, default=None), "longest_calendar_days": max((t["calendar_days"] for t in trades), default=0),
            "events_count": {status: sum(e["status"] == status for e in events) for status in sorted({e["status"] for e in events})},
            "invalid": invalid, "unresolved_position": position, "trades": trades, "events": events,
            "equity": curve, "daily_equity": daily_curve}


def run(root):
    plan, baseline, histories, minutes, statuses, indices, hashes = inputs(root)
    prepared, audit_data = load(root / "prepared.json"), load(root / "data-audit.json")
    checks = {"protocol.json": prepared["protocol_sha256"], "data-audit.json": prepared["audit_sha256"],
              "tech-only-addendum.json": prepared["addendum_sha256"], "daily-setups-addendum.json": prepared["daily_setups_sha256"], **prepared["decision_hashes"]}
    if prepared["script_sha256"] != digest(Path(__file__)) or hashes != prepared["input_hashes"]:
        raise ValueError("冻结后代码或行情改变")
    for name, expected in checks.items():
        if digest(root / name) != expected:
            raise ValueError(f"冻结文件改变：{name}")
    for day, feature in prepared["features"].items():
        if not feature["growth_errors"]:
            for name, key in [("daily.json", "daily_sha256"), ("intraday.json", "intraday_sha256"), ("history-visible.json", "history_sha256")]:
                if digest(root / "features" / day / name) != feature[key]:
                    raise ValueError("已冻结可见数据改变")
    decisions = load(root / "decisions-growth.json")
    indexed = {symbol: {day: {r["day"][11:]: r for r in rows} for day, rows in days.items()} for symbol, days in minutes.items()}
    groups = [{"id": "year_continuous", "buy_dates": plan["buy_dates"]}, *plan["windows"]]
    groups += [{"id": f"Q{q}", "buy_dates": [d for d in plan["buy_dates"] if (int(d[5:7]) - 1) // 3 + 1 == q]} for q in [1, 2, 3, 4]]
    results = []
    for group in groups:
        values = []
        for variant in plan["variants"]:
            for stress in [0, .001]:
                result = evaluate(plan, baseline, prepared, audit_data, histories, indexed, decisions, variant, group["buy_dates"], stress)
                values.append(result)
        results.append({"id": group["id"], "start": group["buy_dates"][0], "end": group["buy_dates"][-1], "results": values})
        save(root / "results-progress.json", results)
        print({"finished_group": group["id"], "complete": sum(r["valid"] for r in values), "comparisons": len(values)}, flush=True)
    original = load(root / "decisions-original.json")
    comparisons = []
    for group in plan["windows"]:
        if group["buy_dates"][0] < "2026-05-07":
            continue
        values = [evaluate(plan, baseline, prepared, audit_data, histories, indexed, original, v, group["buy_dates"])
                  for v in plan["variants"] if v["id"].endswith("1500_d1")]
        comparisons.append({"id": group["id"], "results": values})
    save(root / "results.json", {"protocol": plan, "addendum": load(root / "tech-only-addendum.json"), "groups": results,
                                 "original_92_stock_comparison": comparisons, "prepared_sha256": digest(root / "prepared.json")})
    compact = [{**g, "results": [{k: v for k, v in r.items() if k not in ["trades", "events", "equity", "daily_equity", "unresolved_position"]} for r in g["results"]]} for g in results]
    save(root / "summary.json", compact)
    rows = []
    for group in results:
        for r in group["results"]:
            if r["extra_slippage_per_side"]:
                continue
            cells = [group["id"], r["variant"], f"{r['net_return']:.2%}" if r["valid"] else "数据/持仓未解决",
                     f"{r['sampled_max_drawdown']:.2%}" if r["valid"] else "—", r["closed_trades"], r["wins"],
                     f"{r['net_pnl_without_best_trade']:.2f}" if r["valid"] else "—"]
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>")
    (root / "report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>2026科技固定组量价研究</title>'
        '<style>body{font:16px/1.6 system-ui;max-width:1500px;margin:30px auto;padding:20px}table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #ddd}</style>'
        '<h1>2026固定科技组：199个决策日、22组对照</h1><p>2026-01-05至11-02选股，退出缓冲截至11-05。'
        '74只当前科技股票，历史成分未核实；属于有选池/幸存者偏差的真实行情研发回放。没有调用AI生成逐日选股，也没有实盘委托。</p>'
        '<p>15:00报价代理买入，D+1/2/3交易日09:40退出。5万元，100股整手、最多一仓、每笔不超过5万元。'
        '两边万三佣金（最低5元）、万分之0.1过户、卖出万分之5印花税、两边10bp滑点；压力场景两边各再加10bp，重新计算资金与股数。'
        '所有比较在结果前冻结；各月独立本金，月收益不能相加成连续收益。</p>'
        '<p>指数分钟只能追溯至5月，所以全年采用另行冻结的仅科技版本；原92股版本另存于JSON。'
        '数据异常、未解析公司行动和无法退出保留并阻止完整收益；回撤仅采样5分钟收盘。使用过的窗口全属研发，未来独立验证尚未完成。</p>'
        '<table><tr><th>期间</th><th>策略</th><th>净收益</th><th>采样回撤</th><th>成交</th><th>盈利笔数</th><th>去掉最佳单笔盈亏/元</th></tr>'
        + "".join(rows) + '</table><p><a href="summary.json">简表（含全账户成本压力）</a> · <a href="results.json">逐笔账本与失败</a> · '
        '<a href="protocol.json">事前方案</a> · <a href="tech-only-addendum.json">取数限制补充</a> · '
        '<a href="data-audit.json">行情核验</a> · <a href="prepared.json">截断及原入口对照</a></p></html>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "prepare", "run"])
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    {"audit": audit, "prepare": prepare, "run": run}[args.action](args.root.resolve())


if __name__ == "__main__":
    main()
