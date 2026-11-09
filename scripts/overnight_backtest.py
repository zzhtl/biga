"""使用生产 Rust 信号回放尾盘买入、下一交易日开盘退出；不进行参数搜索。"""
import argparse
import datetime as dt
import hashlib
import html
import json
from pathlib import Path

from screening_backtest import fee, tradable


def profitability_timing(equity, capital):
    if not equity:
        return dict(first_positive=None, positive_at_end=False, remained_positive_after_first=False)
    first = next((i for i, point in enumerate(equity) if point["equity"] > capital + .005), None)
    milestone = None
    if first is not None:
        point = equity[first]
        milestone = dict(date=point["date"], trading_days=first + 1,
                         calendar_days=(dt.date.fromisoformat(point["date"]) - dt.date.fromisoformat(equity[0]["date"])).days + 1,
                         net_return=point["equity"] / capital - 1)
    return dict(first_positive=milestone, positive_at_end=equity[-1]["equity"] > capital + .005,
                remained_positive_after_first=first is not None and all(p["equity"] > capital + .005 for p in equity[first:]))


def evaluate(strategy, sessions, histories, calendar, settings, start, end, ai_reports=None):
    cash = float(settings["capital"])
    positions, trades, skips, equity, actions = {}, [], [], [], []
    sessions = {s["as_of"]: s for s in sessions}
    previous_session = {calendar[i]: calendar[i - 1] for i in range(1, len(calendar))}
    next_session = dict(zip(calendar, calendar[1:]))
    last_marks = {}
    for symbol, bars in histories.items():
        known = [d for d in bars if d < start]
        if known:
            last_marks[symbol] = bars[max(known)]["close"]
    idle_days = 0
    month, month_peak, previous_equity = None, cash, cash
    paused = False
    risk_pauses = []
    for date in (d for d in calendar if start <= d <= end):
        if date[:7] != month:
            month, month_peak, paused = date[:7], previous_equity, False
        # 早盘只使用开盘价格；绝不利用当日最高价寻找有利卖点。
        for symbol, position in list(positions.items()):
            bar = histories[symbol].get(date)
            if bar:
                if abs((bar["close"] - bar["change"]) / last_marks[symbol] - 1) > .005:
                    position["unresolved_action"] = True
                    actions.append(dict(symbol=symbol, date=date))
                if date >= position["planned_exit"] and tradable(bar, symbol, "sell", bar["open"]):
                    proceeds = position["quantity"] * bar["open"]
                    costs = fee(proceeds, "sell", settings)
                    cash += proceeds - costs
                    trades.append({**position, "exit_date": date, "exit_price": bar["open"], "sell_costs": costs,
                                   "net_pnl": proceeds - costs - position["outlay"],
                                   "net_return": (proceeds - costs) / position["outlay"] - 1,
                                   "deferred_exit": date != position["planned_exit"]})
                    del positions[symbol]
        opening_equity = cash + sum(p["quantity"] * histories[s].get(date, {}).get("open", last_marks[s]) for s, p in positions.items())
        month_peak = max(month_peak, opening_equity)
        opening_drawdown = 1 - opening_equity / month_peak
        limit = settings.get("monthly_drawdown_limit")
        if limit is not None and opening_equity <= month_peak * (1 - limit) and not paused:
            paused = True
            risk_pauses.append(dict(date=date, equity=opening_equity, peak=month_peak, phase="open"))
        as_of = previous_session.get(date)
        session = sessions.get(as_of, {"candidates": []})
        candidates = session["candidates"]
        pick_limit = min(settings["slots"], settings.get("daily_pick_limit", settings["slots"]))
        bands = {}
        if strategy == "ai":
            report = (ai_reports or {}).get(as_of)
            if report and (report.get("discipline") or {}).get("version") != settings["strategy_version"]:
                raise ValueError("AI 报告不是当前隔夜策略，不能冒充新策略回测")
            candidate_map = {c["stock"]["symbol"]: c for c in report["candidates"]} if report else {}
            bands = {p["symbol"]: p["entry"] for p in report["selection"]["picks"]} if report else {}
            pick_limit = min(pick_limit, (report.get("discipline") or {}).get("daily_pick_limit", pick_limit)) if report else pick_limit
            candidates = [candidate_map[p["symbol"]] for p in report["selection"]["picks"][:pick_limit]] if report else []
        elif strategy != "pool":
            candidates = [c for c in candidates if c["overnight"]["signal"]["eligible"] and (strategy == "rebound" or c["overnight"]["eligible"])]
            candidates = sorted(candidates, key=lambda c: (-c["overnight"]["signal"]["score"], c["stock"]["symbol"]))[:pick_limit]
        slots = len(candidates) if strategy == "pool" else settings["slots"]
        if paused:
            skips.extend(dict(symbol=c["stock"]["symbol"], date=date, reason="月内回撤触及阈值，本月暂停新买入") for c in candidates)
            candidates = []
        if positions:
            skips.extend(dict(symbol=c["stock"]["symbol"], date=date, reason="旧仓未完成早盘退出，暂停新增持仓") for c in candidates)
            candidates = []
        # 单股最多占当前净值的 1/slots，受已有未退出持仓和可用现金约束。
        value_before = cash + sum(p["quantity"] * last_marks[s] for s, p in positions.items())
        allocation = value_before / max(slots, 1)
        for candidate in candidates:
            symbol = candidate["stock"]["symbol"]
            bar = histories[symbol].get(date)
            reason = None
            if symbol in positions:
                reason = "仍有未退出持仓"
            elif date not in next_session:
                reason = "缺少下一交易日，不能制定退出日"
            elif not bar or not tradable(bar, symbol, "buy", bar["close"]):
                reason = "缺失、无成交或收盘涨停，不能假定买入"
            elif settings.get("exclude_entry_limit_down") and not tradable(bar, symbol, "sell", bar["low"]):
                reason = "买入日盘中触及跌停，排除高风险，不递补"
            elif symbol not in last_marks or abs((bar["close"] - bar["change"]) / last_marks[symbol] - 1) > .005:
                reason = "价格基准变化，旧信号失效"
            elif strategy == "ai" and not bands[symbol]["low"] <= bar["close"] <= bands[symbol]["high"]:
                reason = "收盘代理价格超出 AI 尾盘区间"
            if reason:
                skips.append(dict(symbol=symbol, date=date, reason=reason))
                continue
            budget = min(cash, allocation)
            quantity = int(budget / bar["close"] / 100) * 100
            while quantity > 0 and quantity * bar["close"] + fee(quantity * bar["close"], "buy", settings) > budget:
                quantity -= 100
            if quantity < (200 if symbol.startswith("688") else 100):
                skips.append(dict(symbol=symbol, date=date, reason="现金不足最小买入数量"))
                continue
            costs = fee(quantity * bar["close"], "buy", settings)
            outlay = quantity * bar["close"] + costs
            cash -= outlay
            positions[symbol] = dict(symbol=symbol, name=candidate["stock"]["name"], signal_date=as_of,
                                     entry_date=date, entry_price=bar["close"], planned_exit=next_session[date],
                                     quantity=quantity, buy_costs=costs, outlay=outlay, unresolved_action=False)
        for symbol, bars in histories.items():
            if date in bars:
                last_marks[symbol] = bars[date]["close"]
        value = cash + sum(p["quantity"] * last_marks[s] for s, p in positions.items())
        month_peak = max(month_peak, value)
        if limit is not None and value <= month_peak * (1 - limit) and not paused:
            paused = True
            risk_pauses.append(dict(date=date, equity=value, peak=month_peak, phase="close"))
        equity.append(dict(date=date, equity=value, cash=cash, exposure=1 - cash / value, monthly_drawdown=max(opening_drawdown, 1 - value / month_peak), paused=paused))
        previous_equity = value
        if not positions:
            idle_days += 1
    peak, drawdown = settings["capital"], 0.0
    for point in equity:
        peak = max(peak, point["equity"])
        drawdown = max(drawdown, 1 - point["equity"] / peak)
    valid_trades = [t for t in trades if not t["unresolved_action"]]
    monthly = []
    previous_equity = settings["capital"]
    for point in equity:
        month = point["date"][:7]
        if not monthly or monthly[-1]["month"] != month:
            monthly.append(dict(month=month, starting_equity=previous_equity, first_date=point["date"], max_drawdown=0.0))
        row = monthly[-1]
        row.update(last_date=point["date"], ending_equity=point["equity"], net_return=point["equity"] / row["starting_equity"] - 1,
                   max_drawdown=max(row["max_drawdown"], point["monthly_drawdown"]))
        previous_equity = point["equity"]
    if actions:
        for row in monthly:
            row["net_return"], row["max_drawdown"] = None, None
    consecutive_losses, longest_loss_streak = 0, 0
    for trade in valid_trades:
        consecutive_losses = consecutive_losses + 1 if trade["net_pnl"] < 0 else 0
        longest_loss_streak = max(longest_loss_streak, consecutive_losses)
    return dict(strategy=strategy, start=start, end=end, portfolio_valid=not actions,
                net_return=equity[-1]["equity"] / settings["capital"] - 1 if equity and not actions else None,
                max_drawdown=drawdown if not actions else None,
                win_rate=sum(t["net_pnl"] > 0 for t in valid_trades) / len(valid_trades) if valid_trades else None,
                average_net_return=sum(t["net_return"] for t in valid_trades) / len(valid_trades) if valid_trades else None,
                average_gross_return=sum(t["exit_price"] / t["entry_price"] - 1 for t in valid_trades) / len(valid_trades) if valid_trades else None,
                average_exposure=sum(p["exposure"] for p in equity) / len(equity) if equity else 0,
                closed_trades=len(trades), idle_days=idle_days, total_days=len(equity),
                monthly=monthly, risk_pauses=risk_pauses, longest_loss_streak=longest_loss_streak,
                profitability_timing=profitability_timing(equity, settings["capital"]) if not actions else None,
                deferred_exits=sum(t["deferred_exit"] for t in trades), open_positions=list(positions.values()),
                corporate_actions=actions, trades=trades, skips=skips, equity=equity)


def evaluate_ai_coverage(reports, sessions, histories, calendar, settings, start, end):
    required = sorted(s["as_of"] for s in sessions if any(c["overnight"]["eligible"] for c in s["candidates"]))
    missing = [date for date in required if date not in reports]
    result = evaluate("ai", sessions, histories, calendar, settings, start, end, reports)
    result.update(period="ai_daily", evaluated_ai_windows=sorted(reports), required_ai_windows=required,
                  missing_ai_windows=missing, rules_empty_windows=len(sessions) - len(required),
                  coverage_note="有合格候选的日期逐日运行真实AI；无合格候选由硬门槛确定空仓。缺失/失败的AI窗口不当作空仓收益。")
    if missing:
        result["portfolio_valid"] = False
        result["net_return"] = result["max_drawdown"] = None
        result["profitability_timing"] = None
        for month in result["monthly"]:
            month["net_return"] = month["max_drawdown"] = None
    return result


def main(output):
    plan = json.loads((output / "plan.json").read_text())
    signals_path = output / "signals.json"
    signals = json.loads(signals_path.read_text())
    if signals["version"] != plan["strategy_version"]:
        raise ValueError("策略版本与预定计划不一致")
    plan["daily_pick_limit"] = signals["discipline"].get("daily_pick_limit", plan.get("daily_pick_limit", plan["slots"]))
    data = Path(plan["source"])
    histories = {}
    for path in sorted(data.glob("history-*.json")):
        downloaded = json.loads(path.read_text())
        histories[downloaded["stock"]["symbol"]] = {b["date"]: b for b in downloaded["bars"]}
    calendar = signals["calendar"]
    start = calendar[calendar.index(plan["signal_start"]) + 1]
    last_signal = plan["signal_end"]
    end = calendar[min(calendar.index(last_signal) + 2, len(calendar) - 1)]
    sessions = [s for s in signals["sessions"] if s["as_of"] < calendar[calendar.index(end) - 1]]
    results = []
    risk_path = output / "risk-plan.json"
    risk_plan = json.loads(risk_path.read_text()) if risk_path.exists() else None
    for label, begin, finish in (("full", start, end), ("holdout", plan["holdout_start"], end)):
        for strategy in ("pool", "rebound", "validated"):
            result = evaluate(strategy, sessions, histories, calendar, plan, begin, finish)
            result["period"] = label
            results.append(result)
        if risk_plan:
            for slots in risk_plan["slots"]:
                settings = dict(plan, slots=slots, monthly_drawdown_limit=risk_plan["monthly_drawdown_limit"])
                result = evaluate("validated", sessions, histories, calendar, settings, begin, finish)
                result.update(period=label, strategy=f"validated_{slots}_risk10")
                results.append(result)
    ai_reports = {}
    for path in sorted((output / "ai").glob("*/report.json")):
        report = json.loads(path.read_text())
        ai_reports[report["as_of"]] = report
    if plan.get("ai_all_eligible_sessions"):
        for slots in (risk_plan["slots"] if risk_plan else [plan["slots"]]):
            settings = dict(plan, slots=slots)
            result = evaluate_ai_coverage(ai_reports, sessions, histories, calendar, settings, start, end)
            result["strategy"] = f"ai_daily_{slots}"
            results.append(result)
    elif ai_reports:
        ai_end = max(r["dates"][1] for r in ai_reports.values())
        ai_start = min(r["dates"][0] for r in ai_reports.values())
        if ai_end <= calendar[-1]:
            result = evaluate("ai", sessions, histories, calendar, plan, ai_start, ai_end, ai_reports)
            result["period"] = "ai_windows"
            result["evaluated_ai_windows"] = sorted(ai_reports)
            result["coverage_note"] = "仅上述两个预选窗口实际运行模型；其余日期没有AI推荐，按现金处理，不代表每日AI策略业绩"
            results.append(result)
    summary = dict(plan=plan, risk_plan=risk_plan, signals_sha256=hashlib.sha256(signals_path.read_bytes()).hexdigest(),
                   disclaimer="后半期按预定参数单列，无参数寻优；当前固定池仍有存活者偏差。AI窗口与规则回测单列。",
                   results=results)
    (output / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    percent = lambda v: "无有效结果" if v is None else f"{v * 100:.2f}%"
    labels = {"pool": "有效池等权隔夜", "rebound": "超跌止跌 · 隔夜", "validated": "增加历史收益门槛", "ai": "真实 AI 筛选 · 尾盘区间代理"}
    if plan.get("ai_all_eligible_sessions"):
        labels.update({f"ai_daily_{slots}": f"完整筛选执行流程 · 每日最多1只 · 单股上限{100 / slots:.1f}%" for slots in (risk_plan["slots"] if risk_plan else [plan["slots"]])})
    if risk_plan:
        labels.update({f"validated_{slots}_risk10": f"每日重选 · 最多{min(slots,plan['daily_pick_limit'])}只 · 单股上限{100 / slots:.1f}% · 月回撤10%暂停" for slots in risk_plan["slots"]})
    rows = "".join(f"<tr><td>{r['period']}</td><td>{labels[r['strategy']]}</td><td>{percent(r['net_return'])}</td><td>{percent(r['max_drawdown'])}</td><td>{percent(r['win_rate'])}</td><td>{r['closed_trades']}</td><td>{r['idle_days']}/{r['total_days']}</td><td>{r['deferred_exits']}</td></tr>" for r in results)
    economics = "".join(f"<tr><td>{r['period']}</td><td>{labels[r['strategy']]}</td><td>{percent(r['average_gross_return'])}</td><td>{percent(r['average_net_return'])}</td><td>{percent(r['average_exposure'])}</td></tr>" for r in results)
    limitations = "".join(f"<li>{html.escape(x)}</li>" for x in plan["limitations"])
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>尾买早卖策略验证</title><style>body{{font:16px/1.7 system-ui;max-width:1200px;margin:35px auto;padding:20px;color:#183044}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:10px;text-align:right}}h1{{color:#11687a}}</style><h1>尾盘买入、次日早盘退出 · 真实日线代理回测</h1><p>{start} 至 {end}，后半期从 {plan['holdout_start']} 开始。固定规则，不搜索最优参数。资金 100 万，基础策略每股最多 10%，集中对照每股最多 1/3；不足持仓留现金，基准为有效池等权。</p><p>单股规则筛选的统计口径：{html.escape(signals['discipline']['costs'])}；组合按各自实际分配金额计算相同费率和最低佣金。推荐用信号前已完成日线，不用买入日完整K线产生买入信号。涨停不买、跌停不能卖则顺延并记录。</p><table><tr><th>区间</th><th>策略</th><th>扣费收益</th><th>收盘净值回撤</th><th>单笔胜率</th><th>平仓数</th><th>空仓天数</th><th>延期卖出</th></tr>{rows}</table><p>无合适标的即空仓；空仓零收益不构成策略具有盈利能力的证据。发生未解析公司行动时，组合收益留空。后半期是固定规则的时间切分检验，不是全市场独立实盘。</p><ul>{limitations}</ul><p><a href="results.json">逐笔交易与净值 JSON</a> · <a href="plan.json">事先固定的规则和成本</a></p></html>'''
    page = page.replace('<p><a href="results.json">', f'<h2>每笔收益与资金使用</h2><p>不同策略的仓位和交易频次不同，低回撤可能主要来自更多现金；须同时比较单笔净收益。</p><table><tr><th>区间</th><th>策略</th><th>单笔毛收益均值</th><th>单笔净收益均值</th><th>平均隔夜仓位</th></tr>{economics}</table><p><a href="results.json">')
    monthly_rows = "".join(f"<tr><td>{labels[r['strategy']]}</td><td>{m['month']}</td><td>{percent(m['net_return'])}</td><td>{percent(m['max_drawdown'])}</td></tr>" for r in results if (r['period'] == 'full' and r['strategy'].startswith('validated')) or r['period'] == 'ai_daily' for m in r['monthly'])
    page = page.replace('<p><a href="results.json">', f'<h2>月度组合结果（首尾月份可能不完整）</h2><p>每日重新筛选，不固定每天买同一只股票；每笔仍在尾盘买、次日早盘卖。允许单笔亏损，评价月度净收益。用户指定月内从净值高点回撤10%暂停本月新买入；已有仓位继续按早盘规则退出，跨月重新评估。跳空或不能成交可能超过10%，这不是损失上限保证。</p><table><tr><th>方案</th><th>月份</th><th>净收益</th><th>月内回撤</th></tr>{monthly_rows}</table><p>真实 AI 仅在 {html.escape("、".join(sorted(ai_reports)) or "尚未执行")} 回放；其他日期未运行模型，按现金处理，不能把两个窗口当成每日 AI 策略的完整业绩。</p><p><a href="results.json">')
    if plan.get("ai_all_eligible_sessions"):
        audit = next(r for r in results if r["period"] == "ai_daily")
        coverage = f"AI 应运行 {len(audit['required_ai_windows'])} 个有合格候选的日期，已完成 {len(audit['evaluated_ai_windows'])} 个；硬门槛直接空仓 {audit['rules_empty_windows']} 个日期；缺失 {len(audit['missing_ai_windows'])} 个。缺失 AI 日期时不公布完整收益。"
        begin = page.index('<p>真实 AI 仅在 ')
        finish = page.index('</p>', begin) + 4
        page = page[:begin] + '<p>' + coverage + '</p>' + page[finish:]
        page = page.replace('<h1>尾盘买入、次日早盘退出 · 真实日线代理回测</h1>', '<h1>每日最多一只 · 尾买早卖回测</h1><p>规则对照按技术反弹分排序；实际AI策略按收益40/风险25/止跌20/流动性15评分，仅选择第一名，价格超界不递补。这两种排序分开统计。</p>')
    timing_rows = []
    for result in results:
        if result["period"] not in ("full", "ai_daily") or result["strategy"] == "pool":
            continue
        timing = result["profitability_timing"]
        first = timing["first_positive"] if timing else None
        reached = f"{first['date']}（第{first['trading_days']}个交易日 / {first['calendar_days']}个日历日）" if first else "区间内未转正" if timing else "数据尚不完整"
        timing_rows.append(f"<tr><td>{labels[result['strategy']]}</td><td>{reached}</td><td>{percent(result['net_return'])}</td><td>{'是' if timing and timing['remained_positive_after_first'] else '否' if timing else '未验证'}</td></tr>")
    page = page.replace('<p><a href="results.json">', '<h2>多久转正与最终结果</h2><p>以启动时本金为基准，扣除费用后的累计账户净值首次大于本金；持仓按已知收盘价估值。首次转正只是历史路径统计，不是回看后选择退出点，也不等于之后一直盈利。月度回撤规则是风险约束，不要求每月盈利。</p><table><tr><th>方案</th><th>首次累计转正</th><th>期末净收益</th><th>转正后是否始终保持盈利</th></tr>' + ''.join(timing_rows) + '</table><p><a href="results.json">')
    (output / "report.html").write_text(page)
    for r in results:
        print(r["period"], labels[r["strategy"]], "净收益", percent(r["net_return"]), "回撤", percent(r["max_drawdown"]), "交易", r["closed_trades"], "空仓", r["idle_days"], "未平仓", len(r["open_positions"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
