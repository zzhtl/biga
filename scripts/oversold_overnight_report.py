"""核查超跌研究的真实时点与连续账户，输出完整结果。"""
import collections
import csv
import gzip
import hashlib
import html
import json

from paired_backtest import PROJECT, load, save, digest
from oversold_overnight_research import BASE, ROOT, FAMILIES, GATES, LABELS, GATE_LABELS


def label(variant):
    if variant == "monthly_walk_forward":
        return "仅用已结算历史逐月择规则"
    family, gate, _ = variant.split("_")
    return LABELS[family] + "／" + GATE_LABELS[gate]


def audit_data():
    checks, problems, missing = 0, [], []
    for file in sorted((ROOT / "minutes").glob("*.json")):
        raw, reference = load(file), load(ROOT / "daily" / file.name)
        daily = {r[0]: dict(zip(reference["fields"], r)) for r in reference["rows"]}
        groups = collections.defaultdict(list)
        for values in raw["rows"]:
            row = dict(zip(raw["fields"], values))
            groups[row["date"]].append(row)
        for day, rows in groups.items():
            if day not in daily:
                continue
            checks += 1
            bar = daily[day]
            volume, amount = sum(float(r["volume"]) for r in rows), sum(float(r["amount"]) for r in rows)
            price_diff = float(rows[-1]["close"]) - float(bar["close"])
            vr = volume / float(bar["volume"]) - 1 if float(bar["volume"] or 0) else 0
            ar = amount / float(bar["amount"]) - 1 if float(bar["amount"] or 0) else 0
            if len(rows) != 48 or abs(price_diff) > .011 or abs(vr) > .02 or abs(ar) > .02:
                problems.append({"code": file.stem, "day": day, "rows": len(rows), "close_difference": price_diff, "volume_difference": vr, "amount_difference": ar})
        for day in raw["missing_dates"]:
            if day != "2026-11-09":
                missing.append({"code": file.stem, "day": day, "status": daily.get(day, {}).get("tradestatus")})
    save(ROOT / "data-audit.json", {"stock_day_checks": checks, "problems": problems, "historical_missing": missing,
                                   "use": "事后行情核验，不用整日质检结果筛股票；冲突须解决并保留来源后才能评价。"})
    print({"stock_day_checks": checks, "problems": problems, "missing": missing}, flush=True)


def run():
    plan, shortlists, orders = load(ROOT / "protocol.json"), load(ROOT / "shortlists.json"), load(ROOT / "orders.json")
    results = load(ROOT / "results.json")["results"]
    walk = load(ROOT / "walk-forward-schedule.json")
    assert list(shortlists) == plan["buy_dates"] == list(orders)
    source_review = load(ROOT / "source-review.json")
    assert source_review["original_audit_sha256"] == digest(ROOT / "data-audit.json")
    assert not source_review["blocking_problems"]
    assert len(source_review["reviewed"]) == len(load(ROOT / "data-audit.json")["problems"])
    daily_bars, minute_bars, source_files, trades_checked = 0, 0, 0, 0
    for day, shortlist in shortlists.items():
        raw = gzip.decompress((BASE / "daily-decisions" / day / "visible-daily.json.gz").read_bytes())
        assert hashlib.sha256(raw).hexdigest() == shortlist["base_visible_sha256"]
        snapshot = json.loads(raw)
        for stock in snapshot["stocks"]:
            assert max(b["date"] for b in stock["bars"]) == shortlist["daily_as_of"] < day
            daily_bars += len(stock["bars"])
        for path in (ROOT / "orders" / day / "visible").glob("*/*.json"):
            rows = load(path)
            assert rows[-1]["day"] == day + " 14:40:00"
            assert all(r["day"] <= day + " 14:40:00" for r in rows)
            minute_bars += len(rows)
        for key, order in orders[day].items():
            if order["status"] != "ready":
                continue
            family, gate = key.split("_")
            assert order["candidate"]["code"] in [r["code"] for r in shortlist["shortlists"][family]]
            assert order["visible_through"] == day + " 14:40:00"
            if family == "dayflush":
                assert order["day_atr_change"] < -1
            if gate in ["reclaim", "stable"]:
                assert order["visible_last"] > order["vwap"] and order["last30_change_pct"] > 0
            if gate == "stable":
                assert order["recent_low"] - order["earlier_low"] >= .005
                assert order["visible_last"] - order["vwap"] <= .5 * order["candidate"]["atr"]
    for month, training in walk["training"].items():
        for row in training:
            assert row["max_label_time"] is None or row["max_label_time"][:10] <= walk["schedule"][month]["known_through"]
    for path in (ROOT / "minutes").glob("*.json"):
        for source in load(path)["sources"]:
            assert digest(PROJECT / source["path"]) == source["sha256"]
            source_files += 1
    for result in results:
        assert len(result["events"]) == len(plan["buy_dates"])
        events = {e["date"]: e for e in result["events"]}
        for trade in result["trades"]:
            assert trade["entry_time"] == "15:00:00" and trade["exit_time"] == "09:40:00"
            assert trade["exit_date"] == plan["calendar"][plan["calendar"].index(trade["entry_date"]) + 1]
            assert trade["quantity"] == events[trade["entry_date"]]["shares_prespecified"]
            assert trade["entry_price"] <= trade["limit_price"] + 1e-8
            assert trade["quantity"] % 100 == 0
            trades_checked += 1
        if result["valid"]:
            assert abs(sum(t["net_pnl"] for t in result["trades"]) - result["net_pnl"]) < 1e-6
            assert abs(result["ending_cash"] + sum(r["net_cash"] for r in result["dividend_receivables"]) - plan["capital"] - result["net_pnl"]) < 1e-6
    verification = {"planned_days": len(plan["buy_dates"]), "daily_bar_records_checked": daily_bars,
                    "visible_minute_rows_checked": minute_bars, "source_files_checked_including_reuse": source_files,
                    "closed_trade_records_checked_including_shared_variants_and_stress": trades_checked,
                    "daily_before_decision_day": True, "intraday_at_or_before_1440": True, "all_entries_1500_exits_next_session_0940": True,
                    "shares_prespecified": True, "training_labels_only_in_past": True, "cash_conserved": True,
                    "protocol_sha256": digest(ROOT / "protocol.json"), "shortlists_sha256": digest(ROOT / "shortlists.json"),
                    "orders_sha256": digest(ROOT / "orders.json"), "results_sha256": digest(ROOT / "results.json"),
                    "data_conflicts_reviewed": source_review["reviewed"],
                    "limitations": ["所有2026已读历史属于研发，非独立验证", "固定年初423股且按日线有限候选比较，不是全市场实时扫描",
                                    "行业快照的逐条公开时点未单独归档", "报价成交代理，缺乏盘口队列与部分成交证明", "最大回撤只取5分钟收盘采样"]}
    save(ROOT / "verification.json", verification)
    admission = []
    monthly = []
    months = sorted({d[:7] for d in plan["buy_dates"]})
    for result in results:
        prior = plan["capital"]
        failure = min((f["date"][:7] for f in result["failures"]), default=None)
        for month in months:
            points = [p for p in result["equity"] if p["date"][:7] <= month]
            value = points[-1]["equity"] if points else prior
            complete = failure is None or month < failure
            monthly.append({"variant": result["variant"], "stress": result["extra_cost_per_side"], "month": month,
                            "net_return": value / prior - 1 if complete else None, "ending_equity": value if complete else None,
                            "trades": sum(t["exit_date"].startswith(month) for t in result["trades"])})
            prior = value
        if result["extra_cost_per_side"]:
            continue
        stress = next(r for r in results if r["variant"] == result["variant"] and r["extra_cost_per_side"] == .001)
        passed = (result["valid"] and stress["valid"] and result["net_pnl"] > 0 and stress["net_pnl"] > 0
                  and result["sampled_max_drawdown"] <= .10 and result["closed_trades"] >= 30 and result["pnl_without_best"] > 0)
        admission.append({"variant": result["variant"], "passed_research_threshold": bool(passed), "independent_validation": False})
    save(ROOT / "admission.json", admission)
    save(ROOT / "monthly-results.json", {"basis": "同一账户，不重置本金；11月为截至9日的部分月份", "rows": monthly})
    for filename, key, fields in [
        ("trades.csv", "trades", ["strategy", "variant", "stress", "code", "name", "entry_date", "entry_time", "entry_price", "quantity", "limit_price", "exit_date", "exit_time", "exit_price", "exit_quantity", "net_pnl", "dividend_net", "dividend_tax"]),
        ("decisions.csv", "events", ["strategy", "stress", "date", "variant", "status", "code", "limit_price", "shares_prespecified", "order_information_at"])]:
        with (ROOT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for result in results:
                for row in result[key]:
                    writer.writerow({**row, "strategy": result["variant"], "variant": row.get("variant", result["variant"]), "stress": result["extra_cost_per_side"]})
    fmt = lambda value, percent=False: "未能完整结算" if value is None else (f"{value:.2%}" if percent else f"{value:,.2f}")
    table = []
    for result in results:
        if result["extra_cost_per_side"]:
            continue
        stress = next(r for r in results if r["variant"] == result["variant"] and r["extra_cost_per_side"] == .001)
        passed = next(r["passed_research_threshold"] for r in admission if r["variant"] == result["variant"])
        cells = [label(result["variant"]), result["closed_trades"], fmt(result["net_pnl"]), fmt(result["net_return"], True),
                 fmt(result["sampled_max_drawdown"], True), fmt(stress["net_return"], True), fmt(result["pnl_without_best"]), "通过研发门槛" if passed else "未通过"]
        table.append("<tr>" + "".join("<td>" + html.escape(str(c)) + "</td>" for c in cells) + "</tr>")
    schedules = []
    for month, choice in walk["schedule"].items():
        schedules.append(f'<tr><td>{month}</td><td>{html.escape(label(choice["variant"])) if choice["variant"] else "空仓"}</td><td>{choice["known_through"]}</td></tr>')
    failures = [{"variant": r["variant"], **f} for r in results if not r["extra_cost_per_side"] for f in r["failures"]]
    save(ROOT / "failures.json", failures)
    definitions = ''.join('<li><strong>' + html.escape(LABELS[f]) + '</strong>：' + html.escape(plan["oversold_definitions"][f]) + '</li>' for f in FAMILIES)
    gates = ''.join('<li><strong>' + html.escape(GATE_LABELS[g]) + '</strong>：' + html.escape(plan["oversold_gates"][g]) + '</li>' for g in GATES)
    (ROOT / "report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>超跌隔夜回测</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1250px;margin:30px auto;padding:20px;color:#26313d}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}a{color:#1261ae}</style>'
        '<h1>超跌为主：15:00买入，下一交易日09:40卖出</h1><p>2026-01-05至11-06共203个买入交易日，退出至11月9日09:40。'
        '沿用年初423只沪深主板股票、5万元连续账户、100股整手、每日最多一只和一仓。全部历史已用于研发，不是独立前向结果。</p>'
        '<h2>先冻结的四类超跌与三档确认</h2><ul>' + definitions + '</ul><ul>' + gates + '</ul>'
        '<p>先按前一交易日及更早的信息筛候选；当天只读截至14:40的完整分钟，14:45确定唯一标的。'
        'ATR沿用生产工具prior_atr14口径；多个超跌指标分别研究，不重复计票。选中后以14:40价格上浮1%并向下取到分确定限价及股数。'
        '15:00超限或不可成交则放弃，不递补；09:40停牌、跌停或缺价保留失败。所有股票池过滤均不读取后续收益。</p>'
        '<p>15:00统一按日线收盘价结算。两处分钟末价与独立来源确认的收盘价相差2分钱，已保留原文并改正结算来源；'
        '另外两处上一年最后一日的分时量额差异，仅影响本轮未使用的同期量比。选择输入、阈值和候选未因此调整。'
        '分钟供应商之间仍存在一分钱采样差异，未证明策略跨来源完全不敏感。详见<a href="source-review.json">来源复核</a>和<a href="closing-price-addendum.json">收盘价结算补充</a>。</p>'
        '<h2>全部方案连续账户结果</h2><p>费用：双边佣金万三最低5元、过户费十万分之一、卖出印花税万五、每边10bp滑点；压力列额外每边10bp并重算股数和现金。'
        '已核实分红按此前同一资金与税费口径处理，未知公司行动不填造。最大回撤仅为5分钟收盘采样。</p>'
        '<table><tr><th>规则</th><th>平仓数</th><th>净盈亏/元</th><th>净收益</th><th>采样回撤</th><th>增加成本后</th><th>剔除最佳单笔/元</th><th>研发验收</th></tr>'
        + ''.join(table) + '</table><p>研发验收仍要求至少30笔、净收益与增加成本后均为正、剔除最佳单笔后为正、回撤不超过10%。'
        '完整收益留空表示执行或数据未解决，不能算成空仓。所有方案、失败与亏损均保留；事后最高收益不能冒充当时已经选中的规则。</p>'
        '<h2>只用过去数据逐月选择</h2><p>每月开始前只用此前已平仓的最近60个买入日，沿用上轮训练门槛；没有合格规则就空仓。1月没有今年已经结算的训练样本，按冻结计划空仓。</p>'
        '<table><tr><th>月份</th><th>使用规则</th><th>训练信息截止</th></tr>' + ''.join(schedules) + '</table>'
        '<p>本报告是固定年初股票组与有限候选的条件性研究，不是全市场每日扫描。历史行业快照逐条公开时点未单独存档。'
        '虽然程序输入按历史时点截断，但今年数据已被研发查看，因此不能宣称独立样本外验证；报价代理也不是券商实际成交。本轮未逐日调用AI，不称AI业绩。</p>'
        '<p><a href="protocol.json">冻结规则</a> · <a href="trades.csv">逐笔交易</a> · <a href="decisions.csv">全部交易日记录</a> · '
        '<a href="monthly-results.json">全部分月结果</a> · <a href="walk-forward-schedule.json">逐月训练与选择</a> · '
        '<a href="verification.json">真实输入和账本核验</a> · <a href="results.json">完整结果</a> · <a href="failures.json">失败记录</a></p></html>')
    print(json.dumps({"verification": verification, "admission": admission}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import sys
    audit_data() if len(sys.argv) > 1 and sys.argv[1] == "audit-data" else run()
