"""核查真实历史回放的输入时间边界、资金和执行记录，生成可审阅报告。"""
import collections
import csv
import gzip
import hashlib
import html
import json
from pathlib import Path

from paired_backtest import PROJECT, load, save, digest
from pit_overnight_research import ROOT

LABELS = {"liquid": "流动性基线", "momentum20": "20日动量", "trend_pullback": "上升趋势回落",
          "reversal3": "三日下跌修复", "low_vol_trend": "低波动上升趋势", "three_session_rise": "三日量价递升",
          "second_retest": "二次回踩突破", "ma5_cross_ma10": "MA5/MA10金叉", "monthly_walk_forward": "逐月只用过去择规则"}


def monthly_results():
    results = load(ROOT / "results.json")["results"]
    months = sorted({d[:7] for d in load(ROOT / "protocol.json")["buy_dates"]})
    rows = []
    for result in results:
        previous = 50000.0
        failure_month = min((f["date"][:7] for f in result["failures"]), default=None)
        for month in months:
            complete = failure_month is None or month < failure_month
            points = [p for p in result["equity"] if p["date"][:7] <= month]
            current = points[-1]["equity"] if points else previous
            rows.append({"variant": result["variant"], "extra_cost_per_side": result["extra_cost_per_side"], "month": month,
                         "valid": complete, "start_equity": previous if complete else None,
                         "end_equity": current if complete else None, "net_change": current - previous if complete else None,
                         "return": current / previous - 1 if complete else None,
                         "closed_trades": sum(t["exit_date"].startswith(month) for t in result["trades"])})
            previous = current
    save(ROOT / "monthly-results.json", {"basis": "同一连续账户月末采样权益变化，包含跨月持仓；不是每月重置本金。11月仅截至11月9日09:40。", "rows": rows})
    chosen = [r for r in rows if r["variant"] == "three_session_rise_reclaim" and r["extra_cost_per_side"] == 0]
    table = '<h2>完整结算中收益最高方案的分月表现</h2><p>三日量价递升＋分时修复，仅为事后研发比较，不代表当时已经选择此规则。以下是同一账户月度权益变化，11月为截至9日的部分月份。</p><table><tr><th>月份</th><th>月度权益变化</th><th>月内退出笔数</th></tr>'
    for row in chosen:
        table += f'<tr><td>{row["month"]}</td><td>{row["return"]:.2%}</td><td>{row["closed_trades"]}</td></tr>'
    table += '</table><p><a href="monthly-results.json">全部方案的连续账户分月结果</a></p>'
    path = ROOT / "report.html"
    text = path.read_text()
    marker = '<h2>公司行动与证据边界</h2>'
    if '<h2>完整结算中收益最高方案的分月表现</h2>' not in text:
        path.write_text(text.replace(marker, table + marker))


def label(variant):
    if variant in LABELS:
        return LABELS[variant]
    family, gate = variant.rsplit("_", 1)
    return LABELS[family] + ("＋分时修复" if gate == "reclaim" else "")


def run():
    plan = load(ROOT / "protocol.json")
    calendar = plan["calendar"]
    days = load(ROOT / "daily-decisions.json")
    orders = load(ROOT / "orders.json")
    results = load(ROOT / "results.json")["results"]
    walk = load(ROOT / "walk-forward-schedule.json")
    assert list(days) == plan["buy_dates"] == list(orders)
    assert load(ROOT / "calendar-check.json")["matched"]
    daily_bars, minute_rows, fills = 0, 0, 0
    for day, decision in days.items():
        raw = gzip.decompress((ROOT / "daily-decisions" / day / "visible-daily.json.gz").read_bytes())
        assert hashlib.sha256(raw).hexdigest() == decision["visible_sha256"]
        snapshot = json.loads(raw)
        for stock in snapshot["stocks"]:
            assert stock["bars"][-1]["date"] == decision["daily_as_of"] < day
            assert all(b["date"] < day for b in stock["bars"])
            daily_bars += len(stock["bars"])
        for exclusion in decision["known_exclusions"]:
            if "out_date" in exclusion:
                assert exclusion["out_date"] <= day
        for path in (ROOT / "orders" / day / "visible").glob("*/*.json"):
            rows = load(path)
            assert all(r["day"] <= day + " 14:40:00" for r in rows)
            assert rows[-1]["day"] == day + " 14:40:00"
            minute_rows += len(rows)
        for order in orders[day].values():
            if order["status"] == "ready":
                assert order["visible_through"] == day + " 14:40:00"
    for month, rows in walk["training"].items():
        cutoff = walk["schedule"][month]["known_through"]
        for row in rows:
            assert row["max_label_time"] is None or row["max_label_time"][:10] <= cutoff
    for result in results:
        assert len(result["events"]) == len(plan["buy_dates"])
        events = {e["date"]: e for e in result["events"]}
        for trade in result["trades"]:
            assert trade["entry_time"] == "15:00:00" and trade["exit_time"] == "09:40:00"
            assert calendar[calendar.index(trade["entry_date"]) + 1] == trade["exit_date"]
            assert trade["entry_price"] <= trade["limit_price"] + 1e-8
            assert events[trade["entry_date"]]["shares_prespecified"] == trade["quantity"]
            assert trade["quantity"] % 100 == 0
            assert abs((trade["exit_quantity"] * trade["exit_price"] - trade["sell_costs"] + trade["dividend_net"] - trade["outlay"]) - trade["net_pnl"]) < 1e-6
            fills += 1
        if result["valid"]:
            assert abs(sum(t["net_pnl"] for t in result["trades"]) - result["net_pnl"]) < 1e-6
            assert abs(result["ending_cash"] + sum(x["net_cash"] for x in result["dividend_receivables"]) - plan["capital"] - result["net_pnl"]) < 1e-6
    source_count = 0
    for path in (ROOT / "minutes").glob("*.json"):
        for source in load(path).get("sources", []):
            assert digest(PROJECT / source["path"]) == source["sha256"]
            source_count += 1
    unique_trades = {(t["code"], t["entry_date"]) for r in results for t in r["trades"]}
    checks = {"planned_buy_days": len(plan["buy_dates"]), "daily_visible_bar_records_checked": daily_bars,
              "minute_visible_row_records_checked": minute_rows, "source_files_checked_including_reuse": source_count,
              "all_daily_before_decision_day": True, "all_intraday_at_or_before_1440": True,
              "all_monthly_training_labels_prior_to_month": True, "all_fills_at_1500_and_next_session_0940": True,
              "all_shares_prespecified": True, "cash_conservation_checked": True,
              "trade_records_checked_including_shared_variants_and_stress": fills,
              "unique_stock_entry_days_in_closed_trades": len(unique_trades), "protocol_sha256": digest(ROOT / "protocol.json"),
              "orders_sha256": digest(ROOT / "orders.json"), "results_sha256": digest(ROOT / "results.json"),
              "script_sha256": digest(PROJECT / "scripts/pit_overnight_research.py"),
              "limits": ["固定2025年底423只科技股票，不代表全部沪深主板或年内新股", "行业历史快照的逐条公开时间未单独归档，使用跨年滞后",
                         "2026历史已经被研发查看，不是未见样本或前向验证", "15:00和09:40分钟报价为成交代理，无盘口队列或券商回执", "回撤为5分钟收盘采样，未覆盖所有盘中极值"]}
    save(ROOT / "verification.json", checks)
    admission = []
    for r in results:
        if r["extra_cost_per_side"] != 0:
            continue
        stress = next(s for s in results if s["variant"] == r["variant"] and s["extra_cost_per_side"] == .001)
        passed = (r["valid"] and stress["valid"] and r["net_pnl"] > 0 and stress["net_pnl"] > 0
                  and r["sampled_max_drawdown"] <= .10 and r["closed_trades"] >= 30 and r["pnl_without_best"] > 0)
        admission.append({"variant": r["variant"], "passed_frozen_research_criteria": bool(passed),
                          "independently_validated": False})
    save(ROOT / "admission.json", admission)
    with (ROOT / "trades.csv").open("w", newline="") as stream:
        fields = ["variant", "extra_cost_per_side", "code", "name", "entry_date", "entry_time", "entry_price", "limit_price", "quantity",
                  "exit_date", "exit_time", "exit_price", "exit_quantity", "buy_costs", "sell_costs", "dividend_net", "dividend_tax", "net_pnl"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerows({**t, "variant": r["variant"], "extra_cost_per_side": r["extra_cost_per_side"]} for t in r["trades"])
    with (ROOT / "decisions.csv").open("w", newline="") as stream:
        fields = ["strategy", "extra_cost_per_side", "date", "variant", "status", "code", "limit_price", "shares_prespecified", "order_information_at"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerows({**e, "strategy": r["variant"], "extra_cost_per_side": r["extra_cost_per_side"]} for e in r["events"])
    money = lambda n: "未完成" if n is None else f"{n:,.2f}"
    pct = lambda n: "未完成" if n is None else f"{n:.2%}"
    body = []
    for r in results:
        if r["extra_cost_per_side"]:
            continue
        stress = next(s for s in results if s["variant"] == r["variant"] and s["extra_cost_per_side"] == .001)
        passed = next(a["passed_frozen_research_criteria"] for a in admission if a["variant"] == r["variant"])
        cells = [label(r["variant"]), r["closed_trades"], money(r["net_pnl"]), pct(r["net_return"]), pct(r["sampled_max_drawdown"]),
                 money(stress["net_pnl"]), money(r["pnl_without_best"]), "通过研发门槛" if passed else "未通过"]
        body.append("<tr>" + "".join("<td>" + html.escape(str(c)) + "</td>" for c in cells) + "</tr>")
    month_rows = []
    for month, selected in walk["schedule"].items():
        month_rows.append("<tr><td>" + month + "</td><td>" + (html.escape(label(selected["variant"])) if selected["variant"] else "空仓")
                          + "</td><td>" + selected["known_through"] + "</td><td>" + str(len(selected["training_dates"])) + "</td></tr>")
    all_failures = [{"variant": r["variant"], **f} for r in results if not r["extra_cost_per_side"] for f in r["failures"]]
    save(ROOT / "failures.json", all_failures)
    (ROOT / "report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>2026固定隔夜逐时点回测</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1250px;margin:30px auto;padding:20px;color:#202530}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}a{color:#1462b7}.note{background:#f3f5f8;padding:14px}code{overflow-wrap:anywhere}</style>'
        '<h1>2026年固定隔夜回测：15:00买，下一交易日09:40卖</h1>'
        '<p>买入决策范围：2026-01-05至2026-11-06，共203个交易日；最后退出为11月9日09:40。今年尚未发生的日期不在结果中。'
        '本金5万元，100股整手，每日最多一只、最多一仓，单笔预算不超过5万元。允许空仓，失败与缺数据单列。</p>'
        '<p>股票范围固定为2025年底已经上市、历史行业属于计算机通信电子设备、仪器仪表、电信、互联网、软件信息服务的423只沪深主板股票。'
        '保留年内退市股票此前的历史，每日重新筛选；这不是全市场策略，也不含2026年新上市股票。</p>'
        '<div class="note">14:45决策：完整日线最多到前一交易日，分钟最多到当天14:40；15:00收盘仅用于后续成交结算。'
        '限价为14:40报价上浮1%并向下取到分，按限价和当时现金事前算股数，收盘超限则未成交，不递补。'
        '下一交易日09:40采用真实5分钟收盘报价，停牌/跌停/缺价保留失败。双边佣金万三最低5元、过户费十万分之一、卖出印花税万五、每边10bp滑点。'
        '成本压力另加每边10bp并重新计算股数和现金。</div>'
        '<h2>全部冻结方案的连续账户结果</h2><p>表内固定规则结果用于研发比较，不能把事后最赚钱的规则当成全年事前已经选中的规则。'
        '通过研发门槛还要求至少30笔、回撤不超过10%、额外成本后为正且去掉最佳单笔仍为正；不代表独立验证通过。</p>'
        '<table><tr><th>规则</th><th>平仓笔数</th><th>净盈亏/元</th><th>账户收益</th><th>采样回撤</th><th>增加成本后/元</th><th>去掉最佳单笔/元</th><th>结果</th></tr>'
        + ''.join(body) + '</table><h2>逐月选择的真实时间顺序</h2><p>每月只用此前已经退出的最近60个买入交易日评估16个规则；至少20个训练日、10笔交易，'
        '净额、额外成本净额和去掉最佳单笔均为正，回撤≤10%，按预先定义的均值减波动惩罚排序。无人通过则空仓；1月没有本年度训练样本，按冻结计划空仓。</p>'
        '<table><tr><th>月份</th><th>当月采用</th><th>训练信息截止</th><th>训练买入日数</th></tr>' + ''.join(month_rows)
        + '</table><h2>公司行动与证据边界</h2><p>已核实现金分红和可上市交易的资本公积转增进入结算，隔夜个人持股按20%红利税预提。'
        '税后股息先记应收，派息日之后首个交易日才允许用于买入；未解决的公司行动不计算完整收益。'
        '仅有报价代理，没有实际证券委托、盘口队列或部分成交证据；回撤仅按5分钟收盘采样。</p>'
        '<p>历史行业快照逐条公告时间没有单独归档，本轮使用跨年滞后；2026部分历史在此前研究已被查看，因此全部属于研发。'
        '程序逐时点隔离与按时间选择规则，可以防止后续行情直接进入历史判断，但不能把已看过的数据变回独立检验集。本轮未调用AI，不称AI选股业绩。</p>'
        '<p>交易日核对：<a href="https://www.sse.com.cn/disclosure/announcement/general/c/c_20251222_10802507.shtml">上交所2026休市安排</a>。'
        '红利税假设依据：<a href="https://m.mof.gov.cn/czxw/201509/t20150907_1452683.htm">财政部股息红利差别化政策</a>。</p>'
        '<p><a href="protocol.json">事前冻结方案</a> · <a href="walk-forward-schedule.json">逐月选择及全部训练结果</a> · '
        '<a href="trades.csv">逐笔交易CSV</a> · <a href="decisions.csv">全部交易日记录CSV</a> · '
        '<a href="verification.json">真实输入/账本核验</a> · <a href="results.json">完整账户结果</a> · <a href="failures.json">失败与缺口</a></p></html>')
    monthly_results()
    print(json.dumps({"verification": checks, "admission": admission}, ensure_ascii=False))


if __name__ == "__main__":
    run()
