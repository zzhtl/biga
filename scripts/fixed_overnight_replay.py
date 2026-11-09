"""固定15:00买入、下一交易日09:40卖出，复用已归档真实选择和生产结算。"""
import argparse
import datetime as dt
import html
from pathlib import Path

from paired_backtest import PROJECT, digest, load, save
from year_research import evaluate, inputs


SOURCE = PROJECT / ".data/year-research-20261106-v1"
POLICY = PROJECT / "resources/strategies/overnight_fixed.v1.json"
LABELS = {
    "flush_1500": "急跌修复",
    "trend_1500": "趋势回落修复",
    "tech_priority_1500": "科技优先组合",
    "daily_three_session_rise": "三日量价新触发",
    "daily_second_retest": "二次回踩新突破",
    "daily_ma5_cross_ma10": "MA5/MA10新金叉",
}


def freeze(root):
    if (root / "protocol.json").exists():
        raise ValueError("方案已冻结；复算执行run，规则变化使用新目录")
    policy = load(POLICY)
    if (policy["entry_time"], policy["holding_lag_sessions"], policy["exit_time"]) != ("15:00:00", 1, "09:40:00"):
        raise ValueError("当前用户要求仅允许15:00买、下一交易日09:40卖")
    original = load(SOURCE / "protocol.json")
    if policy["fees"] != original["parameters"]["fees"] or policy["capital"] != original["parameters"]["capital"]:
        raise ValueError("费用或资金与本次复用结算入口不一致")
    source_files = [SOURCE / n for n in ["protocol.json", "prepared.json", "decisions-growth.json", "data-audit.json", "results.json"]]
    source_files += [PROJECT / "scripts/year_research.py", PROJECT / "scripts/screening_backtest.py", POLICY,
                     PROJECT / "resources/strategies/volume_price.md", Path(__file__)]
    save(root / "protocol.json", {
        "version": "fixed-overnight-replay-v1", "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": str(SOURCE.relative_to(PROJECT)), "policy": policy,
        "variants": [{"id": base + "_fixed_overnight", "base": base, "lag": 1, "margin": False,
                      "calendar_guard": False, "presize": True} for base in LABELS],
        "buy_dates": original["buy_dates"], "capital": policy["capital"],
        "cost_stress_per_side": [0, .001],
        "input_hashes": {str(p.resolve().relative_to(PROJECT)): digest(p) for p in source_files},
        "comparison": "原flush_presize_d1与新急跌修复方案是同一执行规则，逐区间逐笔核对相等；其他入场规则也统一事前股数与隔夜时点",
        "scope": "已读历史的固定科技组条件性研发回放；当前成分及事后数据审核限制保留，未重新调用AI，未部署或提交真实委托",
    })
    print({"frozen": True, "decision_days": len(original["buy_dates"]), "entry": "15:00:00", "exit": "D+1 09:40:00"}, flush=True)


def run(root):
    protocol = load(root / "protocol.json")
    for name, expected in protocol["input_hashes"].items():
        if digest(PROJECT / name) != expected:
            raise ValueError(f"冻结依据改变：{name}")
    if any(v["lag"] != 1 or not v["presize"] for v in protocol["variants"]):
        raise ValueError("禁止偏离固定隔夜和事前股数约定")
    source = PROJECT / protocol["source"]
    plan, baseline, histories, minutes, statuses, indices, hashes = inputs(source)
    prepared, audit_data = load(source / "prepared.json"), load(source / "data-audit.json")
    if hashes != prepared["input_hashes"] or digest(PROJECT / "scripts/year_research.py") != prepared["script_sha256"]:
        raise ValueError("原冻结数据或计算入口改变")
    for name, key in [("protocol.json", "protocol_sha256"), ("data-audit.json", "audit_sha256"),
                      ("tech-only-addendum.json", "addendum_sha256"), ("daily-setups-addendum.json", "daily_setups_sha256")]:
        if digest(source / name) != prepared[key]:
            raise ValueError("原实验协议或数据审核改变")
    for name, expected in prepared["decision_hashes"].items():
        if digest(source / name) != expected:
            raise ValueError("原选择账本改变")
    for day, feature in prepared["features"].items():
        if feature["growth_errors"]:
            continue
        for name, key in [("daily.json", "daily_sha256"), ("intraday.json", "intraday_sha256"), ("history-visible.json", "history_sha256")]:
            if digest(source / "features" / day / name) != feature[key]:
                raise ValueError("历史决策输入改变")
    decisions = load(source / "decisions-growth.json")
    indexed = {symbol: {day: {r["day"][11:]: r for r in rows} for day, rows in days.items()} for symbol, days in minutes.items()}
    original_results = {g["id"]: g for g in load(source / "results.json")["groups"]}
    groups = [{"id": "year_continuous", "buy_dates": protocol["buy_dates"]}, *plan["windows"]]
    groups += [{"id": f"Q{q}", "buy_dates": [d for d in protocol["buy_dates"] if (int(d[5:7]) - 1) // 3 + 1 == q]} for q in [1, 2, 3, 4]]
    results, compared, checked_trades = [], 0, 0
    for group in groups:
        values = []
        for variant in protocol["variants"]:
            for stress in protocol["cost_stress_per_side"]:
                result = evaluate(plan, baseline, prepared, audit_data, histories, indexed, decisions, variant, group["buy_dates"], stress)
                for trade in result["trades"]:
                    next_day = plan["calendar"][plan["calendar"].index(trade["entry_date"]) + 1]
                    if (trade["entry_time"], trade["exit_date"], trade["exit_time"], trade["holding_lag_sessions"]) != ("15:00:00", next_day, "09:40:00", 1):
                        raise ValueError("真实回放交易偏离15:00/下一交易日09:40")
                    if trade["limit_price"] is None or trade["entry_price"] > trade["limit_price"] + 1e-8:
                        raise ValueError("缺少事前限价或超出限价成交")
                    checked_trades += 1
                if variant["base"] == "flush_1500":
                    previous = next(r for r in original_results[group["id"]]["results"]
                                    if r["variant"] == "flush_presize_d1" and r["extra_slippage_per_side"] == stress)
                    if {k: v for k, v in result.items() if k != "variant"} != {k: v for k, v in previous.items() if k != "variant"}:
                        raise ValueError("同一真实数据和原隔夜执行版本的账本不一致")
                    compared += 1
                values.append(result)
        results.append({"id": group["id"], "start": group["buy_dates"][0], "end": group["buy_dates"][-1], "results": values})
        print({"period": group["id"], "valid": sum(r["valid"] for r in values), "comparisons": len(values)}, flush=True)
    save(root / "results.json", {"protocol": protocol, "groups": results})
    summary = [{**g, "results": [{k: v for k, v in r.items() if k not in ["trades", "events", "equity", "daily_equity", "unresolved_position"]}
                                 for r in g["results"]]} for g in results]
    save(root / "summary.json", summary)
    verification = {"completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "account_runs": sum(len(g["results"]) for g in results),
                    "trade_records_checked_including_overlapping_periods_and_stress": checked_trades,
                    "all_entries_at_1500": True, "all_exits_next_session_0940": True,
                    "all_filled_orders_with_prespecified_limit": True, "original_real_account_comparisons_matched": compared,
                    "protocol_sha256": digest(root / "protocol.json"), "results_sha256": digest(root / "results.json"),
                    "limitations": protocol["policy"]["evidence_limits"]}
    save(root / "verification.json", verification)
    rows = []
    for group in results:
        for result in group["results"]:
            if result["extra_slippage_per_side"]:
                continue
            label = LABELS[result["variant"].removesuffix("_fixed_overnight")]
            cells = [group["id"], label, f"{result['net_return']:.2%}" if result["valid"] else "数据/持仓未解决",
                     f"{result['sampled_max_drawdown']:.2%}" if result["valid"] else "—", result["closed_trades"]]
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in cells) + "</tr>")
    (root / "report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>固定隔夜回测：15:00至次日09:40</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:20px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}td:first-child,td:nth-child(2){text-align:left}</style>'
        '<h1>15:00收盘买入，下一交易日09:40卖出</h1><p>当前用户固定模式；六类入场对照全部只持有一个交易日。'
        '北京时间，节假日按交易日历顺延。14:45选择只读至14:40，事前限价为14:40报价上浮1%并按分向下取整，股数按限价和费用确定；收盘超出限价不成交、不递补。</p>'
        '<p>沿用2026-01-05至11-02的199个计划决策日、74只当前科技股、5万元单仓和100股整手。'
        '已扣双边万三佣金（最低5元）、双边万分之0.1过户、卖出万分之5印花税、双边10bp滑点；额外成本压力结果在JSON中。</p>'
        '<p>各月独立重置本金，季度和全年各自运行连续账户；不同汇总共享样本，不能相加当作全年收益。'
        '1月与6月行情冲突保留，全年收益留空；11月仅一个决策日。历史名单和事后质量审核限制仍在，属于有偏差的研发报价回放，不是AI真实历史选择或实盘成交。</p>'
        '<table><tr><th>区间</th><th>入场规则</th><th>扣费收益</th><th>5分钟采样回撤</th><th>交易数</th></tr>'
        + "".join(rows) + '</table><p><a href="protocol.json">冻结规则</a> · <a href="results.json">逐笔与资金曲线</a> · '
        '<a href="summary.json">完整统计与成本压力</a> · <a href="verification.json">实际运行核验</a></p></html>')
    print(verification, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(PROJECT):
        raise ValueError("实验目录必须在当前项目内部")
    {"freeze": freeze, "run": run}[args.action](root)


if __name__ == "__main__":
    main()
