"""使用已核验的30日行情研究回落修复；与顺势研究分开冻结，不掩盖已失败候选。"""
import argparse
import datetime as dt
import html
import json
from pathlib import Path

from paired_backtest import code_for, digest, load, save
from short_horizon_research import EXITS, evaluate, inputs


RULES = {
    "intraday_flush_reclaim": "盘中跌幅超过1倍已知历史ATR，重新站上VWAP且最后30分钟上涨；优先当日跌幅较大者",
    "three_day_repair": "此前三根完整日线收盘连续下降，现价高于今日开盘和VWAP且最后30分钟上涨；优先此前三点累计跌幅较大者",
    "trend_repair": "前日收盘高于MA10且MA10向上，今日下跌但重回VWAP且最后30分钟上涨；优先距离前日MA10较近者",
}


def prepare(base, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "plan.json").exists():
        raise ValueError("方案已经冻结，不允许覆盖")
    original, _, _, _ = inputs(base)
    plan = {**original, "version": "reversal-research-v1", "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "base": str(base), "base_plan_sha256": digest(base / "research-plan.json"),
            "prior_results_sha256": digest(base / "research-results.json"), "script_sha256": digest(Path(__file__)),
            "entry_rules": RULES, "market_filter": "本轮不要求指数当日上涨；回落承接按已知个股数据判断",
            "ranking": "按各候选定义排序，同值按可见成交额降序、股票代码升序；只买第一名，不递补",
            "variants": [{"entry": entry, "exit": exit_rule} for entry in RULES for exit_rule in EXITS],
            "limitations": original["limitations"] + ["这是观察首轮亏损后提出的第二轮假设，整个30日仍是研发样本；须合并报告两轮全部12个候选"]}
    save(output / "plan.json", plan)
    print(json.dumps({"frozen": True, "variants": len(plan["variants"]), "entries": RULES}, ensure_ascii=False))


def run(output):
    plan = load(output / "plan.json")
    base = Path(plan["base"])
    for path, expected in [(Path(__file__), plan["script_sha256"]), (base / "research-plan.json", plan["base_plan_sha256"]),
                           (base / "research-results.json", plan["prior_results_sha256"])]:
        if digest(path) != expected:
            raise ValueError(f"冻结内容改变：{path}")
    _, minute, reference, _ = inputs(base)
    source = load(base / "plan.json")
    history = {r["stock"]["symbol"]: r["bars"] for r in load(base / "research-history.json")["stocks"]}
    decisions = {entry: {} for entry in RULES}
    for fold in source["folds"]:
        day, previous = fold["decision_date"], fold["previous_date"]
        if day not in plan["calendar"]:
            continue
        intraday = {r["symbol"]: r["evidence"]["current"] for r in load(base / day / "tool_analysis.json")["records"]}
        daily = {r["stock"]["symbol"]: r["rules"] for r in load(base / "research-daily" / f"{previous}.json")["records"]}
        eligible = {entry: [] for entry in RULES}
        for stock in source["pool"]:
            symbol = stock["symbol"]
            current = intraday[code_for(stock)]
            if current["through"] != "1440" or current["missing_bars"] or daily[symbol]["as_of"] != previous:
                raise ValueError("可见时点或数据完整性不符")
            signals = {s["id"]: s for s in daily[symbol]["signals"]}
            ma = signals["ma5_cross_ma10"]["facts"]
            atr = signals["three_session_rise"]["facts"].get("prior_atr14")
            if not atr or atr <= 0 or "ma10" not in ma:
                continue
            if current["last"] <= current["vwap"] or current["last_30_minutes"]["change_pct"] <= 0:
                continue
            known = [bar for bar in history[symbol] if bar["date"] <= previous]
            prior_drop = known[-1]["close"] / known[-3]["close"] - 1
            conditions = {
                "intraday_flush_reclaim": current["last"] < current["previous_close"] - atr,
                "three_day_repair": known[-3]["close"] > known[-2]["close"] > known[-1]["close"] and current["last"] > current["open"],
                "trend_repair": known[-1]["close"] > ma["ma10"] and ma["ma10_change_pct"] > 0 and current["change_pct"] < 0,
            }
            ranks = {"intraday_flush_reclaim": current["change_pct"], "three_day_repair": prior_drop,
                     "trend_repair": abs(current["last"] / ma["ma10"] - 1)}
            for entry, selected in conditions.items():
                if selected:
                    eligible[entry].append({"symbol": symbol, "name": stock["name"], "atr": atr,
                                            "amount": current["amount"], "visible_last": current["last"],
                                            "observed_at": day + " 14:40:00", "daily_as_of": previous, "rank_value": ranks[entry]})
        for entry in RULES:
            ranked = sorted(eligible[entry], key=lambda p: (p["rank_value"], -p["amount"], p["symbol"]))
            decisions[entry][day] = {"ranked": ranked, "pick": ranked[0] if ranked else None}
    save(output / "decisions.json", decisions)
    results = []
    for variant in plan["variants"]:
        result = evaluate(plan, minute, reference, decisions, variant)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k not in ["trades", "events", "daily_equity", "equity"]}, ensure_ascii=False))
    save(output / "results.json", {"plan": plan, "results": results})
    first = load(base / "research-results.json")
    rows = []
    for batch, entries, values in [("首轮", first["plan"]["entry_rules"], first["results"]), ("第二轮", RULES, results)]:
        for result in values:
            v = result["variant"]
            cells = [batch, entries[v["entry"]], EXITS[v["exit"]], result["closed_trades"], result["wins"],
                     f"{result['net_pnl']:.2f}元" if result["net_pnl"] is not None else "不可核实",
                     f"{result['net_return']:.2%}" if result["net_return"] is not None else "不可核实",
                     f"{result['max_drawdown']:.2%}", f"{result['net_pnl_without_best_trade']:.2f}元",
                     result["longest_holding_sessions"], result["qualifies_holding_and_data"]]
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in cells) + "</tr>")
    (output / "report.html").write_text(
        "<!doctype html><html lang=zh-CN><meta charset=utf-8><title>30日两轮策略研究</title>"
        "<style>body{font:16px/1.7 system-ui;max-width:1700px;margin:30px auto;padding:20px}td,th{padding:10px;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>"
        f"<h1>30日策略研究：{plan['calendar'][0]} 至 {plan['calendar'][-1]}</h1>"
        "<p>5万元、最多一只、14:40可见数据决策、14:55代理买入。买入日起最多3个交易日；最后两天不新开仓。两轮全部12组结果如下。</p>"
        "<p>这些是纯规则候选研究，第二轮在观察首轮亏损后提出；不是独立样本外业绩，不是重新运行的30日AI策略，未修改实时交易程序。</p>"
        "<table><tr><th>轮次</th><th>入场</th><th>退出</th><th>交易</th><th>盈利笔数</th><th>净盈亏</th><th>30日收益</th><th>采样回撤</th><th>去掉最佳单笔</th><th>最长持有</th><th>满足约束</th></tr>"
        + "".join(rows) + "</table><ul>" + "".join(f"<li>{html.escape(v)}</li>" for v in plan["limitations"])
        + "</ul><p><a href=results.json>第二轮成交与资金曲线</a> · <a href=plan.json>第二轮冻结规则</a> · <a href=../research-results.json>首轮全部结果</a> · <a href=../research-verification.json>首轮真实流程校验</a></p></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.base is None:
            parser.error("prepare需要--base")
        prepare(args.base.resolve(), args.output.resolve())
    else:
        run(args.output.resolve())


if __name__ == "__main__":
    main()
