"""独立核查当前研发候选的资金、冷静期与可执行价格边界，输出候选档案。"""
import csv
import datetime as dt
from decimal import Decimal, ROUND_HALF_UP
import html
from pathlib import Path

from paired_backtest import PROJECT, load, save, digest

ROOT = PROJECT / ".data/volume-price-learning-20261109-v7"
SOURCE = PROJECT / ".data/volume-price-learning-20261109-v4"
CANDIDATE = "v4__tree3_leaf40_w120_b60_daily_plain__three_losses_pause5"
SOURCE_VARIANT = "tree3_leaf40_w120_b60_daily_plain"


def run():
    plan = load(ROOT / "protocol.json")
    frozen = load(ROOT / "freeze.json")
    assert digest(ROOT / "risk-engine.py") == frozen["risk_engine_sha256"]
    for path, expected in frozen["source_orders"].items():
        assert digest(PROJECT / path / "orders.json") == expected
    assert digest(ROOT / "results.json") == load(ROOT / "verification.json")["results_sha256"]
    legal = load(ROOT / "legal-candidate-results.json")
    addendum = load(ROOT / "legal-order-addendum.json")
    assert digest(ROOT / "legal-risk-engine.py") == addendum["engine_sha256"] == legal["engine_sha256"]
    original = load(ROOT / "results.json")["results"]
    source_orders = load(SOURCE / "orders.json")
    rows = legal["results"]
    financial_fields = ["valid", "net_pnl", "closed_trades", "wins", "ending_cash", "sampled_max_drawdown", "pnl_without_best", "costs"]
    windows_by_cost, checked_trades, checked_orders = {}, 0, 0
    price_checks, capacity = [], []
    daily_cache, minute_cache = {}, {}
    for result in rows:
        old = next(r for r in original if r["variant"] == CANDIDATE and r["extra_cost_per_side"] == result["extra_cost_per_side"])
        for name in financial_fields:
            assert result[name] == old[name], name
        assert result["valid"] and result["unresolved_position"] is None and not result["failures"]
        assert len(result["events"]) == len(plan["buy_dates"])
        assert abs(sum(t["net_pnl"] for t in result["trades"]) - result["net_pnl"]) < 1e-7
        assert abs(result["ending_cash"] - plan["capital"] - result["net_pnl"]) < 1e-7
        events = {e["date"]: e for e in result["events"]}
        streak, windows = 0, []
        for trade, previous in zip(result["trades"], old["trades"]):
            code, day, exit_day = trade["code"], trade["entry_date"], trade["exit_date"]
            for name in ["code", "entry_date", "exit_date", "entry_price", "exit_price", "quantity", "net_pnl"]:
                assert trade[name] == previous[name]
            assert trade["entry_time"] == "15:00:00" and trade["exit_time"] == "09:40:00"
            assert exit_day == plan["calendar"][plan["calendar"].index(day) + 1]
            assert trade["visible_through"] == day + " 14:55:00"
            order = source_orders[day][SOURCE_VARIANT.removesuffix("_plain")]
            assert order["status"] == "ready" and order["candidate"]["code"] == code
            assert order["max_training_label_time"][:10] < order["model_before"] <= day
            assert trade["quantity"] == events[day]["shares_prespecified"] and trade["quantity"] % 100 == 0
            assert trade["entry_price"] <= trade["limit_price"] <= trade["budget_cap"] + 1e-8
            if code not in daily_cache:
                raw = load(ROOT / "daily" / (code + ".json"))
                daily_cache[code] = {r[0]: dict(zip(raw["fields"], r)) for r in raw["rows"]}
                raw = load(ROOT / "minutes" / (code + ".json"))
                minute_cache[code] = {(r[0], r[1][8:14]): dict(zip(raw["fields"], r)) for r in raw["rows"]}
            daily = daily_cache[code]
            up = (Decimal(daily[day]["preclose"]) * Decimal("1.1")).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
            assert Decimal(str(trade["limit_price"])) <= up
            assert trade["entry_price"] == float(daily[day]["close"])
            assert daily[day]["isST"] == "0"
            if exit_day in daily:
                down = (Decimal(daily[exit_day]["preclose"]) * Decimal(".9")).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
                assert Decimal(str(trade["exit_price"])) > down
            price_checks.append({"date": day, "code": code, "budget_cap": trade["budget_cap"], "execution_limit": trade["limit_price"], "up_limit": float(up)})
            for side, at, clock, quantity in [("buy", day, "150000", trade["quantity"]), ("sell", exit_day, "094000", trade["exit_quantity"])]:
                bar = minute_cache[code].get((at, clock))
                if bar:
                    assert float(bar["volume"]) > 0 and quantity <= float(bar["volume"])
                    capacity.append({"date": at, "code": code, "side": side, "ratio": quantity / float(bar["volume"])})
            assert not any(day in w["paused_buy_dates"] for w in windows)
            streak = streak + 1 if trade["net_pnl"] < 0 else 0
            if streak == 3:
                start = plan["calendar"].index(exit_day)
                windows.append({"trigger_exit_date": exit_day, "paused_buy_dates": plan["calendar"][start:start + 5],
                                "resume_date": plan["calendar"][start + 5] if start + 5 < len(plan["calendar"]) else None})
                streak = 0
            checked_trades += 1
        for day, event in events.items():
            if "account_risk" in event:
                risk = event["account_risk"]
                assert risk["latest_result_at"] is None or risk["latest_result_at"][:10] <= day
                expected_pause = any(day in w["paused_buy_dates"] for w in windows)
                assert risk["paused"] == expected_pause
                if risk["paused"]:
                    assert event["status"] == "account_risk_pause"
                checked_orders += 1
        windows_by_cost[str(result["extra_cost_per_side"])] = windows
    base, stress = next(r for r in rows if not r["extra_cost_per_side"]), next(r for r in rows if r["extra_cost_per_side"])
    assert base["closed_trades"] >= 30 and base["net_pnl"] > 0 and stress["net_pnl"] > 0
    assert base["sampled_max_drawdown"] <= .10 and base["pnl_without_best"] > 0
    monthly, prior = [], plan["capital"]
    for month in sorted({d[:7] for d in plan["buy_dates"]}):
        points = [p for p in base["equity"] if p["date"][:7] <= month]
        value = points[-1]["equity"] if points else prior
        monthly.append({"month": month, "starting_equity": prior, "ending_equity": value, "return": value / prior - 1,
                        "closed_trades": sum(t["exit_date"].startswith(month) for t in base["trades"])})
        prior = value
    limits = ["全部2026历史已反复用于研发，最终选型使用了全年结果，不是独立样本外或前向业绩。",
              "模型的逐日训练及候选判断截断在当时已知信息；这不能消除外层规则选择的研发偏差。",
              "额外成本下再扣除最佳单笔贡献为负，仍有收益集中度风险；扣除贡献没有重算交易和资金路径。",
              "报价代理不是券商成交，5分钟成交量不等于集合竞价盘口或该订单可成交数量。",
              "回撤为5分钟收盘采样，不是单笔损失上限；行情时效实测只覆盖当日3只股票。",
              "固定年初股票组和有限候选，不代表全市场；未计未取得账单的研发/模型服务成本。"]
    candidate = {"version": "volume-price-candidate-v1", "status": "research_qualified_candidate_not_live_validated",
                 "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(), "source_case": CANDIDATE,
                 "model": {"kind": "daily_refit_decision_tree", "training_sessions": 120, "max_depth": 3, "min_leaf_samples": 40,
                           "predicted_gross_return_min": .006, "exit_risk_score_max": .02, "scores_are_not_calibrated_probabilities": True},
                 "information_boundary": {"daily": "previous_session_or_earlier", "intraday": "14:55", "decision": "14:56",
                                          "labels": "known_at before prediction date; same-morning labels excluded in this frozen candidate"},
                 "execution": {"entry": "15:00", "exit": "next_session 09:40", "capital": 50000, "max_order_budget": 50000,
                               "lot": 100, "max_positions": 1, "budget_price": "floor(last_1455*1.01*100)/100",
                               "limit_price": "min(budget_price, known_daily_upper_limit)", "shares": "presized at budget_price including fees",
                               "unfilled": "no replacement", "real_orders": False},
                 "risk_rule": "resources/strategies/trading_cooldown.v1.json", "fees": plan["fees"],
                 "sample": {"buy_dates": len(plan["buy_dates"]), "first": plan["buy_dates"][0], "last": plan["buy_dates"][-1], "closed_trades": base["closed_trades"], "wins": base["wins"]},
                 "results": {"net_pnl": base["net_pnl"], "net_return": base["net_return"], "sampled_drawdown": base["sampled_max_drawdown"],
                             "stress_pnl": stress["net_pnl"], "stress_return": stress["net_return"], "without_best_contribution": base["pnl_without_best"],
                             "stress_without_best_contribution": stress["pnl_without_best"], "worst_trade": base["worst_trade"]},
                 "passed_original_research_gate": True, "independent_forward_validation": False, "limitations": limits,
                 "artifacts": {"results": str((ROOT / "legal-candidate-results.json").relative_to(PROJECT)), "engine": str((ROOT / "legal-risk-engine.py").relative_to(PROJECT)),
                               "source_orders": str((SOURCE / "orders.json").relative_to(PROJECT)), "models": str((SOURCE / "models").relative_to(PROJECT))}}
    save(ROOT / "candidate.json", candidate)
    save(PROJECT / "resources/strategies/volume_price_learning_candidate.v1.json", candidate)
    verification = {"verified_at": dt.datetime.now(dt.timezone.utc).isoformat(), "actual_trade_records_checked": checked_trades,
                    "account_decisions_checked": checked_orders, "original_financial_results_unchanged_after_legal_limit_fix": True,
                    "pause_windows": windows_by_cost, "prespecified_legal_price_checks": price_checks,
                    "max_order_fraction_of_corresponding_5minute_volume": max(r["ratio"] for r in capacity),
                    "all_funds_and_clocks_verified": True, "results_sha256": digest(ROOT / "legal-candidate-results.json"),
                    "engine_sha256": digest(ROOT / "legal-risk-engine.py"), "candidate_sha256": digest(ROOT / "candidate.json")}
    save(ROOT / "candidate-verification.json", verification)
    save(ROOT / "candidate-monthly.json", monthly)
    with (ROOT / "candidate-trades.csv").open("w", newline="") as stream:
        fields = ["stress", "code", "name", "entry_date", "entry_time", "entry_price", "quantity", "budget_cap", "limit_price", "exit_date", "exit_time", "exit_price", "buy_costs", "sell_costs", "net_pnl"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerows({**t, "stress": r["extra_cost_per_side"]} for t in r["trades"])
    cells = ''.join(f'<tr><td>{m["month"]}</td><td>{m["return"]:.2%}</td><td>{m["closed_trades"]}</td><td>{m["ending_equity"]:,.2f}</td></tr>' for m in monthly)
    sensitivity = load(ROOT / "sensitivity-results.json") if (ROOT / "sensitivity-results.json").exists() else None
    sensitivity_table = ''
    if sensitivity:
        sensitivity_table = '<h2>暂停长度敏感性</h2><p>4/5/6日只作邻域诊断，基准仍为用户认可的5日；共享交易不能算新的独立样本。</p><table><tr><th>暂停交易日</th><th>额外单边成本</th><th>平仓数</th><th>净盈亏</th></tr>'
        for r in sensitivity["results"]:
            sensitivity_table += f'<tr><td>{r["pause_sessions"]}</td><td>{r["extra_slippage_per_side"] if "extra_slippage_per_side" in r else r["extra_cost_per_side"]:.2%}</td><td>{r["closed_trades"]}</td><td>{r["net_pnl"]:,.2f}</td></tr>' if r["valid"] else '<tr><td colspan="4">存在未解决执行问题</td></tr>'
        sensitivity_table += '</table>'
    (ROOT / "candidate-report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>量价候选与三亏停五核验</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:20px;color:#26313d}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}td:first-child{text-align:left}a{color:#1261ae}</style>'
        '<h1>量价候选：每日学习＋连续三亏暂停五个交易日</h1>'
        f'<p>固定15:00收盘价代理买入、下一交易日09:40卖出。2026-01-05至11-06共203个买入日，退出至11月9日。5万元连续账户，{base["closed_trades"]}笔平仓，其中{base["wins"]}笔净盈利。</p>'
        f'<p><strong>交易费用后净额{base["net_pnl"]:,.2f}元（{base["net_return"]:.2%}）</strong>，最大5分钟收盘采样回撤{base["sampled_max_drawdown"]:.2%}；额外每边10bp成本重算后净额{stress["net_pnl"]:,.2f}元（{stress["net_return"]:.2%}）。</p>'
        '<p>此候选通过预先设定的研发门槛，但最终选型已用过全年结果，不能把它当作当年事前就知道的最优规则，也未证明未来稳定盈利。多数交易仍可能亏损，当前样本依靠盈亏金额分布及暂停机制取得正净额。</p>'
        '<h2>规则与执行</h2><p>用此前120个已产生标签的交易日量价样本，每日重拟合深度3、最小叶样本40的回归树；预测报价总回报至少0.6%，同时满足退出风险分数筛查。风险分数不是校准后的未来概率。前日及更早日线和当日14:55以前完整分钟进入判断，不使用15:00结果选股。</p>'
        '<p>同一账户扣费后已平仓连亏3笔，从第三笔退出当日起暂停5个市场交易日的新买入，恢复后重新计数；空仓和未成交不打断连亏。出场仍按09:40，不因暂停延长持有。所有订单股数按事前预算价计算，真正限价不超过当日涨停价，未成交不递补。</p>'
        f'<p>剔除最佳单笔贡献的普通成本统计为{base["pnl_without_best"]:,.2f}元；在增加成本后再剔除最佳单笔贡献，统计为<strong>{stress["pnl_without_best"]:,.2f}元</strong>。这是集中度诊断，未重新生成资金与交易路径；不能称为另一条可交易策略。</p>'
        '<h2>同一连续账户的分月权益</h2><p>不按月重置本金；月末持仓用当时采样价计值，11月仅截至9日早盘。</p><table><tr><th>月份</th><th>权益变化</th><th>平仓笔数</th><th>期末权益</th></tr>' + cells + '</table>' + sensitivity_table +
        '<h2>限制与状态</h2><ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in limits) + '</ul>'
        '<p>本次仅完成研究回放和行情接口时效检查。没有事前生成2026年11月9日的新策略订单，不会盘后倒填成交；新的独立前向验证最早从下一交易日开始。运行中的原桌面程序和定时任务尚未接入本候选。</p>'
        '<p><a href="candidate.json">完整候选定义</a> · <a href="candidate-trades.csv">逐笔记录</a> · <a href="candidate-verification.json">实际核验</a> · <a href="legal-candidate-results.json">完整资金路径</a> · <a href="../live-bar-timing-20261109/verification.json">实时行情时效检查</a></p></html>')
    print({"candidate_verified": True, "trades": base["closed_trades"], "net_pnl": base["net_pnl"], "stress_pnl": stress["net_pnl"], "independent_forward_validation": False}, flush=True)


if __name__ == "__main__":
    run()
