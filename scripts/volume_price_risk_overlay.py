"""在冻结量价订单上增加因果账户风控，暂停只影响尚未发生的新买入。"""
import argparse
import datetime as dt
import importlib.util
from pathlib import Path

from paired_backtest import PROJECT, load, save, digest

ROOT = PROJECT / ".data/volume-price-learning-20261109-v7"
SOURCES = [PROJECT / ".data/volume-price-learning-20261109-v4", PROJECT / ".data/volume-price-learning-20261109-v6"]
ENGINE = PROJECT / ".data/oversold-overnight-20261109-v1/settlement-engine-close.py"


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("账户风控对照已冻结")
    plan = load(SOURCES[0] / "protocol.json")
    cases = []
    for source in SOURCES:
        for result in load(source / "results.json")["results"]:
            if not result["extra_cost_per_side"]:
                cases.append({"id": source.name.rsplit("-", 1)[-1] + "__" + result["variant"], "source": str(source.relative_to(PROJECT)), "variant": result["variant"]})
    plan.update(version="volume-price-risk-overlay-v7", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(), cases=cases,
                risk_policies=["none", "monthly_5", "monthly_10", "three_losses_pause5"],
                risk_definition="月度风控参考现有paper.rs已实现回撤机制：新月首次空仓决策时按当时净资产重置月内峰值，原有亏损仍在连续账户中；已平仓净资产较峰值回撤达到5%/10%则本月暂停新买。另测连续3笔净亏后从第三笔退出当日起暂停5个买入交易日，恢复后重新计数。",
                boundary="风控只看截至当前决策前已平仓的结果；不提前卖出、不延长9:40退出、不假定无法退出已经卖出。阈值不是最大损失保证。量价模型及参数选择全部复用冻结订单，不因风控结果重新挑股票。",
                native_reference="src-tauri/src/scheduler/paper.rs:408,468,477；本研究增加5%及冷静期对照，不修改实际应用设置。")
    save(ROOT / "protocol.json", plan)
    for name in ["daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions", "calendar-check.json"]:
        (ROOT / name).symlink_to(SOURCES[0] / name, target_is_directory=(SOURCES[0] / name).is_dir())
    source = ENGINE.read_text()
    old_signature = "def simulate(variant, buy_dates, orders, daily, minutes, extra=0, schedule=None):"
    assert source.count(old_signature) == 1
    source = source.replace(old_signature, "def simulate(variant, buy_dates, orders, daily, minutes, extra=0, schedule=None, risk_policy=None):")
    marker = "    position, receivables = None, []\n    for day in buy_dates:\n"
    assert source.count(marker) == 1
    source = source.replace(marker, "    position, receivables = None, []\n    risk_month, risk_peak, inspected_trades, loss_streak, pause_until = None, capital, 0, 0, -1\n    for day in buy_dates:\n")
    marker = "        receivable_value = sum(r[\"net_cash\"] for r in receivables)\n"
    addition = '''        account_risk = None
        if risk_policy and position is None:
            assert not trades or trades[-1]["exit_date"] <= day
            net_asset = cash + receivable_value
            if risk_month != day[:7]:
                risk_month, risk_peak = day[:7], net_asset
            else:
                risk_peak = max(risk_peak, net_asset)
            for settled in trades[inspected_trades:]:
                loss_streak = loss_streak + 1 if settled["net_pnl"] < 0 else 0
                if loss_streak >= 3:
                    pause_until = max(pause_until, plan["calendar"].index(settled["exit_date"]) + 5)
                    loss_streak = 0
            inspected_trades = len(trades)
            drawdown = 1 - net_asset / risk_peak
            paused = (risk_policy == "monthly_5" and drawdown >= .05 or risk_policy == "monthly_10" and drawdown >= .10
                      or risk_policy == "three_losses_pause5" and plan["calendar"].index(day) < pause_until)
            account_risk = {"policy": risk_policy, "month": risk_month, "peak_realized_equity": risk_peak,
                            "realized_equity": net_asset, "realized_drawdown": drawdown, "paused": paused,
                            "latest_result_at": trades[-1]["exit_date"] + " 09:40:00" if trades else None,
                            "cooldown_until_calendar_index": pause_until}
'''
    assert source.count(marker) == 1
    source = source.replace(marker, marker + addition)
    marker = "        code, cap = order[\"candidate\"][\"code\"], order[\"limit_price\"]\n"
    gate = '''        if account_risk is not None:
            event["account_risk"] = account_risk
            if account_risk["paused"]:
                event["status"] = "account_risk_pause"
                equity.append({"date": day + " 14:56 risk gate", "equity": cash + receivable_value})
                continue
'''
    assert source.count(marker) == 1
    source = source.replace(marker, gate + marker)
    path = ROOT / "risk-engine.py"
    path.write_text(source)
    save(ROOT / "freeze.json", {"protocol_sha256": digest(ROOT / "protocol.json"), "parent_engine_sha256": digest(ENGINE), "risk_engine_sha256": digest(path),
                               "source_orders": {str(s.relative_to(PROJECT)): digest(s / "orders.json") for s in SOURCES}})
    print({"source_cases": len(cases), "risk_modes": 4}, flush=True)


def run():
    frozen = load(ROOT / "freeze.json")
    assert digest(ROOT / "risk-engine.py") == frozen["risk_engine_sha256"]
    for source, expected in frozen["source_orders"].items():
        assert digest(PROJECT / source / "orders.json") == expected
    spec = importlib.util.spec_from_file_location("volume_price_risk_execution", ROOT / "risk-engine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    plan = load(ROOT / "protocol.json")
    daily, minutes = module.daily_data(), module.minute_data()
    sources = {str(p.relative_to(PROJECT)): {"orders": load(p / "orders.json"), "results": load(p / "results.json")["results"],
                                            "schedule": load(p / "training-validation.json")["schedule"]} for p in SOURCES}
    results, verified_controls = [], 0
    for n, case in enumerate(plan["cases"], 1):
        source = sources[case["source"]]
        orders = {}
        for day in plan["buy_dates"]:
            variant = source["schedule"][day[:7]]["variant"] if case["variant"] == "adaptive" else case["variant"]
            order = ({"date": day, "candidate": None, "status": "no_daily_signal"} if variant is None
                     else {**source["orders"][day][variant.removesuffix("_plain")], "selected_model_variant": variant})
            orders[day] = {"risk": order}
        for policy in plan["risk_policies"]:
            for extra in [0, .001]:
                result = module.simulate("risk_plain", plan["buy_dates"], orders, daily, minutes, extra, risk_policy=None if policy == "none" else policy)
                if policy == "none":
                    expected = next(r for r in source["results"] if r["variant"] == case["variant"] and r["extra_cost_per_side"] == extra)
                    for field in ["valid", "net_pnl", "closed_trades", "ending_cash", "sampled_max_drawdown", "pnl_without_best"]:
                        assert result[field] == expected[field], (case["id"], field, result[field], expected[field])
                    verified_controls += 1
                result.update(variant=case["id"] + "__" + policy, source_case=case, risk_policy=policy)
                results.append(result)
        if n % 10 == 0:
            print({"risk_cases_done": n, "total": len(plan["cases"])}, flush=True)
    save(ROOT / "results.json", {"results": results})
    save(ROOT / "summary.json", [{k: v for k, v in r.items() if k not in ["trades", "events", "equity"]} for r in results])
    save(ROOT / "verification.json", {"original_account_controls_matched": verified_controls,
                                      "paused_entries_only_use_already_closed_results": all(e["account_risk"]["latest_result_at"] is None or e["account_risk"]["latest_result_at"][:10] <= e["date"]
                                          for r in results for e in r["events"] if "account_risk" in e), "results_sha256": digest(ROOT / "results.json")})
    print({"risk_accounts_completed": len(results), "original_controls_matched": verified_controls}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    globals()[parser.parse_args().action]()
