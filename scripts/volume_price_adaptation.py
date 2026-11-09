"""复用已冻结量价预测，只比较规则效果复核的频率。"""
import argparse
import datetime as dt
from pathlib import Path

import volume_price_learning as base
from paired_backtest import PROJECT, load, save, digest

SOURCE = PROJECT / ".data/volume-price-learning-20261109-v2"
ROOT = PROJECT / ".data/volume-price-learning-20261109-v3"


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("复核频率对照已冻结")
    plan = load(SOURCE / "protocol.json")
    plan.update(version="volume-price-learning-adaptation-v3", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                adaptation_candidates=["monthly", "weekly", "daily"],
                adaptation="只改变参数效果复核频率：月初/每5个买入日块首/每日，始终只看复核日前已经结算的最近20个买入日。原48组量价模型及预测全部冻结复用。",
                validation_gate="完整账户、至少3笔、额外每边10bp成本后净额为正、剔除最佳单笔后为正、采样回撤<=10%；按压力净额排名，无合格参数则空仓。未放宽门槛。")
    save(ROOT / "protocol.json", plan)
    for name in ["daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions", "features.json", "labels.json", "calendar-check.json"]:
        (ROOT / name).symlink_to(SOURCE / name, target_is_directory=(SOURCE / name).is_dir())
    save(ROOT / "freeze.json", {"source_orders_sha256": digest(SOURCE / "orders.json"), "source_validation_sha256": digest(SOURCE / "training-validation.json"),
                               "protocol_sha256": digest(ROOT / "protocol.json"), "script_sha256": digest(Path(__file__))})
    print({"adaptation_cadences_frozen": 3}, flush=True)


def run():
    frozen = load(ROOT / "freeze.json")
    assert digest(SOURCE / "orders.json") == frozen["source_orders_sha256"]
    assert digest(ROOT / "protocol.json") == frozen["protocol_sha256"]
    base.ROOT = ROOT
    engine = base.settlement()
    plan, source_orders = load(ROOT / "protocol.json"), load(SOURCE / "orders.json")
    daily, minutes = engine.daily_data(), engine.minute_data()
    candidates = [r["id"] for r in plan["variants"]]
    validation_cache = {}

    def assess(before):
        if before in validation_cache:
            return validation_cache[before]
        dates = [d for d in plan["buy_dates"] if d < before and plan["calendar"][plan["calendar"].index(d) + 1] < before][-20:]
        results = []
        if len(dates) == 20:
            for variant in candidates:
                base_result = engine.simulate(variant, dates, source_orders, daily, minutes)
                stress = engine.simulate(variant, dates, source_orders, daily, minutes, .001)
                allowed = (base_result["valid"] and stress["valid"] and base_result["closed_trades"] >= 3 and stress["net_pnl"] > 0
                           and base_result["pnl_without_best"] > 0 and base_result["sampled_max_drawdown"] <= .10)
                results.append({"variant": variant, "passed": bool(allowed), "trades": base_result["closed_trades"],
                                "net_pnl": base_result["net_pnl"], "stress_pnl": stress["net_pnl"], "failures": base_result["failures"]})
        eligible = sorted([r for r in results if r["passed"]], key=lambda r: (-r["stress_pnl"], r["variant"]))
        chosen = {"before": before, "validation_dates": dates, "variant": eligible[0]["variant"] if eligible else None, "comparisons": results}
        assert all(plan["calendar"][plan["calendar"].index(d) + 1] < before for d in dates)
        validation_cache[before] = chosen
        return chosen

    orders, schedules = {}, {m: {} for m in plan["adaptation_candidates"]}
    for i, day in enumerate(plan["buy_dates"]):
        orders[day] = {}
        for mode in plan["adaptation_candidates"]:
            before = day if mode == "daily" else plan["buy_dates"][(i // 5) * 5] if mode == "weekly" else next(d for d in plan["buy_dates"] if d.startswith(day[:7]))
            chosen = assess(before)
            schedules[mode][day] = {"before": before, "variant": chosen["variant"]}
            if chosen["variant"] is None:
                order = {"date": day, "candidate": None, "status": "no_daily_signal", "reason": "no_parameters_pass_past_validation"}
            else:
                order = {**source_orders[day][chosen["variant"].removesuffix("_plain")], "selected_model_variant": chosen["variant"], "adapted_before": before}
            orders[day]["meta_" + mode] = order
        if i % 20 == 0:
            save(ROOT / "progress.json", {"through": day, "evaluated_cutoffs": len(validation_cache)})
            print({"adapted_through": day, "cutoffs": len(validation_cache)}, flush=True)
    save(ROOT / "orders.json", orders)
    save(ROOT / "adaptation-history.json", {"schedules": schedules, "validation": validation_cache})
    save(ROOT / "forecast-freeze.json", {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "orders_sha256": digest(ROOT / "orders.json"),
                                        "source_orders_sha256": digest(SOURCE / "orders.json"), "script_sha256": digest(Path(__file__))})
    results = [engine.simulate("meta_" + mode + "_plain", plan["buy_dates"], orders, daily, minutes, extra)
               for mode in plan["adaptation_candidates"] for extra in [0, .001]]
    source_results = load(SOURCE / "results.json")["results"]
    for extra in [0, .001]:
        expected = next(r for r in source_results if r["variant"] == "adaptive" and r["extra_cost_per_side"] == extra)
        actual = next(r for r in results if r["variant"] == "meta_monthly_plain" and r["extra_cost_per_side"] == extra)
        for key in ["valid", "net_pnl", "closed_trades", "sampled_max_drawdown", "ending_cash"]:
            assert actual[key] == expected[key], (key, actual[key], expected[key])
    save(ROOT / "results.json", {"results": results})
    save(ROOT / "summary.json", [{k: v for k, v in r.items() if k not in ["trades", "events", "equity"]} for r in results])
    print({"completed": len(results), "monthly_control_matched": True}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    globals()[parser.parse_args().action]()
