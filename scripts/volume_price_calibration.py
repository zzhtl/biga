"""使用已发生的影子预测误差校正量价模型，校准只读此前已知标签。"""
import argparse
import collections
import datetime as dt
from pathlib import Path
import re
import statistics
import sys

import volume_price_learning as base
from paired_backtest import PROJECT, load, save, digest

SOURCE = PROJECT / ".data/volume-price-learning-20261109-v4"
ROOT = PROJECT / ".data/volume-price-learning-20261109-v5"


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("误差校准对照已冻结")
    plan = load(SOURCE / "protocol.json")
    original = plan["variants"]
    plan.update(version="volume-price-calibration-v5", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                variants=[{**v, "source_variant": v["id"], "calibration": mode,
                           "id": v["id"].removesuffix("_plain") + "_" + mode + "_plain"}
                          for v in original for mode in ["guard", "bias"]],
                calibration_rule="每日记录原模型在可交易候选中预测最高的一只，未达进场阈值也仅作为影子预测留痕。只用此前标签已产生、入场限价可成交的最近20次影子预测，至少10次；校准误差=真实报价总回报-当时冻结的预测值。",
                calibration_gate="若窗口存在已知无法退出的影子样本，两组都不开新仓；未知数据单列。guard组不改预测值，bias组加上过去误差均值；其他进场阈值保持不变。影子预测不记作实际成交或盈利。",
                validation_definition="两组仍由每月此前20个已结算交易日按原门槛比较，校准窗口对每个历史预测日分别截断，不能用验证期末误差回填前面的预测。")
    save(ROOT / "protocol.json", plan)
    for name in ["daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions", "features.json", "labels.json", "calendar-check.json"]:
        (ROOT / name).symlink_to(SOURCE / name, target_is_directory=(SOURCE / name).is_dir())
    save(ROOT / "freeze.json", {"source_orders_sha256": digest(SOURCE / "orders.json"), "source_forecast_sha256": digest(SOURCE / "forecast-freeze.json"),
                               "features_sha256": digest(ROOT / "features.json"), "labels_sha256": digest(ROOT / "labels.json"),
                               "protocol_sha256": digest(ROOT / "protocol.json"), "script_sha256": digest(Path(__file__))})
    print({"calibration_variants": len(plan["variants"])}, flush=True)


def run():
    sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
    import numpy as np
    import joblib
    base.ROOT = ROOT
    engine = base.settlement()
    plan, features, labels = load(ROOT / "protocol.json"), load(ROOT / "features.json"), load(ROOT / "labels.json")
    daily, minutes = engine.daily_data(), engine.minute_data()
    source_plan, source_orders = load(SOURCE / "protocol.json"), load(SOURCE / "orders.json")
    label_index = {(r["date"], r["code"]): r for r in labels}
    grouped = collections.defaultdict(list)
    for row in features:
        grouped[row["date"]].append(row)
    model_cache, shadow_cache = {}, {}

    def shadow(config, day):
        index = plan["buy_dates"].index(day)
        before = day if config["cadence"] == "daily" else plan["buy_dates"][(index // 5) * 5]
        structural = f'd{config["depth"]}-l{config["leaf"]}-w{config["window"]}'
        key = (structural, config["cadence"], day)
        if key in shadow_cache:
            return shadow_cache[key]
        path = SOURCE / "models" / before / (structural + ".joblib")
        if not path.exists():
            shadow_cache[key] = None
            return None
        if path not in model_cache:
            model_cache[path] = joblib.load(path)
        stored = model_cache[path]
        assert stored["metadata"]["max_label_time"][:10] < before <= day
        available = [r for r in grouped[day] if r["order"]["status"] == "ready"]
        if not available:
            shadow_cache[key] = None
            return None
        X = np.array([[r["features"][name] for name in base.FEATURES] for r in available])
        values, risks = stored["model"].predict(X), stored["risk"].predict_proba(X)
        risk_column = next((j for j, cls in enumerate(stored["risk"].classes_) if cls == 1), None)
        ranked = []
        for i, row in enumerate(available):
            risk = float(risks[i][risk_column]) if risk_column is not None else 0.0
            if risk <= .02:
                ranked.append((float(values[i]), row["features"]["log_amount20"], row["code"], row, risk))
        ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
        if not ranked:
            shadow_cache[key] = None
            return None
        predicted, _, code, row, risk = ranked[0]
        output = {"date": day, "code": code, "predicted": predicted, "risk": risk, "order": row["order"], "model_before": before,
                  "max_training_label_time": stored["metadata"]["max_label_time"]}
        source = source_orders[day][config["id"].removesuffix("_plain")]
        if predicted >= config["threshold"]:
            assert source["status"] == "ready" and source["candidate"]["code"] == code
            assert abs(source["predicted_gross_quote_return"] - predicted) < 1e-12
        else:
            assert source["status"] != "ready"
        shadow_cache[key] = output
        return output

    all_orders = {day: {} for day in plan["buy_dates"]}
    calibration_history = {}
    for source in source_plan["variants"]:
        available_past = []
        for day in plan["buy_dates"]:
            current = shadow(source, day)
            # 先按已知交易日历截断，再读取这些过去预测的标签；当前预测对象不携带未来结果。
            prior_forecasts = [r for r in available_past if plan["calendar"][plan["calendar"].index(r["date"]) + 1] < day]
            known = []
            for past in prior_forecasts:
                label = label_index[(past["date"], past["code"])]
                if label["entry_fillable"]:
                    known.append({**past, "label": label})
            known = known[-20:]
            blocked = any(r["label"]["exit_blocked"] == 1 for r in known)
            missing = any(r["label"]["gross_quote_return"] is None and r["label"]["exit_blocked"] != 1 for r in known)
            errors = [r["label"]["gross_quote_return"] - r["predicted"] for r in known if r["label"]["gross_quote_return"] is not None]
            bias = statistics.mean(errors) if errors else None
            history = {"date": day, "samples": len(known), "max_known_label": max((r["label"]["known_at"] for r in known), default=None),
                       "exit_failure_in_window": blocked, "data_missing": missing, "mean_error": bias,
                       "sample_keys": [[r["date"], r["code"]] for r in known]}
            assert history["max_known_label"] is None or history["max_known_label"][:10] < day
            calibration_history.setdefault(source["id"], []).append(history)
            for mode in ["guard", "bias"]:
                prefix = source["id"].removesuffix("_plain") + "_" + mode
                order = {"date": day, "candidate": None, "status": "no_daily_signal", "calibration": history}
                if missing:
                    order["status"] = "minute_input_gap"
                elif current and len(known) >= 10 and not blocked and bias is not None:
                    corrected = current["predicted"] + (bias if mode == "bias" else 0)
                    if corrected >= source["threshold"]:
                        order = {**current["order"], "predicted_gross_quote_return": current["predicted"], "corrected_gross_quote_return": corrected,
                                 "calibration": history, "selected_model_variant": source["id"], "model_before": current["model_before"],
                                 "max_training_label_time": current["max_training_label_time"]}
                all_orders[day][prefix] = order
            if current:
                available_past.append(current)
        print({"calibrated": source["id"]}, flush=True)
    save(ROOT / "orders.json", all_orders)
    save(ROOT / "calibration-history.json", calibration_history)
    save(ROOT / "shadow-forecasts.json", [r for r in shadow_cache.values() if r is not None])
    schedule, comparisons = {}, {}
    for month in sorted({d[:7] for d in plan["buy_dates"]}):
        first = next(d for d in plan["buy_dates"] if d.startswith(month))
        dates = [d for d in plan["buy_dates"] if d < first and plan["calendar"][plan["calendar"].index(d) + 1] < first][-20:]
        rows = []
        if len(dates) == 20:
            for config in plan["variants"]:
                result = engine.simulate(config["id"], dates, all_orders, daily, minutes)
                stress = engine.simulate(config["id"], dates, all_orders, daily, minutes, .001)
                passed = (result["valid"] and stress["valid"] and result["closed_trades"] >= 3 and stress["net_pnl"] > 0
                          and result["pnl_without_best"] > 0 and result["sampled_max_drawdown"] <= .10)
                rows.append({"variant": config["id"], "dates": dates, "passed": bool(passed), "trades": result["closed_trades"],
                             "net_pnl": result["net_pnl"], "stress_pnl": stress["net_pnl"], "failures": result["failures"]})
        eligible = sorted([r for r in rows if r["passed"]], key=lambda r: (-r["stress_pnl"], r["variant"]))
        schedule[month] = {"variant": eligible[0]["variant"] if eligible else None, "known_before": first}
        comparisons[month] = rows
    save(ROOT / "training-validation.json", {"schedule": schedule, "comparisons": comparisons})
    save(ROOT / "forecast-freeze.json", {"orders_sha256": digest(ROOT / "orders.json"), "features_sha256": digest(ROOT / "features.json"),
                                        "labels_sha256": digest(ROOT / "labels.json"), "script_sha256": digest(Path(__file__))})
    results = [engine.simulate(c["id"], plan["buy_dates"], all_orders, daily, minutes, extra) for c in plan["variants"] for extra in [0, .001]]
    results += [engine.simulate("adaptive", plan["buy_dates"], all_orders, daily, minutes, extra, schedule) for extra in [0, .001]]
    save(ROOT / "results.json", {"results": results})
    save(ROOT / "summary.json", [{k: v for k, v in r.items() if k not in ["trades", "events", "equity"]} for r in results])
    print({"completed": len(results), "best_complete_pnl": max((r["net_pnl"] for r in results if r["valid"] and not r["extra_cost_per_side"]), default=None)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    globals()[parser.parse_args().action]()
