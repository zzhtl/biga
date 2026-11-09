"""量价学习的更新频率对照，全部交易日按当时可知标签更新。"""
import argparse
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import volume_price_learning as base
from paired_backtest import PROJECT, load, save, digest

SOURCE = base.ROOT
ROOT = PROJECT / ".data/volume-price-learning-20261109-v2"


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("频率对照已冻结")
    plan = load(SOURCE / "protocol.json")
    plan.update(version="volume-price-learning-frequency-v2", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                variants=[{**v, "id": v["id"].removesuffix("_plain") + "_" + cadence + "_plain", "cadence": cadence}
                          for v in plan["variants"] for cadence in ["daily", "weekly"]],
                cadence_definition="daily每个买入日前重拟合；weekly按从本年首个交易日起每5个交易日的固定块在块首重拟合。两者都只使用重拟合日之前已产生的09:40标签，保持原严格时间边界。",
                comparison="仅改变重拟合频率；28项量价特征、树深2/3、叶最少40/80、60/120日窗口、0.4%/0.6%/0.8%阈值与退出风险阈值保持不变。",
                adaptive_validation="每月参数选择仍只用此前20个已结算日；验证窗口内也按各自每日/每5日频率实时更新模型，不能用验证期末一次拟合的模型回填整个窗口。其余准入条件同v1。")
    save(ROOT / "protocol.json", plan)
    for name in ["features.json", "labels.json", "features-freeze.json", "label-audit.json", "daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions", "stock-basic.json", "calendar-check.json"]:
        (ROOT / name).symlink_to(SOURCE / name, target_is_directory=(SOURCE / name).is_dir())
    save(ROOT / "freeze.json", {"source_protocol_sha256": digest(SOURCE / "protocol.json"), "features_sha256": digest(SOURCE / "features.json"),
                               "labels_sha256": digest(SOURCE / "labels.json"), "protocol_sha256": digest(ROOT / "protocol.json"),
                               "script_sha256": digest(Path(__file__))})
    print({"frozen_variants": len(plan["variants"])}, flush=True)


def run():
    sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
    import numpy as np
    import joblib
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
    frozen = load(ROOT / "freeze.json")
    for name in ["features", "labels", "protocol"]:
        assert digest(ROOT / (name + ".json")) == frozen[name + "_sha256"]
    base.ROOT = ROOT
    execution = base.settlement()
    plan, features, labels_list = load(ROOT / "protocol.json"), load(ROOT / "features.json"), load(ROOT / "labels.json")
    daily, minutes = execution.daily_data(), execution.minute_data()
    labels_map = {(r["date"], r["code"]): r for r in labels_list}
    labels = [labels_map[(r["date"], r["code"])] for r in features]
    indices, by_day = {}, collections.defaultdict(list)
    for i, row in enumerate(features):
        indices[(row["date"], row["code"])] = i
        by_day[row["date"]].append(i)
    X = np.array([[r["features"][key] for key in base.FEATURES] for r in features])
    fit_cache, prediction_cache = {}, {}
    fits = []

    def fit(config, before):
        key = (config["depth"], config["leaf"], config["window"], before)
        if key in fit_cache:
            return fit_cache[key]
        dates = [d for d in plan["buy_dates"] if d < before and plan["calendar"][plan["calendar"].index(d) + 1] < before][-config["window"]:]
        allowed = set(dates)
        selected = [i for i, r in enumerate(features) if r["date"] in allowed and r["order"]["status"] == "ready"
                    and labels[i]["known_at"][:10] < before and labels[i]["entry_fillable"] and labels[i]["gross_quote_return"] is not None]
        risk_rows = [i for i, r in enumerate(features) if r["date"] in allowed and r["order"]["status"] == "ready"
                     and labels[i]["known_at"][:10] < before and labels[i]["entry_fillable"] and labels[i]["exit_blocked"] is not None]
        if len(dates) < plan["minimum_training_days"] or len(selected) < plan["minimum_training_rows"]:
            fit_cache[key] = None
            return None
        model = DecisionTreeRegressor(max_depth=config["depth"], min_samples_leaf=config["leaf"], random_state=plan["random_state"])
        risk = DecisionTreeClassifier(max_depth=2, min_samples_leaf=80, random_state=plan["random_state"])
        counts = collections.Counter(features[i]["date"] for i in selected)
        risk_counts = collections.Counter(features[i]["date"] for i in risk_rows)
        model.fit(X[selected], np.array([labels[i]["gross_quote_return"] for i in selected]), sample_weight=np.array([1 / counts[features[i]["date"]] for i in selected]))
        risk.fit(X[risk_rows], np.array([labels[i]["exit_blocked"] for i in risk_rows], dtype=int), sample_weight=np.array([1 / risk_counts[features[i]["date"]] for i in risk_rows]))
        meta = {"before": before, "first_date": min(dates), "last_date": max(dates), "rows": len(selected), "risk_rows": len(risk_rows),
                "max_label_time": max(labels[i]["known_at"] for i in selected + risk_rows), "depth": config["depth"], "leaf": config["leaf"], "window": config["window"]}
        assert meta["max_label_time"][:10] < before
        folder = ROOT / "models" / before
        folder.mkdir(parents=True, exist_ok=True)
        name = f'd{config["depth"]}-l{config["leaf"]}-w{config["window"]}'
        joblib.dump({"model": model, "risk": risk, "features": base.FEATURES, "metadata": meta}, folder / (name + ".joblib"))
        (folder / (name + ".txt")).write_text(export_text(model, feature_names=base.FEATURES, decimals=6))
        fits.append(meta)
        fit_cache[key] = (model, risk, meta)
        return fit_cache[key]

    def choose(config, dates):
        prefix = config["id"].removesuffix("_plain")
        selected_orders = {}
        for day in dates:
            key = (config["id"], day)
            if key in prediction_cache:
                selected_orders[day] = {prefix: prediction_cache[key]}
                continue
            i = plan["buy_dates"].index(day)
            before = day if config["cadence"] == "daily" else plan["buy_dates"][(i // 5) * 5]
            trained = fit(config, before)
            order = {"date": day, "daily_as_of": plan["calendar"][plan["calendar"].index(day) - 1],
                     "visible_through": day + " 14:40:00", "candidate": None, "status": "no_daily_signal", "model_before": before}
            if trained is not None:
                candidates = [j for j in by_day[day] if features[j]["order"]["status"] == "ready"]
                if candidates:
                    model, risk, meta = trained
                    predictions = model.predict(X[candidates])
                    probabilities = risk.predict_proba(X[candidates])
                    column = next((j for j, cls in enumerate(risk.classes_) if cls == 1), None)
                    ranked = []
                    for n, j in enumerate(candidates):
                        response = float(predictions[n])
                        risk_value = float(probabilities[n][column]) if column is not None else 0.0
                        if response >= config["threshold"] and risk_value <= .02:
                            ranked.append((response, features[j]["features"]["log_amount20"], features[j]["code"], j, risk_value))
                    ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
                    if ranked:
                        response, _, _, j, risk_value = ranked[0]
                        order = {**features[j]["order"], "predicted_gross_quote_return": response, "estimated_exit_failure": risk_value,
                                 "model_before": before, "max_training_label_time": meta["max_label_time"]}
            prediction_cache[key] = order
            selected_orders[day] = {prefix: order}
        return selected_orders

    all_orders = {day: {} for day in plan["buy_dates"]}
    validation, schedule = {}, {}
    for month in sorted({d[:7] for d in plan["buy_dates"]}):
        dates = [d for d in plan["buy_dates"] if d.startswith(month)]
        first = dates[0]
        validation_dates = [d for d in plan["buy_dates"] if d < first and plan["calendar"][plan["calendar"].index(d) + 1] < first][-20:]
        comparisons = []
        for config in plan["variants"]:
            observed_orders = choose(config, dates)
            for day in dates:
                all_orders[day].update(observed_orders[day])
            if len(validation_dates) == 20:
                past_orders = choose(config, validation_dates)
                result = execution.simulate(config["id"], validation_dates, past_orders, daily, minutes)
                stress = execution.simulate(config["id"], validation_dates, past_orders, daily, minutes, .001)
                passed = (result["valid"] and stress["valid"] and result["closed_trades"] >= 3 and stress["net_pnl"] > 0
                          and result["pnl_without_best"] > 0 and result["sampled_max_drawdown"] <= .10)
                comparisons.append({"variant": config["id"], "dates": validation_dates, "passed": bool(passed), "trades": result["closed_trades"],
                                    "net_pnl": result["net_pnl"], "stress_pnl": stress["net_pnl"], "failures": result["failures"]})
        admitted = sorted([r for r in comparisons if r["passed"]], key=lambda r: (-r["stress_pnl"], r["variant"]))
        schedule[month] = {"variant": admitted[0]["variant"] if admitted else None, "known_before": first}
        validation[month] = comparisons
        save(ROOT / "progress.json", {"through": month, "fits": len(fits), "adaptive": schedule[month]})
        print({"predicted_month": month, "fits": len(fits), "adaptive": schedule[month]["variant"]}, flush=True)
    save(ROOT / "orders.json", all_orders)
    save(ROOT / "training-log.json", fits)
    save(ROOT / "training-validation.json", {"schedule": schedule, "comparisons": validation})
    save(ROOT / "forecast-freeze.json", {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "orders_sha256": digest(ROOT / "orders.json"),
                                        "features_sha256": digest(ROOT / "features.json"), "labels_sha256": digest(ROOT / "labels.json"), "script_sha256": digest(Path(__file__))})
    results = [execution.simulate(c["id"], plan["buy_dates"], all_orders, daily, minutes, extra) for c in plan["variants"] for extra in [0, .001]]
    results += [execution.simulate("adaptive", plan["buy_dates"], all_orders, daily, minutes, extra, schedule) for extra in [0, .001]]
    save(ROOT / "results.json", {"results": results})
    save(ROOT / "summary.json", [{k: v for k, v in r.items() if k not in ["trades", "events", "equity"]} for r in results])
    print({"completed": len(results), "best_complete_pnl": max((r["net_pnl"] for r in results if r["valid"] and not r["extra_cost_per_side"]), default=None)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    globals()[parser.parse_args().action]()
