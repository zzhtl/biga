"""用正则化量价模型控制局部样本过拟合，并对共同市场变化作独立对照。"""
import argparse
import collections
import datetime as dt
from pathlib import Path
import statistics
import sys

import volume_price_learning as base
from paired_backtest import PROJECT, load, save, digest

SOURCE = PROJECT / ".data/volume-price-learning-20261109-v4"
OV = PROJECT / ".data/oversold-overnight-20261109-v1"
ROOT = PROJECT / ".data/volume-price-learning-20261109-v6"
MARKET_FEATURES = ["liquid_breadth", "liquid_median_change", "liquid_median_volume_ratio", "calendar_days"]


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("正则化对照已冻结")
    plan = load(SOURCE / "protocol.json")
    variants = [{"id": f"ridge_{kind}_a{alpha}_w{window}_b{threshold}_{cadence}_plain", "kind": kind, "alpha": alpha,
                 "window": window, "threshold": threshold / 10000, "cadence": cadence}
                for kind in ["absolute", "relative"] for alpha in [10, 100] for window in [60, 120]
                for threshold in [40, 60, 80] for cadence in ["daily", "weekly"]]
    plan.update(version="volume-price-regularized-v6", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(), variants=variants,
                learning="以岭回归替换浅层树；按交易日等权，只用训练窗拟合1%/99%特征截尾边界和标准化参数。风险分类器、买卖与费用口径保持不变。",
                paired_methods={"absolute": "直接预测股票的隔夜报价总回报。",
                                "relative": "用前日筛出的20只流动性候选的报价总回报均值作为共同变化标签；先预测共同变化，再预测个股相对该共同变化的部分。预测时只用当时量价特征，不输入当日未来共同变化标签。"},
                market_features=MARKET_FEATURES,
                training_only_transforms="特征截尾只用于模型矩阵，原始行情与成交价格绝不改动；分位数与标准化只在各次训练的过去样本上计算。",
                limits="仍是同一2026已见历史的研发。共同变化只代表候选池，不能冒称全市场指数；正则化与共同变化分解是待验证假设。")
    save(ROOT / "protocol.json", plan)
    for name in ["daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions", "features.json", "labels.json", "calendar-check.json"]:
        (ROOT / name).symlink_to(SOURCE / name, target_is_directory=(SOURCE / name).is_dir())
    save(ROOT / "freeze.json", {"features_sha256": digest(ROOT / "features.json"), "labels_sha256": digest(ROOT / "labels.json"),
                               "protocol_sha256": digest(ROOT / "protocol.json"), "script_sha256": digest(Path(__file__))})
    print({"regularized_variants": len(variants)}, flush=True)


def run():
    sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
    import numpy as np
    import joblib
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    base.ROOT = ROOT
    execution = base.settlement()
    plan, features, labels_list = load(ROOT / "protocol.json"), load(ROOT / "features.json"), load(ROOT / "labels.json")
    daily, minutes = execution.daily_data(), execution.minute_data()
    index = {(r["date"], r["code"]): i for i, r in enumerate(features)}
    labels_map = {(r["date"], r["code"]): r for r in labels_list}
    labels = [labels_map[(r["date"], r["code"])] for r in features]
    by_day = collections.defaultdict(list)
    for i, row in enumerate(features):
        by_day[row["date"]].append(i)
    X = np.array([[r["features"][name] for name in base.FEATURES] for r in features])
    market_columns = [base.FEATURES.index(name) for name in MARKET_FEATURES]
    shortlists = load(OV / "shortlists.json")
    market_labels = {}
    for day, ids in by_day.items():
        liquid = {r["code"] for r in shortlists[day]["shortlists"]["dayflush"]}
        selected = [i for i in ids if features[i]["code"] in liquid and labels[i]["gross_quote_return"] is not None]
        if len(selected) >= 10:
            market_labels[day] = {"return": statistics.mean(labels[i]["gross_quote_return"] for i in selected),
                                  "known_at": max(labels[i]["known_at"] for i in selected), "rows": len(selected)}
    save(ROOT / "market-labels.json", market_labels)
    models, risks, forecast_cache, training = {}, {}, {}, []

    def fit(config, before):
        key = (config["kind"], config["alpha"], config["window"], before)
        if key in models:
            return models[key]
        dates = [d for d in plan["buy_dates"] if d < before and plan["calendar"][plan["calendar"].index(d) + 1] < before][-config["window"]:]
        allowed = set(dates)
        selected = [i for i, r in enumerate(features) if r["date"] in allowed and r["order"]["status"] == "ready"
                    and labels[i]["entry_fillable"] and labels[i]["gross_quote_return"] is not None and labels[i]["known_at"][:10] < before
                    and (config["kind"] == "absolute" or r["date"] in market_labels)]
        risk_rows = [i for i, r in enumerate(features) if r["date"] in allowed and r["order"]["status"] == "ready"
                     and labels[i]["entry_fillable"] and labels[i]["exit_blocked"] is not None and labels[i]["known_at"][:10] < before]
        if len(dates) < plan["minimum_training_days"] or len(selected) < plan["minimum_training_rows"]:
            models[key] = None
            return None
        counts = collections.Counter(features[i]["date"] for i in selected)
        weights = np.array([1 / counts[features[i]["date"]] for i in selected])
        low, high = np.quantile(X[selected], [.01, .99], axis=0)
        clipped = np.clip(X[selected], low, high)
        scaler = StandardScaler().fit(clipped, sample_weight=weights)
        target = np.array([labels[i]["gross_quote_return"] for i in selected])
        market_model, market_scaler, market_low, market_high = None, None, None, None
        if config["kind"] == "relative":
            target -= np.array([market_labels[features[i]["date"]]["return"] for i in selected])
            market_dates = [d for d in dates if d in market_labels and market_labels[d]["known_at"][:10] < before]
            if len(market_dates) < plan["minimum_training_days"]:
                models[key] = None
                return None
            MX = np.array([X[by_day[d][0], market_columns] for d in market_dates])
            MY = np.array([market_labels[d]["return"] for d in market_dates])
            market_low, market_high = np.quantile(MX, [.01, .99], axis=0)
            MC = np.clip(MX, market_low, market_high)
            market_scaler = StandardScaler().fit(MC)
            market_model = Ridge(alpha=config["alpha"]).fit(market_scaler.transform(MC), MY)
        model = Ridge(alpha=config["alpha"]).fit(scaler.transform(clipped), target, sample_weight=weights)
        risk_key = (config["window"], before)
        if risk_key not in risks:
            risk_counts = collections.Counter(features[i]["date"] for i in risk_rows)
            risk = DecisionTreeClassifier(max_depth=2, min_samples_leaf=80, random_state=plan["random_state"])
            risk.fit(X[risk_rows], np.array([labels[i]["exit_blocked"] for i in risk_rows], dtype=int),
                     sample_weight=np.array([1 / risk_counts[features[i]["date"]] for i in risk_rows]))
            risks[risk_key] = risk
        metadata = {"before": before, "first_date": min(dates), "last_date": max(dates), "rows": len(selected), "risk_rows": len(risk_rows),
                    "max_label_time": max(labels[i]["known_at"] for i in selected + risk_rows), "kind": config["kind"], "alpha": config["alpha"], "window": config["window"],
                    "transforms_fitted_only_on_past": True}
        assert metadata["max_label_time"][:10] < before
        stored = {"kind": config["kind"], "model": model, "scaler": scaler, "low": low, "high": high,
                  "market_model": market_model, "market_scaler": market_scaler, "market_low": market_low, "market_high": market_high,
                  "market_columns": market_columns, "risk": risks[risk_key], "features": base.FEATURES, "metadata": metadata}
        folder = ROOT / "models" / before
        folder.mkdir(parents=True, exist_ok=True)
        name = f'{config["kind"]}-a{config["alpha"]}-w{config["window"]}'
        joblib.dump(stored, folder / (name + ".joblib"))
        save(folder / (name + ".json"), {"metadata": metadata, "features": base.FEATURES, "coefficients": model.coef_.tolist(),
                                         "intercept": float(model.intercept_), "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()})
        training.append(metadata)
        models[key] = stored
        return stored

    def predict(config, dates):
        prefix = config["id"].removesuffix("_plain")
        orders = {}
        for day in dates:
            cache_key = (config["id"], day)
            if cache_key in forecast_cache:
                orders[day] = {prefix: forecast_cache[cache_key]}
                continue
            i = plan["buy_dates"].index(day)
            before = day if config["cadence"] == "daily" else plan["buy_dates"][(i // 5) * 5]
            fitted = fit(config, before)
            order = {"date": day, "candidate": None, "status": "no_daily_signal", "visible_through": day + " 14:55:00", "model_before": before}
            ids = [j for j in by_day[day] if features[j]["order"]["status"] == "ready"]
            if fitted is not None and ids:
                prediction = fitted["model"].predict(fitted["scaler"].transform(np.clip(X[ids], fitted["low"], fitted["high"])))
                if fitted["kind"] == "relative":
                    current_market = X[ids][:, market_columns]
                    prediction += fitted["market_model"].predict(fitted["market_scaler"].transform(np.clip(current_market, fitted["market_low"], fitted["market_high"])))
                probabilities = fitted["risk"].predict_proba(X[ids])
                column = next((j for j, cls in enumerate(fitted["risk"].classes_) if cls == 1), None)
                ranked = []
                for n, j in enumerate(ids):
                    score = float(prediction[n])
                    risk = float(probabilities[n][column]) if column is not None else 0.0
                    if score >= config["threshold"] and risk <= .02:
                        ranked.append((score, features[j]["features"]["log_amount20"], features[j]["code"], j, risk))
                ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
                if ranked:
                    score, _, _, j, risk = ranked[0]
                    order = {**features[j]["order"], "predicted_gross_quote_return": score, "estimated_exit_failure": risk,
                             "model_before": before, "max_training_label_time": fitted["metadata"]["max_label_time"]}
            forecast_cache[cache_key] = order
            orders[day] = {prefix: order}
        return orders

    all_orders, schedule, validation = {d: {} for d in plan["buy_dates"]}, {}, {}
    for month in sorted({d[:7] for d in plan["buy_dates"]}):
        dates = [d for d in plan["buy_dates"] if d.startswith(month)]
        first = dates[0]
        past = [d for d in plan["buy_dates"] if d < first and plan["calendar"][plan["calendar"].index(d) + 1] < first][-20:]
        comparisons = []
        for config in plan["variants"]:
            forecast = predict(config, dates)
            for day in dates:
                all_orders[day].update(forecast[day])
            if len(past) == 20:
                past_orders = predict(config, past)
                r = execution.simulate(config["id"], past, past_orders, daily, minutes)
                s = execution.simulate(config["id"], past, past_orders, daily, minutes, .001)
                passed = r["valid"] and s["valid"] and r["closed_trades"] >= 3 and s["net_pnl"] > 0 and r["pnl_without_best"] > 0 and r["sampled_max_drawdown"] <= .10
                comparisons.append({"variant": config["id"], "dates": past, "passed": bool(passed), "trades": r["closed_trades"], "net_pnl": r["net_pnl"], "stress_pnl": s["net_pnl"], "failures": r["failures"]})
        eligible = sorted([r for r in comparisons if r["passed"]], key=lambda r: (-r["stress_pnl"], r["variant"]))
        schedule[month] = {"variant": eligible[0]["variant"] if eligible else None, "known_before": first}
        validation[month] = comparisons
        print({"regularized_through": month, "models": len(training), "adaptive": schedule[month]["variant"]}, flush=True)
    save(ROOT / "orders.json", all_orders)
    save(ROOT / "training-log.json", training)
    save(ROOT / "training-validation.json", {"schedule": schedule, "comparisons": validation})
    save(ROOT / "forecast-freeze.json", {"orders_sha256": digest(ROOT / "orders.json"), "features_sha256": digest(ROOT / "features.json"),
                                        "labels_sha256": digest(ROOT / "labels.json"), "script_sha256": digest(Path(__file__))})
    results = [execution.simulate(c["id"], plan["buy_dates"], all_orders, daily, minutes, extra) for c in plan["variants"] for extra in [0, .001]]
    results += [execution.simulate("adaptive", plan["buy_dates"], all_orders, daily, minutes, extra, schedule) for extra in [0, .001]]
    save(ROOT / "results.json", {"results": results})
    save(ROOT / "summary.json", [{k: v for k, v in r.items() if k not in ["trades", "events", "equity"]} for r in results])
    print({"completed": len(results), "best_complete_pnl": max((r["net_pnl"] for r in results if r["valid"] and not r["extra_cost_per_side"]), default=None)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    globals()[parser.parse_args().action]()
