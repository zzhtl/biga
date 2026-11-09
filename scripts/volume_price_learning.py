"""量价时序学习：每月只用此前已知的量价和收益重新拟合浅层规则。"""
import argparse
import collections
import datetime as dt
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

from paired_backtest import PROJECT, load, save, digest, timeline
from screening_backtest import tradable, fee
import pit_overnight_research as data_engine

BASE = PROJECT / ".data/pit-overnight-20261109-v1"
OV = PROJECT / ".data/oversold-overnight-20261109-v1"
ROOT = PROJECT / ".data/volume-price-learning-20261109-v1"
FEATURES = ["day_change", "open_gap", "vwap_distance", "tail30", "tail60", "afternoon", "range_position",
            "from_high", "from_low_atr", "range_atr", "volume_ratio", "tail_volume_ratio", "up_volume_fraction",
            "up_down_volume", "last_vs_ma5", "last_vs_ma20", "prior_ret1", "prior_ret3", "prior_ret5", "prior_ret20",
            "prior_volume_ratio", "atr_fraction", "room_to_prior_high", "log_amount20", "calendar_days",
            "liquid_breadth", "liquid_median_change", "liquid_median_volume_ratio"]


def settlement():
    path = OV / "settlement-engine-close.py"
    if digest(path) != load(OV / "closing-price-addendum.json")["engine_sha256"]:
        raise ValueError("已核实结算入口改变")
    spec = importlib.util.spec_from_file_location("vp_learning_settlement", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    return module


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("研究已冻结")
    plan = load(BASE / "protocol.json")
    variants = [{"id": f"tree{depth}_leaf{leaf}_w{window}_b{threshold}_plain", "depth": depth, "leaf": leaf,
                 "window": window, "threshold": threshold / 10000}
                for depth in [2, 3] for leaf in [40, 80] for window in [60, 120] for threshold in [40, 60, 80]]
    plan.update(version="volume-price-learning-v1", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(), variants=variants,
                features=FEATURES, universe="合并上一轮日线八类候选与超跌轮的日线候选，全部名单均按前一交易日信息产生；不按结果增删股票。",
                target="真实15:00日线收盘到次一交易日09:40报价的总回报，含已核实税后股息，未扣交易费；无法退出单独作为风险标签，不冒称已实现收益。",
                learning="浅层回归树深度2/3、叶样本最少40/80、最近60/120日训练；每月开盘前拟合，只使用截至前日09:40已产生的标签。逐日特征不含当天15:00或未来价格。",
                execution_gate="当前已知交易状态有效，回归树预测总回报超过0.4%/0.6%/0.8%；过去样本拟合的退出风险树估计<=2%。每日按预测回报降序选第一名，不使用代码或日期作为预测特征。",
                minimum_training_days=20, minimum_training_rows=400, random_state=20261109,
                adaptive_validation="另列逐月择参数版本：此前最近20个已结算买入日做内层验证；模型只在更早的60/120日训练，至少20日400样本。验证账户完整、至少3笔、成本压力后净额为正、去掉最佳单笔后为正、采样回撤<=10%，按压力净额排序。无人通过则空仓。选定后用全部已知历史重拟合，预测当月。",
                limits="全部2026历史已用于研发。时序学习防止未来标签进入预测，但不能消除研究者已见历史的研发偏差。概率是模型经验输出，不是经过校准的实际风险保证。继承原数据源差异与固定股票组范围限制。")
    save(ROOT / "protocol.json", plan)
    for name in ["daily", "stock-basic.json", "calendar.json", "calendar-check.json"]:
        (ROOT / name).symlink_to(BASE / name, target_is_directory=(BASE / name).is_dir())
    shutil.copytree(OV / "corporate-actions", ROOT / "corporate-actions")
    save(ROOT / "freeze.json", {"protocol_sha256": digest(ROOT / "protocol.json"),
                               "source_shortlists_sha256": digest(OV / "shortlists.json"), "source_daily_decisions_sha256": digest(BASE / "daily-decisions.json"),
                               "settlement_sha256": digest(OV / "settlement-engine-close.py"), "features": FEATURES})
    print({"frozen_variants": len(variants), "feature_count": len(FEATURES)}, flush=True)


def merge():
    plan = load(ROOT / "protocol.json")
    oversold, baseline = load(OV / "shortlists.json"), load(BASE / "daily-decisions.json")
    requests, candidates = {}, {}
    for day, record in oversold.items():
        codes = {r["code"] for rows in record["shortlists"].values() for r in rows}
        codes.update(r["code"] for r in baseline[day]["candidates"].values() if r)
        candidates[day] = sorted(codes)
        i = plan["calendar"].index(day)
        for code in codes:
            requests.setdefault(code, set()).update(plan["calendar"][i - 1:i + 2])
    save(ROOT / "candidates.json", candidates)
    save(ROOT / "minute-requests.json", {code: sorted(days) for code, days in requests.items()})
    for code, days in requests.items():
        rows, sources = {}, []
        for parent in [OV, BASE]:
            path = parent / "minutes" / (code + ".json")
            if not path.exists():
                continue
            raw = load(path)
            sources.append({"path": str(path.relative_to(PROJECT)), "sha256": digest(path)})
            for row in raw["rows"]:
                if row[0] in days:
                    if row[1] in rows and rows[row[1]] != row:
                        raise ValueError("归档重叠冲突，不择优取价")
                    rows[row[1]] = row
        save(ROOT / "minutes" / (code + ".json"), {"fields": data_engine.MINUTE_FIELDS.split(","), "rows": [r for _, r in sorted(rows.items())],
                                                   "sources": sources, "error_code": "0", "error_msg": "success"})
    supplemental = {"data": {}, "open_metadata": {}, "sources": []}
    for parent in [OV, BASE]:
        path = parent / "minute-supplement.json"
        raw = load(path)
        supplemental["sources"].append({"path": str(path.relative_to(PROJECT)), "sha256": digest(path)})
        for code, days in raw["data"].items():
            if code not in requests:
                continue
            for day, rows in days.items():
                if day in requests[code] and day not in supplemental["data"].get(code, {}):
                    supplemental["data"].setdefault(code, {})[day] = rows
                    supplemental["open_metadata"].setdefault(code, {})[day] = raw["open_metadata"][code][day]
    save(ROOT / "minute-supplement.json", supplemental)
    print({"candidate_days": sum(map(len, candidates.values())), "symbols": len(requests)}, flush=True)


def actions():
    bs = data_engine.bs_session()
    try:
        for code in load(ROOT / "minute-requests.json"):
            path = ROOT / "corporate-actions" / (code + ".json")
            if path.exists():
                continue
            rs, rows = bs.query_dividend_data(code=code, year="2026", yearType="operate"), []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            save(path, {"fields": rs.fields, "rows": rows, "error_code": rs.error_code, "error_msg": rs.error_msg,
                        "query": {"code": code, "year": "2026", "yearType": "operate"}, "queried_at": dt.datetime.now(dt.timezone.utc).isoformat()})
            if rs.error_code != "0":
                raise ValueError(rs.error_msg)
        print({"actions_complete": True}, flush=True)
    finally:
        bs.logout()


def make_features():
    module = settlement()
    plan, daily, minutes, candidates = load(ROOT / "protocol.json"), module.daily_data(), module.minute_data(), load(ROOT / "candidates.json")
    features, observations = [], []
    prior_shortlists = load(OV / "shortlists.json")
    for day in plan["buy_dates"]:
        prior = plan["calendar"][plan["calendar"].index(day) - 1]
        payload = gzip.decompress((BASE / "daily-decisions" / day / "visible-daily.json.gz").read_bytes())
        daily_input_hash = hashlib.sha256(payload).hexdigest()
        bars_by_code = {s["stock"]["exchange"] + "." + s["stock"]["symbol"]: s for s in json.loads(payload)["stocks"]}
        production = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["rules"]
                      for r in load(BASE / "daily-decisions" / day / "production-setups.json")["records"]}
        day_rows, liquid_context = [], []
        liquid_codes = {r["code"] for r in prior_shortlists[day]["shortlists"]["dayflush"]}
        for code in candidates[day]:
            stock, bars = bars_by_code[code]["stock"], bars_by_code[code]["bars"]
            assert max(b["date"] for b in bars) == prior < day
            rows = [r for r in minutes[code].get(day, []) if r["day"][11:] <= "14:40:00"]
            prior_rows = [r for r in minutes[code].get(prior, []) if r["day"][11:] <= "14:40:00"]
            reference = daily[code].get(day)
            if not reference or reference["isST"] != "0" or reference["tradestatus"] == "0":
                observations.append({"date": day, "code": code, "status": "known_untradeable"})
                continue
            if abs(float(reference["preclose"]) - bars[-1]["close"]) > .011:
                observations.append({"date": day, "code": code, "status": "known_basis_change"})
                continue
            expected = [t for t in timeline(5) if t <= "14:40:00"]
            if [r["day"][11:] for r in rows] != expected or [r["day"][11:] for r in prior_rows] != expected:
                observations.append({"date": day, "code": code, "status": "feature_gap"})
                continue
            facts_path = next((root / "orders" / day / (code + "-facts.json") for root in [OV, BASE]
                               if (root / "orders" / day / (code + "-facts.json")).exists()), None)
            if facts_path is None:
                raise ValueError("候选缺少真实生产分时结果")
            current = load(facts_path)["records"][0]["evidence"]["current"]
            assert current["through"] == "1440" and current["date"] == day
            signal = next(s for s in production[code]["signals"] if s["id"] == "three_session_rise")
            atr = signal["facts"].get("prior_atr14")
            if atr is None or atr <= 0:
                continue
            price, previous = float(rows[-1]["close"]), float(reference["preclose"])
            volume, amount = sum(float(r["volume"]) for r in rows), sum(float(r["amount"]) for r in rows)
            prior_volume = sum(float(r["volume"]) for r in prior_rows)
            low, high = min(float(r["low"]) for r in rows), max(float(r["high"]) for r in rows)
            tail = [r for r in rows if r["day"][11:] > "14:10:00"]
            prior_tail = [r for r in prior_rows if r["day"][11:] > "14:10:00"]
            up = sum(float(r["volume"]) for r in rows if float(r["close"]) > float(r["open"]))
            down = sum(float(r["volume"]) for r in rows if float(r["close"]) < float(r["open"]))
            if min(volume, amount, prior_volume) <= 0:
                continue
            times = {r["day"][11:]: r for r in rows}
            vwap = amount / volume
            assert abs(vwap - current["vwap"]) < 1e-7
            future_day = plan["calendar"][plan["calendar"].index(day) + 1]
            values = {
                "day_change": price / previous - 1, "open_gap": float(rows[0]["open"]) / previous - 1,
                "vwap_distance": price / vwap - 1, "tail30": current["last_30_minutes"]["change_pct"] / 100,
                "tail60": price / float(times["13:40:00"]["close"]) - 1, "afternoon": price / float(times["11:30:00"]["close"]) - 1,
                "range_position": (price - low) / (high - low) if high > low else .5, "from_high": price / high - 1,
                "from_low_atr": (price - low) / atr, "range_atr": (high - low) / atr,
                "volume_ratio": volume / prior_volume,
                "tail_volume_ratio": sum(float(r["volume"]) for r in tail) / max(sum(float(r["volume"]) for r in prior_tail), 1),
                "up_volume_fraction": up / volume, "up_down_volume": (up - down) / volume,
                "last_vs_ma5": price / statistics.mean(b["close"] for b in bars[-5:]) - 1,
                "last_vs_ma20": price / statistics.mean(b["close"] for b in bars[-20:]) - 1,
                "prior_ret1": bars[-1]["close"] / bars[-2]["close"] - 1, "prior_ret3": bars[-1]["close"] / bars[-4]["close"] - 1,
                "prior_ret5": bars[-1]["close"] / bars[-6]["close"] - 1, "prior_ret20": bars[-1]["close"] / bars[-21]["close"] - 1,
                "prior_volume_ratio": bars[-1]["volume"] / statistics.mean(b["volume"] for b in bars[-21:-1]),
                "atr_fraction": atr / previous, "room_to_prior_high": max(b["high"] for b in bars[-20:]) / price - 1,
                "log_amount20": math.log(statistics.mean(b["amount"] for b in bars[-20:])),
                "calendar_days": (dt.date.fromisoformat(future_day) - dt.date.fromisoformat(day)).days}
            actual = {"close": price, "change": price - previous, "volume": float(rows[-1]["volume"]), "amount": float(rows[-1]["amount"])}
            order = {"date": day, "daily_as_of": prior, "visible_through": day + " 14:40:00", "decision_at": day + " 14:45:00",
                     "candidate": {**stock, "code": code}, "status": "ready" if tradable(actual, code[3:], "buy", price) else "visible_untradeable",
                     "visible_last": price, "vwap": vwap, "limit_price": math.floor(price * 1.01 * 100 + 1e-8) / 100,
                     "gate_reclaim": price > vwap and values["tail30"] > 0}
            row = {"date": day, "code": code, "known_at": day + " 14:40:00", "features": values, "order": order,
                   "daily_input_sha256": daily_input_hash, "production_facts_sha256": digest(facts_path)}
            day_rows.append(row)
            if code in liquid_codes:
                liquid_context.append(values)
        if not liquid_context:
            raise ValueError("缺少同日量价环境，不填造")
        for row in day_rows:
            row["features"].update(liquid_breadth=statistics.mean(v["day_change"] > 0 for v in liquid_context),
                                   liquid_median_change=statistics.median(v["day_change"] for v in liquid_context),
                                   liquid_median_volume_ratio=statistics.median(v["volume_ratio"] for v in liquid_context))
            assert set(row["features"]) == set(FEATURES) and all(math.isfinite(v) for v in row["features"].values())
        features.extend(day_rows)
        if len(features) and plan["buy_dates"].index(day) % 20 == 0:
            print({"features_through": day, "rows": len(features)}, flush=True)
    save(ROOT / "features.json", features)
    save(ROOT / "feature-gaps.json", observations)
    save(ROOT / "features-freeze.json", {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "features_sha256": digest(ROOT / "features.json"),
                                        "row_count": len(features), "future_prices_not_in_feature_columns": True, "features": FEATURES})
    print({"feature_rows": len(features), "gaps": len(observations)}, flush=True)


def make_labels():
    module = settlement()
    plan, daily, minutes = load(ROOT / "protocol.json"), module.daily_data(), module.minute_data()
    actions_by_code = {}
    for path in (ROOT / "corporate-actions").glob("*.json"):
        raw = load(path)
        actions_by_code[path.stem] = [dict(zip(raw["fields"], r)) for r in raw["rows"]]
    labels = []
    for item in load(ROOT / "features.json"):
        day, code, order = item["date"], item["code"], item["order"]
        next_day = plan["calendar"][plan["calendar"].index(day) + 1]
        label = {"date": day, "code": code, "known_at": next_day + " 09:40:00", "gross_quote_return": None,
                 "exit_blocked": None, "entry_fillable": False, "label_kind": "quoted_total_return_not_realized_trade"}
        bar = module.normalize_bar(code, daily[code][day])
        price = bar["close"]
        entry_row = next((r for r in minutes[code].get(day, []) if r["day"].endswith("15:00:00")), None)
        if entry_row:
            label["entry_fillable"] = (price <= order["limit_price"] + 1e-8
                                        and tradable({**bar, "volume": float(entry_row["volume"]), "amount": float(entry_row["amount"])}, code[3:], "buy", price))
        exit_row = next((r for r in minutes[code].get(next_day, []) if r["day"].endswith("09:40:00")), None)
        reference = daily[code].get(next_day)
        if reference is None:
            reference = load(ROOT / "minute-supplement.json")["open_metadata"].get(code, {}).get(next_day)
        if exit_row is None:
            label["reason"] = "known_suspension" if reference and reference.get("tradestatus") == "0" else "missing_exit_price"
            label["exit_blocked"] = 1 if label["reason"] == "known_suspension" else None
            labels.append(label)
            continue
        if reference is None:
            label["reason"] = "missing_reference"
            labels.append(label)
            continue
        previous, exit_price = float(reference["preclose"]), float(exit_row["close"])
        matching = [r for r in actions_by_code.get(code, []) if r["dividOperateDate"] == next_day and r["dividRegistDate"] == day]
        shares, dividend = 1.0, 0.0
        if matching:
            if len(matching) != 1:
                label["reason"] = "ambiguous_corporate_actions"
                labels.append(label)
                continue
            action = matching[0]
            if not action["dividPlanDate"] or action["dividPlanDate"] > day:
                label["reason"] = "corporate_action_publication_time_unresolved"
                labels.append(label)
                continue
            if float(action["dividStocksPs"] or 0) != 0:
                label["reason"] = "stock_dividend_tax_basis_unresolved"
                labels.append(label)
                continue
            shares = 1 + float(action["dividReserveToStockPs"] or 0)
            gross_cash = float(action["dividCashPsBeforeTax"] or 0)
            dividend = gross_cash * .8
            if abs((price - gross_cash) / shares - previous) > .011:
                label["reason"] = "corporate_action_reference_conflict"
                labels.append(label)
                continue
            if shares != 1 and (not action["dividStockMarketDate"] or action["dividStockMarketDate"] > next_day):
                label["exit_blocked"] = 1
        elif abs(previous - price) > .011:
            label["reason"] = "missing_corporate_action"
            labels.append(label)
            continue
        exit_bar = {"close": exit_price, "change": exit_price - previous, "volume": float(exit_row["volume"]), "amount": float(exit_row["amount"])}
        blocked = not tradable(exit_bar, code[3:], "sell", exit_price) or str(reference.get("isST", "0")) != "0"
        label.update(gross_quote_return=(shares * exit_price + dividend) / price - 1,
                     exit_blocked=max(label["exit_blocked"] or 0, int(blocked)), entry_price=price, exit_quote=exit_price,
                     dividend_net_per_original_share=dividend, reason="observed_quote_response")
        labels.append(label)
    save(ROOT / "labels.json", labels)
    save(ROOT / "label-audit.json", {"rows": len(labels), "outcomes": dict(collections.Counter(r["reason"] for r in labels)),
                                    "known_at_rule": "下一交易日09:40，训练截点必须不早于此。跌停报价回报是市值变化，绝不当已卖出收益。",
                                    "features_sha256": digest(ROOT / "features.json"), "labels_sha256": digest(ROOT / "labels.json")})
    print(load(ROOT / "label-audit.json"), flush=True)


def run_learning():
    sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
    import numpy as np
    import sklearn
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
    import joblib
    module = settlement()
    plan, daily, minutes = load(ROOT / "protocol.json"), module.daily_data(), module.minute_data()
    features = load(ROOT / "features.json")
    label_index = {(r["date"], r["code"]): r for r in load(ROOT / "labels.json")}
    by_day = collections.defaultdict(list)
    for row in features:
        by_day[row["date"]].append(row)
    indices = {(r["date"], r["code"]): i for i, r in enumerate(features)}
    X = np.array([[r["features"][name] for name in FEATURES] for r in features], dtype=float)
    labels = [label_index[(r["date"], r["code"])] for r in features]
    months = sorted({d[:7] for d in plan["buy_dates"]})
    all_orders = {day: {} for day in plan["buy_dates"]}
    training_log, adaptive_schedule = {}, {}
    fit_cache = {}

    def fit(config, before):
        key = (config["depth"], config["leaf"], config["window"], before)
        if key in fit_cache:
            return fit_cache[key]
        eligible_dates = [d for d in plan["buy_dates"] if d < before and plan["calendar"][plan["calendar"].index(d) + 1] < before][-config["window"]:]
        valid_dates = set(eligible_dates)
        selected = [i for i, row in enumerate(features) if row["date"] in valid_dates and row["order"]["status"] == "ready" and labels[i]["known_at"][:10] < before
                    and labels[i]["entry_fillable"] and labels[i]["gross_quote_return"] is not None]
        risk_rows = [i for i, row in enumerate(features) if row["date"] in valid_dates and row["order"]["status"] == "ready" and labels[i]["known_at"][:10] < before
                     and labels[i]["entry_fillable"] and labels[i]["exit_blocked"] is not None]
        if len(eligible_dates) < plan["minimum_training_days"] or len(selected) < plan["minimum_training_rows"]:
            fit_cache[key] = None
            return None
        model = DecisionTreeRegressor(max_depth=config["depth"], min_samples_leaf=config["leaf"], random_state=plan["random_state"])
        risk = DecisionTreeClassifier(max_depth=2, min_samples_leaf=80, random_state=plan["random_state"])
        day_counts = collections.Counter(features[i]["date"] for i in selected)
        risk_day_counts = collections.Counter(features[i]["date"] for i in risk_rows)
        model.fit(X[selected], np.array([labels[i]["gross_quote_return"] for i in selected]),
                  sample_weight=np.array([1 / day_counts[features[i]["date"]] for i in selected]))
        risk.fit(X[risk_rows], np.array([labels[i]["exit_blocked"] for i in risk_rows], dtype=int),
                 sample_weight=np.array([1 / risk_day_counts[features[i]["date"]] for i in risk_rows]))
        metadata = {"training_first": min(eligible_dates), "training_last": max(eligible_dates), "rows": len(selected), "risk_rows": len(risk_rows),
                    "max_label_time": max(labels[i]["known_at"] for i in selected + risk_rows), "prediction_before": before,
                    "weighting": "equal total weight per trading day; stock-days are not independent trials",
                    "selected_row_hash": hashlib.sha256(json.dumps(selected).encode()).hexdigest()}
        assert metadata["max_label_time"][:10] < before
        result = (model, risk, metadata)
        fit_cache[key] = result
        return result

    def predict(config, trained, dates, prefix):
        output, records = {}, []
        for day in dates:
            empty = {"date": day, "daily_as_of": plan["calendar"][plan["calendar"].index(day) - 1], "visible_through": day + " 14:40:00",
                     "candidate": None, "status": "no_daily_signal"}
            if trained is None:
                output[day] = {prefix: {**empty, "reason": "insufficient_past_training"}}
                continue
            candidates = [r for r in by_day[day] if r["order"]["status"] == "ready"]
            if not candidates:
                output[day] = {prefix: empty}
                continue
            ids = [indices[(r["date"], r["code"])] for r in candidates]
            model, risk, _ = trained
            response = model.predict(X[ids])
            probabilities = risk.predict_proba(X[ids])
            blocked_column = next((i for i, c in enumerate(risk.classes_) if c == 1), None)
            ranked = []
            for n, row in enumerate(candidates):
                blocked = float(probabilities[n][blocked_column]) if blocked_column is not None else 0.0
                predicted = float(response[n])
                records.append({"date": day, "code": row["code"], "predicted_gross_quote_return": predicted, "estimated_exit_failure": blocked})
                if predicted >= config["threshold"] and blocked <= .02:
                    ranked.append((predicted, row["features"]["log_amount20"], row["code"], row))
            ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
            if not ranked:
                output[day] = {prefix: empty}
            else:
                value, _, _, chosen = ranked[0]
                output[day] = {prefix: {**chosen["order"], "predicted_gross_quote_return": value}}
        return output, records

    for month in months:
        dates = [d for d in plan["buy_dates"] if d.startswith(month)]
        first = dates[0]
        month_path = ROOT / "models" / month
        month_path.mkdir(parents=True, exist_ok=True)
        validation_dates = [d for d in plan["buy_dates"] if d < first and plan["calendar"][plan["calendar"].index(d) + 1] < first][-20:]
        comparisons = []
        for config in plan["variants"]:
            prefix = config["id"].removesuffix("_plain")
            trained = fit(config, first)
            orders, predictions = predict(config, trained, dates, prefix)
            for day, value in orders.items():
                all_orders[day].update(value)
            save(month_path / (prefix + "-predictions.json"), predictions)
            if trained is not None:
                model, risk, metadata = trained
                name = f'd{config["depth"]}-l{config["leaf"]}-w{config["window"]}'
                if not (month_path / (name + ".joblib")).exists():
                    joblib.dump({"model": model, "risk": risk, "features": FEATURES, "metadata": metadata}, month_path / (name + ".joblib"))
                    save(month_path / (name + ".json"), metadata)
                    (month_path / (name + "-rules.txt")).write_text(export_text(model, feature_names=FEATURES, decimals=6))
            if len(validation_dates) == 20:
                validated_model = fit(config, validation_dates[0])
                if validated_model is not None:
                    validation_orders, _ = predict(config, validated_model, validation_dates, prefix)
                    result = module.simulate(config["id"], validation_dates, validation_orders, daily, minutes)
                    stress = module.simulate(config["id"], validation_dates, validation_orders, daily, minutes, .001)
                    passed = (result["valid"] and stress["valid"] and result["closed_trades"] >= 3 and stress["net_pnl"] > 0
                              and result["pnl_without_best"] > 0 and result["sampled_max_drawdown"] <= .10)
                    comparisons.append({"variant": config["id"], "validation_dates": validation_dates, "passed": bool(passed),
                                        "net_pnl": result["net_pnl"], "stress_pnl": stress["net_pnl"], "trades": result["closed_trades"],
                                        "failures": result["failures"], "fit": validated_model[2]})
        admitted = sorted([r for r in comparisons if r["passed"]], key=lambda r: (-r["stress_pnl"], r["variant"]))
        adaptive_schedule[month] = {"variant": admitted[0]["variant"] if admitted else None, "known_before": first}
        training_log[month] = comparisons
        print({"forecast_month": month, "adaptive": adaptive_schedule[month]["variant"], "tested_past_configs": len(comparisons)}, flush=True)
    save(ROOT / "orders.json", all_orders)
    save(ROOT / "training-validation.json", {"schedule": adaptive_schedule, "comparisons": training_log})
    save(ROOT / "forecast-freeze.json", {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "orders_sha256": digest(ROOT / "orders.json"),
                                        "features_sha256": digest(ROOT / "features.json"), "labels_sha256": digest(ROOT / "labels.json"),
                                        "script_sha256": digest(Path(__file__)), "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__}})
    results = [module.simulate(config["id"], plan["buy_dates"], all_orders, daily, minutes, extra)
               for config in plan["variants"] for extra in [0, .001]]
    results += [module.simulate("adaptive", plan["buy_dates"], all_orders, daily, minutes, extra, adaptive_schedule) for extra in [0, .001]]
    save(ROOT / "results.json", {"results": results})
    save(ROOT / "summary.json", [{k: v for k, v in r.items() if k not in ["trades", "events", "equity"]} for r in results])
    print({"completed": len(results), "best_complete_pnl": max((r["net_pnl"] for r in results if r["valid"] and not r["extra_cost_per_side"]), default=None)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "merge", "actions", "make-features", "make-labels", "run-learning"])
    action = parser.parse_args().action.replace("-", "_")
    globals()[action]()


if __name__ == "__main__":
    main()
