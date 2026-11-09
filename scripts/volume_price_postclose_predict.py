"""使用已核对的量价模型作盘后预测；不倒补收盘前订单或成交。"""
import datetime as dt
import gzip
import json
import math
import statistics
import subprocess
from pathlib import Path

from paired_backtest import PROJECT, AUDITOR, load, save, digest, timeline
from screening_backtest import tradable
import volume_price_learning as learning
from volume_price_forward_prepare import original_fit, CONFIG, SOURCE

ROOT = PROJECT / ".data/volume-price-postclose-20261109-v1"
BASE = PROJECT / ".data/pit-overnight-20261109-v1"
DAY = "2026-11-09"
PRIOR = "2026-11-06"


def feature_values(bars, rows, previous_rows, reference, atr, facts, next_day):
    day = rows[-1]["day"][:10]
    if max(b["date"] for b in bars) >= day or rows[-1]["day"][11:] != "14:55:00":
        raise ValueError("特征时点越界")
    previous, price = float(reference), float(rows[-1]["close"])
    volume = sum(float(r["volume"]) for r in rows)
    prior_volume = sum(float(r["volume"]) for r in previous_rows)
    high, low = max(float(r["high"]) for r in rows), min(float(r["low"]) for r in rows)
    up = sum(float(r["volume"]) for r in rows if float(r["close"]) > float(r["open"]))
    down = sum(float(r["volume"]) for r in rows if float(r["close"]) < float(r["open"]))
    times = {r["day"][11:]: r for r in rows}
    if min(volume, prior_volume, atr) <= 0 or facts["through"] != "1455" or facts["date"] != day:
        raise ValueError("必要量价特征缺失")
    return {"day_change": price / previous - 1, "open_gap": float(rows[0]["open"]) / previous - 1,
            "vwap_distance": price / facts["vwap"] - 1, "tail30": facts["last_30_minutes"]["change_pct"] / 100,
            "tail60": price / float(times["13:55:00"]["close"]) - 1, "afternoon": price / float(times["11:30:00"]["close"]) - 1,
            "range_position": (price - low) / (high - low) if high > low else .5, "from_high": price / high - 1,
            "from_low_atr": (price - low) / atr, "range_atr": (high - low) / atr, "volume_ratio": volume / prior_volume,
            "tail_volume_ratio": sum(float(r["volume"]) for r in rows if r["day"][11:] > "14:25:00") /
                                 max(sum(float(r["volume"]) for r in previous_rows if r["day"][11:] > "14:25:00"), 1),
            "up_volume_fraction": up / volume, "up_down_volume": (up - down) / volume,
            "last_vs_ma5": price / statistics.mean(b["close"] for b in bars[-5:]) - 1,
            "last_vs_ma20": price / statistics.mean(b["close"] for b in bars[-20:]) - 1,
            "prior_ret1": bars[-1]["close"] / bars[-2]["close"] - 1,
            "prior_ret3": bars[-1]["close"] / bars[-4]["close"] - 1,
            "prior_ret5": bars[-1]["close"] / bars[-6]["close"] - 1,
            "prior_ret20": bars[-1]["close"] / bars[-21]["close"] - 1,
            "prior_volume_ratio": bars[-1]["volume"] / statistics.mean(b["volume"] for b in bars[-21:-1]),
            "atr_fraction": atr / previous, "room_to_prior_high": max(b["high"] for b in bars[-20:]) / price - 1,
            "log_amount20": math.log(statistics.mean(b["amount"] for b in bars[-20:])),
            "calendar_days": (dt.date.fromisoformat(next_day) - dt.date.fromisoformat(day)).days}


def market_context(rows, liquid):
    context = [r["features"] for r in rows if r["code"] in liquid]
    if not context:
        raise ValueError("无同日市场量价背景")
    for row in rows:
        row["features"].update(liquid_breadth=statistics.mean(r["day_change"] > 0 for r in context),
                               liquid_median_change=statistics.median(r["day_change"] for r in context),
                               liquid_median_volume_ratio=statistics.median(r["volume_ratio"] for r in context))


def verify_features():
    archived = load(SOURCE / "features.json")
    plan = load(SOURCE / "protocol.json")
    shortlists = load(PROJECT / ".data/oversold-overnight-20261109-v1/shortlists.json")
    checked, maximum = 0, 0.0
    # 复用真实历史中的普通日、最大收益入场日和大波动日，不构造行情。
    for day in ["2026-07-30", "2026-08-03", "2026-11-06"]:
        folder = BASE / "daily-decisions" / day
        snapshot = json.loads(gzip.decompress((folder / "visible-daily.json.gz").read_bytes()))
        histories = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["bars"] for r in snapshot["stocks"]}
        rules = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["rules"] for r in load(folder / "production-setups.json")["records"]}
        facts = {r["symbol"][:2] + "." + r["symbol"][2:]: r["evidence"]["current"] for r in load(SOURCE / "production" / (day + ".json"))["records"]}
        originals = [r for r in archived if r["date"] == day]
        actual = []
        for old in originals:
            code = old["code"]
            raw = load(SOURCE / "visible" / day / (code.replace(".", "") + ".json"))
            current = [r for r in raw if r["day"][:10] == day]
            prior = [r for r in raw if r["day"][:10] < day and r["day"][11:] <= "14:55:00"]
            daily_raw = load(SOURCE / "daily" / (code + ".json"))
            reference = next(dict(zip(daily_raw["fields"], r))["preclose"] for r in daily_raw["rows"] if r[0] == day)
            atr = next(s for s in rules[code]["signals"] if s["id"] == "three_session_rise")["facts"]["prior_atr14"]
            values = feature_values(histories[code], current, prior, reference, atr, facts[code], plan["calendar"][plan["calendar"].index(day) + 1])
            actual.append({"code": code, "features": values})
        market_context(actual, {r["code"] for r in shortlists[day]["shortlists"]["dayflush"]})
        for old, new in zip(originals, actual):
            if old["code"] != new["code"] or set(new["features"]) != set(learning.FEATURES):
                raise ValueError("特征键或股票对应关系不符")
            error = max(abs(old["features"][key] - new["features"][key]) for key in learning.FEATURES)
            if error > 1e-10:
                raise ValueError(f"真实历史特征不一致：{day} {old['code']} {error}")
            maximum = max(maximum, error)
            checked += 1
    save(ROOT / "feature-verification.json", {"status": "passed", "real_stock_days": checked, "features_per_row": len(learning.FEATURES),
                                               "maximum_absolute_difference": maximum, "script_sha256": digest(Path(__file__))})


def main():
    if (ROOT / "prediction.json").exists():
        raise ValueError("盘后预测已冻结，不能覆盖")
    verify_features()
    daily_path = PROJECT / ".data/volume-price-forward-preparation-20261110/daily-20261109-092811.api.json"
    raw = load(daily_path)
    today = {r[1]: dict(zip(raw["fields"], r)) for r in raw["rows"]}
    folder = ROOT / "daily-decisions" / DAY
    snapshot = json.loads(gzip.decompress((folder / "visible-daily.json.gz").read_bytes()))
    histories = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["bars"] for r in snapshot["stocks"]}
    rules = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["rules"] for r in load(folder / "production-setups.json")["records"]}
    codes = load(ROOT / "candidate-freeze.json")["candidates"]
    prefix, previous, gaps, audits = {}, {}, [], []
    visible = ROOT / "visible"
    for code in codes:
        path = ROOT / "current-source/source" / (code.replace(".", "") + ".json")
        rows = load(path)
        cur = [r for r in rows if r["day"][:10] == DAY]
        prev = [r for r in rows if r["day"][:10] == PRIOR]
        if [r["day"][11:] for r in cur] != timeline(5) or [r["day"][11:] for r in prev] != timeline(5):
            gaps.append({"code": code, "reason": "分钟覆盖不足"})
            continue
        daily = today[code]
        close_gap = float(cur[-1]["close"]) - float(daily["close"])
        volume_gap = sum(float(r["volume"]) for r in cur) / float(daily["volume"]) - 1
        amount_gap = sum(float(r["amount"]) for r in cur) / float(daily["amount"]) - 1
        audits.append({"code": code, "close_gap": close_gap, "volume_relative_gap": volume_gap, "amount_relative_gap": amount_gap})
        if abs(close_gap) > .000001 or abs(volume_gap) > .001 or abs(amount_gap) > .001:
            gaps.append({"code": code, "reason": "分钟与日线对账冲突", "audit": audits[-1]})
            continue
        if daily["isST"] != "0" or daily["tradestatus"] != "1" or abs(float(daily["preclose"]) - histories[code][-1]["close"]) > .011:
            gaps.append({"code": code, "reason": "当前已知证券状态或价格基准不符"})
            continue
        prefix[code] = [r for r in cur if r["day"][11:] <= "14:55:00"]
        previous[code] = [r for r in prev if r["day"][11:] <= "14:55:00"]
        save(visible / (code.replace(".", "") + ".json"), prev + prefix[code])
    save(ROOT / "source-audit.json", {"audits": audits, "gaps": gaps})
    if gaps:
        raise ValueError("必要行情存在缺口，保留原文，不按结果删除股票")
    facts_path = ROOT / "production.json"
    subprocess.run([str(AUDITOR), str(visible), DAY + "T14:56:00+08:00", str(facts_path), "5"], check=True, capture_output=True)
    facts = {r["symbol"][:2] + "." + r["symbol"][2:]: r["evidence"]["current"] for r in load(facts_path)["records"]}
    features = []
    for code in codes:
        atr = next(s for s in rules[code]["signals"] if s["id"] == "three_session_rise")["facts"]["prior_atr14"]
        values = feature_values(histories[code], prefix[code], previous[code], today[code]["preclose"], atr, facts[code], "2026-11-10")
        price = float(prefix[code][-1]["close"])
        visible_bar = {"close": price, "change": price - float(today[code]["preclose"]),
                       "volume": float(prefix[code][-1]["volume"]), "amount": float(prefix[code][-1]["amount"])}
        features.append({"code": code, "features": values, "ready": tradable(visible_bar, code[3:], "buy", price)})
    liquid = {r["code"] for r in load(ROOT / "oversold/shortlists.json")[DAY]["shortlists"]["dayflush"]}
    market_context(features, liquid)
    save(ROOT / "features.json", features)
    env, _, np = original_fit(ROOT)
    model, risk, metadata = env["fit"](CONFIG, DAY)
    x = np.array([[r["features"][key] for key in learning.FEATURES] for r in features])
    predictions, probabilities = model.predict(x), risk.predict_proba(x)
    column = next((i for i, cls in enumerate(risk.classes_) if cls == 1), None)
    names = {s["code"]: s["code_name"] for s in load(ROOT / "protocol.json")["pool"]}
    ranked = []
    for i, row in enumerate(features):
        estimate = float(probabilities[i][column]) if column is not None else 0.0
        code = row["code"]
        ranked.append({**row, "name": names[code], "predicted_gross_quote_return": float(predictions[i]),
                       "estimated_exit_failure": estimate, "passes_model_gate": row["ready"] and float(predictions[i]) >= .006 and estimate <= .02,
                       "actual_close": float(today[code]["close"]), "preclose": float(today[code]["preclose"]),
                       "visible_1455": float(prefix[code][-1]["close"]), "vwap_1455": facts[code]["vwap"],
                       "day_high": float(today[code]["high"]), "day_low": float(today[code]["low"]),
                       "volume": float(today[code]["volume"]), "amount": float(today[code]["amount"])})
    ranked.sort(key=lambda r: (-r["predicted_gross_quote_return"], -r["features"]["log_amount20"], r["code"]))
    admitted = [r for r in ranked if r["passes_model_gate"]]
    pick = admitted[0] if admitted else ranked[0]
    result = {"recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(), "status": "postclose_prediction_not_1500_forward_trade",
              "date": DAY, "target_time": "2026-11-10 09:40:00+08:00", "selected": pick, "ranked": ranked,
              "qualified_candidates": len(admitted), "training": metadata, "features_sha256": digest(ROOT / "features.json"),
              "model_sha256": digest(ROOT / "models" / DAY / "d3-l40-w120.joblib"),
              "script_sha256": digest(Path(__file__)), "real_orders": 0, "paper_orders": 0,
              "warning": "已收盘后形成，只能作为事后观察预测；没有今日15:00事前订单，不计为该策略可执行前向业绩。模型分值不是实际收益或胜率保证；未过门槛时仅列观察对象。"}
    save(ROOT / "prediction.json", result)
    print({"status": result["status"], "qualified_candidates": len(admitted), "training": metadata, "selected": pick}, flush=True)


if __name__ == "__main__":
    main()
