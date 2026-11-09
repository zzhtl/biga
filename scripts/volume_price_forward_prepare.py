"""固定候选的前向准备：复用真实日线筛选与冻结训练函数，不生成或倒补委托。"""
import argparse
import ast
import collections
import datetime as dt
from pathlib import Path
import sys

import pit_overnight_research as daily_engine
import oversold_overnight_research as oversold_engine
import volume_price_learning as learning
from paired_backtest import PROJECT, load, save, digest

SOURCE = PROJECT / ".data/volume-price-learning-20261109-v4"
BASE = PROJECT / ".data/pit-overnight-20261109-v1"
ROOT = PROJECT / ".data/volume-price-forward-preparation-20261110"
DAY = "2026-11-10"
PRIOR = "2026-11-09"
CONFIG = {"depth": 3, "leaf": 40, "window": 120}


def prepare_daily():
    target = ROOT / "daily-selection"
    if target.exists():
        raise ValueError("已有准备目录；须核对既有结果，不能覆盖冻结输入")
    raw_path = ROOT / "daily-20261109-092811.api.json"
    calendar_path = ROOT / "calendar-092811.api.json"
    raw, calendar_raw, plan = load(raw_path), load(calendar_path), load(BASE / "protocol.json")
    if raw["error_code"] != "0" or calendar_raw["error_code"] != "0":
        raise ValueError("源查询失败")
    rows = [dict(zip(raw["fields"], row)) for row in raw["rows"]]
    if not rows or {r["date"] for r in rows} != {PRIOR} or len({r["code"] for r in rows}) != len(rows):
        raise ValueError("新日线日期、覆盖或唯一性不符")
    current = {r["code"]: r for r in rows}
    calendar = sorted(set(plan["calendar"]) | {r[0] for r in calendar_raw["rows"] if r[1] == "1"})
    if calendar[calendar.index(DAY) - 1] != PRIOR or calendar[calendar.index(DAY) + 1] != "2026-11-11":
        raise ValueError("交易日顺序不符")
    basic = load(BASE / "stock-basic.json")
    basics = {r[0]: dict(zip(basic["fields"], r)) for r in basic["rows"]}
    missing = [s["code"] for s in plan["pool"] if s["code"] not in current]
    if any(not basics[c].get("outDate") or basics[c]["outDate"] > PRIOR for c in missing):
        raise ValueError("仍有存续证券缺日线，不能当作空仓或静默删股")
    plan.update(version="forward-daily-preparation-v1", buy_dates=[DAY], calendar=calendar,
                frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(), daily_end=PRIOR,
                purpose="盘后准备次日池；没有次日分时、没有前向选股决定或成交",
                new_source_sha256=digest(raw_path), calendar_source_sha256=digest(calendar_path))
    save(target / "protocol.json", plan)
    (target / "stock-basic.json").symlink_to(BASE / "stock-basic.json")
    for stock in plan["pool"]:
        code = stock["code"]
        old_path = BASE / "daily" / (code + ".json")
        old = load(old_path)
        if code in current:
            row = current[code]
            if row["adjustflag"] != "3" or any(r[0] >= PRIOR for r in old["rows"]):
                raise ValueError("复权口径或追加顺序不符")
            old["rows"] = old["rows"] + [[row[field] for field in old["fields"]]]
        old["sources"] = [{"path": str(old_path.relative_to(PROJECT)), "sha256": digest(old_path)},
                          {"path": str(raw_path.relative_to(PROJECT)), "sha256": digest(raw_path)}]
        save(target / "daily" / (code + ".json"), old)
    # 直接走原实际生产筛选入口；历史研究目录保持不变。
    daily_engine.ROOT = target
    daily_engine.prepare_daily()
    over = ROOT / "prior-shortlists"
    save(over / "protocol.json", plan)
    oversold_engine.BASE, oversold_engine.ROOT = target, over
    oversold_engine.prepare()
    daily = load(target / "daily-decisions.json")[DAY]
    shortlists = load(over / "shortlists.json")[DAY]
    codes = {r["code"] for r in daily["candidates"].values() if r}
    codes.update(r["code"] for group in shortlists["shortlists"].values() for r in group)
    result = {"created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "date": DAY,
              "daily_as_of": PRIOR, "status": "candidate_pool_ready_no_intraday_decision",
              "pool_count": len(plan["pool"]), "new_daily_covered": len(plan["pool"]) - len(missing),
              "known_delisted_without_new_row": missing, "candidates": sorted(codes),
              "liquid_context": [r["code"] for r in shortlists["shortlists"]["dayflush"]],
              "data_gaps": daily["data_gaps"], "decision_sha256": digest(target / "daily-decisions.json"),
              "shortlists_sha256": digest(over / "shortlists.json"), "real_orders": 0, "paper_orders": 0}
    save(ROOT / "universe-freeze.json", result)
    print({k: result[k] for k in ["status", "pool_count", "new_daily_covered", "data_gaps"]}, flush=True)
    print({"candidate_count": len(codes)}, flush=True)


def original_fit(destination):
    """仅抽取冻结实际入口中的原 fit 函数；算法正文和行号不改写。"""
    sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
    import joblib
    import numpy as np
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
    frozen = load(SOURCE / "freeze.json")
    engine_path = SOURCE / "learning-engine.py"
    if digest(engine_path) != frozen["script_sha256"]:
        raise ValueError("冻结训练入口指纹已变化")
    for name in ["features", "labels", "protocol"]:
        if digest(SOURCE / (name + ".json")) != frozen[name + "_sha256"]:
            raise ValueError("冻结训练输入已变化：" + name)
    features, plan = load(SOURCE / "features.json"), load(SOURCE / "protocol.json")
    label_map = {(r["date"], r["code"]): r for r in load(SOURCE / "labels.json")}
    labels = [label_map[(r["date"], r["code"])] for r in features]
    x = np.array([[r["features"][key] for key in learning.FEATURES] for r in features])
    environment = {"ROOT": destination, "base": learning, "features": features, "labels": labels,
                   "plan": plan, "X": x, "np": np, "joblib": joblib, "collections": collections,
                   "DecisionTreeRegressor": DecisionTreeRegressor, "DecisionTreeClassifier": DecisionTreeClassifier,
                   "export_text": export_text, "fit_cache": {}, "fits": []}
    parsed = ast.parse(engine_path.read_text(), filename=str(engine_path))
    run = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    fit = next(n for n in run.body if isinstance(n, ast.FunctionDef) and n.name == "fit")
    exec(compile(ast.Module(body=[fit], type_ignores=[]), str(engine_path), "exec"), environment)
    return environment, joblib, np


def verify():
    destination = ROOT / "historical-training-replay"
    if (destination / "verification.json").exists():
        raise ValueError("复核结果已存在，不覆盖")
    env, joblib, np = original_fit(destination)
    checked, predictions = 0, 0
    for path in sorted((SOURCE / "models").glob("*/d3-l40-w120.joblib")):
        day = path.parent.name
        old = joblib.load(path)
        model, risk, metadata = env["fit"](CONFIG, day)
        if metadata != old["metadata"]:
            raise ValueError("训练元数据与真实历史入口不一致：" + day)
        indices = [i for i, row in enumerate(env["features"]) if row["date"] == day]
        values = env["X"][indices]
        if not np.array_equal(model.predict(values), old["model"].predict(values)):
            raise ValueError("历史收益预测不一致：" + day)
        if not np.array_equal(risk.classes_, old["risk"].classes_) or not np.array_equal(risk.predict_proba(values), old["risk"].predict_proba(values)):
            raise ValueError("历史风险预测不一致：" + day)
        if metadata["max_label_time"][:10] >= day:
            raise ValueError("未来标签进入拟合")
        checked += 1
        predictions += len(indices)
    if not checked:
        raise ValueError("没有实际历史模型可复核")
    result = {"status": "passed", "checked_real_fit_dates": checked, "checked_stock_day_predictions": predictions,
              "original_engine_sha256": digest(SOURCE / "learning-engine.py"),
              "scope": "原真实历史行情和冻结实际训练函数，全部已有该参数模型逐值复核；不表示明日行情接入及下单流程已验证",
              "at": dt.datetime.now(dt.timezone.utc).isoformat(), "script_sha256": digest(Path(__file__))}
    save(destination / "verification.json", result)
    print(result, flush=True)


def train():
    if (ROOT / "training-freeze.json").exists():
        raise ValueError("前向训练结果已冻结，不覆盖")
    verified = load(ROOT / "historical-training-replay/verification.json")
    if verified["status"] != "passed" or verified["script_sha256"] != digest(Path(__file__)):
        raise ValueError("当前入口尚未完成真实历史复核")
    env, _, _ = original_fit(ROOT)
    _, _, metadata = env["fit"](CONFIG, DAY)
    known = dt.datetime.fromisoformat(metadata["max_label_time"]).replace(tzinfo=dt.timezone(dt.timedelta(hours=8)))
    if known > dt.datetime.now(dt.timezone.utc):
        raise ValueError("当前实际时间还未到训练标签公开时点")
    path = ROOT / "models" / DAY / "d3-l40-w120.joblib"
    result = {"created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "target_buy_date": DAY,
              "status": "model_ready_waiting_for_target_day_intraday_data", "metadata": metadata,
              "model_sha256": digest(path), "engine_sha256": digest(SOURCE / "learning-engine.py"),
              "features_sha256": digest(SOURCE / "features.json"), "labels_sha256": digest(SOURCE / "labels.json"),
              "historical_verification_sha256": digest(ROOT / "historical-training-replay/verification.json"),
              "parameters": CONFIG, "candidate_rule_sha256": digest(PROJECT / "resources/strategies/volume_price_learning_candidate.v1.json"),
              "paper_orders": 0, "real_orders": 0,
              "pending": ["次日真实14:55量价快照及实际接收时刻", "14:56前固定选择、限价和股数", "随后15:00成交条件与次日09:40退出核对"],
              "no_backfill": "没有2026-11-09事前决定，不把事后生成结果计入前向业绩"}
    save(ROOT / "training-freeze.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare_daily", "verify", "train"])
    globals()[parser.parse_args().action]()
