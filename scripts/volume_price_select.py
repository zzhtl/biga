"""AI自助量价选股：自行取数、按交易日更新模型，输出候选或空仓。"""
import argparse
import collections
import concurrent.futures
import datetime as dt
from decimal import Decimal, ROUND_HALF_UP
import gzip
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import urllib.request
from zoneinfo import ZoneInfo

from paired_backtest import PROJECT, AUDITOR, load, save, digest, parse_source, timeline
from screening_backtest import tradable, fee
import pit_overnight_research as daily_engine
import oversold_overnight_research as oversold_engine
import volume_price_learning as learning
import volume_price_forward_prepare as trainer
from volume_price_postclose_predict import feature_values, market_context

ZONE = ZoneInfo("Asia/Shanghai")
STATE = PROJECT / ".data/volume-price-selector-v1"
LIBRARY = PROJECT / "resources/strategies/profitable_overnight_library.v1.json"


def now():
    return dt.datetime.now(ZONE)


def initialize():
    library = load(LIBRARY)
    rule = next(r for r in library["rules"] if r["id"] == "vp-main-v1")
    path = STATE / "config.json"
    if path.exists():
        config = load(path)
        if config["library_sha256"] != digest(LIBRARY):
            raise ValueError("规则库版本改变，必须另建运行版本，不能覆盖已有账户")
    else:
        config = {"version": "volume-price-selector-v1", "created_at": now().isoformat(),
                  "library_sha256": digest(LIBRARY), "rule": rule, "bundle": library["bundle"],
                  "scope": "数据自动获取及研究建议；成交为报价代理，不发证券委托", "capital": 50000,
                  "review_policy": "新增真实结果进入下一次允许的训练窗口；算法变更另立版本，收益不佳不能直接覆盖旧版"}
        save(path, config)
    bundle = PROJECT / config["bundle"]
    trainer.SOURCE = bundle / rule["binding"]["orders_root"]
    paths = [Path(__file__), PROJECT / "scripts/volume_price_review.py", PROJECT / "scripts/volume_price_postclose_predict.py",
             PROJECT / "scripts/volume_price_forward_prepare.py", PROJECT / "scripts/screening_backtest.py", AUDITOR]
    implementation = {str(p.relative_to(PROJECT)): digest(p) for p in paths}
    key = hashlib.sha256(json.dumps(implementation, sort_keys=True).encode()).hexdigest()
    archive = STATE / "implementations" / key
    if not archive.exists():
        for p in paths:
            if p.suffix == ".py":
                target = archive / p.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(p.read_bytes())
        save(archive / "manifest.json", {"at": now().isoformat(), "hashes": implementation})
    config["implementation_sha256"] = key
    return config, bundle


def query_rows(bs, kind, params):
    at = now()
    path = STATE / "api" / kind / (at.strftime("%Y%m%d-%H%M%S-%f") + ".json")
    rs = getattr(bs, kind)(**params)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    raw = {"provider": "BaoStock", "queried_at": at.isoformat(), "received_at": now().isoformat(),
           "query": params, "fields": rs.fields, "rows": rows, "error_code": rs.error_code, "error_msg": rs.error_msg}
    save(path, raw)
    if rs.error_code != "0":
        raise ValueError(rs.error_msg)
    return raw, path


def calendar_for(bs, bundle, day):
    base = load(bundle / ".data/pit-overnight-20261109-v1/protocol.json")["calendar"]
    raw, path = query_rows(bs, "query_trade_dates", {"start_date": min(day, base[-1]),
                           "end_date": (dt.date.fromisoformat(day) + dt.timedelta(days=20)).isoformat()})
    dates = sorted(set(base) | {r[0] for r in raw["rows"] if r[1] == "1"})
    if not any(d > day for d in dates):
        raise ValueError("交易日历缺少后续交易日")
    return dates, path


def daily_batch(bs, day):
    cached = STATE / "daily-cache" / (day + ".json")
    if cached.exists():
        raw = load(cached)
        if raw["date"] != day or digest(PROJECT / raw["source"]) != raw["sha256"]:
            raise ValueError("日线缓存原文改变")
        return load(PROJECT / raw["source"])
    raw, source = query_rows(bs, "query_daily_history_k_AStock", {"date": day})
    if not raw["rows"] or {r[0] for r in raw["rows"]} != {day}:
        raise ValueError(f"{day}完整日线尚未返回；不填零、不沿用旧日线")
    save(cached, {"date": day, "source": str(source.relative_to(PROJECT)), "sha256": digest(source)})
    return raw


def prepare(day, config, bundle):
    folder = STATE / "days" / day
    if (folder / "prepared.json").exists():
        prepared = load(folder / "prepared.json")
        for relative, expected in prepared["hashes"].items():
            if digest(folder / relative) != expected:
                raise ValueError("已冻结的日线准备发生改变：" + relative)
        return folder, prepared
    bs = daily_engine.bs_session()
    try:
        calendar, calendar_source = calendar_for(bs, bundle, day)
        if day not in calendar:
            raise ValueError("目标不是市场交易日")
        prior = calendar[calendar.index(day) - 1]
        if now() < dt.datetime.fromisoformat(prior + "T15:00:00").replace(tzinfo=ZONE):
            raise ValueError("前一交易日尚未收盘")
        base = bundle / ".data/pit-overnight-20261109-v1"
        plan = load(base / "protocol.json")
        basic, basic_path = query_rows(bs, "query_stock_basic", {})
        basics = {r[0]: dict(zip(basic["fields"], r)) for r in basic["rows"]}
        additions = {}
        for date in calendar:
            if plan["daily_end"] < date <= prior:
                raw = daily_batch(bs, date)
                additions[date] = {r[1]: dict(zip(raw["fields"], r)) for r in raw["rows"]}
        target = folder / "daily-selection"
        if (target / "protocol.json").exists():
            raise ValueError("存在未完成准备，须核对失败记录后另存尝试，不能覆盖")
        plan.update(version="volume-price-selector-day-v1", buy_dates=[day], calendar=calendar,
                    daily_end=prior, created_at=now().isoformat(), visible_through="14:55:00", decision_at="14:56:00")
        save(target / "protocol.json", plan)
        save(target / "stock-basic.json", basic)
        for stock in plan["pool"]:
            code = stock["code"]
            raw = load(base / "daily" / (code + ".json"))
            for date, values in additions.items():
                if code not in values:
                    out = basics.get(code, {}).get("outDate")
                    if not out or out > date:
                        raise ValueError(f"存续证券日线缺失：{code} {date}")
                    continue
                raw["rows"].append([values[code][name] for name in raw["fields"]])
            save(target / "daily" / (code + ".json"), raw)
    finally:
        bs.logout()
    daily_engine.ROOT = target
    daily_engine.prepare_daily()
    over = folder / "oversold"
    save(over / "protocol.json", plan)
    oversold_engine.BASE, oversold_engine.ROOT = target, over
    oversold_engine.prepare()
    decision = load(target / "daily-decisions.json")[day]
    shortlists = load(over / "shortlists.json")[day]
    if decision["data_gaps"]:
        raise ValueError("必要日线存在缺口，不能静默减少股票池")
    codes = {r["code"] for r in decision["candidates"].values() if r}
    codes.update(r["code"] for group in shortlists["shortlists"].values() for r in group)
    prepared = {"day": day, "prior": prior, "next": calendar[calendar.index(day) + 1], "candidates": sorted(codes),
                "liquid_context": [r["code"] for r in shortlists["shortlists"]["dayflush"]],
                "created_at": now().isoformat(), "calendar_source": str(calendar_source.relative_to(PROJECT)),
                "basic_source": str(basic_path.relative_to(PROJECT)), "hashes": {p: digest(folder / p) for p in
                    ["daily-selection/protocol.json", "daily-selection/daily-decisions.json", "oversold/shortlists.json"]}}
    save(folder / "prepared.json", prepared)
    return folder, prepared


def fit_model(folder, prepared, config):
    path = folder / "model-freeze.json"
    if path.exists():
        frozen = load(path)
        if digest(folder / frozen["model_path"]) != frozen["model_sha256"]:
            raise ValueError("日模型被改写")
        sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
        import joblib
        return joblib.load(folder / frozen["model_path"]), frozen
    env, joblib, np = trainer.original_fit(folder)
    keys = {(r["date"], r["code"]) for r in env["features"]}
    # 后续真实样本按实际首次取得标签的日期接入；当日早盘标签仍遵守原版保守排除。
    for label_path in sorted((STATE / "days").glob("*/outcomes/labels.json")):
        feature_path = label_path.parent.parent / "features.json"
        feature_map = {(r["date"], r["code"]): r for r in load(feature_path)}
        for label in load(label_path):
            key = label["date"], label["code"]
            if key in keys or key not in feature_map:
                raise ValueError("滚动训练样本重复或缺少事前特征")
            env["features"].append(feature_map[key])
            env["labels"].append(label)
            keys.add(key)
    calendar = load(folder / "daily-selection/protocol.json")["calendar"]
    env["plan"]["calendar"] = calendar
    env["plan"]["buy_dates"] = [d for d in calendar if "2026-01-05" <= d <= prepared["day"]]
    env["X"] = np.array([[r["features"][name] for name in learning.FEATURES] for r in env["features"]])
    parameters = config["rule"]["parameters"]
    fitted = env["fit"](parameters, prepared["day"])
    if fitted is None:
        raise ValueError("滚动窗口中完整训练样本不足，停止生成买入建议")
    model, risk, metadata = fitted
    if dt.datetime.fromisoformat(metadata["max_label_time"]).replace(tzinfo=ZONE) > now():
        raise ValueError("训练标签晚于真实当前时刻")
    relative = f'models/{prepared["day"]}/d{parameters["depth"]}-l{parameters["leaf"]}-w{parameters["window"]}.joblib'
    frozen = {"created_at": now().isoformat(), "model_path": relative, "model_sha256": digest(folder / relative),
              "metadata": metadata, "rule_id": config["rule"]["id"], "training_feature_rows": len(env["features"])}
    save(path, frozen)
    return joblib.load(folder / relative), frozen


def capture(folder, prepared):
    destination = folder / "snapshot"
    if destination.exists():
        raise ValueError("本日已有行情捕获尝试；不自动重抽后挑选结果")
    destination.mkdir()
    started = now()

    def one(code):
        symbol = code.replace(".", "")
        url = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_data=/CN_MarketDataService.getKLineData?symbol=" + symbol + "&scale=5&ma=no&datalen=1970"
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"}), timeout=12).read()
        received = now()
        path = destination / (symbol + ".raw")
        path.write_bytes(raw)
        rows = parse_source(raw)
        save(path.with_suffix(".json"), rows)
        return {"code": code, "received_at": received.isoformat(), "raw_sha256": digest(path), "url": url}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        observations = list(pool.map(one, prepared["candidates"]))
    url = "https://qt.gtimg.cn/q=" + ",".join(c.replace(".", "") for c in prepared["candidates"])
    raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=12).read()
    received = now()
    path = destination / "quotes.raw"
    path.write_bytes(raw)
    quotes = {}
    for symbol, content in re.findall(r'v_((?:sh|sz)\d{6})="([^"]*)"', raw.decode("gb18030")):
        fields = content.split("~")
        code = symbol[:2] + "." + symbol[2:]
        if len(fields) <= 48 or fields[2] != symbol[2:]:
            raise ValueError("证券报价字段不符")
        quotes[code] = {"name": fields[1], "preclose": float(fields[4]), "upper_limit": float(fields[47]),
                        "quoted_at": dt.datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=ZONE).isoformat(),
                        "received_at": received.isoformat(), "isST": "1" if "ST" in fields[1].upper() or "退" in fields[1] else "0"}
    if set(quotes) != set(prepared["candidates"]):
        raise ValueError("参考报价证券覆盖不完整")
    record = {"started_at": started.isoformat(), "completed_at": now().isoformat(), "minutes": observations,
              "quotes_sha256": digest(path), "quotes_url": url, "quotes": quotes}
    save(destination / "manifest.json", record)
    return record


def build_features(folder, prepared, snapshot):
    day, prior = prepared["day"], prepared["prior"]
    original = folder / "daily-selection/daily-decisions" / day
    payload = json.loads(gzip.decompress((original / "visible-daily.json.gz").read_bytes()))
    stocks = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r for r in payload["stocks"]}
    rules = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["rules"] for r in load(original / "production-setups.json")["records"]}
    current, previous, exclusions = {}, {}, []
    for code in prepared["candidates"]:
        quote = snapshot["quotes"][code]
        if quote["quoted_at"][:10] != day:
            raise ValueError("参考报价日期不符，不能拿当前前收回填历史")
        if quote["isST"] != "0" or abs(quote["preclose"] - stocks[code]["bars"][-1]["close"]) > .011:
            exclusions.append({"code": code, "reason": "known_ST_or_basis_change"})
            continue
        raw = load(folder / "snapshot" / (code.replace(".", "") + ".json"))
        cur = [r for r in raw if r["day"][:10] == day and r["day"][11:] <= "14:55:00"]
        prev = [r for r in raw if r["day"][:10] == prior and r["day"][11:] <= "14:55:00"]
        expected = [t for t in timeline(5) if t <= "14:55:00"]
        if [r["day"][11:] for r in cur] != expected or [r["day"][11:] for r in prev] != expected:
            raise ValueError("必要分钟缺失，不缩小股票池后继续挑选")
        current[code], previous[code] = cur, prev
        save(folder / "visible" / (code.replace(".", "") + ".json"), [r for r in raw if r["day"][:10] == prior] + cur)
    save(folder / "known-exclusions.json", exclusions)
    facts_path = folder / "production.json"
    subprocess.run([str(AUDITOR), str(folder / "visible"), day + "T14:56:00+08:00", str(facts_path), "5"], check=True, capture_output=True)
    facts = {r["symbol"][:2] + "." + r["symbol"][2:]: r["evidence"]["current"] for r in load(facts_path)["records"]}
    rows = []
    for code, cur in current.items():
        quote = snapshot["quotes"][code]
        atr = next(s for s in rules[code]["signals"] if s["id"] == "three_session_rise")["facts"]["prior_atr14"]
        values = feature_values(stocks[code]["bars"], cur, previous[code], quote["preclose"], atr, facts[code], prepared["next"])
        price = float(cur[-1]["close"])
        bar = {"close": price, "change": price - quote["preclose"], "volume": float(cur[-1]["volume"]), "amount": float(cur[-1]["amount"])}
        order = {"date": day, "daily_as_of": prior, "visible_through": day + " 14:55:00", "decision_at": day + " 14:56:00",
                 "candidate": {**stocks[code]["stock"], "code": code}, "status": "ready" if tradable(bar, code[3:], "buy", price) else "visible_untradeable",
                 "visible_last": price, "vwap": facts[code]["vwap"], "limit_price": math.floor(price * 1.01 * 100 + 1e-8) / 100,
                 "gate_reclaim": price > facts[code]["vwap"] and values["tail30"] > 0}
        rows.append({"date": day, "code": code, "known_at": day + " 14:55:00", "features": values, "order": order})
    market_context(rows, set(prepared["liquid_context"]))
    save(folder / "features.json", rows)
    return rows


def select(folder, prepared, config, model, frozen):
    path = folder / "decision.json"
    if path.exists():
        return load(path)
    day = prepared["day"]
    cutoff = dt.datetime.fromisoformat(day + "T14:56:00").replace(tzinfo=ZONE)
    start = cutoff - dt.timedelta(seconds=30)
    if now() < start:
        return {"status": "prepared_waiting_for_1455_data", "date": day, "next_required_at": start.isoformat(), "candidate": None}
    observation = now() >= cutoff.replace(hour=15, minute=0)
    if not observation and now() >= cutoff:
        raise ValueError("错过14:56决策时点，不能补为收盘前选择")
    if now() >= dt.datetime.fromisoformat(prepared["next"] + "T09:40:00").replace(tzinfo=ZONE):
        raise ValueError("预测目标已经发生，禁止生成事后预测")
    snapshot = capture(folder, prepared)
    if not observation and dt.datetime.fromisoformat(snapshot["completed_at"]) > cutoff:
        raise ValueError("数据在决策截止后才收到，不能记成主动空仓或合格事前选择")
    rows = build_features(folder, prepared, snapshot)
    sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
    import numpy as np
    x = np.array([[r["features"][key] for key in learning.FEATURES] for r in rows])
    predictions, risks = model["model"].predict(x), model["risk"].predict_proba(x)
    risk_column = next((i for i, value in enumerate(model["risk"].classes_) if value == 1), None)
    ranked = [{**r, "predicted_gross_return": float(predictions[i]), "exit_risk_score": float(risks[i][risk_column]) if risk_column is not None else 0.0}
              for i, r in enumerate(rows) if r["order"]["status"] == "ready"]
    ranked.sort(key=lambda r: (-r["predicted_gross_return"], -r["features"]["log_amount20"], r["code"]))
    admitted = [r for r in ranked if r["predicted_gross_return"] >= config["rule"]["parameters"]["threshold"] and r["exit_risk_score"] <= .02]
    chosen = admitted[0] if admitted else None
    # 账户由已核对的实际前向代理账本更新；历史研究收益不充值到新账户。
    book_path = STATE / "account.json"
    book = load(book_path) if book_path.exists() else {"cash": config["capital"], "position": None, "trades": [], "pending": None}
    if not observation and not book.get("pending"):
        payable = [r for r in book.get("receivables", []) if r["pay_date"] < day]
        book["cash"] += sum(r["net_cash"] for r in payable)
        book["receivables"] = [r for r in book.get("receivables", []) if r["pay_date"] >= day]
        if payable:
            save(book_path, book)
    status = "candidate" if chosen else "cash_no_qualified_candidate"
    if book.get("position") or book.get("pending"):
        status, chosen = "unresolved_position_blocks_new_entry", None
    paused = book.get("resume_date") and day < book["resume_date"]
    if paused:
        status, chosen = "account_risk_pause", None
    order = None
    if chosen:
        budget_cap = chosen["order"]["limit_price"]
        upper = snapshot["quotes"][chosen["code"]]["upper_limit"]
        expected = float((Decimal(str(snapshot["quotes"][chosen["code"]]["preclose"])) * Decimal("1.1")).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
        if abs(upper - expected) > .000001:
            raise ValueError("当前涨跌幅限制不符合已验证主板口径")
        budget = min(book["cash"], config["rule"]["execution"]["max_position_budget"])
        quantity = math.floor(budget / budget_cap / 100) * 100
        while quantity > 0 and quantity * budget_cap + fee(quantity * budget_cap, "buy", config["rule"]["execution"]["fees"]) > budget:
            quantity -= 100
        if quantity <= 0:
            status, chosen = "insufficient_budget", None
        else:
            order = {"code": chosen["code"], "name": chosen["order"]["candidate"]["name"], "quantity": quantity,
                     "budget_cap": budget_cap, "limit_price": min(budget_cap, upper), "entry_at": day + "T15:00:00+08:00",
                     "exit_at": prepared["next"] + "T09:40:00+08:00"}
    created = now()
    if not observation and created > cutoff:
        raise ValueError("模型计算完成晚于截止时间，不能补成事前决定")
    result = {"created_at": created.isoformat(), "date": day, "target_time": prepared["next"] + "T09:40:00+08:00",
              "status": status, "evidence_mode": "postclose_observation" if observation else "forward_paper_decision",
              "candidate": chosen, "order": order, "ranked": ranked, "model": frozen,
              "features_sha256": digest(folder / "features.json"), "snapshot_sha256": digest(folder / "snapshot/manifest.json"),
              "rule_id": config["rule"]["id"], "real_orders": 0,
              "implementation_sha256": config["implementation_sha256"],
              "limitation": "历史研发正收益不保证未来有效；盘后观察没有15:00事前成交，模型分值不是实际胜率"}
    save(path, result)
    if not observation and order:
        book["pending"] = {"date": day, "decision_file": str(path.relative_to(PROJECT)), "decision_sha256": digest(path), "cash_before": book["cash"]}
        save(book_path, book)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="select", choices=["select", "prepare", "review", "status"])
    parser.add_argument("--date", help="由AI确定；省略时使用北京时间今天，非用户必填数据")
    args = parser.parse_args()
    STATE.mkdir(exist_ok=True)
    lock = (STATE / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config, bundle = initialize()
    if args.action == "status":
        outputs = sorted((STATE / "days").glob("*/decision.json"))
        print(json.dumps({"rule_id": config["rule"]["id"], "latest_decision": str(outputs[-1].relative_to(PROJECT)) if outputs else None,
                          "account": load(STATE / "account.json") if (STATE / "account.json").exists() else None}, ensure_ascii=False))
        return
    day = args.date or now().date().isoformat()
    try:
        from volume_price_review import review
        # 盘前准备阶段回收结果；短暂决策时窗不启动批量历史下载。
        live_window = now().date().isoformat() == day and "14:55:00" <= now().strftime("%H:%M:%S") < "15:00:00"
        reviewed = [] if args.action == "select" and live_window else review(config, bundle)
        if args.action == "review":
            print(json.dumps({"status": "reviewed", "results": reviewed}, ensure_ascii=False), flush=True)
            return
        folder, prepared = prepare(day, config, bundle)
        model, frozen = fit_model(folder, prepared, config)
        result = select(folder, prepared, config, model, frozen) if args.action == "select" else {"status": "prepared", "date": day, "candidates": len(prepared["candidates"]), "model": frozen}
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except Exception as error:
        failure = {"at": now().isoformat(), "date": day, "status": "data_or_execution_failure_not_cash", "error": str(error)}
        save(STATE / "failures" / (now().strftime("%Y%m%d-%H%M%S-%f") + ".json"), failure)
        print(json.dumps(failure, ensure_ascii=False), flush=True)
        raise


if __name__ == "__main__":
    main()
