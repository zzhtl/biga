"""回收自助选股的真实09:40结果，追加训练样本及独立前向代理账本。"""
import datetime as dt
import concurrent.futures
import importlib.util
import json
import math
import os
import urllib.request

from paired_backtest import PROJECT, load, save, digest
import volume_price_learning as learning
import pit_overnight_research as data_engine
from volume_price_select import STATE, ZONE, now, capture, daily_batch, query_rows


def exit_prices(destination, codes, exit_day):
    """退出价格统一取腾讯m5；新浪原始量额仅用于同区间成交活跃性检查。"""
    destination.mkdir()
    def one(code):
        symbol = code.replace(".", "")
        url = "https://ifzq.gtimg.cn/appstock/app/kline/mkline?param=" + symbol + ",m5," + exit_day.replace("-", "") + "1501,320"
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read()
        path = destination / (symbol + ".json")
        path.write_bytes(raw)
        payload = json.loads(raw)
        if payload.get("code") != 0:
            raise ValueError("腾讯分钟查询失败：" + code)
        rows = payload.get("data", {}).get(symbol, {}).get("m5", [])
        prefix = exit_day.replace("-", "")
        matched = [r for r in rows if r[0].startswith(prefix) and r[0][-4:] <= "0940"]
        if [r[0][-4:] for r in matched] != ["0935", "0940"]:
            raise ValueError("腾讯目标09:40覆盖不足，保留待核对：" + code)
        values = {}
        for row in matched:
            prices = {"open": float(row[1]), "close": float(row[2]), "high": float(row[3]), "low": float(row[4])}
            if not all(math.isfinite(v) and v > 0 for v in prices.values()) or prices["low"] > min(prices["open"], prices["close"]) or prices["high"] < max(prices["open"], prices["close"]):
                raise ValueError("腾讯价格无效：" + code)
            values[exit_day + " " + row[0][-4:-2] + ":" + row[0][-2:] + ":00"] = prices
        save(destination / (symbol + ".metadata.json"), {"url": url, "received_at": now().isoformat(), "sha256": digest(path), "target_date": exit_day})
        return code, values
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(one, sorted(codes)))


def collect(folder, prepared, bundle):
    completed = folder / "outcomes"
    if completed.exists():
        return completed
    day, exit_day = prepared["day"], prepared["next"]
    if now() < dt.datetime.fromisoformat(exit_day + "T09:40:30").replace(tzinfo=ZONE):
        return None
    attempt = folder / ("outcomes-at-" + now().strftime("%Y%m%d-%H%M%S-%f"))
    attempt.mkdir()
    record = capture(attempt, prepared)
    prices = exit_prices(attempt / "exit-price-source", prepared["candidates"], exit_day)
    save(attempt / "source-policy.json", {"version": "selector-price-sources-v2", "entry_price": "BaoStock不复权日线收盘",
         "exit_prices": "腾讯m5的09:35/09:40真实OHLC，固定主源，失败时不择取其他价格",
         "exit_volume_amount": "新浪同一标注区间原始量额，仅用于有无成交检查，不据此计算混合源VWAP或重建成交额",
         "reason": "真实历史复核发现新浪09:40与原回测价格存在差异；独立腾讯价格核对后统一固定退出主源，新旧记录分开保留"})
    bs = data_engine.bs_session()
    try:
        entry_raw = daily_batch(bs, day)
        entries = {r[1]: dict(zip(entry_raw["fields"], r)) for r in entry_raw["rows"]}
        exits = {}
        if exit_day < now().date().isoformat():
            exit_raw = daily_batch(bs, exit_day)
            exits = {r[1]: dict(zip(exit_raw["fields"], r)) for r in exit_raw["rows"]}
        plan = load(folder / "daily-selection/protocol.json")
        features = load(folder / "features.json")
        codes = {r["code"] for r in features}
        plan["pool"] = [r for r in plan["pool"] if r["code"] in codes]
        save(attempt / "protocol.json", plan)
        save(attempt / "features.json", features)
        save(attempt / "minute-requests.json", {c: [day, exit_day] for c in codes})
        supplemental = {"data": {}, "open_metadata": {}}
        for code in sorted(codes):
            if code not in entries:
                raise ValueError("入场日线缺失：" + code)
            quote = record["quotes"][code]
            if code in exits:
                reference = exits[code]
            elif quote["quoted_at"][:10] == exit_day:
                reference = {"preclose": quote["preclose"], "isST": quote["isST"]}
                supplemental["open_metadata"][code] = {exit_day: reference}
            else:
                raise ValueError("退出日参考前收缺失，不能用其他日期回填：" + code)
            raw = load(folder / "daily-selection/daily" / (code + ".json"))
            for value in [entries[code]] + ([exits[code]] if code in exits else []):
                if any(r[0] == value["date"] for r in raw["rows"]):
                    raise ValueError("结算日线与决策历史重叠")
                raw["rows"].append([value[name] for name in raw["fields"]])
            save(attempt / "daily" / (code + ".json"), raw)
            minutes = load(attempt / "snapshot" / (code.replace(".", "") + ".json"))
            visible = [{**r, **prices[code].get(r["day"], {})} for r in minutes
                       if r["day"][:10] == day or r["day"][:10] == exit_day and r["day"][11:] <= "09:40:00"]
            if not any(r["day"] == day + " 15:00:00" for r in visible) or not any(r["day"] == exit_day + " 09:40:00" for r in visible):
                raise ValueError("缺少真实15:00或09:40分钟，不补造成交：" + code)
            rows = [[r["day"][:10], r["day"].replace("-", "").replace(" ", "").replace(":", "") + "000", code,
                     *[str(r[key]) for key in ["open", "high", "low", "close", "volume", "amount"]], "3"] for r in visible]
            save(attempt / "minutes" / (code + ".json"), {"fields": data_engine.MINUTE_FIELDS.split(","), "rows": rows,
                 "error_code": "0", "error_msg": "success", "provider": "Sina normalized to verified minute schema",
                 "source_sha256": digest(attempt / "snapshot" / (code.replace(".", "") + ".raw")),
                 "exit_price_source_sha256": digest(attempt / "exit-price-source" / (code.replace(".", "") + ".json")),
                 "source_policy_sha256": digest(attempt / "source-policy.json")})
            if abs(float(reference["preclose"]) - float(entries[code]["close"])) > .011:
                action, source = query_rows(bs, "query_dividend_data", {"code": code, "year": exit_day[:4], "yearType": "operate"})
                action["source_file"] = str(source.relative_to(PROJECT))
                save(attempt / "corporate-actions" / (code + ".json"), action)
        (attempt / "corporate-actions").mkdir(exist_ok=True)
        save(attempt / "minute-supplement.json", supplemental)
    finally:
        bs.logout()
    learning.ROOT = attempt
    learning.OV = bundle / ".data/oversold-overnight-20261109-v1"
    learning.make_labels()
    labels = load(attempt / "labels.json")
    save(attempt / "nominal-labels.json", labels)
    received = now()
    for label in labels:
        label["nominal_quote_time"] = label["known_at"]
        label["known_at"] = received.strftime("%Y-%m-%d %H:%M:%S")
        label["first_observed_at"] = received.isoformat()
    save(attempt / "labels.json", labels)
    save(attempt / "completed.json", {"at": received.isoformat(), "labels": len(labels), "labels_sha256": digest(attempt / "labels.json"),
                                       "feature_sha256": digest(folder / "features.json"), "original_label_engine": digest(learning.OV / "settlement-engine-close.py")})
    completed.symlink_to(os.path.relpath(attempt, completed.parent), target_is_directory=True)
    return completed


def update_account(folder, outcome, config, bundle):
    decision = load(folder / "decision.json")
    if decision["evidence_mode"] != "forward_paper_decision" or decision["order"] is None:
        return {"status": "observation_or_cash_no_trade", "date": decision["date"]}
    path = STATE / "account.json"
    book = load(path)
    identity = digest(folder / "decision.json")
    if any(r["decision_sha256"] == identity for r in book.get("processed", [])):
        return {"status": "already_reviewed", "date": decision["date"]}
    if not book.get("pending") or book["pending"]["decision_sha256"] != identity:
        raise ValueError("待处理账户与冻结决定不一致")
    attempt = folder / ("account-replay-" + now().strftime("%Y%m%d-%H%M%S-%f"))
    attempt.mkdir()
    plan = load(outcome / "protocol.json")
    plan["capital"] = book["pending"]["cash_before"]
    save(attempt / "protocol.json", plan)
    for name in ["daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions"]:
        (attempt / name).symlink_to(os.path.relpath(outcome / name, attempt), target_is_directory=(outcome / name).is_dir())
    engine_path = bundle / config["rule"]["binding"]["engine"]
    spec = importlib.util.spec_from_file_location("forward_account_original_engine", engine_path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.ROOT = attempt
    day = decision["date"]
    orders = {day: {"risk": decision["candidate"]["order"]}}
    result = engine.simulate("risk_plain", [day], orders, engine.daily_data(), engine.minute_data())
    event = result["events"][0]
    if event.get("shares_prespecified") != decision["order"]["quantity"] or event.get("limit_price") != decision["order"]["limit_price"]:
        raise ValueError("真实结算入口的事前数量/限价与冻结决定不一致")
    save(attempt / "result.json", result)
    book["cash"] = result["ending_cash"]
    book["position"] = result["unresolved_position"]
    book.setdefault("receivables", []).extend(result["dividend_receivables"])
    book.setdefault("processed", []).append({"date": day, "decision_sha256": identity, "result": str((attempt / "result.json").relative_to(PROJECT)), "valid": result["valid"]})
    if result["valid"]:
        book["pending"] = None
        for trade in result["trades"]:
            book["trades"].append(trade)
            book["loss_streak"] = book.get("loss_streak", 0) + 1 if trade["net_pnl"] < 0 else 0
            if book["loss_streak"] == 3:
                start = plan["calendar"].index(trade["exit_date"])
                if start + 5 >= len(plan["calendar"]):
                    raise ValueError("日历不足以确定冷静期恢复日")
                book["resume_date"] = plan["calendar"][start + 5]
                book["loss_streak"] = 0
    book["updated_at"] = now().isoformat()
    save(path, book)
    return {"date": day, "valid": result["valid"], "status": event["status"], "net_pnl": result["net_pnl"], "cash": book["cash"]}


def review(config, bundle):
    reports = []
    for path in sorted((STATE / "days").glob("*/decision.json")):
        folder = path.parent
        prepared = load(folder / "prepared.json")
        if now() < dt.datetime.fromisoformat(prepared["next"] + "T09:40:30").replace(tzinfo=ZONE):
            reports.append({"date": prepared["day"], "status": "waiting_for_actual_next_0940"})
            continue
        outcome = collect(folder, prepared, bundle)
        reports.append(update_account(folder, outcome, config, bundle))
    save(STATE / "review-latest.json", {"at": now().isoformat(), "results": reports, "real_orders": 0})
    return reports
