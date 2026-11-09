"""超跌隔夜研究：复用真实历史截断输入、生产量价与固定隔夜结算。"""
import argparse
import collections
import datetime as dt
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import urllib.request

import pit_overnight_research as engine
from paired_backtest import PROJECT, RUNNER, AUDITOR, load, save, digest, parse_source, timeline
from screening_backtest import tradable

BASE = PROJECT / ".data/pit-overnight-20261109-v1"
ROOT = PROJECT / ".data/oversold-overnight-20261109-v1"
FAMILIES = ["ret5", "drawdown20", "bias20", "dayflush"]
GATES = ["raw", "reclaim", "stable"]
LABELS = {"ret5": "5日超跌", "drawdown20": "20日高位回撤", "bias20": "均线负乖离", "dayflush": "当日急跌"}
GATE_LABELS = {"raw": "直接买入对照", "reclaim": "均价修复", "stable": "低点抬高确认"}


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("本轮已冻结，不能覆盖规则")
    plan = load(BASE / "protocol.json")
    plan.update(version="oversold-overnight-v1", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                base_protocol_sha256=digest(BASE / "protocol.json"),
                variants=[{"id": f + "_" + g + "_plain", "family": f + "_" + g, "gate": "plain"} for f in FAMILIES for g in GATES],
                oversold_definitions={
                    "ret5": "前一完整日收盘相对5个交易日前收盘跌幅>=8%，跌幅由深到浅，取前5只进入分时比较。",
                    "drawdown20": "前收相对最近20根完整日线最高价回撤>=15%，回撤由深到浅，取前5只。",
                    "bias20": "前收<=MA20-1.5*prior_atr14，按(前收-MA20)/ATR升序取前5只。",
                    "dayflush": "先按前20日均额取20只；14:40价格<当日开盘已知参考前收-1*prior_atr14，按当日跌幅/ATR升序排名。"},
                atr_definition="复用生产volume_price_setups中的prior_atr14：从当时已知完整日线中排除最近三根后计算，不重新拟合定义。",
                oversold_gates={"raw": "无额外止跌确认，仅检查14:40真实价格与成交状态。",
                                "reclaim": "14:40价格>当日VWAP且最近30分钟价格变化>0。",
                                "stable": "reclaim成立；14:10以后各已完成5分钟K线最低价的最小值，高于此前当日最低价至少一档；14:40价格-VWAP<=0.5*ATR，限制修复后追价。"},
                shortlist_policy="先用前日信息形成有限候选，再用当天截至14:40的全部候选分时确认并排序；选择唯一第一名。15:00未成交不递补。缺候选分时作为失败，不跳过缺数据挑另一只。",
                research_limits="本轮是用户提出超跌方向后的新研发版本，2026数据此前已见；不是独立前向验证。所有阈值为待检验假设，不代表最优阈值或上涨概率。保留上一轮全部证据，不修改应用或后台任务。")
    save(ROOT / "protocol.json", plan)
    for name in ["daily", "daily-decisions", "daily-decisions.json", "stock-basic.json", "calendar-check.json", "calendar.json"]:
        (ROOT / name).symlink_to(BASE / name, target_is_directory=(BASE / name).is_dir())
    shutil.copytree(BASE / "corporate-actions", ROOT / "corporate-actions")
    shutil.copy2(BASE / "settlement-addendum.json", ROOT / "settlement-addendum.json")
    save(ROOT / "freeze.json", {"protocol_sha256": digest(ROOT / "protocol.json"), "base_orders_sha256": digest(BASE / "orders.json"),
                               "base_settlement_inputs_sha256": digest(BASE / "settlement-input-hashes.json"),
                               "engine_sha256": digest(PROJECT / "scripts/pit_overnight_research.py"),
                               "base_verification_sha256": digest(BASE / "verification.json")})
    print({"frozen": True, "variants": 12, "buy_days": len(plan["buy_dates"]), "pool": len(plan["pool"])}, flush=True)


def prepare():
    plan = load(ROOT / "protocol.json")
    if (ROOT / "shortlists.json").exists():
        raise ValueError("候选已冻结，不重复生成")
    all_days, requests = {}, {}
    for day in plan["buy_dates"]:
        old = load(BASE / "daily-decisions" / day / "decision.json")
        raw = gzip.decompress((BASE / "daily-decisions" / day / "visible-daily.json.gz").read_bytes())
        if hashlib.sha256(raw).hexdigest() != old["visible_sha256"]:
            raise ValueError("已冻结历史输入改变")
        snapshot = json.loads(raw)
        production = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["rules"]
                      for r in load(BASE / "daily-decisions" / day / "production-setups.json")["records"]}
        features = []
        for item in snapshot["stocks"]:
            stock, bars = item["stock"], item["bars"]
            if max(b["date"] for b in bars) != old["daily_as_of"] or old["daily_as_of"] >= day:
                raise ValueError("后续日线进入候选")
            code = stock["exchange"] + "." + stock["symbol"]
            signals = {s["id"]: s for s in production[code]["signals"]}
            atr = signals["three_session_rise"]["facts"].get("prior_atr14")
            if atr is None or atr <= 0:
                continue
            close = bars[-1]["close"]
            ma20 = statistics.mean(b["close"] for b in bars[-20:])
            features.append({**stock, "code": code, "prior": old["daily_as_of"], "prior_close": close,
                             "amount20": statistics.mean(b["amount"] for b in bars[-20:]), "atr": atr, "ma20": ma20,
                             "ret5": close / bars[-6]["close"] - 1,
                             "drawdown20": close / max(b["high"] for b in bars[-20:]) - 1, "bias20": (close - ma20) / atr})
        sets = {"ret5": [f for f in features if f["ret5"] <= -.08],
                "drawdown20": [f for f in features if f["drawdown20"] <= -.15],
                "bias20": [f for f in features if f["bias20"] <= -1.5], "dayflush": list(features)}
        for family, rows in sets.items():
            rows.sort(key=lambda r: (-r["amount20"] if family == "dayflush" else r[family], -r["amount20"], r["code"]))
            sets[family] = rows[:20 if family == "dayflush" else 5]
        i = plan["calendar"].index(day)
        for pick in {r["code"]: r for rows in sets.values() for r in rows}.values():
            requests.setdefault(pick["code"], set()).update([plan["calendar"][i - 1], day, plan["calendar"][i + 1]])
        all_days[day] = {"date": day, "daily_as_of": old["daily_as_of"], "base_visible_sha256": old["visible_sha256"],
                         "base_production_sha256": digest(BASE / "daily-decisions" / day / "production-setups.json"),
                         "data_gaps": old["data_gaps"], "shortlists": sets}
    save(ROOT / "shortlists.json", all_days)
    save(ROOT / "minute-requests.json", {code: sorted(days) for code, days in sorted(requests.items())})
    save(ROOT / "prepared.json", {"protocol_sha256": digest(ROOT / "protocol.json"), "shortlists_sha256": digest(ROOT / "shortlists.json"),
                                 "requests_sha256": digest(ROOT / "minute-requests.json"), "script_sha256": digest(Path(__file__))})
    print({"prepared_days": len(all_days), "symbols": len(requests), "stock_days": sum(map(len, requests.values()))}, flush=True)


def fetch():
    requests = load(ROOT / "minute-requests.json")
    calendar = load(ROOT / "protocol.json")["calendar"]
    base_hashes = load(BASE / "settlement-input-hashes.json")["inputs"]
    bs = engine.bs_session()
    try:
        for number, (code, days) in enumerate(requests.items(), 1):
            target = ROOT / "minutes" / (code + ".json")
            if target.exists():
                continue
            combined, sources = {}, []
            files = []
            old = PROJECT / ".data/year-research-20261106-v1/stocks" / code[3:] / "minute.api.json"
            if old.exists():
                metadata = load(old.with_name("metadata.json"))
                expected = next(s["sha256"] for s in metadata["sources"] if s["kind"] == "minute")
                if digest(old) != expected:
                    raise ValueError("原始全年分钟归档改变")
                files.append(old)
            previous = BASE / "minutes" / (code + ".json")
            if previous.exists():
                if digest(previous) != base_hashes[str(previous.relative_to(BASE))]:
                    raise ValueError("上轮分钟资料改变")
                files.append(previous)
            files += sorted((BASE / "minute-raw" / code).glob("*.json"))
            for path in files:
                data = load(path)
                if data["error_code"] != "0" or data["fields"] != engine.MINUTE_FIELDS.split(","):
                    raise ValueError("原始字段不一致")
                sources.append({"path": str(path.relative_to(PROJECT)), "sha256": digest(path), "reuse": True})
                for row in data["rows"]:
                    if row[0] in days:
                        if row[1] in combined and combined[row[1]] != row:
                            raise ValueError("重叠历史原文冲突")
                        combined[row[1]] = row
            missing = sorted(set(days) - {r[0] for r in combined.values()})
            groups = []
            for day in missing:
                if groups and calendar.index(day) - calendar.index(groups[-1][-1]) <= 3:
                    groups[-1].append(day)
                else:
                    groups.append([day])
            for dates in groups:
                path = ROOT / "minute-raw" / code / (dates[0] + "_" + dates[-1] + ".json")
                data = engine.fetch_api(bs, path, code, dates[0], dates[-1], "5")
                sources.append({"path": str(path.relative_to(PROJECT)), "sha256": digest(path), "reuse": False})
                for row in data["rows"]:
                    if row[0] in days:
                        if row[1] in combined and combined[row[1]] != row:
                            raise ValueError("补取数据与旧记录冲突")
                        combined[row[1]] = row
            save(target, {"fields": engine.MINUTE_FIELDS.split(","), "rows": [r for _, r in sorted(combined.items())],
                          "provider": "BaoStock", "error_code": "0", "error_msg": "success", "sources": sources,
                          "requested_dates": days, "missing_dates": sorted(set(days) - {r[0] for r in combined.values()})})
            print({"fetched": number, "total": len(requests), "code": code, "queries": len(groups), "rows": len(combined)}, flush=True)
    finally:
        bs.logout()


def supplement():
    old = load(BASE / "minute-supplement.json")
    supplement = {"source": "BaoStock未入库的当日分钟用新浪真实5分钟补充，历史数据不覆盖", "data": {}, "open_metadata": {}}
    needed = []
    for code in load(ROOT / "minute-requests.json"):
        missing = load(ROOT / "minutes" / (code + ".json"))["missing_dates"]
        for day in missing:
            if day != "2026-11-09":
                source = load(ROOT / "daily" / (code + ".json"))
                status = next((dict(zip(source["fields"], r)) for r in source["rows"] if r[0] == day), None)
                if status and status["tradestatus"] == "0" and float(status["volume"] or 0) == 0:
                    continue
                raise ValueError(f"历史分钟缺失，须核实：{code} {day}")
            if day in old["data"].get(code, {}):
                supplement["data"].setdefault(code, {})[day] = old["data"][code][day]
                supplement["open_metadata"].setdefault(code, {})[day] = old["open_metadata"][code][day]
            else:
                needed.append(code)
    for code in needed:
        ticker = code.replace(".", "")
        url = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_data=/CN_MarketDataService.getKLineData?symbol=" + ticker + "&scale=5&ma=no&datalen=1970"
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"})
        raw = urllib.request.urlopen(request, timeout=30).read()
        path = ROOT / "recent-source" / (ticker + ".raw")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        rows = [r for r in parse_source(raw) if r["day"].startswith("2026-11-09 ")]
        if not any(r["day"] == "2026-11-09 09:40:00" for r in rows):
            raise ValueError("当日分时不含退出时点")
        save(path.with_suffix(".metadata.json"), {"url": url, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(), "sha256": digest(path)})
        quote_url = "https://qt.gtimg.cn/q=" + ticker
        quote_raw = urllib.request.urlopen(urllib.request.Request(quote_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
        quote_path = path.with_suffix(".quote.raw")
        quote_path.write_bytes(quote_raw)
        fields = quote_raw.decode("gb18030").split('"')[1].split("~")
        if not fields[30].startswith("20261109"):
            raise ValueError("退出日参考价不属于目标日期")
        supplement["data"][code] = {"2026-11-09": rows}
        supplement["open_metadata"][code] = {"2026-11-09": {"preclose": float(fields[4]), "isST": "1" if "ST" in fields[1] or "退" in fields[1] else "0",
                                                              "quote_time": fields[30], "source_url": quote_url, "sha256": digest(quote_path)}}
        print({"recent_added": code}, flush=True)
    save(ROOT / "minute-supplement.json", supplement)


def select():
    engine.ROOT = ROOT
    plan, daily, minutes = load(ROOT / "protocol.json"), engine.daily_data(), engine.minute_data()
    shortlists = load(ROOT / "shortlists.json")
    if digest(ROOT / "shortlists.json") != load(ROOT / "prepared.json")["shortlists_sha256"]:
        raise ValueError("事前候选名单改变")
    orders, audit = {}, []
    for day, frozen in shortlists.items():
        folder = ROOT / "orders" / day
        folder.mkdir(parents=True, exist_ok=True)
        records = {}
        unique = {r["code"]: r for rows in frozen["shortlists"].values() for r in rows}
        for code, pick in unique.items():
            reference = daily[code].get(day)
            prior_rows = minutes[code].get(frozen["daily_as_of"], [])
            rows = [r for r in minutes[code].get(day, []) if r["day"][11:] <= "14:40:00"]
            state = "ready"
            if reference is None:
                state = "missing_reference_metadata"
            elif reference["isST"] != "0":
                state = "known_st_at_open"
            elif reference["tradestatus"] == "0" and not rows:
                state = "known_suspension"
            elif abs(float(reference["preclose"]) - pick["prior_close"]) > .011:
                state = "known_basis_change_at_open"
            elif rows and all(float(r["volume"]) == 0 for r in rows):
                state = "visible_untradeable"
            elif [r["day"][11:] for r in prior_rows] != timeline(5) or [r["day"][11:] for r in rows] != [t for t in timeline(5) if t <= "14:40:00"]:
                state = "minute_input_gap"
            if state != "ready":
                records[code] = {"status": state}
                continue
            visible = folder / "visible" / code
            visible_path = visible / (code.replace(".", "") + ".json")
            save(visible_path, prior_rows + rows)
            output = folder / (code + "-facts.json")
            if not output.exists():
                result = subprocess.run([str(AUDITOR), str(visible), day + "T14:45:00+08:00", str(output), "5"], capture_output=True, text=True)
                if result.returncode:
                    records[code] = {"status": "production_feature_error", "error": result.stderr}
                    continue
            facts = load(output)["records"][0]["evidence"]["current"]
            if facts["date"] != day or facts["through"] != "1440":
                raise ValueError("生产分时计算截点错误")
            price, previous = float(rows[-1]["close"]), float(reference["preclose"])
            actual = {"close": price, "change": price - previous, "volume": float(rows[-1]["volume"]), "amount": float(rows[-1]["amount"])}
            earlier_low = min(float(r["low"]) for r in rows if r["day"][11:] <= "14:10:00")
            recent_low = min(float(r["low"]) for r in rows if r["day"][11:] > "14:10:00")
            reclaim = price > facts["vwap"] and facts["last_30_minutes"]["change_pct"] > 0
            records[code] = {"status": "ready" if tradable(actual, code[3:], "buy", price) else "visible_untradeable",
                             "visible_last": price, "vwap": facts["vwap"], "last30_change_pct": facts["last_30_minutes"]["change_pct"],
                             "open_metadata": {"preclose": previous, "isST": reference["isST"]},
                             "earlier_low": earlier_low, "recent_low": recent_low, "day_atr_change": (price - previous) / pick["atr"],
                             "reclaim": reclaim, "stable": reclaim and recent_low - earlier_low >= .005 and price - facts["vwap"] <= .5 * pick["atr"],
                             "visible_input_sha256": digest(visible_path), "facts_sha256": digest(output)}
        daily_orders = {}
        for family in FAMILIES:
            candidates = frozen["shortlists"][family]
            errors = [{"code": r["code"], **records[r["code"]]} for r in candidates
                      if records[r["code"]]["status"] in ["minute_input_gap", "missing_reference_metadata", "production_feature_error"]]
            for gate in GATES:
                common = {"date": day, "daily_as_of": frozen["daily_as_of"], "decision_at": day + " 14:45:00", "visible_through": day + " 14:40:00"}
                key = family + "_" + gate
                if frozen["data_gaps"] or errors:
                    daily_orders[key] = {**common, "status": "minute_input_gap", "errors": errors, "candidate": None}
                    continue
                valid = [r for r in candidates if records[r["code"]]["status"] == "ready"
                         and (family != "dayflush" or records[r["code"]]["day_atr_change"] < -1)
                         and (gate == "raw" or records[r["code"]][gate])]
                valid.sort(key=lambda r: (records[r["code"]]["day_atr_change"] if family == "dayflush" else r[family], -r["amount20"], r["code"]))
                if not valid:
                    daily_orders[key] = {**common, "status": "no_daily_signal" if not candidates else "intraday_gate_rejected", "candidate": None}
                    continue
                pick = valid[0]
                observed = records[pick["code"]]
                daily_orders[key] = {**common, **observed, "candidate": pick, "limit_price": math.floor(observed["visible_last"] * 1.01 * 100 + 1e-8) / 100,
                                     "gate_reclaim": observed["reclaim"], "ranked_eligible": [r["code"] for r in valid]}
        save(folder / "orders.json", daily_orders)
        save(folder / "candidate-observations.json", records)
        orders[day] = daily_orders
        audit.append({"date": day, "visible_candidates": len(unique), "errors": sum(r["status"] in ["minute_input_gap", "production_feature_error", "missing_reference_metadata"] for r in records.values())})
    save(ROOT / "orders.json", orders)
    save(ROOT / "selection-audit.json", audit)
    save(ROOT / "orders-freeze.json", {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "orders_sha256": digest(ROOT / "orders.json"),
                                      "protocol_sha256": digest(ROOT / "protocol.json"), "script_sha256": digest(Path(engine.__file__)),
                                      "selector_sha256": digest(Path(__file__)), "shortlists_sha256": digest(ROOT / "shortlists.json")})
    shutil.copy2(Path(__file__), ROOT / "selector.py")
    shutil.copy2(Path(engine.__file__), ROOT / "settlement-engine.py")
    print({"orders": len(orders), "states": dict(collections.Counter(o["status"] for day in orders.values() for o in day.values()))}, flush=True)


def actions():
    engine.ROOT = ROOT
    daily, orders = engine.daily_data(), load(ROOT / "orders.json")
    calendar = load(ROOT / "protocol.json")["calendar"]
    required = set()
    for day, values in orders.items():
        exit_day = calendar[calendar.index(day) + 1]
        for order in values.values():
            if order["status"] != "ready":
                continue
            code = order["candidate"]["code"]
            # 所有候选都核对分红记录，避免小额分红未改变一分钱报价而被价格差检查漏掉。
            required.add(code)
    bs = engine.bs_session()
    try:
        for code in sorted(required):
            path = ROOT / "corporate-actions" / (code + ".json")
            if path.exists():
                continue
            result, rows = bs.query_dividend_data(code=code, year="2026", yearType="operate"), []
            while result.error_code == "0" and result.next():
                rows.append(result.get_row_data())
            save(path, {"fields": result.fields, "rows": rows, "query": {"code": code, "year": "2026", "yearType": "operate"},
                        "error_code": result.error_code, "error_msg": result.error_msg, "queried_at": dt.datetime.now(dt.timezone.utc).isoformat()})
            if result.error_code != "0":
                raise ValueError(result.error_msg)
            print({"corporate_action": code}, flush=True)
    finally:
        bs.logout()


def run():
    frozen = load(ROOT / "orders-freeze.json")
    if digest(Path(__file__)) != frozen["selector_sha256"]:
        raise ValueError("选股实现冻结后发生改变")
    engine.ROOT = ROOT
    inputs = list((ROOT / "minutes").glob("*.json")) + list((ROOT / "corporate-actions").glob("*.json")) + [ROOT / "minute-supplement.json"]
    save(ROOT / "settlement-input-hashes.json", {"inputs": {str(p.relative_to(ROOT)): digest(p) for p in inputs}, "prior_inputs": digest(BASE / "settlement-input-hashes.json")})
    engine.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "prepare", "fetch", "supplement", "select", "actions", "run"])
    action = parser.parse_args().action
    globals()[action]()


if __name__ == "__main__":
    main()
