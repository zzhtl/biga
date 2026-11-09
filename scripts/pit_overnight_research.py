"""按真实历史截点研究固定15:00买入、下一交易日09:40退出。"""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
import gzip

from paired_backtest import PROJECT, RUNNER, AUDITOR, digest, load, save, timeline
from screening_backtest import fee, tradable

ROOT = PROJECT / ".data/pit-overnight-20261109-v1"
DAILY_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,pctChg,isST"
MINUTE_FIELDS = "date,time,code,open,high,low,close,volume,amount,adjustflag"
FAMILIES = ["liquid", "momentum20", "trend_pullback", "reversal3", "low_vol_trend",
            "three_session_rise", "second_retest", "ma5_cross_ma10"]
FEES = {"commission_min": 5.0, "commission_rate": .0003, "transfer_rate": .00001,
        "slippage_cost_rate": .001, "stamp_sell_rate": .0005}


def freeze():
    target = ROOT / "protocol.json"
    if target.exists():
        raise ValueError("已有冻结方案，不能覆盖")
    industry = load(ROOT / "industry-20251231.json")
    universe = load(ROOT / "universe-20251231.json")
    members = {r[0] for r in universe["rows"]}
    pool = [dict(zip(industry["fields"], r)) for r in industry["rows"]
            if r[1] in members and r[1].startswith(("sh.600", "sh.601", "sh.603", "sh.605", "sz.000", "sz.001", "sz.002", "sz.003"))
            and r[3][:3] in ["C39", "C40", "I63", "I64", "I65"]]
    if not pool or any(r["updateDate"] > "2025-12-31" for r in pool):
        raise ValueError("年初股票池没有有效历史依据")
    calendar = [r[0] for r in load(ROOT / "calendar.json")["rows"] if r[1] == "1"]
    save(target, {
        "version": "pit-overnight-v1", "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "buy_dates": [d for d in calendar if "2026-01-01" <= d <= "2026-11-06"], "calendar": calendar,
        "pool": pool, "pool_policy": "2025-12-31已上市沪深主板，2025-12-29历史行业为C39/C40/I63/I64/I65；固定年初研究范围，每日重新筛选，不因以后退市、亏损或缺数据删股；不纳入年内IPO。行业历史快照不提供逐条公告时间，使用跨年滞后。",
        "daily_start": "2025-09-01", "daily_end": "2026-11-06", "exit_end": "2026-11-09",
        "capital": 50000.0, "max_position_budget": 50000.0, "lot": 100,
        "decision_at": "14:45:00", "visible_through": "14:40:00", "entry_at": "15:00:00", "exit_at": "09:40:00", "holding_sessions": 1,
        "limit_rule": "floor(14:40报价*1.01*100)/100，决策时固定股数；15:00超限不成交，不递补。",
        "fees": FEES, "stress_extra_per_side": .001,
        "eligibility": "至少60根历史日线；近20个市场交易日有连续有效非ST交易记录；前收>=2；近20日均额>=1亿元；不使用当天收盘/最高/最低/全日量筛选。当天公开证券状态与参考前收只允许作为开盘已知元数据。",
        "daily_ranking": {
            "liquid": "20日均成交额降序，作为无形态基线",
            "momentum20": "前收>MA20，20日涨幅降序",
            "trend_pullback": "MA5>MA20且前收<MA5，前收/MA5升序",
            "reversal3": "三日收益<0，三日收益升序",
            "low_vol_trend": "前收>MA20且20日收益>0，ATR14/前收升序",
            "three_session_rise": "真实生产量价函数前一交易日新触发，20日均额降序",
            "second_retest": "真实生产量价函数前一交易日新触发，20日均额降序",
            "ma5_cross_ma10": "真实生产量价函数前一交易日新金叉，20日均额降序"},
        "variants": [{"id": f + "_" + gate, "family": f, "gate": gate} for f in FAMILIES for gate in ["plain", "reclaim"]],
        "intraday_gate": "plain仅检查真实14:40报价/成交状态；reclaim另要求14:40在当日VWAP上方且最近30分钟上涨；先按前日信息取唯一第一名，再判断，不递补。",
        "actions": "使用不复权价格；20日内已知前收基准与前次收盘不一致时暂不进入候选；持仓期间公司行动保留未解决，不能凭价格修正虚构收益。",
        "missing": "每个计划日留痕；缺信息与主动空仓分开。无法取得入场/退出或公司行动未解决则完整账户收益留空；不删坏日拼接全年。",
        "walk_forward": {"rebalance": "每月首个交易日前", "lookback_sessions": 60, "minimum_history_sessions": 20,
                         "minimum_trades": 10, "max_drawdown": .10,
                         "admission": "训练窗完整，净额>0、额外成本后>0、剔除最佳单笔后>0；仅用截至前一交易日已经退出的样本。",
                         "ranking": "逐笔扣费收益均值-1.645*样本标准差/sqrt(n)，要求>0，按此排序；无合格规则空仓。1月没有今年已结算训练记录，空仓。"},
        "success": "连续账户净额及额外成本下均为正、最大采样回撤<=10%、至少30笔、剔除最佳单笔后仍正；不满足则不宣布找到可采用规则。空仓基线0。",
        "research_limits": "部分2026历史在以前研究已被查看，本轮所有历史均为研发而非独立前向。冻结后不按全年结果改阈值；按时间验证不能消除研究者已见历史的偏差。报价代理不代表真实委托；未调用AI，不称AI业绩。",
        "source_files": {str(p.relative_to(PROJECT)): digest(p) for p in [RUNNER, AUDITOR, PROJECT / "scripts/screening_backtest.py",
                         ROOT / "calendar.json", ROOT / "industry-20251231.json", ROOT / "universe-20251231.json"]}})
    print({"frozen": True, "stocks": len(pool), "buy_days": 203, "variants": len(FAMILIES) * 2}, flush=True)


def bs_session():
    sys.path.insert(0, str(PROJECT / ".tools/baostock-deps"))
    import baostock as bs
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    import baostock.common.context as context
    context.default_socket.settimeout(90)
    return bs


def fetch_api(bs, destination, code, start, end, frequency):
    if destination.exists():
        data = load(destination)
        if data["error_code"] == "0":
            return data
        raise ValueError(f"已有失败记录须显式另存重试：{destination}")
    fields = DAILY_FIELDS if frequency == "d" else MINUTE_FIELDS
    at = dt.datetime.now(dt.timezone.utc).isoformat()
    rs = bs.query_history_k_data_plus(code, fields, start_date=start, end_date=end, frequency=frequency, adjustflag="3")
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    result = {"queried_at": at, "provider": "BaoStock", "query": {"code": code, "start": start, "end": end, "frequency": frequency, "adjustflag": "3"},
              "fields": rs.fields, "rows": rows, "error_code": rs.error_code, "error_msg": rs.error_msg}
    save(destination, result)
    if rs.error_code != "0":
        raise RuntimeError(f"{code}: {rs.error_code} {rs.error_msg}")
    return result


def fetch_daily():
    protocol = load(ROOT / "protocol.json")
    bs = bs_session()
    try:
        for i, stock in enumerate(protocol["pool"]):
            code = stock["code"]
            target = ROOT / "daily" / (code + ".json")
            result = fetch_api(bs, target, code, protocol["daily_start"], protocol["daily_end"], "d")
            if i % 10 == 0 or i == len(protocol["pool"]) - 1:
                print({"daily": i + 1, "total": len(protocol["pool"]), "code": code, "rows": len(result["rows"])}, flush=True)
    finally:
        bs.logout()


def fetch_basic():
    destination = ROOT / "stock-basic.json"
    if destination.exists():
        return
    bs = bs_session()
    try:
        rs, rows = bs.query_stock_basic(), []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        save(destination, {"queried_at": dt.datetime.now(dt.timezone.utc).isoformat(), "fields": rs.fields,
                           "rows": rows, "error_code": rs.error_code, "error_msg": rs.error_msg,
                           "usage": "只使用ipoDate/outDate，并在事件日期已到达时生效；当前名称、当前status不用于历史选择。"})
        if rs.error_code != "0":
            raise ValueError(rs.error_msg)
        print({"basic": len(rows)}, flush=True)
    finally:
        bs.logout()


def daily_data():
    plan = load(ROOT / "protocol.json")
    result = {}
    for stock in plan["pool"]:
        code = stock["code"]
        source = load(ROOT / "daily" / (code + ".json"))
        if source["error_code"] != "0" or not source["rows"]:
            raise ValueError(f"日线取数未完成：{code}")
        rows = [dict(zip(source["fields"], r)) for r in source["rows"]]
        if any(r["code"] != code or r["adjustflag"] != "3" for r in rows):
            raise ValueError("证券/复权口径不一致")
        if [r["date"] for r in rows] != sorted(set(r["date"] for r in rows)):
            raise ValueError("日线日期重复或逆序")
        result[code] = {r["date"]: r for r in rows}
    return result


def normalize_bar(code, r):
    close, previous = float(r["close"]), float(r["preclose"])
    return {"symbol": code[3:], "date": r["date"], "open": float(r["open"]), "close": close,
            "high": float(r["high"]), "low": float(r["low"]), "volume": int(float(r["volume"])),
            "amount": float(r["amount"]), "change": close - previous,
            "change_percent": float(r["pctChg"]) if r["pctChg"] else (close / previous - 1) * 100,
            "amplitude": (float(r["high"]) - float(r["low"])) / previous * 100,
            "turnover_rate": float(r["turn"]) if r["turn"] else 0.0, "volume_ratio": 0.0}


def prepare_daily():
    plan, histories = load(ROOT / "protocol.json"), daily_data()
    raw_basic = load(ROOT / "stock-basic.json")
    basic = {r[0]: dict(zip(raw_basic["fields"], r)) for r in raw_basic["rows"]}
    calendar = plan["calendar"]
    implementation = ROOT / "implementation.json"
    frozen_code = {str(p.relative_to(PROJECT)): digest(p) for p in [Path(__file__), RUNNER, AUDITOR, PROJECT / "scripts/screening_backtest.py"]}
    if implementation.exists() and load(implementation)["hashes"] != frozen_code:
        raise ValueError("计算实现已改变，应核实并另存实现修订依据")
    if not implementation.exists():
        save(implementation, {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "hashes": frozen_code, "protocol_sha256": digest(ROOT / "protocol.json")})
    decisions = {}
    for day in plan["buy_dates"]:
        folder = ROOT / "daily-decisions" / day
        if (folder / "decision.json").exists():
            decisions[day] = load(folder / "decision.json")
            continue
        index = calendar.index(day)
        prior, required = calendar[index - 1], calendar[index - 20:index]
        visible, features, exclusions, gaps = [], {}, [], []
        for stock in plan["pool"]:
            code, data = stock["code"], histories[stock["code"]]
            out_date = basic.get(code, {}).get("outDate")
            if out_date and out_date <= day:
                exclusions.append({"code": code, "reason": "退市事件日期已经到达", "out_date": out_date})
                continue
            history = [r for d, r in data.items() if d <= prior]
            if len(history) < 60:
                exclusions.append({"code": code, "reason": "不足60日已知历史"})
                continue
            missing = [d for d in required if d not in data]
            if missing:
                gaps.append({"code": code, "missing_prior_days": missing})
                continue
            recent = [data[d] for d in required]
            if any(r["tradestatus"] != "1" or r["isST"] != "0" or not r["volume"] or float(r["volume"]) <= 0 for r in recent):
                exclusions.append({"code": code, "reason": "近20日存在已知停牌/ST/无成交"})
                continue
            bars = [normalize_bar(code, r) for r in history[-250:]
                    if all(r[k] for k in ["open", "high", "low", "close", "preclose", "volume", "amount"]) and float(r["preclose"]) > 0]
            if len(bars) < 60 or bars[-1]["date"] != prior:
                gaps.append({"code": code, "reason": "有效历史不完整"})
                continue
            close = bars[-1]["close"]
            amount = statistics.mean(b["amount"] for b in bars[-20:])
            if close < 2 or amount < 100000000:
                continue
            changed = any(abs(float(data[b["date"]]["preclose"]) - a["close"]) > .011 for a, b in zip(bars[-21:-1], bars[-20:]))
            if changed:
                exclusions.append({"code": code, "reason": "近20日已知公司行动/价格基准变化"})
                continue
            ma5 = statistics.mean(b["close"] for b in bars[-5:])
            ma20 = statistics.mean(b["close"] for b in bars[-20:])
            features[code] = {"code": code, "symbol": code[3:], "name": stock["code_name"], "exchange": code[:2],
                              "prior": prior, "prior_close": close, "amount20": amount, "ma5": ma5, "ma20": ma20,
                              "ret20": close / bars[-21]["close"] - 1, "ret3": close / bars[-4]["close"] - 1}
            visible.append({"stock": {"symbol": code[3:], "name": stock["code_name"], "exchange": code[:2]}, "bars": bars})
        payload = {"stocks": visible}
        input_path, output_path = ROOT / "work/history-visible.json", folder / "production-setups.json"
        save(input_path, payload)
        folder.mkdir(parents=True, exist_ok=True)
        if visible:
            subprocess.run([str(RUNNER), "setups", str(input_path), prior, str(output_path)], check=True, capture_output=True)
            rules = {r["stock"]["exchange"] + "." + r["stock"]["symbol"]: r["rules"] for r in load(output_path)["records"]}
        else:
            rules = {}
            save(output_path, {"records": []})
        with gzip.open(folder / "visible-daily.json.gz", "wb") as stream:
            stream.write(input_path.read_bytes())
        ranked = {family: [] for family in FAMILIES}
        for code, f in features.items():
            signals = {s["id"]: s for s in rules[code]["signals"]}
            atr = signals["three_session_rise"]["facts"].get("prior_atr14")
            flags = {"liquid": True, "momentum20": f["prior_close"] > f["ma20"],
                     "trend_pullback": f["ma5"] > f["ma20"] and f["prior_close"] < f["ma5"],
                     "reversal3": f["ret3"] < 0,
                     "low_vol_trend": f["prior_close"] > f["ma20"] and f["ret20"] > 0 and atr is not None}
            flags.update({key: signals[key]["state"] == "triggered" and signals[key]["triggered_at"] == prior
                          for key in ["three_session_rise", "second_retest", "ma5_cross_ma10"]})
            for family, eligible in flags.items():
                if not eligible:
                    continue
                rank = (-f["ret20"] if family == "momentum20" else f["prior_close"] / f["ma5"] if family == "trend_pullback"
                        else f["ret3"] if family == "reversal3" else atr / f["prior_close"] if family == "low_vol_trend" else -f["amount20"])
                ranked[family].append({**f, "rank": rank})
        for family in ranked:
            ranked[family].sort(key=lambda r: (r["rank"], -r["amount20"], r["code"]))
        decision = {"date": day, "daily_as_of": prior, "visible_max_date": max((b["date"] for s in visible for b in s["bars"]), default=None),
                    "visible_sha256": digest(input_path), "production_sha256": digest(output_path),
                    "eligible_count": len(features), "known_exclusions": exclusions, "data_gaps": gaps,
                    "candidates": {f: r[0] if r else None for f, r in ranked.items()}}
        if decision["visible_max_date"] and decision["visible_max_date"] >= day:
            raise ValueError("未来日线进入选股")
        save(folder / "decision.json", decision)
        decisions[day] = decision
        print({"prepared_daily": day, "eligible": len(features), "gaps": len(gaps)}, flush=True)
    save(ROOT / "daily-decisions.json", decisions)
    requests = {}
    for day, decision in decisions.items():
        i = calendar.index(day)
        for pick in decision["candidates"].values():
            if pick:
                requests.setdefault(pick["code"], set()).update([calendar[i - 1], day, calendar[i + 1]])
    save(ROOT / "minute-requests.json", {code: sorted(days) for code, days in requests.items()})
    print({"minute_symbols": len(requests), "stock_days": sum(len(d) for d in requests.values())}, flush=True)


def fetch_minutes():
    requests = load(ROOT / "minute-requests.json")
    bs = bs_session()
    try:
        for i, (code, days) in enumerate(requests.items()):
            # 每只股票一次查询所需首末日期，归档全部原始行；选择函数只读取截断后的副本。
            result = fetch_api(bs, ROOT / "minutes" / (code + ".json"), code, min(days), max(days), "5")
            print({"minute": i + 1, "total": len(requests), "code": code, "rows": len(result["rows"])}, flush=True)
    finally:
        bs.logout()


def minute_data():
    result = {}
    for code in load(ROOT / "minute-requests.json"):
        path = ROOT / "minutes" / (code + ".json")
        raw = load(path)
        if raw["error_code"] != "0":
            raise ValueError(f"分钟下载失败：{code}")
        days = {}
        for values in raw["rows"]:
            row = dict(zip(raw["fields"], values))
            if row["code"] != code or row["adjustflag"] != "3":
                raise ValueError("分钟证券或复权不一致")
            at = dt.datetime.strptime(row["time"][:14], "%Y%m%d%H%M%S")
            if at.date().isoformat() != row["date"]:
                raise ValueError("分钟日期不一致")
            normalized = {"day": at.strftime("%Y-%m-%d %H:%M:%S"),
                          **{k: row[k] for k in ["open", "high", "low", "close", "volume", "amount"]}}
            days.setdefault(row["date"], []).append(normalized)
        for day, rows in days.items():
            if [r["day"] for r in rows] != sorted(set(r["day"] for r in rows)):
                raise ValueError("分钟时间重复/逆序")
        result[code] = days
    supplemental = ROOT / "minute-supplement.json"
    if supplemental.exists():
        for code, days in load(supplemental)["data"].items():
            for day, rows in days.items():
                if result[code].get(day):
                    raise ValueError("补充源不能覆盖已存在行情")
                result[code][day] = rows
    return result


def prepare_intraday():
    archive = ROOT / "engine.py"
    if archive.exists() and digest(archive) != digest(Path(__file__)):
        raise ValueError("分时/结算实现已归档，不能静默替换")
    if not archive.exists():
        archive.write_bytes(Path(__file__).read_bytes())
        save(ROOT / "implementation.v2.json", {"script_sha256": digest(archive), "source": str(Path(__file__).relative_to(PROJECT)),
                                             "previous": load(ROOT / "implementation.json"),
                                             "reason": "日线候选已冻结；收益计算前完善已核实公司行动记账与可见无成交处理，不改变日线候选排序。",
                                             "settlement_addendum_sha256": digest(ROOT / "settlement-addendum.json")})
    plan, daily, minutes = load(ROOT / "protocol.json"), daily_data(), minute_data()
    decisions = load(ROOT / "daily-decisions.json")
    frozen = {}
    for day, decision in decisions.items():
        folder = ROOT / "orders" / day
        folder.mkdir(parents=True, exist_ok=True)
        orders = {}
        for family, pick in decision["candidates"].items():
            common = {"date": day, "daily_as_of": decision["daily_as_of"], "candidate": pick,
                      "decision_at": day + " 14:45:00", "visible_through": day + " 14:40:00"}
            if decision["data_gaps"]:
                orders[family] = {**common, "status": "daily_data_gap", "gaps": decision["data_gaps"]}
                continue
            if not pick:
                orders[family] = {**common, "status": "no_daily_signal"}
                continue
            code = pick["code"]
            # 证券参考价与风险警示标记在当日开盘前生效；其余当日日线字段不进入判断。
            status_row = daily[code].get(day)
            if not status_row:
                orders[family] = {**common, "status": "missing_reference_metadata"}
                continue
            metadata = {"preclose": status_row["preclose"], "isST": status_row["isST"]}
            if metadata["isST"] != "0":
                orders[family] = {**common, "status": "known_st_at_open", "open_metadata": metadata}
                continue
            if abs(float(metadata["preclose"]) - pick["prior_close"]) > .011:
                orders[family] = {**common, "status": "known_basis_change_at_open", "open_metadata": metadata}
                continue
            prior_rows = minutes[code].get(decision["daily_as_of"], [])
            rows = [r for r in minutes[code].get(day, []) if r["day"][11:] <= plan["visible_through"]]
            if rows and all(float(r["volume"]) == 0 for r in rows):
                orders[family] = {**common, "status": "visible_untradeable", "reason": "截至14:40没有成交量"}
                continue
            prior_expected = timeline(5)
            current_expected = [t for t in prior_expected if t <= plan["visible_through"]]
            if [r["day"][11:] for r in prior_rows] != prior_expected or [r["day"][11:] for r in rows] != current_expected:
                orders[family] = {**common, "status": "minute_input_gap", "previous_rows": len(prior_rows), "current_rows": len(rows)}
                continue
            visible_folder = folder / "visible" / code
            save(visible_folder / (code.replace(".", "") + ".json"), prior_rows + rows)
            output = folder / (code + "-facts.json")
            if not output.exists():
                completed = subprocess.run([str(AUDITOR), str(visible_folder), day + "T14:45:00+08:00", str(output), "5"], capture_output=True, text=True)
                if completed.returncode:
                    orders[family] = {**common, "status": "production_feature_error", "error": completed.stderr.strip()}
                    continue
            facts = load(output)["records"][0]["evidence"]["current"]
            if facts["date"] != day or facts["through"] != "1440":
                raise ValueError("分时截点不正确")
            price = float(rows[-1]["close"])
            cap = math.floor(price * 1.01 * 100 + 1e-8) / 100
            previous = float(metadata["preclose"])
            known_bar = {"close": price, "change": price - previous, "volume": float(rows[-1]["volume"]), "amount": float(rows[-1]["amount"])}
            state = "ready" if tradable(known_bar, code[3:], "buy", price) else "visible_untradeable"
            orders[family] = {**common, "status": state, "open_metadata": metadata, "limit_price": cap,
                              "visible_last": price, "vwap": facts["vwap"], "last30_change_pct": facts["last_30_minutes"]["change_pct"],
                              "gate_reclaim": price > facts["vwap"] and facts["last_30_minutes"]["change_pct"] > 0,
                              "visible_input_sha256": digest(visible_folder / (code.replace(".", "") + ".json")), "facts_sha256": digest(output)}
        save(folder / "orders.json", orders)
        frozen[day] = orders
    save(ROOT / "orders.json", frozen)
    save(ROOT / "orders-freeze.json", {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "orders_sha256": digest(ROOT / "orders.json"),
                                      "protocol_sha256": digest(ROOT / "protocol.json"), "script_sha256": digest(Path(__file__)),
                                      "no_future_ohlcv": True, "entry_and_exit_prices_not_read_by_selector": True})
    counts = {}
    for orders in frozen.values():
        for order in orders.values():
            counts[order["status"]] = counts.get(order["status"], 0) + 1
    print({"order_states": counts}, flush=True)


def simulate(variant, buy_dates, orders, daily, minutes, extra=0, schedule=None):
    plan = load(ROOT / "protocol.json")
    cash = capital = plan["capital"]
    settings = {**FEES, "slippage_cost_rate": FEES["slippage_cost_rate"] + extra}
    trades, events, equity, failures = [], [], [], []
    position, receivables = None, []
    for day in buy_dates:
        payable = [r for r in receivables if r["pay_date"] < day]
        cash += sum(r["net_cash"] for r in payable)
        receivables = [r for r in receivables if r["pay_date"] >= day]
        receivable_value = sum(r["net_cash"] for r in receivables)
        chosen = schedule[day[:7]]["variant"] if schedule is not None else variant
        event = {"date": day, "variant": chosen}
        events.append(event)
        if position:
            event["status"] = "unresolved_position_blocks_new_entry"
            continue
        if chosen is None:
            event["status"] = "walk_forward_cash"
            equity.append({"date": day, "equity": cash + receivable_value})
            continue
        family, gate = chosen.rsplit("_", 1)
        order = orders[day][family]
        if order["status"] != "ready":
            event["status"] = order["status"]
            if order["status"] in ["daily_data_gap", "missing_reference_metadata", "minute_input_gap", "production_feature_error"]:
                failures.append({"date": day, "reason": order["status"]})
            equity.append({"date": day, "equity": cash + receivable_value})
            continue
        if gate == "reclaim" and not order["gate_reclaim"]:
            event["status"] = "intraday_gate_rejected"
            equity.append({"date": day, "equity": cash + receivable_value})
            continue
        code, cap = order["candidate"]["code"], order["limit_price"]
        budget = min(cash, plan["max_position_budget"])
        quantity = math.floor(budget / cap / 100) * 100
        while quantity > 0 and quantity * cap + fee(quantity * cap, "buy", settings) > budget:
            quantity -= 100
        event.update(code=code, limit_price=cap, shares_prespecified=quantity, order_information_at=order["visible_through"])
        if quantity <= 0:
            event["status"] = "insufficient_budget"
            continue
        # 从这里开始才读取15:00和次日数据；不把此处结果返回给当天选择器。
        entry_rows = minutes[code].get(day, [])
        row = next((r for r in entry_rows if r["day"][11:] == "15:00:00"), None)
        if not row:
            event["status"] = "entry_price_missing"
            failures.append({"date": day, "code": code, "reason": event["status"]})
            continue
        price = float(row["close"])
        bar = normalize_bar(code, daily[code][day])
        if abs(price - bar["close"]) > .011:
            event["status"] = "entry_source_conflict"
            failures.append({"date": day, "code": code, "reason": event["status"], "minute": price, "daily": bar["close"]})
            continue
        if price > cap + 1e-8:
            event["status"] = "above_limit_unfilled"
            continue
        if not tradable({**bar, "volume": float(row["volume"]), "amount": float(row["amount"])}, code[3:], "buy", price):
            event["status"] = "entry_untradeable"
            continue
        buy_fee = fee(quantity * price, "buy", settings)
        outlay = quantity * price + buy_fee
        cash -= outlay
        exit_day = plan["calendar"][plan["calendar"].index(day) + 1]
        position = {"code": code, "name": order["candidate"]["name"], "entry_date": day, "entry_time": "15:00:00", "entry_price": price,
                    "exit_date": exit_day, "exit_time": "09:40:00", "quantity": quantity, "buy_costs": buy_fee,
                    "outlay": outlay, "limit_price": cap, "variant": chosen, "visible_through": order["visible_through"]}
        event["status"] = "filled_proxy"
        equity.append({"date": day + " 15:00", "equity": cash + receivable_value + quantity * price})
        rows = [r for r in minutes[code].get(exit_day, []) if r["day"][11:] <= "09:40:00"]
        exit_row = next((r for r in rows if r["day"][11:] == "09:40:00"), None)
        if not exit_row:
            failures.append({"date": exit_day, "code": code, "reason": "exit_0940_missing"})
            continue
        reference = daily[code].get(exit_day)
        if reference is not None:
            previous, st = float(reference["preclose"]), reference["isST"]
        else:
            supplemental = load(ROOT / "minute-supplement.json") if (ROOT / "minute-supplement.json").exists() else {}
            meta = supplemental.get("open_metadata", {}).get(code, {}).get(exit_day)
            if not meta:
                failures.append({"date": exit_day, "code": code, "reason": "exit_reference_missing"})
                continue
            previous, st = meta["preclose"], meta["isST"]
        action, dividend_net, dividend_tax, exit_quantity = None, 0.0, 0.0, quantity
        if abs(previous - price) > .011:
            action_file = ROOT / "corporate-actions" / (code + ".json")
            raw_action = load(action_file) if action_file.exists() else {"fields": [], "rows": []}
            actions = [dict(zip(raw_action["fields"], row)) for row in raw_action["rows"]]
            matching = [r for r in actions if r["dividOperateDate"] == exit_day and r["dividRegistDate"] == day]
            if len(matching) == 1:
                candidate_action = matching[0]
                cash_ps = float(candidate_action["dividCashPsBeforeTax"] or 0)
                stock_ratio = float(candidate_action["dividStocksPs"] or 0)
                reserve_ratio = float(candidate_action["dividReserveToStockPs"] or 0)
                expected_reference = (price - cash_ps) / (1 + stock_ratio + reserve_ratio)
                known_announcement = candidate_action["dividPlanDate"] and candidate_action["dividPlanDate"] <= day
                shares_available = reserve_ratio == 0 or bool(candidate_action["dividStockMarketDate"] and candidate_action["dividStockMarketDate"] <= exit_day)
                # 非零送红股还需核实面值与税基；不猜测。资本公积转增须上市日已到达。
                if (stock_ratio == 0 and shares_available and known_announcement and candidate_action["dividPayDate"]
                        and abs(expected_reference - previous) <= .011 and abs(quantity * (1 + reserve_ratio) - round(quantity * (1 + reserve_ratio))) < 1e-6):
                    action = candidate_action
                    exit_quantity = round(quantity * (1 + reserve_ratio))
                    dividend_tax = quantity * cash_ps * .2
                    dividend_net = quantity * cash_ps - dividend_tax
                    receivables.append({"code": code, "pay_date": candidate_action["dividPayDate"], "net_cash": dividend_net})
        if (abs(previous - price) > .011 and action is None) or st != "0":
            failures.append({"date": exit_day, "code": code, "reason": "overnight_corporate_action_or_ST"})
            continue
        for r in rows:
            equity.append({"date": r["day"], "equity": cash + receivable_value + dividend_net + exit_quantity * float(r["close"])})
        exit_price = float(exit_row["close"])
        exit_bar = {"close": exit_price, "change": exit_price - previous, "volume": float(exit_row["volume"]), "amount": float(exit_row["amount"])}
        if not tradable(exit_bar, code[3:], "sell", exit_price):
            failures.append({"date": exit_day, "code": code, "reason": "exit_0940_untradeable"})
            continue
        sell_fee = fee(exit_quantity * exit_price, "sell", settings)
        proceeds = exit_quantity * exit_price - sell_fee
        pnl = proceeds + dividend_net - outlay
        cash += proceeds
        trade = {**position, "exit_price": exit_price, "sell_costs": sell_fee, "net_pnl": pnl,
                 "exit_quantity": exit_quantity, "corporate_action": action, "dividend_net": dividend_net, "dividend_tax": dividend_tax,
                 "net_return_on_outlay": pnl / outlay, "label_available_at": exit_day + " 09:40:00"}
        if extra == 0:
            original = json.loads(subprocess.check_output([str(RUNNER), "settle", str(outlay + 1e-6), str(price), str(exit_price)], text=True))
            expected_pnl = original["net_pnl"] + dividend_net + (exit_quantity - quantity) * exit_price - (sell_fee - original["sell_costs"])
            if original["shares"] != quantity or abs(expected_pnl - pnl) > 1e-7:
                raise ValueError("真实交易与生产费用入口不一致")
        trades.append(trade)
        position = None
        equity.append({"date": exit_day + " 09:40 after_costs", "equity": cash + receivable_value + dividend_net})
    peak, drawdown = capital, 0.0
    for point in equity:
        peak = max(peak, point["equity"])
        drawdown = max(drawdown, 1 - point["equity"] / peak)
    pnl = sum(t["net_pnl"] for t in trades)
    ending_value = cash + sum(r["net_cash"] for r in receivables)
    if position is None and abs(ending_value - capital - pnl) > 1e-6:
        raise ValueError("现金守恒失败")
    profits = sorted([t["net_pnl"] for t in trades], reverse=True)
    valid = not failures and position is None
    return {"variant": variant, "extra_cost_per_side": extra, "valid": valid,
            "net_pnl": pnl if valid else None, "net_return": ending_value / capital - 1 if valid else None,
            "sampled_max_drawdown": drawdown if valid else None, "closed_trades": len(trades),
            "wins": sum(t["net_pnl"] > 0 for t in trades), "costs": sum(t["buy_costs"] + t["sell_costs"] + t["dividend_tax"] for t in trades),
            "ending_cash": cash, "dividend_receivables": receivables,
            "pnl_without_best": pnl - max(profits, default=0) if valid else None,
            "worst_trade": min(profits, default=None), "failures": failures, "unresolved_position": position,
            "trades": trades, "events": events, "equity": equity}


def run():
    plan, daily, minutes, orders = load(ROOT / "protocol.json"), daily_data(), minute_data(), load(ROOT / "orders.json")
    frozen = load(ROOT / "orders-freeze.json")
    if digest(ROOT / "orders.json") != frozen["orders_sha256"] or digest(ROOT / "protocol.json") != frozen["protocol_sha256"]:
        raise ValueError("冻结订单或研究方案改变")
    if digest(Path(__file__)) != frozen["script_sha256"]:
        raise ValueError("冻结后的计算入口改变")
    variants = [v["id"] for v in plan["variants"]]
    buy_dates = plan["buy_dates"]
    # 月度选择只接收当前月份之前已经结算的区间，不接收全年的评价结果。
    schedule, training = {}, {}
    wf = plan["walk_forward"]
    for month in sorted({d[:7] for d in buy_dates}):
        first = next(d for d in buy_dates if d.startswith(month))
        before = plan["calendar"][plan["calendar"].index(first) - 1]
        dates = [d for d in buy_dates if d < first and plan["calendar"][plan["calendar"].index(d) + 1] <= before][-wf["lookback_sessions"]:]
        eligible, rows = [], []
        if len(dates) >= wf["minimum_history_sessions"]:
            for variant in variants:
                result = simulate(variant, dates, orders, daily, minutes)
                stress = simulate(variant, dates, orders, daily, minutes, .001)
                returns = [t["net_return_on_outlay"] for t in result["trades"]]
                score = statistics.mean(returns) - 1.645 * statistics.stdev(returns) / math.sqrt(len(returns)) if len(returns) >= 2 else None
                passes = (result["valid"] and stress["valid"] and result["closed_trades"] >= wf["minimum_trades"]
                          and result["net_pnl"] > 0 and stress["net_pnl"] > 0 and result["pnl_without_best"] > 0
                          and result["sampled_max_drawdown"] <= wf["max_drawdown"] and score is not None and score > 0)
                labels = [t["label_available_at"] for t in result["trades"]]
                if any(t[:10] > before for t in labels):
                    raise ValueError("未来收益进入逐月规则选择")
                row = {"variant": variant, "score": score, "passes": passes, "net_pnl": result["net_pnl"],
                       "stress_pnl": stress["net_pnl"], "trades": result["closed_trades"], "valid": result["valid"],
                       "max_label_time": max(labels, default=None), "failures": result["failures"]}
                rows.append(row)
                if passes:
                    eligible.append(row)
        eligible.sort(key=lambda r: (-r["score"], r["variant"]))
        schedule[month] = {"variant": eligible[0]["variant"] if eligible else None, "decision_date": first,
                           "known_through": before, "training_dates": dates, "reason": "符合事前门槛" if eligible else "没有通过事前门槛的规则，空仓"}
        training[month] = rows
    save(ROOT / "walk-forward-schedule.json", {"schedule": schedule, "training": training})
    results = [simulate(variant, buy_dates, orders, daily, minutes, extra) for variant in variants for extra in [0, .001]]
    results += [simulate("monthly_walk_forward", buy_dates, orders, daily, minutes, extra, schedule) for extra in [0, .001]]
    save(ROOT / "results.json", {"protocol_sha256": digest(ROOT / "protocol.json"), "results": results})
    summary = [{k: v for k, v in r.items() if k not in ["trades", "events", "equity"]} for r in results]
    save(ROOT / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "fetch-daily", "fetch-basic", "prepare-daily", "fetch-minutes", "prepare-intraday", "run"])
    args = parser.parse_args()
    {"freeze": freeze, "fetch-daily": fetch_daily, "fetch-basic": fetch_basic, "prepare-daily": prepare_daily,
     "fetch-minutes": fetch_minutes, "prepare-intraday": prepare_intraday, "run": run}[args.action]()


if __name__ == "__main__":
    main()
