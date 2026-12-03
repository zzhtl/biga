"""真实分钟线配对回测：原始量价AI与量价工具辅助AI，共用模型及成交口径。"""
import argparse
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import html
import json
import math
import os
import shutil
from pathlib import Path
import sqlite3
import statistics
import subprocess
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
ARMS = ["raw_ai", "ai_with_volume_price_tool"]
AUDITOR = PROJECT / ".tools/release-target/release/examples/volume_price_audit"
RUNNER = PROJECT / ".tools/release-target/release/examples/paired_ai_runner"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def database():
    connection = sqlite3.connect(f"file:{PROJECT / 'src-tauri/db/stock_data.db'}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def code_for(stock):
    if stock["exchange"] not in ["sh", "sz"] or len(stock["symbol"]) != 6 or not stock["symbol"].isascii() or not stock["symbol"].isdigit():
        raise ValueError("股票池代码或交易所无效")
    return stock["exchange"] + stock["symbol"]


def parse_source(raw):
    # 只解析JSON数组，不执行供应商返回的JSONP或脚本。
    text = raw.decode("utf-8")
    start = text.index("=(["); end = text.rindex("]);")
    rows = json.loads(text[start + 2:end + 1])
    required = {"day", "open", "high", "low", "close", "volume", "amount"}
    if not rows or any(not required <= row.keys() for row in rows):
        raise ValueError("分钟源缺少完整价格、成交量或成交额")
    previous = ""
    for row in rows:
        if row["day"] <= previous:
            raise ValueError("分钟源存在重复或逆序时间")
        dt.datetime.strptime(row["day"], "%Y-%m-%d %H:%M:%S")
        values = [float(row[k]) for k in ["open", "high", "low", "close", "volume", "amount"]]
        if any(not math.isfinite(v) for v in values) or values[2] <= 0 or values[2] > min(values[0], values[3]) or values[1] < max(values[0], values[3]) or min(values[4:]) < 0:
            raise ValueError("分钟源价格或成交量额无效")
        previous = row["day"]
    return rows


def fetch_sources(args):
    pool = load(args.stock_plan)["pool"]
    codes = [code_for(s) for s in pool] + ["sh000001", "sz399001"]
    folder = args.output / "source"; folder.mkdir(parents=True, exist_ok=True)
    if (args.output / "plan.json").exists():
        plan = load(args.output / "plan.json")
        if pool != plan["pool"] or args.interval != plan["interval_minutes"]:
            raise ValueError("请求与冻结股票池或周期不一致，请使用新的输出目录")
        for code, expected in plan["source_files"].items():
            if digest(folder / f"{code}.raw") != expected["raw_sha256"] or digest(folder / f"{code}.json") != expected["normalized_sha256"]:
                raise ValueError("冻结行情已经改变，拒绝用新数据覆盖")
        print(json.dumps({"sources": len(codes), "status": "frozen_sources_verified_without_rewrite"}), flush=True)
        return

    def one(code):
        raw_file = folder / f"{code}.raw"
        metadata_file = folder / f"{code}.metadata.json"
        if raw_file.exists() and metadata_file.exists():
            metadata = load(metadata_file)
            if digest(raw_file) != metadata["raw_sha256"]:
                raise ValueError(f"{code} 原始归档指纹不一致")
            if f"scale={args.interval}" not in metadata["url"]:
                raise ValueError("归档周期与请求不一致，请使用新的输出目录")
            rows = parse_source(raw_file.read_bytes())
        else:
            url = ("https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_data=/"
                   f"CN_MarketDataService.getKLineData?symbol={code}&scale={args.interval}&ma=no&datalen=1970")
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"})
            raw = urllib.request.urlopen(request, timeout=25).read()
            rows = parse_source(raw)
            raw_file.write_bytes(raw)
            metadata = {"symbol": code, "url": url, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "raw_sha256": digest(raw_file), "rows": len(rows), "first": rows[0]["day"], "last": rows[-1]["day"]}
            save(metadata_file, metadata)
        save(folder / f"{code}.json", rows)
        return metadata

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        sources = list(executor.map(one, codes))
    save(args.output / "source_manifest.json", {"interval_minutes": args.interval, "sources": sources})
    print(json.dumps({"sources": len(sources), "interval_minutes": args.interval}, ensure_ascii=False), flush=True)


def timeline(interval):
    return [f"{clock // 60:02}:{clock % 60:02}:00" for clock in list(range(570 + interval, 691, interval)) + list(range(780 + interval, 901, interval))]


def sessions_for(rows):
    sessions = {}
    for row in rows:
        sessions.setdefault(row["day"][:10], []).append(row)
    return sessions


def relative(value, labels):
    if isinstance(value, dict):
        return {k: relative(v, labels) for k, v in value.items()}
    if isinstance(value, list):
        return [relative(v, labels) for v in value]
    return labels.get(value, value) if isinstance(value, str) else value


def prepare(args):
    if (args.output / "plan.json").exists():
        raise ValueError("方案已经冻结，继续执行请使用run/evaluate；新方案使用新目录")
    if args.days <= 0 or args.interval not in [1, 5]:
        raise ValueError("天数必须为正数，分钟周期不受支持")
    pool = load(args.stock_plan)["pool"]
    if len(pool) != 10:
        raise ValueError("当前配对契约固定10只股票；不能静默改变原样本池")
    config = load(args.config)
    connection = database()
    daily_ends = [connection.execute("SELECT max(date) FROM historical_data WHERE symbol=?", (s["symbol"],)).fetchone()[0] for s in pool]
    if any(end is None for end in daily_ends):
        raise ValueError("样本股票缺少日线")
    exit_end = args.last_exit_date or min(daily_ends)
    calendar = [r[0] for r in connection.execute("SELECT DISTINCT date FROM historical_data WHERE date<=? ORDER BY date", (exit_end,))]
    dates = calendar[-(args.days + 2):]
    if len(dates) != args.days + 2 or dates[-1] != exit_end:
        raise ValueError("没有足够交易日及前日背景/次日退出数据")
    codes = [code_for(s) for s in pool] + ["sh000001", "sz399001"]
    all_rows = {code: load(args.output / "source" / f"{code}.json") for code in codes}
    all_sessions = {code: sessions_for(rows) for code, rows in all_rows.items()}
    expected = timeline(args.interval)
    crosschecks = []
    warnings_by_day = {}
    execution_reference = {}
    for code in codes:
        for day in dates:
            rows = all_sessions[code].get(day, [])
            if [r["day"][11:] for r in rows] != expected:
                raise ValueError(f"{code} {day} 缺少完整{args.interval}分钟线，不能凑够天数")
            if code in ["sh000001", "sz399001"]:
                continue
            bar = connection.execute("SELECT * FROM historical_data WHERE symbol=? AND date=?", (code[2:], day)).fetchone()
            if bar is None:
                raise ValueError(f"{code} {day} 缺少日线交叉核验")
            execution_reference.setdefault(code[2:], {})[day] = dict(bar)
            volume = sum(float(r["volume"]) for r in rows)
            amount = sum(float(r["amount"]) for r in rows)
            check = {"symbol": code, "day": day, "bars": len(rows),
                     "close_difference": float(rows[-1]["close"]) - bar["close"],
                     "volume_relative_difference": volume / bar["volume"] - 1 if bar["volume"] else None,
                     "amount_relative_difference": amount / bar["amount"] - 1 if bar["amount"] else None}
            if abs(check["close_difference"]) > .011:
                raise ValueError(f"{code} {day} 分钟收盘与日线不一致，需先核实")
            if volume <= 0 or amount <= 0:
                raise ValueError(f"{code} {day} 没有有效量价，不能作为完整样本")
            if any(abs(check[k]) > .02 for k in ["volume_relative_difference", "amount_relative_difference"]):
                raise ValueError(f"{code} {day} 量额口径差异超过2%，需先核实")
            if any(abs(check[k]) > .005 for k in ["volume_relative_difference", "amount_relative_difference"]):
                warnings_by_day[(code, day)] = (f"分钟汇总相对日线：成交量{check['volume_relative_difference']*100:+.3f}%，"
                                               f"成交额{check['amount_relative_difference']*100:+.3f}%；保留各自真实数据，不用日线倒填分钟。")
            crosschecks.append(check)
    save(args.output / "source_crosschecks.json", crosschecks)
    save(args.output / "execution_reference.json", execution_reference)
    aliases = {s["symbol"]: f"S{i + 1:02}" for i, s in enumerate(pool)}
    folds = [{"previous_date": dates[i - 1], "decision_date": dates[i], "exit_date": dates[i + 1]} for i in range(1, len(dates) - 1)]
    plan = {"version": "paired-volume-price-bars-v2", "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "question": "同一AI读取相同原始量价，增加BigA量价计算结果是否改善判断。",
            "comparison_scope": "量价计算组件，不是完整自动选股及其他评分系统。",
            "days": args.days, "pool": pool, "aliases": aliases, "folds": folds, "arms": ARMS,
            "model": config["model"], "reasoning_effort": config["reasoning_effort"],
            "interval_minutes": args.interval, "decision_time": "14:45:00", "cutoff": "14:44:59",
            "entry_minute": "14:55:00", "exit_minute": "09:40:00", "initial_capital": 50000.0,
            "source": "新浪真实历史分钟K线：量为股，额为元；原始JSONP及指纹归档。",
            "execution_reference_sha256": digest(args.output / "execution_reference.json"),
            "source_files": {code: {"raw_sha256": digest(args.output / "source" / f"{code}.raw"), "normalized_sha256": digest(args.output / "source" / f"{code}.json")} for code in codes},
            "metrics": ["net_return", "net_pnl", "sampled_max_drawdown", "win_rate", "cash_days", "unfilled_days", "latency", "completion_rate"],
            "limitations": ["只有10个交易日，不能证明长期收益优势", "固定当前主题样本池有选池偏差", "使用当前供应商历史版本，匿名化不能完全排除模型记忆", "真实分钟收盘价为成交代理，没有盘口成交保证", "原3日1分钟实验保留，新周期数据不混入旧结果", "已知日线与分钟汇总差异明示，不补造缺失量额", "两组禁止联网，不使用缺少历史公开时点的新闻或财务"],
            "production_hashes": {p: digest(PROJECT / p) for p in ["src-tauri/src/ai/screening/intraday.rs", "src-tauri/src/ai/process.rs", "src-tauri/src/ai/screening/overnight.rs"]}}
    save(args.output / "config.json", config)
    text = {"type": "string"}
    schema = {"type": "object", "additionalProperties": False,
              "required": ["decision", "symbol", "ranked_symbols", "rationale", "positive_evidence", "counter_evidence"],
              "properties": {"decision": {"type": "string", "enum": ["pick", "cash"]}, "symbol": text,
                             "ranked_symbols": {"type": "array", "items": text, "maxItems": 3}, "rationale": text,
                             "positive_evidence": {"type": "array", "items": text, "minItems": 1, "maxItems": 5},
                             "counter_evidence": {"type": "array", "items": text, "minItems": 1, "maxItems": 5}}}
    save(args.output / "schema.json", schema)
    common = {
        "task": "你是A股短线研究AI，只依据给定真实截断量价选择0至1只隔夜候选。关注连续推进、回落承接、再次上行与剩余空间，目标为扣费小波段盈利；不依赖主观大行情预言，不借用记忆中的后续行情。",
        "contract": "当前为D日14:45。pick即按D日14:55的分钟K线收盘价代理买入，D+1日09:40代理卖出，不加本实验未执行的文字条件。沪深主板普通股，100股整手，初始5万元，每笔最多5万元。双边佣金万三最低5元，过户费万分之0.1，每边滑点10bp，卖出印花税万分之5。涨停不假定买入，跌停不假定卖出，成交窗口无量不成交；不递补。允许空仓。",
        "decision_rules": "综合比较量价过程、持续性与反例，不按单一量比或涨跌幅机械选股。缩量不自动证明抛压消失，上涨不要求每根K线放量。不要把当天已实现涨幅当成剩余利润，不编造概率。仅从S01至S10选择，ranked_symbols最多3项；pick时symbol为第一项，cash时symbol为空。中文输出，证据具体，理由简洁。",
        "data_rules": f"证券与日期匿名化，不猜名称或代码。日线为[相对日期,开,高,低,收,成交量股,成交额元]，全部早于D。intraday为真实{args.interval}分钟K线：[结束HHMM,开,高,低,收,本根成交量股,本根成交额元]，不会补造09:30或缺失分钟。只给出14:45之前已结束的K线，指数不计算股票VWAP。两组使用相同数据与执行约束。",
    }
    audits = []
    for fold in folds:
        day, previous = fold["decision_date"], fold["previous_date"]
        folder = args.output / day; visible = folder / "visible_raw"; visible.mkdir(parents=True, exist_ok=True)
        records = []
        for code in codes:
            alias = aliases.get(code[2:], "INDEX_SH" if code == "sh000001" else "INDEX_SZ")
            last = [r for r in all_sessions[code][day] if r["day"][11:] < "14:45:00"]
            old = all_sessions[code][previous]
            save(visible / f"{code}.json", old + last)
            record = {"symbol": alias, "intraday": [], "data_quality": []}
            for label, date, rows in [("D-1", previous, old), ("D", day, last)]:
                record["intraday"].append({"day": label, "bars": [[r["day"][11:16].replace(":", ""), *[float(r[k]) for k in ["open", "high", "low", "close", "volume", "amount"]]] for r in rows]})
                if (code, date) in warnings_by_day:
                    record["data_quality"].append(label + ": " + warnings_by_day[(code, date)])
            if code[2:] in aliases:
                history = connection.execute("SELECT date,open,high,low,close,volume,amount FROM historical_data WHERE symbol=? AND date<? ORDER BY date DESC LIMIT 60", (code[2:], day)).fetchall()[::-1]
                if len(history) != 60 or history[-1]["date"] != previous:
                    raise ValueError(f"{code} {day} 缺少完整历史背景")
                record["daily_history"] = [[f"D-{60-i}", *list(row)[1:]] for i, row in enumerate(history)]
            records.append(record)
        analysis_path = folder / "tool_analysis.json"
        subprocess.run([str(AUDITOR), str(visible), day + "T14:45:00+08:00", str(analysis_path), str(args.interval)], check=True, capture_output=True)
        facts = {}
        for row in load(analysis_path)["records"]:
            code, value = row["symbol"], row["evidence"]
            if value["current"]["missing_bars"] or not value["previous"]["complete"]:
                raise ValueError("生产计算入口报告缺失数据")
            alias = aliases.get(code[2:], "INDEX_SH" if code == "sh000001" else "INDEX_SZ")
            facts[alias] = relative(value, {day: "D", previous: "D-1"})
        for arm in ARMS:
            prompt = {**common, "data": records}
            if arm == ARMS[1]: prompt["calculated_volume_price_facts"] = facts
            path = folder / f"{arm}.prompt.json"; save(path, prompt)
            audits.append({"day": day, "arm": arm, "prompt_sha256": digest(path), "prompt_bytes": path.stat().st_size})
        base = load(folder / f"{ARMS[0]}.prompt.json"); aided = load(folder / f"{ARMS[1]}.prompt.json")
        aided.pop("calculated_volume_price_facts")
        if base != aided: raise ValueError("两组原始输入不一致")
    save(args.output / "input_audit.json", audits)
    save(args.output / "plan.json", plan)
    print(json.dumps({"prepared_days": len(folds), "first_decision": folds[0]["decision_date"], "last_decision": folds[-1]["decision_date"], "last_exit": exit_end, "interval_minutes": args.interval}, ensure_ascii=False), flush=True)


def run_models(args):
    with (args.output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("当前实验已有运行进程，不能重复启动AI调用") from error
        run_locked(args)


def run_locked(args):
    plan = load(args.output / "plan.json")
    arms = plan["arms"]
    for audit in load(args.output / "input_audit.json"):
        if digest(args.output / audit["day"] / f"{audit['arm']}.prompt.json") != audit["prompt_sha256"]:
            raise ValueError("冻结输入已改变，拒绝继续")
    protocol = args.output / "run_protocol.json"
    if protocol.exists():
        original = load(protocol)
        if original["binary_sha256"] != digest(RUNNER) or original["config_sha256"] != digest(args.output / "config.json"):
            raise ValueError("运行入口或模型配置改变，不能混合为同一轮实验")
    else:
        save(protocol, {"started_at": dt.datetime.now(dt.timezone.utc).isoformat(), "binary_sha256": digest(RUNNER),
                        "config_sha256": digest(args.output / "config.json"), "max_parallel_calls": 2, "retries": False})
    progress = []

    def one(day, arm):
        folder = args.output / day / arm; folder.mkdir(exist_ok=True)
        if (folder / "attempt.json").exists():
            return {"day": day, "arm": arm, "status": "completed" if (folder / "reply.json").exists() else "previous_failure_not_retried", "reused": True}
        temporary = folder / "tmp"; temporary.mkdir(exist_ok=True)
        command = [str(RUNNER), "infer", str(args.output / "config.json"), str(args.output / day / f"{arm}.prompt.json"), str(args.output / "schema.json"), str(folder)]
        with (folder / "execution.log").open("w") as log:
            process = subprocess.run(command, cwd=PROJECT, env=dict(os.environ, TMPDIR=str(temporary)), stdout=log, stderr=subprocess.STDOUT, timeout=650)
        return {"day": day, "arm": arm, "status": "completed" if process.returncode == 0 else "failed", "exit_code": process.returncode}

    for i, fold in enumerate(plan["folds"]):
        day = fold["decision_date"]
        print(json.dumps({"starting_day": day, "progress": f"{i+1}/{len(plan['folds'])}"}), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = {executor.submit(one, day, arm): arm for arm in (arms if i % 2 == 0 else arms[::-1])}
            for future in concurrent.futures.as_completed(futures):
                try: result = future.result()
                except Exception as error: result = {"day": day, "arm": futures[future], "status": "failed", "error": str(error)}
                progress.append(result); save(args.output / "progress.json", progress)
                print(json.dumps(result, ensure_ascii=False), flush=True)


def validate_decision(reply, allowed):
    result = reply["response"]
    if result["decision"] not in ["pick", "cash"] or not result["rationale"].strip():
        raise ValueError("无效AI决策")
    ranked = result["ranked_symbols"]
    if len(ranked) > 3 or len(set(ranked)) != len(ranked) or any(s not in allowed for s in ranked):
        raise ValueError("排名超出固定股票池或存在重复")
    if result["decision"] == "cash" and result["symbol"]:
        raise ValueError("空仓结果不应包含交易标的")
    if result["decision"] == "pick" and (not ranked or ranked[0] != result["symbol"] or result["symbol"] not in allowed):
        raise ValueError("交易标的与首选不一致")
    return result


def evaluate(args):
    plan = load(args.output / "plan.json")
    arms = plan["arms"]
    progress = load(args.output / "progress.json")
    if len(progress) != plan["days"] * len(arms):
        raise ValueError("尚未完成全部预定调用，不提前比较收益")
    for code, hashes in plan["source_files"].items():
        if digest(args.output / "source" / f"{code}.json") != hashes["normalized_sha256"]:
            raise ValueError("原始结算数据已改变")
    expected_reference = plan.get("execution_reference_sha256") or load(args.output / "run_protocol.json").get("execution_reference_sha256")
    if expected_reference is None or digest(args.output / "execution_reference.json") != expected_reference:
        raise ValueError("缺少冻结日线执行基准或其内容已改变")
    execution_reference = load(args.output / "execution_reference.json")
    inverse = {alias: symbol for symbol, alias in plan["aliases"].items()}
    names = {s["symbol"]: s["name"] for s in plan["pool"]}
    data = {s["symbol"]: sessions_for(load(args.output / "source" / f"{code_for(s)}.json")) for s in plan["pool"]}

    def point(symbol, date, at):
        bar = next(r for r in data[symbol][date] if r["day"][11:] == at)
        if float(bar["volume"]) <= 0 or float(bar["amount"]) <= 0:
            raise ValueError("预定成交K线没有成交量额")
        return float(bar["close"])

    def pre_close(symbol, date):
        row = execution_reference.get(symbol, {}).get(date)
        if row is None or row["close"] - row["change"] <= 0:
            raise ValueError("缺少真实前收盘基准")
        return row["close"] - row["change"]

    results = []
    for arm in arms:
        cash = plan["initial_capital"]
        curve = [{"at": "initial", "equity": cash}]
        days = []; trades = []; usages = []; unresolved = None
        for fold in plan["folds"]:
            day = fold["decision_date"]; folder = args.output / day / arm
            row = {"date": day, "exit_date": fold["exit_date"], "arm": arm, "net_pnl": 0.0, "equity_before": cash, "equity_after": cash}
            days.append(row)
            if not (folder / "reply.json").exists():
                row.update(status="model_failed", error=load(folder / "error.json") if (folder / "error.json").exists() else "没有完整返回")
                continue
            reply = load(folder / "reply.json")
            row["elapsed_seconds"] = reply["elapsed_seconds"]
            usages.append(reply["usage"])
            try:
                decision = validate_decision(reply, inverse)
            except Exception as error:
                row.update(status="invalid_model_response", error=str(error)); continue
            row["decision"] = decision
            if reply["elapsed_seconds"] > 600:
                row.update(status="late_decision", error="超出14:45至14:55的决策时间预算"); continue
            if unresolved:
                row.update(status="blocked_by_unresolved_position", net_pnl=None, equity_after=None); continue
            if decision["decision"] == "cash":
                row["status"] = "cash"; continue
            symbol = inverse[decision["symbol"]]
            row.update(symbol=symbol, name=names[symbol])
            try:
                base = pre_close(symbol, day)
                previous = float(data[symbol][fold["previous_date"]][-1]["close"])
                if abs(base / previous - 1) > .005: raise ValueError("入场日价格基准变化")
                entry = point(symbol, day, plan["entry_minute"])
                upper = math.floor(base * 1.1 * 100 + .5) / 100
                if entry >= upper - .005: raise ValueError("涨停不假定买入，不递补")
            except Exception as error:
                row.update(status="entry_unfilled", error=str(error)); continue
            try:
                base = pre_close(symbol, fold["exit_date"])
                if abs(base / float(data[symbol][day][-1]["close"]) - 1) > .005: raise ValueError("持有期间价格基准变化")
                exit_price = point(symbol, fold["exit_date"], plan["exit_minute"])
                lower = math.floor(base * .9 * 100 + .5) / 100
                if exit_price <= lower + .005: raise ValueError("跌停不假定卖出")
            except Exception as error:
                unresolved = {"symbol": symbol, "entry_date": day, "entry_price": entry, "reason": str(error)}
                row.update(status="exit_unfilled", net_pnl=None, equity_after=None, error=str(error)); continue
            settlement = json.loads(subprocess.check_output([str(RUNNER), "settle", str(min(cash, plan["initial_capital"])), str(entry), str(exit_price)], text=True))
            if settlement["shares"] == 0:
                row.update(status="insufficient_cash", error=settlement["reason"]); continue
            remaining = cash - settlement["outlay"]
            for date, start, end in [(day, plan["entry_minute"], "15:00:00"), (fold["exit_date"], "09:30:00", plan["exit_minute"])]:
                for bar in data[symbol][date]:
                    if start <= bar["day"][11:] <= end:
                        curve.append({"at": bar["day"], "equity": remaining + settlement["shares"] * float(bar["close"])})
            cash += settlement["net_pnl"]
            curve.append({"at": fold["exit_date"] + " " + plan["exit_minute"] + " after costs", "equity": cash})
            row.update(status="filled_proxy", entry_price=entry, exit_price=exit_price, equity_after=cash, **settlement)
            if abs(settlement["shares"] * (exit_price - entry) - settlement["buy_costs"] - settlement["sell_costs"] - settlement["net_pnl"]) > 1e-7:
                raise ValueError("成交价与费用无法核对净盈亏")
            trades.append(row.copy())
        peak = plan["initial_capital"]; drawdown = 0.0
        for row in curve:
            peak = max(peak, row["equity"]); drawdown = max(drawdown, 1 - row["equity"] / peak)
        times = [row["elapsed_seconds"] for row in days if "elapsed_seconds" in row]
        results.append({"arm": arm, "scheduled_days": len(days), "completed_model_calls": len(usages),
                        "model_failures": sum(r["status"] in ["model_failed", "invalid_model_response", "late_decision"] for r in days),
                        "closed_trades": len(trades), "cash_days": sum(r["status"] == "cash" for r in days),
                        "unfilled_days": sum(r["status"] in ["entry_unfilled", "exit_unfilled", "insufficient_cash"] for r in days),
                        "wins": sum(t["net_pnl"] > 0 for t in trades),
                        "win_rate": sum(t["net_pnl"] > 0 for t in trades) / len(trades) if trades else None,
                        "net_pnl": cash - plan["initial_capital"] if unresolved is None else None,
                        "net_return": cash / plan["initial_capital"] - 1 if unresolved is None else None,
                        "end_equity": cash if unresolved is None else None,
                        "sampled_max_drawdown": drawdown if unresolved is None else None,
                        "mean_model_seconds": statistics.mean(times) if times else None,
                        "input_tokens": sum(u.get("input_tokens", 0) for u in usages),
                        "reasoning_tokens": sum(u.get("reasoning_output_tokens", 0) for u in usages),
                        "days": days, "trades": trades, "equity": curve, "unresolved": unresolved})
    pairs = []
    valid = {"cash", "filled_proxy", "entry_unfilled", "insufficient_cash"}
    for a, b in zip(results[0]["days"], results[1]["days"]):
        usable = a["status"] in valid and b["status"] in valid
        pair = {"date": a["date"], "both_valid_decisions": usable,
                      "same_decision": a.get("decision", {}).get("decision") == b.get("decision", {}).get("decision") and a.get("decision", {}).get("symbol") == b.get("decision", {}).get("symbol") if usable else None,
                      "second_minus_first_pnl": b["net_pnl"] - a["net_pnl"] if usable else None}
        if arms == ARMS: pair["tool_minus_raw_pnl"] = pair["second_minus_first_pnl"]
        pairs.append(pair)
    result = {"evaluated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "plan": plan, "strategies": results,
              "paired_days": pairs, "completed_pairs": sum(p["both_valid_decisions"] for p in pairs),
              "conclusion_limit": f"{plan['days']}个历史日期只是探索样本，不能由短期结果证明长期优劣；任务失败不算策略主动空仓。"}
    save(args.output / "results.json", result)
    labels = plan.get("arm_labels", {ARMS[0]: "AI直接读原始量价", ARMS[1]: "AI＋量价计算工具"})
    percent = lambda v: "待核实" if v is None else f"{v*100:.2f}%"
    money = lambda v: "待核实" if v is None else f"{v:.2f}元"
    rows = []
    for arm in results:
        cells = [labels[arm["arm"]], arm["closed_trades"], arm["cash_days"], arm["unfilled_days"], money(arm["net_pnl"]), percent(arm["net_return"]), percent(arm["sampled_max_drawdown"]), percent(arm["win_rate"]), f"{arm['mean_model_seconds']:.1f}秒" if arm["mean_model_seconds"] is not None else "无返回", arm["model_failures"]]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in cells) + "</tr>")
    details = []
    for a, b in zip(results[0]["days"], results[1]["days"]):
        cells = [a["date"], a.get("name", "空仓/无结果"), a["status"], money(a["net_pnl"]), b.get("name", "空仓/无结果"), b["status"], money(b["net_pnl"])]
        details.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in cells) + "</tr>")
    title = plan.get("comparison_title", "原始量价AI与量价工具辅助AI")
    scope = plan.get("comparison_scope", "量价计算组件对比")
    page = f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>{plan['days']}日量价配对回测</title><style>body{{font:16px/1.7 system-ui;max-width:1300px;margin:30px auto;padding:0 20px}}td,th{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}table{{width:100%;border-collapse:collapse}}</style><h1>{plan['days']}日：{html.escape(title)}</h1><p>固定10股池、同一模型；真实{plan['interval_minutes']}分钟线，14:45决策，14:55代理买入，次日09:40代理卖出，初始资金50,000元。{html.escape(scope)}。周期高低点、最大回撤按收盘采样计算，不覆盖K线内部极值。</p><table><tr><th>方法</th><th>交易</th><th>空仓</th><th>未成交</th><th>净盈亏</th><th>收益率</th><th>采样最大回撤</th><th>交易胜率</th><th>平均用时</th><th>模型失败</th></tr>{''.join(rows)}</table><h2>逐日对照</h2><table><tr><th>日期</th><th>{html.escape(labels[arms[0]])}</th><th>状态</th><th>净盈亏</th><th>{html.escape(labels[arms[1]])}</th><th>状态</th><th>净盈亏</th></tr>{''.join(details)}</table><p>{result['conclusion_limit']}</p><p><a href=results.json>逐笔数据</a> · <a href=plan.json>冻结方案</a> · <a href=source_crosschecks.json>数据交叉核验</a></p></html>"""
    (args.output / "report.html").write_text(page)
    print(json.dumps({"days": plan["days"], "completed_pairs": result["completed_pairs"], "strategies": [{k: a[k] for k in ["arm", "closed_trades", "cash_days", "unfilled_days", "net_pnl", "net_return", "sampled_max_drawdown", "model_failures"]} for a in results]}, ensure_ascii=False), flush=True)


def prepare_rules(args):
    baseline = args.baseline.resolve()
    if (args.output / "plan.json").exists():
        raise ValueError("新规则实验已经冻结，不能覆盖")
    original = load(baseline / "plan.json")
    if original["arms"] != ARMS:
        raise ValueError("请指定原始量价/工具配对实验作为基线")
    policy_file = PROJECT / "resources/strategies/overnight_volume_price.md"
    policy = policy_file.read_text()
    plan = {**original, "version": "priority-volume-price-rules-v1-development",
            "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "arms": ["old_rules", "new_rules"],
            "arm_labels": {"old_rules": "旧规则AI＋工具", "new_rules": "量价结构优先AI＋工具"},
            "comparison_title": "旧规则与量价结构优先规则",
            "comparison_scope": "复用旧工具组的已冻结回答，与新策略说明和结构事实比较；属于已使用历史窗口的研发复核，不是独立样本外收益",
            "baseline": str(baseline), "policy_sha256": digest(policy_file),
            "rule_engine_sha256": digest(PROJECT / "src-tauri/src/ai/volume_price_rules.rs"),
            "intraday_engine_sha256": digest(PROJECT / "src-tauri/src/ai/screening/intraday.rs"),
            "selection_rules": ["three_session_rise", "second_retest", "ma5_cross_ma10"],
            "exit_policy": "fixed_next_morning_0940",
            "limitations": original["limitations"] + ["本轮仍固定早盘退出，只验证选股规则组合，不代表MA5波段持仓退出业绩"]}
    for name in ["config.json", "schema.json", "execution_reference.json", "source_crosschecks.json"]:
        shutil.copy2(baseline / name, args.output / name)
    plan["execution_reference_sha256"] = digest(args.output / "execution_reference.json")
    (args.output / "source").mkdir(exist_ok=True)
    for file in (baseline / "source").iterdir():
        if file.is_file(): shutil.copy2(file, args.output / "source" / file.name)
    inverse = {v:k for k,v in original["aliases"].items()}
    stocks = {s["symbol"]:s for s in original["pool"]}
    db = database(); audits=[]

    def mask(value, labels):
        if isinstance(value, dict): return {k:mask(v,labels) for k,v in value.items()}
        if isinstance(value, list): return [mask(v,labels) for v in value]
        if isinstance(value, str):
            for old,new in labels.items(): value=value.replace(old,new)
        return value

    for fold in original["folds"]:
        day = fold["decision_date"]; folder=args.output/day;folder.mkdir(exist_ok=True)
        old_prompt = load(baseline/day/f"{ARMS[1]}.prompt.json")
        save(folder/"old_rules.prompt.json",old_prompt)
        target=folder/"old_rules";target.mkdir(exist_ok=True)
        for file in (baseline/day/ARMS[1]).iterdir():
            if file.is_file():shutil.copy2(file,target/file.name)
        save(target/"baseline_provenance.json",{"source":str(baseline/day/ARMS[1]),"reply_sha256":digest(baseline/day/ARMS[1]/"reply.json")})
        archived=[]; date_labels={}
        for record in old_prompt["data"]:
            if record["symbol"] not in inverse:continue
            symbol=inverse[record["symbol"]]
            history=[dict(row) for row in db.execute("SELECT * FROM historical_data WHERE symbol=? AND date<? ORDER BY date DESC LIMIT 60",(symbol,day))][::-1]
            expected=[[f"D-{60-i}",*[b[k] for k in ["open","high","low","close","volume","amount"]]] for i,b in enumerate(history)]
            if expected!=record["daily_history"]:raise ValueError("应用日线与原冻结输入不一致，不能混合回放")
            archived.append({"stock":stocks[symbol],"bars":history})
            date_labels[symbol]={b["date"]:f"D-{60-i}" for i,b in enumerate(history)}
            date_labels[symbol].update({day:"D",fold["previous_date"]:"D-1"})
        save(folder/"rules_history.json",{"stocks":archived})
        output=folder/"daily_rules.json"
        subprocess.run([str(RUNNER),"setups",str(folder/"rules_history.json"),fold["previous_date"],str(output)],check=True,capture_output=True)
        rules=load(output)
        if rules["policy_hash"]!=plan["policy_sha256"]:raise ValueError("实际运行程序未包含当前策略正文，请重新构建")
        shutil.copytree(baseline/day/"visible_raw",folder/"visible_raw",dirs_exist_ok=True)
        analysis=folder/"tool_analysis.json"
        subprocess.run([str(AUDITOR),str(folder/"visible_raw"),day+"T14:45:00+08:00",str(analysis),str(original["interval_minutes"])],check=True,capture_output=True)
        facts={}
        for record in load(analysis)["records"]:
            code=record["symbol"];symbol=code[2:]
            alias=original["aliases"].get(symbol,"INDEX_SH" if code=="sh000001" else "INDEX_SZ")
            facts[alias]=mask(record["evidence"],date_labels.get(symbol,{day:"D",fold["previous_date"]:"D-1"}))
            comparable=json.loads(json.dumps(facts[alias]))
            for session in ["previous","current"]:comparable[session].pop("second_retest",None)
            old_fact=json.loads(json.dumps(old_prompt["calculated_volume_price_facts"][alias]))
            for session in ["previous","current"]:old_fact[session].pop("second_retest",None)
            if comparable!=old_fact:raise ValueError("原有量价数值发生变化，不能只按新规则增量解释结果")
        prompt={**old_prompt,"execution_mode":"overnight_fixed_0940","volume_price_policy":policy,
                "calculated_volume_price_facts":facts,
                "volume_price_setups":{original["aliases"][r["stock"]["symbol"]]:mask(r["rules"],date_labels[r["stock"]["symbol"]]) for r in rules["records"]}}
        prompt["decision_rules"]="优先比较三日量价递升、二次回踩守住前低后突破、MA5上穿MA10，按共享volume_price_policy解释平缓程度、确认时间、反例和费用空间。三条分别评价，不要求同时满足；没有命中也可据其他明确量价证据选择，但须说明。新交叉与已有排列分开。当前实验是隔夜固定09:40退出，MA5退出只作波段研究提示，不能改变本轮退出时间。"+old_prompt["decision_rules"]
        save(folder/"new_rules.prompt.json",prompt)
        for arm in plan["arms"]:
            path=folder/f"{arm}.prompt.json";audits.append({"day":day,"arm":arm,"prompt_sha256":digest(path),"prompt_bytes":path.stat().st_size})
    save(args.output/"input_audit.json",audits);save(args.output/"plan.json",plan)
    print(json.dumps({"prepared_rule_comparison_days":plan["days"],"baseline_calls_reused":plan["days"],"new_ai_calls":plan["days"],"policy_hash":plan["policy_sha256"]},ensure_ascii=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "prepare", "prepare-rules", "run", "evaluate", "all"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stock-plan", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--interval", type=int, choices=[1, 5], default=5,
                        help="周期须覆盖14:55和09:40成交时点；默认使用5分钟历史线")
    parser.add_argument("--last-exit-date")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args(); args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    if args.action in ["fetch", "prepare", "all"] and args.stock_plan is None: parser.error("需要--stock-plan以固定股票池")
    if args.action in ["prepare", "all"] and args.config is None: parser.error("需要--config以固定AI连接")
    if args.action=="prepare-rules":
        if args.baseline is None:parser.error("prepare-rules需要--baseline")
        prepare_rules(args)
    if args.action in ["fetch", "all"]: fetch_sources(args)
    if args.action == "prepare" or args.action == "all" and not (args.output / "plan.json").exists(): prepare(args)
    elif args.action == "all":
        frozen = load(args.output / "plan.json")
        if args.days != frozen["days"] or load(args.config) != load(args.output / "config.json") or args.last_exit_date and args.last_exit_date != frozen["folds"][-1]["exit_date"]:
            raise ValueError("请求参数与冻结实验不一致，请使用新的输出目录")
    if args.action in ["run", "all"]: run_models(args)
    if args.action in ["evaluate", "all"]: evaluate(args)


if __name__ == "__main__":
    main()
