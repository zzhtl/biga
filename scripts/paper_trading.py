"""北京时间的有限期前向模拟。只记账，不连接券商，不把错过的时点倒填为成交。"""
import argparse
import datetime as dt
import fcntl
import hashlib
import html
import json
import math
from pathlib import Path
import re
import subprocess
import time
import urllib.request
from zoneinfo import ZoneInfo

from fetch_screening_history import fetch
from screening_backtest import fee

ROOT = Path(__file__).resolve().parents[1]
ZONE = ZoneInfo("Asia/Shanghai")
DEFAULT_RUN = ROOT / ".data/paper-trading-20261102"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def mainboard(symbol):
    return bool(re.fullmatch(r"(?:600|601|603|605|000|001|002|003)\d{3}", symbol))


def next_session(date):
    # 此有限实验仅涵盖2026年11月；正式计划固定交易日期，不外推未知年度假期。
    value = dt.date.fromisoformat(date) + dt.timedelta(days=1)
    while value.weekday() >= 5:
        value += dt.timedelta(days=1)
    return value.isoformat()


def initialize(run):
    run.mkdir(parents=True, exist_ok=True)
    plan_path = run / "plan.json"
    if not plan_path.exists():
        plan = json.loads((ROOT / "scripts/paper_plan.json").read_text())
        plan["created_at"] = dt.datetime.now(ZONE).isoformat()
        save(plan_path, plan)
    if not (run / "book.json").exists():
        plan = json.loads(plan_path.read_text())
        save(run / "book.json", {"cash": plan["capital"], "position": None, "days": {}, "trades": [], "errors": [], "status": "scheduled"})
    return json.loads(plan_path.read_text()), json.loads((run / "book.json").read_text())


def archive_quote(run, symbol, now):
    prefix = "sh" if symbol.startswith("6") else "sz"
    url = f"https://qt.gtimg.cn/q={prefix}{symbol}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(request, timeout=15).read()
    digest = hashlib.sha256(raw).hexdigest()
    path = run / "quotes" / f"{now:%Y%m%d-%H%M%S}-{symbol}-{digest[:12]}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    fields = raw.decode("gb18030").split('"')[1].split("~")
    quote = {"symbol": fields[2], "name": fields[1], "price": float(fields[3]), "previous_close": float(fields[4]),
             "volume_lots": float(fields[6]), "quoted_at": dt.datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=ZONE).isoformat(),
             "limit_up": float(fields[47]), "limit_down": float(fields[48]), "source_url": url,
             "fetched_at": dt.datetime.now(ZONE).isoformat(), "raw_file": str(path.relative_to(run)), "sha256": digest}
    save(path.with_suffix(".json"), quote)
    return quote


def validate_quote(quote, symbol, now, side):
    if quote["symbol"] != symbol or not mainboard(symbol) or "ST" in quote["name"].upper() or "退" in quote["name"]:
        raise ValueError("报价不是允许交易的沪深主板普通股")
    stamp = dt.datetime.fromisoformat(quote["quoted_at"])
    received = dt.datetime.fromisoformat(quote["fetched_at"]).astimezone(ZONE)
    if stamp.utcoffset() != dt.timedelta(hours=8) or stamp.date() != now.date() or not -5 <= (received-stamp).total_seconds() <= 75:
        raise ValueError("报价时间不属于当前北京时间交易日或已过期，不能补造成交")
    if side == "sell" and not ("09:45" <= stamp.strftime("%H:%M") < "10:00" and received.strftime("%H:%M") < "10:00"):
        raise ValueError("未取得09:45至10:00之前的可核验卖出报价")
    if side == "buy" and stamp.strftime("%H:%M") < "15:00":
        raise ValueError("收盘报价尚未形成，不能用14:59价格冒充收盘")
    for field in ("price", "previous_close", "volume_lots", "limit_up", "limit_down"):
        if not math.isfinite(quote[field]) or quote[field] <= 0:
            raise ValueError("行情缺失、无成交或价格无效")
    if side == "buy" and quote["price"] >= quote["limit_up"] - .005:
        raise ValueError("收盘涨停不假定买入排队成交")
    if side == "sell" and quote["price"] <= quote["limit_down"] + .005:
        raise ValueError("跌停不假定卖出成交，保留持仓")


def capture_quote(run, symbol, now, side):
    # 分钟交界可能仍返回上一分钟缓存；在本分钟内短暂重查，避免直接拖到09:46。
    for attempt in range(4):
        result = archive_quote(run, symbol, now)
        try:
            validate_quote(result, symbol, now, side)
            return result
        except ValueError as error:
            if attempt == 3 or not any(word in str(error) for word in ("报价时间", "报价尚未形成", "未取得09:45")):
                raise
            time.sleep(3)


def ai_quote_review(run, record):
    target = run / "reviews" / f"{record['date']}-{record['side']}"
    target.mkdir(parents=True, exist_ok=True)
    save(target / "input.json", record)
    command = [str(ROOT / "src-tauri/target/debug/examples/paper_quote_review"), str(target / "input.json"), str(target / "output.json")]
    with (target / "execution.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1250)
    if result.returncode:
        raise RuntimeError("AI报价联网核验失败；结构化报价和原始响应已保留，不能声称AI已核验")


def prepare(run, plan, date):
    target = run / "decisions" / date
    target.mkdir(parents=True, exist_ok=True)
    if (target / "attempt.json").exists():
        raise RuntimeError("本日AI已尝试，不自动重复生成或覆盖原始决策")
    data = run / "history"
    data.mkdir(exist_ok=True)
    if not (data / "universe.json").exists():
        source = (ROOT / "src-tauri/examples/fetch_sector_leaders.rs").read_text()
        stocks = []
        groups = re.findall(r'\(\s*"([^"\n]+)",\s*&\[(.*?)\],\s*\)', source, re.S)
        sectors = [re.findall(r'\("(\d{6})", "([^"]+)"\)', body) for _, body in groups]
        for index in range(max(map(len, sectors))):
            for members in sectors:
                if index >= len(members):
                    continue
                symbol, name = members[index]
                if mainboard(symbol) and symbol not in {s["symbol"] for s in stocks}:
                    stocks.append({"symbol": symbol, "name": name, "exchange": "sh" if symbol.startswith("6") else "sz"})
        save(data / "universe.json", stocks[:100])
    # 只导入昨天及以前的数据，生产流程再次按最后已完成交易日截断。
    previous = (dt.date.fromisoformat(date)-dt.timedelta(days=1)).isoformat()
    fetch(data, previous)
    command = [str(ROOT / "src-tauri/target/debug/examples/screening_validation"), str(data), str(target), "live", "api", "--web"]
    if (run / "learning.jsonl").exists():
        command.extend(["--feedback", str(run / "learning.jsonl")])
    with (target / "execution.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=2000)
    if result.returncode or not (target / "report.json").exists():
        raise RuntimeError("生产AI选股未完成，本日不得伪装成有依据的空仓或追补推荐")
    report = json.loads((target / "report.json").read_text())
    if report["dates"][0] != date or report["model"] != plan["model"] or report["discipline"]["version"] != plan["strategy_version"]:
        raise ValueError("AI报告买入日、模型或策略版本与实验计划不一致")
    made = dt.datetime.fromisoformat(report["generated_at"].replace("Z", "+00:00")).astimezone(ZONE)
    if made.date().isoformat() != date or made.strftime("%H:%M") >= plan["decision_deadline"]:
        raise ValueError("AI决策晚于14:57，不能收盘后选股再倒填买入")
    return report


def buy(plan, book, report, quote, now, report_file):
    date = now.date().isoformat()
    if date in book["days"]:
        return None
    picks = report["selection"]["picks"]
    if book["position"]:
        raise ValueError("旧仓未退出，禁止新增持仓")
    if not picks:
        book["days"][date] = {"status": "cash", "reason": report["selection"]["summary"], "report_file": report_file}
        return None
    pick = picks[0]
    validate_quote(quote, pick["symbol"], now, "buy")
    if not pick["entry"]["low"] <= quote["price"] <= pick["entry"]["high"]:
        book["days"][date] = {"status": "cash", "reason": "第一名收盘价超出预定买入区间，不递补", "quote": quote, "report_file": report_file}
        return None
    budget = min(plan["allocation"], book["cash"])
    quantity = math.floor(budget / quote["price"] / 100) * 100
    while quantity > 0 and quantity*quote["price"] + fee(quantity*quote["price"], "buy", plan) > budget:
        quantity -= 100
    if quantity < 100:
        raise ValueError("资金不足以覆盖一手及费用")
    value = quantity*quote["price"]
    costs = fee(value, "buy", plan)
    position = {"symbol": pick["symbol"], "quantity": quantity, "entry_price": quote["price"], "entry_date": date,
                "planned_exit": next_session(date), "buy_costs": costs, "outlay": value+costs,
                "prediction": pick, "report_file": report_file, "entry_quote": quote, "strategy_version": report["discipline"]["version"]}
    book["position"] = position
    book["cash"] -= position["outlay"]
    book["days"][date] = {"status": "bought", "position": position}
    return {"date": date, "side": "buy", "quote": quote, "target_time": "15:00 Asia/Shanghai", "paper_only": True}


def sell(plan, book, quote, now):
    position = book["position"]
    date = now.date().isoformat()
    if not position or date < position["planned_exit"]:
        return None
    validate_quote(quote, position["symbol"], now, "sell")
    # 当前没有公司行动现金流与股数调整记录，发生基准变化时不能硬算收益。
    if abs(quote["previous_close"] / position["entry_price"] - 1) > .005 and date == position["planned_exit"]:
        raise ValueError("卖出日价格基准疑似变化，须核对除权与股数，暂不报告完整收益")
    value = position["quantity"] * quote["price"]
    costs = fee(value, "sell", plan)
    pnl = value-costs-position["outlay"]
    expected = position["prediction"]["forecast"][1]["expected"]
    closed = {**position, "exit_date": date, "exit_price": quote["price"], "exit_quote": quote, "sell_costs": costs,
              "net_pnl": pnl, "net_return": pnl/position["outlay"], "prediction_error": quote["price"]/expected-1,
              "on_time_0945": date == position["planned_exit"] and dt.datetime.fromisoformat(quote["quoted_at"]).strftime("%H:%M") == "09:45",
              "forecast_target": "next_session_open_proxy", "observed_target": "09:45" if dt.datetime.fromisoformat(quote["quoted_at"]).strftime("%H:%M") == "09:45" else "late_morning_exit",
              "label_available_at": max(now, dt.datetime.fromisoformat(quote["fetched_at"])).isoformat()}
    book["trades"].append(closed)
    book["cash"] += value-costs
    book["position"] = None
    book["days"][position["entry_date"]]["status"] = "closed"
    return {"date": date, "side": "sell", "quote": quote, "target_time": "09:45 Asia/Shanghai", "paper_only": True}


def publish(run, plan, book, now):
    complete = now.date().isoformat() >= plan["final_exit_date"] and now.strftime("%H:%M") >= "10:00"
    missing = [date for date in plan["buy_dates"] if book["days"].get(date, {}).get("status") in (None, "missed", "error")]
    valid = not missing and not book["position"]
    book["status"] = ("completed" if valid else "incomplete") if complete else ("scheduled" if now.date().isoformat() < plan["buy_dates"][0] else "running")
    save(run / "book.json", book)
    save(run / "summary.json", {"status": book["status"], "as_of": now.isoformat(), "paper_only": True,
        "planned_days": len(plan["buy_dates"]), "closed_trades": len(book["trades"]), "cash": book["cash"],
        "realized_pnl": sum(t["net_pnl"] for t in book["trades"]), "final_net_return": book["cash"]/plan["capital"]-1 if complete and valid else None,
        "missing_or_failed_days": missing, "open_position": book["position"], "limitations": plan["notes"]})
    # 只有结果已经出现的样本才导出标签；预测时点及输入快照与标签可用时点分开。
    with (run / "learning.jsonl").open("w") as file:
        for trade in book["trades"]:
            review_file = run / "reviews" / f"{trade['exit_date']}-sell" / "output.json"
            review = json.loads(review_file.read_text()) if review_file.exists() else None
            file.write(json.dumps({"schema": "paper-learning-v1", "experiment": plan["version"], "model": plan["model"],
                "ai_quote_review": review, "quote_basis": "archived_provider_snapshot_simulated_fill", **trade}, ensure_ascii=False)+"\n")
    rows = ''.join(f"<tr><td>{html.escape(date)}</td><td>{html.escape(book['days'].get(date,{}).get('status','待执行'))}</td></tr>" for date in plan["buy_dates"])
    trades = ''.join(f"<tr><td>{t['symbol']}</td><td>{t['entry_date']}</td><td>{t['exit_quote']['quoted_at']}</td><td>{t['quantity']}</td><td>{t['entry_price']:.2f}</td><td>{t['exit_price']:.2f}</td><td>{t['net_pnl']:.2f}</td></tr>" for t in book["trades"])
    (run / "report.html").write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>10日尾买早卖模拟</title><style>body{{font:16px/1.7 system-ui;max-width:1100px;margin:40px auto}}td,th{{padding:8px;border-bottom:1px solid #ddd}}</style><h1>沪深主板 · 5万元 · 10日模拟</h1><p>北京时间，14:57前固定AI决策，15:00收盘模拟买入，次一交易日09:45卖出。</p><p>状态：{book["status"]}；已平仓 {len(book["trades"])} 笔；已实现扣费盈亏 {sum(t["net_pnl"] for t in book["trades"]):.2f} 元。</p><p>{html.escape(plan["notes"])}</p><table><tr><th>买入日</th><th>执行状态</th></tr>{rows}</table><table><tr><th>代码</th><th>买入日</th><th>卖出报价时间</th><th>股数</th><th>买价</th><th>卖价</th><th>净盈亏</th></tr>{trades}</table><p><a href="summary.json">汇总</a> · <a href="book.json">完整账本与来源</a> · <a href="learning.jsonl">后续评估数据</a></p></html>')


def tick(run, now=None):
    now = (now or dt.datetime.now(ZONE)).astimezone(ZONE)
    plan, book = initialize(run)
    date, clock = now.date().isoformat(), now.strftime("%H:%M")
    if date < plan["buy_dates"][0] or book["status"] in ("completed", "incomplete"):
        return
    records = []
    try:
        if book["position"] and now.weekday() < 5 and "09:45" <= clock < "10:00":
            records.append(sell(plan, book, capture_quote(run, book["position"]["symbol"], now, "sell"), now))
        if date in plan["buy_dates"]:
            target = run / "decisions" / date
            if "14:15" <= clock < "14:40" and date not in book["days"] and not (target / "attempt.json").exists() and not (target / "failed.json").exists():
                try:
                    if book["position"]:
                        raise ValueError("旧仓未退出，暂停新买入计划")
                    peak = max([plan["capital"]] + [plan["capital"]+sum(t["net_pnl"] for t in book["trades"][:i+1]) for i in range(len(book["trades"]))])
                    if book["cash"] <= peak * (1-plan["monthly_drawdown_limit"]):
                        book["days"][date] = {"status": "cash", "reason": "月内已实现净值回撤达到10%，暂停新增买入"}
                    else:
                        prepare(run, plan, date)
                except Exception as error:
                    save(target / "failed.json", {"at": dt.datetime.now(ZONE).isoformat(), "error": str(error)})
                    raise
            if "15:00" <= clock < "15:03" and date not in book["days"]:
                report_file = target / "report.json"
                if not report_file.exists() or (target / "failed.json").exists():
                    raise ValueError("没有收盘前完成且有效的AI决策，本日不模拟买入")
                report = json.loads(report_file.read_text())
                made = dt.datetime.fromisoformat(report["generated_at"].replace("Z", "+00:00")).astimezone(ZONE)
                if report["dates"][0] != date or made.date() != now.date() or made.strftime("%H:%M") >= "14:57":
                    raise ValueError("AI决策过期或形成过晚，禁止倒填买入")
                picks = report["selection"]["picks"]
                quote = capture_quote(run, picks[0]["symbol"], now, "buy") if picks else None
                records.append(buy(plan, book, report, quote, now, str(report_file.relative_to(run))))
        for day in plan["buy_dates"]:
            if (day < date or day == date and clock >= "15:03") and day not in book["days"]:
                book["days"][day] = {"status": "missed", "reason": "未在有效时窗完成，不倒填历史模拟成交"}
    except Exception as error:
        book["errors"].append({"at": now.isoformat(), "error": str(error)})
    # 先保存行情和账本，较慢的AI搜索不能把实际采集时刻改成搜索完成时刻。
    publish(run, plan, book, now)
    for record in filter(None, records):
        try:
            ai_quote_review(run, record)
        except Exception as error:
            book["errors"].append({"at": dt.datetime.now(ZONE).isoformat(), "error": str(error)})
            save(run / "book.json", book)


def scheduled_tick(run):
    _, before = initialize(run)
    errors_before = len(before["errors"])
    tick(run)
    book = json.loads((run / "book.json").read_text())
    new_errors = book["errors"][errors_before:]
    status = {"checked_at": dt.datetime.now(ZONE).isoformat(), "timezone": "Asia/Shanghai",
              "status": book["status"], "paper_only": True, "errors": new_errors}
    save(run / "scheduler-status.json", status)
    print(json.dumps(status, ensure_ascii=False))
    return 1 if new_errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "tick", "status"])
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(ROOT):
        parser.error("实验文件必须放在当前项目内部")
    run.mkdir(parents=True, exist_ok=True)
    with (run / "scheduler.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        if args.action == "tick":
            raise SystemExit(scheduled_tick(run))
        else:
            plan, book = initialize(run)
            if args.action == "init":
                publish(run, plan, book, dt.datetime.now(ZONE))
            print(json.dumps({"timezone": plan["timezone"], "buy_dates": plan["buy_dates"], "final_exit_date": plan["final_exit_date"], "status": book["status"], "closed_trades": len(book["trades"])}, ensure_ascii=False))
