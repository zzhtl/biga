"""为固定股票组的跨窗口复测读取真实历史分钟、日线及指数价格，不按收益筛选数据。"""
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from paired_backtest import PROJECT, load, save


def stock_history(task):
    root_text, stock, begin, end = task
    root = Path(root_text)
    sys.path.insert(0, str(PROJECT / ".tools/baostock-deps"))
    import baostock as bs
    symbol = stock["symbol"]
    folder = root / "stocks" / symbol
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "metadata.json"
    if output.exists():
        return load(output)
    if any(folder.iterdir()):
        failed = root / "failed-attempts" / (symbol + "-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
        failed.parent.mkdir(exist_ok=True)
        folder.rename(failed)
        folder.mkdir()
    logged = bs.login()
    if logged.error_code != "0":
        raise RuntimeError(f"BaoStock登录失败：{logged.error_code} {logged.error_msg}")
    result = {"stock": stock, "provider": "BaoStock", "client_version": "0.9.4", "frequency": "5", "adjustflag": "3",
              "queried_at": dt.datetime.now(dt.timezone.utc).isoformat(), "sources": []}
    try:
        for kind, start, frequency, fields in [
            ("daily", "2025-01-01", "d", "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,pctChg,isST"),
            ("minute", begin, "5", "date,time,code,open,high,low,close,volume,amount,adjustflag"),
        ]:
            rs = bs.query_history_k_data_plus(stock["exchange"] + "." + symbol, fields,
                                             start_date=start, end_date=end, frequency=frequency, adjustflag="3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            response = {"query": {"code": stock["exchange"] + "." + symbol, "fields": fields, "start": start, "end": end,
                                   "frequency": frequency, "adjustflag": "3"},
                        "error_code": rs.error_code, "error_msg": rs.error_msg, "fields": rs.fields, "rows": rows}
            raw_path = folder / f"{kind}.api.json"
            save(raw_path, response)
            if rs.error_code != "0" or not rows:
                raise ValueError(f"{symbol} {kind} 未返回完整可用结果：{rs.error_code} {rs.error_msg}")
            result["sources"].append({"kind": kind, "path": str(raw_path.relative_to(root)),
                                      "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(), "rows": len(rows)})
        daily = load(folder / "daily.api.json")
        bars, status = [], {}
        for values in daily["rows"]:
            row = dict(zip(daily["fields"], values))
            status[row["date"]] = {"tradestatus": row["tradestatus"], "isST": row["isST"]}
            if any(row[key] == "" for key in ["open", "high", "low", "close", "preclose", "volume", "amount"]):
                continue
            close, prior = float(row["close"]), float(row["preclose"])
            bars.append({"symbol": symbol, "date": row["date"], "open": float(row["open"]), "high": float(row["high"]),
                         "low": float(row["low"]), "close": close, "volume": round(float(row["volume"])),
                         "amount": float(row["amount"]), "change": close - prior,
                         "change_percent": float(row["pctChg"]) if row["pctChg"] else (close / prior - 1) * 100,
                         "amplitude": (float(row["high"]) - float(row["low"])) / prior * 100,
                         "turnover_rate": float(row["turn"]) if row["turn"] else 0.0, "volume_ratio": 0.0})
        minute = load(folder / "minute.api.json")
        normalized = []
        for values in minute["rows"]:
            row = dict(zip(minute["fields"], values))
            at = dt.datetime.strptime(row["time"][:14], "%Y%m%d%H%M%S")
            if at.date().isoformat() != row["date"] or row["code"] != stock["exchange"] + "." + symbol:
                raise ValueError("历史分钟证券代码或时间不一致")
            normalized.append({"day": at.strftime("%Y-%m-%d %H:%M:%S"),
                               **{key: row[key] for key in ["open", "high", "low", "close", "volume", "amount"]}})
        save(folder / "history.json", {"stock": stock, "bars": bars, "status": status,
                                       "field_notes": "volume_ratio沿用旧输入结构的未提供占位0，不用于本轮规则；涨跌额和振幅由实际前收及价格计算。"})
        save(folder / "minute.json", normalized)
        result.update(first_minute=normalized[0]["day"], last_minute=normalized[-1]["day"],
                      daily_sha256=hashlib.sha256((folder / "history.json").read_bytes()).hexdigest(),
                      minute_sha256=hashlib.sha256((folder / "minute.json").read_bytes()).hexdigest())
        save(output, result)
        return result
    finally:
        bs.logout()


def index_history(root, code, begin, end):
    folder = root / "indices" / code
    folder.mkdir(parents=True, exist_ok=True)
    cursor = end.replace("-", "") + "1501"
    earliest_required = begin.replace("-", "") + "0935"
    rows, pages = {}, []
    for page in range(40):
        path = folder / f"{cursor}.api.json"
        url = f"https://ifzq.gtimg.cn/appstock/app/kline/mkline?param={code},m5,{cursor},320"
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(request, timeout=25).read()
            path.write_bytes(raw)
        data = load(path)
        if data.get("code") != 0:
            raise ValueError(f"指数 {code} 返回错误")
        batch = data.get("data", {}).get(code, {}).get("m5", [])
        if not batch:
            raise ValueError(f"指数 {code} 在{cursor}之前没有数据，不能补造")
        for row in batch:
            if row[0] in rows and rows[row[0]] != row:
                raise ValueError("指数分页重叠报价不一致")
            rows[row[0]] = row
        first = min(row[0] for row in batch)
        pages.append({"url": url, "path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "rows": len(batch), "first": first, "last": max(row[0] for row in batch)})
        if first <= earliest_required:
            break
        if first >= cursor:
            raise ValueError("指数分页没有向更早时点推进")
        cursor = first
    else:
        raise ValueError("指数分页未覆盖预定窗口")
    normalized = [{"day": dt.datetime.strptime(row[0], "%Y%m%d%H%M").strftime("%Y-%m-%d %H:%M:%S"),
                   "open": row[1], "close": row[2], "high": row[3], "low": row[4], "volume": row[5]}
                  for key, row in sorted(rows.items()) if begin.replace("-", "") <= key[:8] <= end.replace("-", "")]
    save(folder / "minute.json", normalized)
    metadata = {"code": code, "source": "腾讯历史5分钟指数价格", "amount_available": False,
                "note": "原始接口无成交额，不填0、不计算VWAP；本轮指数条件只使用真实前收与14:40价格涨幅。",
                "pages": pages, "rows": len(normalized), "minute_sha256": hashlib.sha256((folder / "minute.json").read_bytes()).hexdigest()}
    save(folder / "metadata.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kind", choices=["stocks", "indices"], required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = load(root / "protocol.json")
    baseline = load(PROJECT / plan["baseline_protocol_path"])
    begin = min(window["previous_context_date"] for window in plan["windows"])
    end = max(window["final_exit_date"] for window in plan["windows"])
    results = []
    if args.kind == "stocks":
        tasks = [(str(root), stock, begin, end) for stock in baseline["pool"]]
        with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
            futures = {executor.submit(stock_history, task): task[1]["symbol"] for task in tasks}
            for future in concurrent.futures.as_completed(futures):
                symbol = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = {"symbol": symbol, "error": str(error)}
                results.append(result)
                save(root / "stock-download-progress.json", results)
                print(json.dumps({"symbol": symbol, "complete": "error" not in result, "progress": len(results),
                                  "error": result.get("error")}, ensure_ascii=False), flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            for result in executor.map(lambda code: index_history(root, code, begin, end), ["sh000001", "sz399001"]):
                results.append(result)
                print(json.dumps({"index": result["code"], "rows": result["rows"], "pages": len(result["pages"])}), flush=True)
        save(root / "index-download-progress.json", results)


if __name__ == "__main__":
    main()
