"""下载公开、不复权日线；原始响应只追加，已完成历史只补缺失区间。"""
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def fetch(output: Path, end: str):
    output.mkdir(parents=True, exist_ok=True)
    raw_dir = output / "raw"
    raw_dir.mkdir(exist_ok=True)
    universe_file = output / "universe.json"
    if universe_file.exists():
        universe = json.loads(universe_file.read_text())
    else:
        source = (ROOT / "src-tauri/examples/fetch_sector_leaders.rs").read_text()
        groups = re.findall(r'\(\s*"([^"\n]+)",\s*&\[(.*?)\],\s*\)', source, re.S)
        sectors = [(name, re.findall(r'\("(\d{6})", "([^"]+)"\)', body)) for name, body in groups]
        universe = []
        for i in range(max(len(members) for _, members in sectors)):
            for category, members in sectors:
                if i < len(members) and len(universe) < 100:
                    symbol, name = members[i]
                    universe.append(dict(symbol=symbol, name=name, exchange="sh" if symbol.startswith("6") else "sz", category=category))
        if len(universe) != 100:
            raise ValueError("未能从仓库预设板块清单确定100只固定候选")
        universe_file.write_text(json.dumps(universe, ensure_ascii=False, indent=2))

    def one(stock):
        symbol = stock["symbol"]
        path = output / f"history-{symbol}.json"
        previous = json.loads(path.read_text()) if path.exists() else {"stock": stock, "bars": [], "sources": []}
        begin = "2025-01-01"
        if previous["bars"]:
            begin = (dt.date.fromisoformat(previous["bars"][-1]["date"]) + dt.timedelta(days=1)).isoformat()
        if begin > end:
            return dict(symbol=symbol, fetched=False, bars=len(previous["bars"]), last=previous["bars"][-1]["date"])
        count = 640 if not previous["bars"] else min(640, (dt.date.fromisoformat(end) - dt.date.fromisoformat(begin)).days + 3)
        query = dict(secid=("1." if stock["exchange"] == "sh" else "0.") + symbol,
                     fields1="f1,f2,f3,f4,f5,f6", fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                     klt="101", fqt="0", end="20500101", lmt=count)
        url = "https://push2his.eastmoney.com/api/qt/stock/kline/get?" + urllib.parse.urlencode(query, safe=",")
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        time.sleep(1.0)
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
        sha = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw).get("data")
        if not data or not data.get("klines"):
            raise ValueError(f"{symbol} {begin}..{end} 无日线数据")
        artifact = raw_dir / f"{symbol}-{begin}-{end}-{sha[:12]}.json"
        if not artifact.exists():
            artifact.write_bytes(raw)
        bars = {b["date"]: b for b in previous["bars"]}
        for row in data["klines"]:
            values = row.split(",")
            date = values[0]
            if date < begin or date > end:
                continue
            opening, close, high, low, volume, amount, amplitude, change_percent, change, turnover = map(float, values[1:11])
            if not (0 < low <= min(opening, close) <= max(opening, close) <= high) or amount < 0 or volume < 0:
                raise ValueError(f"{symbol} {date} 行情价格/成交量无效")
            bars.setdefault(date, dict(symbol=symbol, date=date, open=opening, close=close, high=high, low=low,
                                       volume=round(volume * 100), amount=amount, amplitude=amplitude,
                                       turnover_rate=turnover, volume_ratio=0.0, change_percent=change_percent, change=change))
        previous["stock"] = {**stock, "name": data["name"]}
        previous["bars"] = sorted(bars.values(), key=lambda b: b["date"])
        previous["sources"].append(dict(provider="eastmoney", url=url, fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(), sha256=sha, raw_file=str(artifact.relative_to(output))))
        path.write_text(json.dumps(previous, ensure_ascii=False, indent=2))
        return dict(symbol=symbol, fetched=True, bars=len(bars), last=previous["bars"][-1]["date"])

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        futures = {executor.submit(one, stock): stock for stock in universe}
        for future in concurrent.futures.as_completed(futures):
            stock = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = dict(symbol=stock["symbol"], error=str(error))
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    manifest = dict(source="东方财富公开日线，不复权；成交量由手转换为股，成交额为元", requested_end=end,
                    universe_method="仓库fetch_sector_leaders预设9个板块轮流取股，固定100只；不是历史全市场成分池，存在存活者/选池偏差",
                    downloaded_at=dt.datetime.now(dt.timezone.utc).isoformat(), stocks=sorted(results, key=lambda x: x["symbol"]))
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("complete", len(results), "HTTP", sum(x.get("fetched", False) for x in results), "errors", sum("error" in x for x in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end", required=True, help="已完成交易日 YYYY-MM-DD，禁止包含盘中日线")
    args = parser.parse_args()
    fetch(args.output.resolve(), args.end)
