"""本次交易日的真实5分钟行情时效检查；只取数，不生成证券委托。"""
import datetime as dt
import hashlib
from pathlib import Path
import time
import urllib.request
from zoneinfo import ZoneInfo

from paired_backtest import PROJECT, parse_source, save

ZONE = ZoneInfo("Asia/Shanghai")


def main():
    day = dt.datetime.now(ZONE).date()
    root = PROJECT / ".data" / ("live-bar-timing-" + day.strftime("%Y%m%d"))
    root.mkdir(exist_ok=True)
    clocks, codes = ["14:40:00", "14:55:00"], ["sh600050", "sh601138", "sz002230"]
    save(root / "plan.json", {"created_at": dt.datetime.now(ZONE).isoformat(), "codes": codes, "bar_clocks": clocks,
                              "seconds_after_bar": [5, 30, 60, 90], "scope": "本次真实接口时效检查，非定时服务，不修改应用、不发委托", "pid": __import__("os").getpid()})
    records = []
    for clock in clocks:
        target = dt.datetime.fromisoformat(day.isoformat() + "T" + clock).replace(tzinfo=ZONE)
        for offset in [5, 30, 60, 90]:
            planned = target + dt.timedelta(seconds=offset)
            if dt.datetime.now(ZONE) > planned + dt.timedelta(seconds=5):
                records.append({"planned_at": planned.isoformat(), "status": "missed_not_backfilled"})
                continue
            while dt.datetime.now(ZONE) < planned:
                time.sleep(min(30, max(.05, (planned - dt.datetime.now(ZONE)).total_seconds())))
            for code in codes:
                url = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_data=/CN_MarketDataService.getKLineData?symbol=" + code + "&scale=5&ma=no&datalen=1970"
                started = dt.datetime.now(ZONE)
                record = {"code": code, "target_bar": target.strftime("%Y-%m-%d %H:%M:%S"), "planned_at": planned.isoformat(), "started_at": started.isoformat(), "url": url}
                try:
                    raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"}), timeout=15).read()
                    received = dt.datetime.now(ZONE)
                    path = root / (code + "-" + clock.replace(":", "") + "-" + str(offset) + ".raw")
                    path.write_bytes(raw)
                    rows = parse_source(raw)
                    actual = next((r for r in rows if r["day"] == record["target_bar"]), None)
                    record.update(received_at=received.isoformat(), seconds_after_bar=(received - target).total_seconds(),
                                  status="target_bar_visible" if actual else "target_bar_not_visible", target_values=actual,
                                  latest_response_bar=rows[-1]["day"], raw_file=path.name, sha256=hashlib.sha256(raw).hexdigest())
                except Exception as error:
                    record.update(status="request_failed", error=str(error), received_at=dt.datetime.now(ZONE).isoformat())
                records.append(record)
                save(root / "observations.json", records)
                print({k: record.get(k) for k in ["code", "target_bar", "received_at", "status", "seconds_after_bar"]}, flush=True)
    save(root / "completed.json", {"at": dt.datetime.now(ZONE).isoformat(), "requests": len(records), "paper_orders": 0, "real_orders": 0})


if __name__ == "__main__":
    main()
