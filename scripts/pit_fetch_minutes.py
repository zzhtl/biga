"""复用已核验原始归档，按实际需要的历史日期补取分钟；不读取收益。"""
import datetime as dt
from pathlib import Path

from paired_backtest import PROJECT, load, save, digest
from pit_overnight_research import ROOT, bs_session, fetch_api, MINUTE_FIELDS


def run():
    requests = load(ROOT / "minute-requests.json")
    calendar = load(ROOT / "protocol.json")["calendar"]
    bs = bs_session()
    try:
        for number, (code, dates) in enumerate(requests.items(), 1):
            target = ROOT / "minutes" / (code + ".json")
            if target.exists():
                continue
            combined, sources = {}, []
            original = PROJECT / ".data/year-research-20261106-v1/stocks" / code[3:] / "minute.api.json"
            if original.exists():
                raw = load(original)
                metadata = load(original.with_name("metadata.json"))
                expected = next(s["sha256"] for s in metadata["sources"] if s["kind"] == "minute")
                if digest(original) != expected or raw["error_code"] != "0" or raw["fields"] != MINUTE_FIELDS.split(","):
                    raise ValueError("原始分钟归档/字段校验失败")
                sources.append({"path": str(original.relative_to(PROJECT)), "sha256": expected, "reuse": True})
                for row in raw["rows"]:
                    if row[0] in dates:
                        combined[row[1]] = row
            existing = {r[0] for r in combined.values()}
            missing = sorted(set(dates) - existing)
            groups = []
            for day in missing:
                # 连续日期合并，最多额外跨2个交易日，避免为了零散选股下载整年无关分钟。
                if groups and calendar.index(day) - calendar.index(groups[-1][-1]) <= 3:
                    groups[-1].append(day)
                else:
                    groups.append([day])
            for days in groups:
                destination = ROOT / "minute-raw" / code / (days[0] + "_" + days[-1] + ".json")
                raw = fetch_api(bs, destination, code, days[0], days[-1], "5")
                sources.append({"path": str(destination.relative_to(PROJECT)), "sha256": digest(destination), "reuse": False})
                for row in raw["rows"]:
                    if row[0] in dates:
                        if row[1] in combined and combined[row[1]] != row:
                            raise ValueError("新旧来源重叠报价冲突")
                        combined[row[1]] = row
            save(target, {"provider": "BaoStock", "queried_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                          "fields": MINUTE_FIELDS.split(","), "rows": [r for _, r in sorted(combined.items())],
                          "error_code": "0", "error_msg": "success", "sources": sources,
                          "requested_dates": dates, "missing_dates": sorted(set(dates) - {r[0] for r in combined.values()})})
            print({"minute_symbols": number, "total": len(requests), "code": code, "needed_days": len(dates),
                   "queries": len(groups), "rows": len(combined), "missing_days": load(target)["missing_dates"]}, flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    run()
