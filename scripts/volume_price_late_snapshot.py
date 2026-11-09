"""量价信息截点对照：14:55完整分钟、14:56决策、15:00收盘代理成交。"""
import argparse
import collections
import datetime as dt
import importlib.util
import math
from pathlib import Path
import shutil
import subprocess

import volume_price_learning as base
from paired_backtest import PROJECT, AUDITOR, load, save, digest, timeline
from screening_backtest import tradable

SOURCE = PROJECT / ".data/volume-price-learning-20261109-v2"
DATA = PROJECT / ".data/volume-price-learning-20261109-v1"
OV = PROJECT / ".data/oversold-overnight-20261109-v1"
ROOT = PROJECT / ".data/volume-price-learning-20261109-v4"


def freeze():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "protocol.json").exists():
        raise ValueError("晚截点对照已冻结")
    plan = load(SOURCE / "protocol.json")
    plan.update(version="volume-price-late-snapshot-v4", frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                visible_through="14:55:00", decision_at="14:56:00",
                comparison="与v2保持候选、48组模型参数、更新频率、复核门槛及15:00/次日09:40执行不变，仅把当日量价信息从14:40移到14:55。限价和股数改由14:55已知价格确定。",
                limit_rule="floor(14:55价格*1.01*100)/100；14:56固定参数，收盘集合竞价15:00代理成交。不得把15:00结果用于14:56判断。",
                timing_limit="计算截点不是券商下单回执；真实接入仍须核验14:55分时到达延迟与集合竞价提交时窗。")
    save(ROOT / "protocol.json", plan)
    for name in ["daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions", "calendar-check.json"]:
        (ROOT / name).symlink_to(DATA / name, target_is_directory=(DATA / name).is_dir())
    save(ROOT / "initial-freeze.json", {"source_features_sha256": digest(DATA / "features.json"), "source_labels_sha256": digest(DATA / "labels.json"),
                                       "source_protocol_sha256": digest(SOURCE / "protocol.json"), "protocol_sha256": digest(ROOT / "protocol.json"), "script_sha256": digest(Path(__file__))})
    print({"snapshot_frozen": "14:55", "decision": "14:56", "entry": "15:00", "variants": len(plan["variants"])}, flush=True)


def prepare():
    import statistics
    base.ROOT = ROOT
    engine = base.settlement()
    plan, daily, minutes = load(ROOT / "protocol.json"), engine.daily_data(), engine.minute_data()
    old_features, labels = load(DATA / "features.json"), load(DATA / "labels.json")
    label_index = {(r["date"], r["code"]): r for r in labels}
    grouped = collections.defaultdict(list)
    for row in old_features:
        grouped[row["date"]].append(row)
    shortlists = load(OV / "shortlists.json")
    output, updated_labels = [], []
    for day, originals in grouped.items():
        prior = plan["calendar"][plan["calendar"].index(day) - 1]
        folder = ROOT / "visible" / day
        prefix_rows = {}
        for row in originals:
            code = row["code"]
            current = [r for r in minutes[code].get(day, []) if r["day"][11:] <= "14:55:00"]
            previous = minutes[code].get(prior, [])
            assert [r["day"][11:] for r in current] == [t for t in timeline(5) if t <= "14:55:00"]
            save(folder / (code.replace(".", "") + ".json"), previous + current)
            prefix_rows[code] = current
        facts_path = ROOT / "production" / (day + ".json")
        facts_path.parent.mkdir(exist_ok=True)
        subprocess.run([str(AUDITOR), str(folder), day + "T14:56:00+08:00", str(facts_path), "5"], check=True, capture_output=True)
        facts = {r["symbol"][:2] + "." + r["symbol"][2:]: r["evidence"]["current"] for r in load(facts_path)["records"]}
        day_features, market = [], []
        liquid = {r["code"] for r in shortlists[day]["shortlists"]["dayflush"]}
        for old in originals:
            code, rows, f = old["code"], prefix_rows[old["code"]], facts[old["code"]]
            assert f["date"] == day and f["through"] == "1455"
            previous = float(daily[code][day]["preclose"])
            price, old_price = float(rows[-1]["close"]), old["order"]["visible_last"]
            old_values = old["features"]
            ma5, ma20 = old_price / (1 + old_values["last_vs_ma5"]), old_price / (1 + old_values["last_vs_ma20"])
            prior_high = old_price * (1 + old_values["room_to_prior_high"])
            atr = old_values["atr_fraction"] * previous
            volume = sum(float(r["volume"]) for r in rows)
            previous_rows = [r for r in minutes[code][prior] if r["day"][11:] <= "14:55:00"]
            previous_volume = sum(float(r["volume"]) for r in previous_rows)
            tail = [r for r in rows if r["day"][11:] > "14:25:00"]
            previous_tail = [r for r in previous_rows if r["day"][11:] > "14:25:00"]
            low, high = min(float(r["low"]) for r in rows), max(float(r["high"]) for r in rows)
            up = sum(float(r["volume"]) for r in rows if float(r["close"]) > float(r["open"]))
            down = sum(float(r["volume"]) for r in rows if float(r["close"]) < float(r["open"]))
            times = {r["day"][11:]: r for r in rows}
            values = {**old_values, "day_change": price / previous - 1, "vwap_distance": price / f["vwap"] - 1,
                      "tail30": f["last_30_minutes"]["change_pct"] / 100, "tail60": price / float(times["13:55:00"]["close"]) - 1,
                      "afternoon": price / float(times["11:30:00"]["close"]) - 1,
                      "range_position": (price - low) / (high - low) if high > low else .5, "from_high": price / high - 1,
                      "from_low_atr": (price - low) / atr, "range_atr": (high - low) / atr, "volume_ratio": volume / previous_volume,
                      "tail_volume_ratio": sum(float(r["volume"]) for r in tail) / max(sum(float(r["volume"]) for r in previous_tail), 1),
                      "up_volume_fraction": up / volume, "up_down_volume": (up - down) / volume,
                      "last_vs_ma5": price / ma5 - 1, "last_vs_ma20": price / ma20 - 1, "room_to_prior_high": prior_high / price - 1}
            known_bar = {"close": price, "change": price - previous, "volume": float(rows[-1]["volume"]), "amount": float(rows[-1]["amount"])}
            order = {**old["order"], "visible_through": day + " 14:55:00", "decision_at": day + " 14:56:00",
                     "visible_last": price, "vwap": f["vwap"], "limit_price": math.floor(price * 1.01 * 100 + 1e-8) / 100,
                     "status": "ready" if tradable(known_bar, code[3:], "buy", price) else "visible_untradeable",
                     "gate_reclaim": price > f["vwap"] and values["tail30"] > 0}
            item = {**old, "known_at": day + " 14:55:00", "features": values, "order": order,
                    "production_facts_sha256": digest(facts_path), "visible_input_sha256": digest(folder / (code.replace(".", "") + ".json"))}
            day_features.append(item)
            if code in liquid:
                market.append(values)
            label = dict(label_index[(day, code)])
            bar = engine.normalize_bar(code, daily[code][day])
            entry_row = next(r for r in minutes[code][day] if r["day"].endswith("15:00:00"))
            label["entry_fillable"] = (bar["close"] <= order["limit_price"] + 1e-8
                                       and tradable({**bar, "volume": float(entry_row["volume"]), "amount": float(entry_row["amount"])}, code[3:], "buy", bar["close"]))
            updated_labels.append(label)
        assert market
        for row in day_features:
            row["features"].update(liquid_breadth=statistics.mean(r["day_change"] > 0 for r in market),
                                   liquid_median_change=statistics.median(r["day_change"] for r in market),
                                   liquid_median_volume_ratio=statistics.median(r["volume_ratio"] for r in market))
            assert set(row["features"]) == set(base.FEATURES)
        output.extend(day_features)
        if plan["buy_dates"].index(day) % 20 == 0:
            print({"prepared_late_through": day, "rows": len(output)}, flush=True)
    save(ROOT / "features.json", output)
    save(ROOT / "labels.json", updated_labels)
    engine_path = ROOT / "learning-engine.py"
    original = PROJECT / "scripts/volume_price_frequency.py"
    # 模型算法不变；只修正空仓订单的说明性截点，真实候选订单来自新特征。
    engine_path.write_text(original.read_text().replace('day + " 14:40:00"', 'day + " 14:55:00"'))
    save(ROOT / "freeze.json", {"features_sha256": digest(ROOT / "features.json"), "labels_sha256": digest(ROOT / "labels.json"),
                               "protocol_sha256": digest(ROOT / "protocol.json"), "script_sha256": digest(engine_path),
                               "parent_engine_sha256": digest(original), "feature_builder_sha256": digest(Path(__file__))})
    print({"late_features_ready": len(output)}, flush=True)


def run():
    path = ROOT / "learning-engine.py"
    assert digest(path) == load(ROOT / "freeze.json")["script_sha256"]
    spec = importlib.util.spec_from_file_location("volume_price_late_engine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "prepare", "run"])
    globals()[parser.parse_args().action]()
