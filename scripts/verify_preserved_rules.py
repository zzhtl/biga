"""校验固定规则的来源指纹，并经原研究入口复跑真实行情；不调用AI或修改交易任务。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from paired_backtest import PROJECT, digest, load, save


def verify(library_path, output):
    library = load(library_path)
    for source in library["verification_sources"]:
        path = PROJECT / source["path"]
        if not path.is_file() or digest(path) != source["sha256"]:
            raise ValueError(f"冻结来源缺失或改变：{path}；不能混用版本")
    if output.exists():
        raise ValueError("验证输出目录已存在；请使用新目录，保留之前的复核记录")
    output.mkdir(parents=True)
    source_result_path = next(PROJECT / source["path"] for source in library["verification_sources"]
                              if source["path"].endswith("/reversal/results.json"))
    source_folder = source_result_path.parent
    shutil.copy2(source_folder / "plan.json", output / "plan.json")
    with (output / "replay.log").open("w") as log:
        subprocess.run([sys.executable, str(PROJECT / "scripts/reversal_research.py"), "run", "--output", str(output)],
                       cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)
    original = load(source_result_path)
    replayed = load(output / "results.json")
    if original != replayed:
        raise ValueError("原研究入口复跑与冻结结果不同；不能认定冻结成功")
    rules = []
    for rule in library["rules"]:
        result = next(row for row in replayed["results"] if row["variant"] == rule["execution_binding"])
        expected = rule["evaluation"]
        if (result["trailing_windows"] != expected["trailing_net_returns"]
                or result["net_pnl"] != expected["net_pnl"]
                or result["closed_trades"] != expected["closed_trades"]
                or not result["qualifies_holding_and_data"]):
            raise ValueError(f"固定规则摘要与真实回放不一致：{rule['id']}")
        rules.append({"id": rule["id"], "net_pnl": result["net_pnl"], "closed_trades": result["closed_trades"],
                      "trailing_net_returns": result["trailing_windows"], "reproduced": True})
    case_path = next(PROJECT / source["path"] for source in library["verification_sources"]
                     if source["path"].endswith("close-selection-20261105/selection.json"))
    case = load(case_path)
    close_path = next(PROJECT / source["path"] for source in library["verification_sources"]
                      if source["path"].endswith("qiming-audit/close.json"))
    current = load(close_path)["records"][0]["evidence"]["current"]
    for key in ["last", "vwap", "minutes_above_vwap_fraction", "same_time_volume_ratio"]:
        if current[key] != case["evidence"]["evidence"]["current"][key]:
            raise ValueError("启明星辰原始记录与生产入口复算不一致")
    report = {"library_version": library["library_version"], "library_sha256": digest(library_path),
              "all_original_variants_reproduced": len(replayed["results"]), "preserved_rules": rules,
              "qiming_raw_and_production_facts_match": True, "qiming_after_close_limitation_preserved": True,
              "live_strategy_activated": False, "real_orders_submitted": False}
    save(output / "preservation-verification.json", report)
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=PROJECT / "resources/strategies/preserved_rules.v1.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(PROJECT):
        parser.error("验证输出必须位于本项目目录内部")
    verify(args.library.resolve(), output)


if __name__ == "__main__":
    main()
