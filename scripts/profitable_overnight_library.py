"""冻结并复用本轮真实行情中净盈利的隔夜研究版本，不覆盖原结果或提交证券委托。"""
import argparse
import collections
import datetime as dt
import hashlib
import html
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

from paired_backtest import PROJECT, load, save, digest

LIBRARY = PROJECT / "resources/strategies/profitable_overnight_library.v1.json"
BUNDLE = PROJECT / ".data/frozen-overnight-library-20261109-v1"
BASE = ".data/pit-overnight-20261109-v1"
OV = ".data/oversold-overnight-20261109-v1"
VP = {i: f".data/volume-price-learning-20261109-v{i}" for i in range(1, 8)}
MAIN = "v4__tree3_leaf40_w120_b60_daily_plain__three_losses_pause5"
METRICS = ["valid", "net_pnl", "net_return", "sampled_max_drawdown", "closed_trades", "wins", "costs",
           "ending_cash", "dividend_receivables", "pnl_without_best", "worst_trade", "failures", "unresolved_position"]


def summarize(row):
    return {key: row[key] for key in METRICS}


def build_records():
    records = []
    for tag, source in [("pit", BASE)] + [(f"vp{i}", VP[i]) for i in range(1, 8)]:
        rows = load(PROJECT / source / "results.json")["results"]
        plan = load(PROJECT / source / "protocol.json")
        for original in rows:
            if original["extra_cost_per_side"] or not original["valid"] or original["net_pnl"] <= 0:
                continue
            stress = next(r for r in rows if r["variant"] == original["variant"] and r["extra_cost_per_side"] == .001)
            result = original
            result_file = source + "/results.json"
            engine = "scripts/pit_overnight_research.py" if tag == "pit" else OV + "/settlement-engine-close.py"
            underlying, variant, policy = source, original["variant"], None
            if tag == "vp7":
                underlying = original["source_case"]["source"]
                variant = original["source_case"]["variant"]
                policy = original["risk_policy"]
                engine = source + "/risk-engine.py"
                if original["variant"] == MAIN:
                    result_file = source + "/legal-candidate-results.json"
                    legal = load(PROJECT / result_file)["results"]
                    result = next(r for r in legal if not r["extra_cost_per_side"])
                    stress = next(r for r in legal if r["extra_cost_per_side"])
                    engine = source + "/legal-risk-engine.py"
            underlying_plan = load(PROJECT / underlying / "protocol.json")
            parameters = next((v for v in underlying_plan["variants"] if v["id"] == variant), None)
            if parameters is None:
                parameters = {"id": variant, "selection": "按冻结方案的既定频率，用此前已结算窗口挑选参数；无人达标则空仓",
                              "candidate_parameters": underlying_plan["variants"]}
            row = {"id": "vp-main-v1" if original["variant"] == MAIN else tag + "--" + original["variant"],
                   "study": source, "source_variant": original["variant"], "result_file": result_file,
                   "binding": {"engine": engine, "data_root": source, "orders_root": underlying,
                               "variant": variant, "risk_policy": policy}, "parameters": parameters,
                   "base": summarize(result), "stress": summarize(stress),
                   "execution": {"visible_through": underlying_plan["visible_through"], "decision_at": underlying_plan["decision_at"],
                                 "entry_at": plan["entry_at"], "exit_at": plan["exit_at"], "holding_sessions": plan["holding_sessions"],
                                 "capital": plan["capital"], "max_position_budget": plan["max_position_budget"], "lot": plan["lot"],
                                 "fees": plan["fees"], "limit_rule": underlying_plan["limit_rule"]},
                   "dates": {"first": plan["buy_dates"][0], "last": plan["buy_dates"][-1], "count": len(plan["buy_dates"])},
                   "independent_forward_validation": False,
                   "execution_limit_audited": original["variant"] == MAIN}
            records.append(row)
    # 4日与6日冷静期原本用于敏感性检查；保存正收益事实，但不升级证据等级。
    rows = load(PROJECT / VP[7] / "sensitivity-results.json")["results"]
    main = next(r for r in records if r["id"] == "vp-main-v1")
    for result in rows:
        if result["extra_cost_per_side"] or result["pause_sessions"] == 5 or not result["valid"] or result["net_pnl"] <= 0:
            continue
        days = result["pause_sessions"]
        stress = next(r for r in rows if r["pause_sessions"] == days and r["extra_cost_per_side"] == .001)
        row = json.loads(json.dumps(main))
        row.update(id=f"vp7--three_losses_pause{days}", source_variant="risk_plain", result_file=VP[7] + "/sensitivity-results.json",
                   base=summarize(result), stress=summarize(stress), sensitivity_only=True, execution_limit_audited=True)
        row["binding"].update(engine=VP[7] + "/sensitivity-engine.py", pause_sessions=days)
        records.append(row)
    signatures = {}
    for row in sorted(records, key=lambda r: (r["id"] != "vp-main-v1", r["id"])):
        base, stress = row["base"], row["stress"]
        row["positive_after_stress"] = bool(stress["valid"] and stress["net_pnl"] > 0)
        row["passed_original_research_gate"] = bool(row["positive_after_stress"] and base["closed_trades"] >= 30
                                                     and base["pnl_without_best"] > 0 and base["sampled_max_drawdown"] <= .10)
        row["evidence_status"] = ("research_gate_passed_forward_pending" if row["passed_original_research_gate"]
                                  else "historical_positive_stress_positive" if row["positive_after_stress"]
                                  else "historical_positive_stress_failed")
        signature = hashlib.sha256(json.dumps([base, stress], sort_keys=True).encode()).hexdigest()
        row["same_aggregate_results_as"] = signatures.get(signature)
        signatures.setdefault(signature, row["id"])
    return sorted(records, key=lambda r: (r["id"] != "vp-main-v1", -r["base"]["net_pnl"], r["id"]))


def freeze():
    if LIBRARY.exists() or BUNDLE.exists():
        raise ValueError("已有冻结库，不能覆盖；调整须另存版本")
    records = build_records()
    BUNDLE.mkdir(parents=True)
    files, aliases = {}, {}

    def copy_asset(path):
        path = Path(path)
        if not path.is_absolute():
            path = PROJECT / path
        relative = str(path.relative_to(PROJECT))
        if relative in aliases or relative in files:
            return
        if path.is_symlink():
            real = path.resolve()
            if not real.is_relative_to(PROJECT):
                raise ValueError("研究依赖指向项目外：" + relative)
            copy_asset(real)
            target = BUNDLE / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            destination = BUNDLE / real.relative_to(PROJECT)
            target.symlink_to(os.path.relpath(destination, target.parent), target_is_directory=real.is_dir())
            aliases[relative] = str(real.relative_to(PROJECT))
        elif path.is_dir():
            for child in sorted(path.iterdir()):
                copy_asset(child)
        elif path.is_file():
            target = BUNDLE / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            files[relative] = {"sha256": digest(path), "bytes": path.stat().st_size}
            if digest(target) != files[relative]["sha256"]:
                raise ValueError("复制校验失败：" + relative)
        else:
            raise ValueError("研究依赖不存在：" + relative)

    scripts = ["paired_backtest.py", "screening_backtest.py", "pit_overnight_research.py", "oversold_overnight_research.py",
               "volume_price_learning.py", "volume_price_frequency.py", "volume_price_adaptation.py", "volume_price_late_snapshot.py",
               "volume_price_calibration.py", "volume_price_regularized.py", "volume_price_risk_overlay.py",
               "volume_price_learning_report.py", "profitable_overnight_library.py"]
    for name in scripts:
        copy_asset("scripts/" + name)
    for source in [BASE, OV] + list(VP.values()):
        folder = PROJECT / source
        for name in ["daily", "minutes", "minute-requests.json", "minute-supplement.json", "corporate-actions", "models", "features.json", "labels.json",
                     "protocol.json", "orders.json", "results.json", "freeze.json", "forecast-freeze.json", "orders-freeze.json",
                     "stock-basic.json", "calendar-check.json", "training-validation.json", "training-log.json", "adaptation-history.json",
                     "walk-forward-schedule.json", "settlement-engine-close.py", "closing-price-addendum.json", "learning-engine.py",
                     "risk-engine.py", "legal-risk-engine.py", "sensitivity-engine.py", "legal-candidate-results.json",
                     "legal-order-addendum.json", "sensitivity-results.json", "sensitivity-plan.json", "candidate-verification.json",
                     "verification.json", "source-review.json"]:
            if (folder / name).exists():
                copy_asset(folder / name)
    for name in ["volume_price_learning_candidate.v1.json", "trading_cooldown.v1.json", "preserved_rules.v1.json", "preserved_1500_rules.v1.json"]:
        copy_asset("resources/strategies/" + name)
    for name in ["paired_ai_runner", "volume_price_audit"]:
        copy_asset(".tools/release-target/release/examples/" + name)
    copy_asset(".tools/volume-price-ml-deps")
    runtime = {"python": sys.version, "platform": sys.platform,
               "libraries": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions(path=[str(PROJECT / ".tools/volume-price-ml-deps")])},
               "scope": "保存当前Python模型依赖及原生计算程序；二进制依赖当前操作系统/架构，未验证跨平台运行"}
    save(BUNDLE / "runtime.json", runtime)
    files["runtime.json"] = {"sha256": digest(BUNDLE / "runtime.json"), "bytes": (BUNDLE / "runtime.json").stat().st_size}
    manifest = {"version": "frozen-overnight-assets-v1", "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "files": files, "internal_aliases": aliases, "bytes": sum(r["bytes"] for r in files.values()),
                "source_data_and_models_copied": True, "external_symlinks": False}
    save(BUNDLE / "manifest.json", manifest)
    result = {"version": "profitable-overnight-library-v1", "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
              "scope": "2026-01-05至11-06、203个买入交易日的本轮全样本研究及4/6日冷静期敏感性版本；较早窗口另保留原库，不混算全年",
              "user_direction": "把这些能盈利的的都固定下来，我希望后面能反复使用",
              "bundle": str(BUNDLE.relative_to(PROJECT)), "manifest_sha256": digest(BUNDLE / "manifest.json"),
              "preferred_research_id": "vp-main-v1", "rules": records,
              "counts": {"historical_positive_versions": len(records), "positive_after_stress": sum(r["positive_after_stress"] for r in records),
                         "passed_original_research_gate": sum(r["passed_original_research_gate"] for r in records),
                         "same_aggregate_result_versions": sum(r["same_aggregate_results_as"] is not None for r in records)},
              "reuse_policy": ["按固定ID加载，先校验代码、模型和行情指纹；复跑写新目录。",
                               "固定的是特征、训练窗口、更新频率、排序、门槛、费用与风控；模型按原频率仅用届时已知标签重新拟合，不能永久沿用旧树。",
                               "每次新拟合另存模型及截点；规则改变另建版本，原版及亏损对照保持不变。",
                               "并行规则重复选中同股不叠加收益或仓位；未定义并验证组合算法前，不临时挑当天结果最好的一套。",
                               "连续亏损与暂停状态在各账户持久保存；重启或换模型不清零已有账户风险状态。",
                               "三亏停五是该候选版本的一部分；用户允许另测替代，但本版本复用时不得静默删除。"],
              "limitations": ["全部历史已用于研发；正收益及通过研究门槛均不等于未来盈利或实盘表现。",
                              "72个版本含相同结果的对照，不是72份独立证据；固定股票组也不代表全市场。",
                              "优先候选在额外成本下再扣除最佳交易贡献为负，且4/6日暂停压力收益为负，仍有集中度与参数敏感性。",
                              "除单独核对的候选外，其他版本尚未完成同等限价与行情时效审核，只保存为研究对照。",
                              "收盘代理成交与09:40报价不是券商回执；未部署桌面应用、未启动交易任务。"],
              "legacy_libraries": ["resources/strategies/preserved_rules.v1.json", "resources/strategies/preserved_1500_rules.v1.json"],
              "live_application_changed": False, "real_orders": False}
    save(LIBRARY, result)
    save(BUNDLE / "library.json", result)
    render(result)
    print({"library": str(LIBRARY.relative_to(PROJECT)), **result["counts"], "frozen_files": len(files), "bundle_bytes": manifest["bytes"]}, flush=True)


def verify_assets(library):
    bundle = PROJECT / library["bundle"]
    if digest(bundle / "manifest.json") != library["manifest_sha256"] or load(bundle / "library.json") != library:
        raise ValueError("冻结库或清单被改写")
    manifest = load(bundle / "manifest.json")
    for name, metadata in manifest["files"].items():
        path = bundle / name
        if path.stat().st_size != metadata["bytes"] or digest(path) != metadata["sha256"]:
            raise ValueError("冻结依赖被改写：" + name)
    for alias, target in manifest["internal_aliases"].items():
        if (bundle / alias).resolve() != (bundle / target).resolve() or not (bundle / alias).resolve().is_relative_to(bundle):
            raise ValueError("快照引用越界：" + alias)
    return bundle, manifest


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def replay(library, output, identifier):
    bundle, manifest = verify_assets(library)
    if output.exists() or not output.is_relative_to(PROJECT) or output.is_relative_to(bundle):
        raise ValueError("复跑需项目内的新目录，不能写入冻结快照")
    selected = [r for r in library["rules"] if identifier is None or r["id"] == identifier]
    if not selected:
        raise ValueError("未知固定规则ID")
    output.mkdir(parents=True)
    # 结算只导入已复制且核验的原实现；不受当前研究脚本后续修改影响。
    import_file("screening_backtest", bundle / "scripts/screening_backtest.py")
    import_file("paired_backtest", bundle / "scripts/paired_backtest.py")
    engines, datasets, reports = {}, {}, []
    for i, record in enumerate(selected, 1):
        binding = record["binding"]
        engine_path = bundle / binding["engine"]
        if engine_path not in engines:
            engines[engine_path] = import_file("frozen_engine_" + digest(engine_path)[:12], engine_path)
        engine = engines[engine_path]
        engine.ROOT = bundle / binding["data_root"]
        plan = load(engine.ROOT / "protocol.json")
        key = (str((engine.ROOT / "daily").resolve()), str((engine.ROOT / "minutes").resolve()), digest(engine.ROOT / "minute-supplement.json"))
        if key not in datasets:
            datasets[key] = engine.daily_data(), engine.minute_data()
        daily, minutes = datasets[key]
        source = bundle / binding["orders_root"]
        orders = load(source / "orders.json")
        variant, schedule, kwargs = binding["variant"], None, {}
        if binding["risk_policy"] is not None:
            schedule_raw = load(source / "training-validation.json")["schedule"]
            remapped = {}
            for day in plan["buy_dates"]:
                chosen = schedule_raw[day[:7]]["variant"] if variant == "adaptive" else variant
                order = ({"date": day, "candidate": None, "status": "no_daily_signal"} if chosen is None
                         else {**orders[day][chosen.removesuffix("_plain")], "selected_model_variant": chosen})
                remapped[day] = {"risk": order}
            orders, variant = remapped, "risk_plain"
            kwargs["risk_policy"] = None if binding["risk_policy"] == "none" else binding["risk_policy"]
            if "pause_sessions" in binding:
                kwargs["pause_sessions"] = binding["pause_sessions"]
        elif variant == "adaptive":
            schedule = load(source / "training-validation.json")["schedule"]
        originals = load(bundle / record["result_file"])["results"]
        results = []
        for extra in [0, .001]:
            original = next(r for r in originals if r["variant"] == record["source_variant"] and r["extra_cost_per_side"] == extra
                            and ("pause_sessions" not in binding or r.get("pause_sessions") == binding["pause_sessions"]))
            actual = engine.simulate(variant, plan["buy_dates"], orders, daily, minutes, extra, schedule, **kwargs)
            for key in METRICS:
                if actual[key] != original[key]:
                    raise ValueError(f"{record['id']} {extra} 原入口重放不一致：{key}")
            for key in ["trades", "events", "equity"]:
                if actual[key] != original[key]:
                    raise ValueError(f"{record['id']} {extra} 完整账本重放不一致：{key}")
            for trade in actual["trades"]:
                if trade["entry_time"] != "15:00:00" or trade["exit_time"] != "09:40:00" or plan["calendar"].index(trade["exit_date"]) - plan["calendar"].index(trade["entry_date"]) != 1:
                    raise ValueError("固定隔夜时点不符")
            if summarize(actual) != record["base" if extra == 0 else "stress"]:
                raise ValueError("规则库摘要与原结算不符")
            results.append(actual)
        save(output / (record["id"] + ".json"), {"results": results})
        reports.append({"id": record["id"], "base_pnl": results[0]["net_pnl"], "stress_pnl": results[1]["net_pnl"], "full_ledgers_identical": True})
        if i % 10 == 0 or i == len(selected):
            print({"replayed": i, "total": len(selected)}, flush=True)
    report = {"status": "passed", "library_sha256": digest(LIBRARY), "checked_asset_files": len(manifest["files"]),
              "replayed_rules": len(selected), "accounts": len(selected) * 2, "results": reports,
              "scope": "真实归档行情、冻结原算法及费用入口重放；逐笔交易、全部事件、净值路径及汇总完全一致；不是新的独立盈利证据",
              "at": dt.datetime.now(dt.timezone.utc).isoformat(), "real_orders": 0}
    save(output / "verification.json", report)
    print({"status": "passed", "replayed_rules": len(selected), "accounts": len(selected) * 2, "verification": str((output / "verification.json").relative_to(PROJECT))}, flush=True)


def render(library):
    rows = []
    for r in library["rules"]:
        b, s = r["base"], r["stress"]
        state = "通过研究门槛，待前向" if r["passed_original_research_gate"] else "压力后盈利，证据不足" if r["positive_after_stress"] else "压力后亏损"
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in [r["id"], state, b["closed_trades"], f'{b["net_return"]:.2%}',
                    f'{s["net_return"]:.2%}' if s["valid"] else "未完成", f'{b["sampled_max_drawdown"]:.2%}',
                    f'{b["pnl_without_best"]:.2f}', r["same_aggregate_results_as"] or "—"]) + "</tr>")
    document = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>固定隔夜盈利研究库 v1</title><style>body{font:15px system-ui;margin:30px;color:#172132}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd3dc;text-align:left}td:first-child{max-width:420px;overflow-wrap:anywhere}th{background:#edf3f7}input{padding:9px;width:420px}</style><h1>固定隔夜盈利研究库 v1</h1>'
    document += '<p>固定15:00买入、下一交易日09:40卖出。历史正收益不等于未来盈利；相同结果的版本不是独立样本。</p>'
    document += '<p>' + html.escape(json.dumps(library["counts"], ensure_ascii=False)) + '</p><ul>'
    document += ''.join('<li>' + html.escape(s) + '</li>' for s in library["limitations"]) + '</ul>'
    document += '<p>项目根目录复用：<code>python3 scripts/profitable_overnight_library.py replay --id vp-main-v1 --output .data/profitable-replay-new</code></p>'
    document += '<input id="filter" placeholder="输入规则ID或状态筛选"><table><thead><tr><th>固定ID</th><th>状态</th><th>交易笔数</th><th>净收益</th><th>压力净收益</th><th>采样回撤</th><th>扣除最佳贡献/元</th><th>汇总相同版本</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
    document += '<script>document.getElementById("filter").addEventListener("input",function(){for(const r of document.querySelectorAll("tbody tr"))r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase())})</script></html>'
    LIBRARY.with_suffix(".html").write_text(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "list", "verify", "replay"])
    parser.add_argument("--id")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        return
    library = load(LIBRARY)
    if args.action == "list":
        for row in library["rules"]:
            if args.id is None or row["id"] == args.id:
                print(json.dumps({"id": row["id"], "status": row["evidence_status"], "net_return": row["base"]["net_return"],
                                  "stress_return": row["stress"]["net_return"], "closed_trades": row["base"]["closed_trades"]}, ensure_ascii=False))
    elif args.action == "verify":
        _, manifest = verify_assets(library)
        print({"status": "passed", "files": len(manifest["files"]), "internal_aliases": len(manifest["internal_aliases"])})
    else:
        if args.output is None:
            parser.error("replay需要--output指定项目内的新目录")
        replay(library, args.output.resolve(), args.id)


if __name__ == "__main__":
    main()
