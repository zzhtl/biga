"""逐轮核验量价学习的真实模型、时点隔离与资金账本，保留全部结果。"""
import csv
import html
import json
from pathlib import Path
import re
import sys

from paired_backtest import PROJECT, load, save, digest

PARENT = PROJECT / ".data"
ROOTS = [PARENT / f"volume-price-learning-20261109-v{i}" for i in range(1, 7)]


def run():
    sys.path.insert(0, str(PROJECT / ".tools/volume-price-ml-deps"))
    import numpy as np
    import joblib
    all_rows, verifications, studies = [], {}, []
    for root in ROOTS:
        if not (root / "results.json").exists():
            continue
        plan, result_set, orders = load(root / "protocol.json"), load(root / "results.json")["results"], load(root / "orders.json")
        is_meta = root.name.endswith("v3")
        is_calibrated = root.name.endswith("v5")
        model_root = ROOTS[1] if is_meta else ROOTS[3] if is_calibrated else root
        features = load(model_root / "features.json")
        features_index = {(r["date"], r["code"]): r for r in features}
        feature_names = load(model_root / "protocol.json")["features"]
        assert not set(feature_names) & {"entry_price", "exit_quote", "gross_quote_return", "exit_blocked", "date", "code"}
        checked_predictions, checked_trades = 0, 0
        models, prediction_cache = {}, {}
        cutoff = plan["visible_through"]
        labels = load(model_root / "labels.json")
        label_index = {(r["date"], r["code"]): r for r in labels}
        frozen = load(root / "forecast-freeze.json")
        assert digest(root / "orders.json") == frozen["orders_sha256"]
        if "features_sha256" in frozen:
            assert digest(root / "features.json") == frozen["features_sha256"]
            assert digest(root / "labels.json") == frozen["labels_sha256"]
        for label in labels:
            assert label["known_at"] == plan["calendar"][plan["calendar"].index(label["date"]) + 1] + " 09:40:00"
        assert list(orders) == plan["buy_dates"]
        for day, variants in orders.items():
            for variant, order in variants.items():
                if order["status"] != "ready":
                    continue
                source_variant = order.get("selected_model_variant", variant)
                match = re.match(r"tree(\d+)_leaf(\d+)_w(\d+)_b(\d+)", source_variant)
                ridge = re.match(r"ridge_(absolute|relative)_a(\d+)_w(\d+)_b(\d+)", source_variant)
                assert match or ridge
                if ridge:
                    kind, alpha, window, threshold = ridge.groups()
                    alpha, window, threshold = int(alpha), int(window), int(threshold)
                else:
                    depth, leaf, window, threshold = map(int, match.groups())
                before = order.get("model_before")
                if ridge:
                    model_path = model_root / "models" / before / f"{kind}-a{alpha}-w{window}.joblib"
                elif model_root.name.endswith("v1"):
                    model_path = model_root / "models" / day[:7] / f"d{depth}-l{leaf}-w{window}.joblib"
                else:
                    model_path = model_root / "models" / before / f"d{depth}-l{leaf}-w{window}.joblib"
                if model_path not in models:
                    models[model_path] = joblib.load(model_path)
                stored = models[model_path]
                metadata = stored["metadata"]
                trained_before = metadata.get("before", metadata.get("prediction_before"))
                assert metadata["max_label_time"][:10] < trained_before <= day
                assert stored["features"] == feature_names
                code = order["candidate"]["code"]
                feature = features_index[(day, code)]
                assert feature["known_at"] == day + " " + cutoff
                assert feature["order"]["status"] == "ready"
                assert order["visible_through"] == feature["known_at"]
                cache_key = (model_path, day, code)
                if cache_key not in prediction_cache:
                    values = np.array([[feature["features"][name] for name in feature_names]])
                    if ridge:
                        transformed = stored["scaler"].transform(np.clip(values, stored["low"], stored["high"]))
                        response = float(stored["model"].predict(transformed)[0])
                        if stored["kind"] == "relative":
                            market = values[:, stored["market_columns"]]
                            market = stored["market_scaler"].transform(np.clip(market, stored["market_low"], stored["market_high"]))
                            response += float(stored["market_model"].predict(market)[0])
                    else:
                        response = float(stored["model"].predict(values)[0])
                    probability = stored["risk"].predict_proba(values)[0]
                    column = next((i for i, cls in enumerate(stored["risk"].classes_) if cls == 1), None)
                    risk = float(probability[column]) if column is not None else 0.0
                    prediction_cache[cache_key] = (response, risk)
                response, risk = prediction_cache[cache_key]
                assert abs(response - order["predicted_gross_quote_return"]) < 1e-12
                if is_calibrated:
                    calibration = order["calibration"]
                    assert calibration["samples"] >= 10 and not calibration["exit_failure_in_window"] and not calibration["data_missing"]
                    assert calibration["max_known_label"][:10] < day
                    assert all(label_index[tuple(key)]["known_at"][:10] < day for key in calibration["sample_keys"])
                    assert order["corrected_gross_quote_return"] >= threshold / 10000
                else:
                    assert response >= threshold / 10000
                assert risk <= .02
                checked_predictions += 1
        if is_meta:
            history = load(root / "adaptation-history.json")
            for before, observation in history["validation"].items():
                assert all(plan["calendar"][plan["calendar"].index(d) + 1] < before for d in observation["validation_dates"])
        else:
            history = load(root / "training-validation.json")
            for month, comparisons in history["comparisons"].items():
                first = next(d for d in plan["buy_dates"] if d.startswith(month))
                for comparison in comparisons:
                    dates = comparison.get("dates", comparison.get("validation_dates"))
                    assert all(plan["calendar"][plan["calendar"].index(d) + 1] < first for d in dates)
        for result in result_set:
            assert len(result["events"]) == len(plan["buy_dates"])
            events = {r["date"]: r for r in result["events"]}
            for trade in result["trades"]:
                assert trade["entry_time"] == "15:00:00" and trade["exit_time"] == "09:40:00"
                assert trade["exit_date"] == plan["calendar"][plan["calendar"].index(trade["entry_date"]) + 1]
                assert trade["entry_price"] <= trade["limit_price"] + 1e-8
                assert trade["quantity"] == events[trade["entry_date"]]["shares_prespecified"] and trade["quantity"] % 100 == 0
                assert abs(trade["exit_quantity"] * trade["exit_price"] - trade["sell_costs"] + trade["dividend_net"] - trade["outlay"] - trade["net_pnl"]) < 1e-6
                checked_trades += 1
            if result["valid"]:
                assert abs(sum(t["net_pnl"] for t in result["trades"]) - result["net_pnl"]) < 1e-6
                assert abs(result["ending_cash"] + sum(r["net_cash"] for r in result["dividend_receivables"]) - plan["capital"] - result["net_pnl"]) < 1e-6
            if result["extra_cost_per_side"]:
                continue
            stress = next(r for r in result_set if r["variant"] == result["variant"] and r["extra_cost_per_side"] == .001)
            passes = (result["valid"] and stress["valid"] and result["net_pnl"] > 0 and stress["net_pnl"] > 0
                      and result["closed_trades"] >= 30 and result["sampled_max_drawdown"] <= .10 and result["pnl_without_best"] > 0)
            tick_covered = bool(stress["trades"]) and all(min(t["entry_price"], t["exit_price"]) * .002 >= .01 for t in stress["trades"])
            row = {"study": root.name, "variant": result["variant"], "snapshot": cutoff, "valid": result["valid"], "closed_trades": result["closed_trades"],
                   "net_pnl": result["net_pnl"], "net_return": result["net_return"], "drawdown": result["sampled_max_drawdown"],
                   "stress_pnl": stress["net_pnl"], "without_best": result["pnl_without_best"], "passed_frozen_criteria": bool(passes),
                   "stress_covers_one_tick_each_side": tick_covered, "independent_forward_validation": False}
            all_rows.append(row)
        verification = {"days": len(plan["buy_dates"]), "replayed_real_predictions": checked_predictions, "loaded_real_models": len(models),
                        "trade_records_checked_including_shared_variants_and_stress": checked_trades,
                        "feature_labels_separated": True, "training_labels_precede_model": True, "validation_precedes_selection": True,
                        "entry_and_exit_clocks_verified": True, "shares_fixed_before_close": True, "cash_conserved": True,
                        "results_sha256": digest(root / "results.json"), "orders_sha256": digest(root / "orders.json")}
        save(root / "verification.json", verification)
        verifications[root.name] = verification
        with (root / "trades.csv").open("w", newline="") as stream:
            fields = ["strategy", "stress", "code", "name", "entry_date", "entry_time", "entry_price", "quantity", "limit_price", "exit_date", "exit_time", "exit_price", "net_pnl", "buy_costs", "sell_costs", "dividend_net"]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in result_set:
                writer.writerows({**t, "strategy": r["variant"], "stress": r["extra_cost_per_side"]} for t in r["trades"])
        completed = [r for r in all_rows if r["study"] == root.name and r["valid"]]
        best = max(completed, key=lambda r: r["net_pnl"], default=None)
        studies.append({"study": root.name, "best": best, "parameter_rows": len([r for r in all_rows if r["study"] == root.name])})
    save(PARENT / "volume-price-learning-progress.json", {"studies": studies, "all_results": all_rows, "verifications": verifications,
                                                         "status": "active_research", "scope": "固定2026年203交易日、年初股票组、真实报价回放。已见历史非独立验证；未计未取得账单的研发成本。"})
    money = lambda v: "未能完整结算" if v is None else f"{v:,.2f}"
    percent = lambda v: "未能完整结算" if v is None else f"{v:.2%}"
    rows = []
    for study in studies:
        best = study["best"]
        if not best:
            continue
        cells = [study["study"].rsplit("-", 1)[-1], best["snapshot"], best["variant"], best["closed_trades"], money(best["net_pnl"]), percent(best["net_return"]),
                 percent(best["drawdown"]), money(best["stress_pnl"]), money(best["without_best"]), "通过研发门槛" if best["passed_frozen_criteria"] else "未通过全部门槛"]
        rows.append('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in cells) + '</tr>')
    detail = []
    for study in studies:
        name = study["study"]
        detail.append('<p><strong>' + html.escape(name) + '</strong>：<a href="' + name + '/protocol.json">冻结方案</a> · <a href="' + name + '/results.json">全部结果</a> · <a href="' + name + '/trades.csv">逐笔交易</a> · <a href="' + name + '/verification.json">真实模型与账本核验</a></p>')
    (PARENT / "volume-price-learning-report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>量价持续迭代记录</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1450px;margin:30px auto;padding:20px;color:#26313d}table{border-collapse:collapse;font-size:14px;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:right}td:first-child,td:nth-child(3){text-align:left}a{color:#1261ae}</style>'
        '<h1>量价隔夜策略：持续迭代记录</h1><p>目标：15:00收盘价代理买入、下一交易日09:40卖出。2026-01-05至11-06共203个买入日，最后退出至11月9日09:40。'
        '5万元连续账户，每日最多一只、最多一仓，100股整手，限价与股数提前确定；未成交不递补，无法退出保留失败。所有结果扣除既定交易费用与每边10bp滑点。</p>'
        '<p>量价输入包括成交量变化、上涨/下跌K线量分布、价格推进、回撤、均价位置、已知趋势及候选池环境。日期和代码不作为预测特征。'
        '回归树按历史样本形成浅层条件，同时单列退出风险；模型输出不是校准后的未来概率。参数复核只使用此前已结算的交易，未通过门槛时空仓。</p>'
        '<h2>各轮完整结算中的最佳研发结果</h2><p>此表是研究进展，不代表事前知道哪个版本最好。所有亏损方案仍在完整结果中；多轮共享样本，不能算独立证据。</p>'
        '<table><tr><th>版本</th><th>可见分钟截点</th><th>方案</th><th>笔数</th><th>净盈亏/元</th><th>净收益</th><th>采样回撤</th><th>增加成本后/元</th><th>去掉最佳单笔/元</th><th>状态</th></tr>'
        + ''.join(rows) + '</table><p>原研发门槛保持不变：至少30笔、扣费和增加每边10bp成本后均盈利、去掉最佳单笔仍盈利、采样回撤≤10%。'
        '正收益但样本不足的版本仅保留为候选，不能宣布稳定盈利。去掉最佳单笔只是收益集中度诊断，没有重新生成资金及交易路径。增加成本后如仍覆盖每边一分钱的价格成本，会在机器记录中单列。</p>'
        '<h2>证据与限制</h2><p>真实加载已保存的模型重新预测并核对冻结订单，核查训练标签早于模型、验证早于参数选择、限价及股数早于收盘、资金守恒。'
        '使用年初固定423股范围中按已知历史形成的候选，不是全市场扫描。全部2026历史已被研发查看，尚无独立前向验证；历史行业公开时点、分钟供应商采样差异、盘口和部分成交证据仍有限。'
        '回撤仅取5分钟收盘采样，报价代理不是实盘成交。未计尚未取得实际账单的研发及模型服务费用。</p>'
        '<p>v1：每月更新模型；v2：每5日/每日更新，月度复核参数；v3：只改变参数复核频率；v4：只把可见信息移到14:55，14:56决定，买卖时点仍固定。'
        'v5：使用此前影子预测误差做滚动校准，并保留不校准的退出风险对照。影子预测不当作真实成交，也不累计成模拟盈利。'
        'v6：比较正则化线性量价模型，以及候选池共同变化与个股相对变化的分解。'
        '14:55版本仍需实测数据到达及集合竞价提交时效，不能由历史报价回放推定能够成交。</p>' + ''.join(detail)
        + '<p><a href="volume-price-learning-progress.json">所有版本与全部参数汇总</a></p></html>')
    print(json.dumps({"studies": studies, "verification_complete": True}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
