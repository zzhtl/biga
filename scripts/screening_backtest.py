"""真实 AI 历史回放与三交易日收益评估；不做参数拟合，不自动重试失败窗口。"""
import argparse
import concurrent.futures
import datetime as dt
import html
import json
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run_windows(data, output, plan):
    frozen = output / "backtest-data"
    frozen.mkdir(exist_ok=True)
    if not (frozen / "universe.json").exists():
        for file in data.glob("history-*.json"):
            shutil.copy2(file, frozen / file.name)
        shutil.copy2(data / "universe.json", frozen / "universe.json")
    executable = ROOT / "src-tauri/target/debug/examples/screening_validation"

    def one(window):
        target = output / "backtests" / window["as_of"]
        target.mkdir(parents=True, exist_ok=True)
        report_file = target / "report.json"
        if report_file.exists():
            return {"as_of": window["as_of"], "status": "cached"}
        if (target / "attempt.json").exists():
            return {"as_of": window["as_of"], "status": "previous_failure_not_retried"}
        args = [str(executable), str(frozen), str(target), window["as_of"], "api", "--blind"]
        with (target / "execution.log").open("w") as log:
            result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1500)
        if result.returncode or not report_file.exists():
            return {"as_of": window["as_of"], "status": "failed", "exit_code": result.returncode}
        report = json.loads(report_file.read_text())
        with sqlite3.connect(target / "snapshot.db") as db:
            maximum = db.execute("SELECT MAX(date) FROM historical_data").fetchone()[0]
        if maximum > window["as_of"] or report["web_research"] is not None:
            raise ValueError("回测隔离检查失败：未来日线或联网研究进入历史回放")
        return {"as_of": window["as_of"], "status": "completed", "eligible": len(report["candidates"]), "picks": len(report["selection"]["picks"])}

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(one, w): w for w in plan["windows"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                result = {"as_of": futures[future]["as_of"], "status": "failed", "error": str(error)}
            results.append(result)
            (output / "backtest-progress.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
            print(json.dumps(result, ensure_ascii=False), flush=True)


def limit(symbol):
    return 0.2 if symbol.startswith(("300", "301", "688")) else 0.3 if symbol.startswith(("4", "8", "920")) else 0.1


def tradable(bar, symbol, side, price):
    if not bar or bar["volume"] <= 0 or bar["amount"] <= 0:
        return False
    previous = bar["close"] - bar["change"]
    if previous <= 0:
        return False
    bound = math.floor(previous * (1 + limit(symbol) * (1 if side == "buy" else -1)) * 100 + .5) / 100
    return price < bound - .005 if side == "buy" else price > bound + .005


def fee(value, side, settings):
    return max(settings["commission_min"], value * settings["commission_rate"]) + value * (settings["transfer_rate"] + settings["slippage_cost_rate"] + (settings["stamp_sell_rate"] if side == "sell" else 0))


def evaluate(strategy, reports, histories, calendar, settings):
    cash = float(settings["capital"])
    positions = {}
    trades, skips, equity = [], [], []
    action_events = []
    sessions = {report["dates"][0]: report for report in reports}
    start, end = min(sessions), max(report["dates"][-1] for report in reports)

    def sell(symbol, bar, price, date, deferred):
        nonlocal cash
        position = positions.pop(symbol)
        proceeds = position["quantity"] * price
        costs = fee(proceeds, "sell", settings)
        received = proceeds - costs
        cash += received
        trades.append({**position, "exit_date": date, "exit_price": price, "sell_costs": costs,
                       "net_pnl": received - position["outlay"], "net_return": received / position["outlay"] - 1,
                       "deferred_exit": deferred})

    for date in [d for d in calendar if start <= d <= end]:
        for symbol, position in list(positions.items()):
            bar = histories[symbol].get(date)
            previous_bars = [b for d, b in histories[symbol].items() if d < date]
            if bar and previous_bars:
                previous_close = previous_bars[-1]["close"]
                basis = bar["close"] - bar["change"]
                if basis > 0 and abs(basis - previous_close) / previous_close > .005:
                    position["corporate_action_unresolved"] = True
                    action_events.append({"symbol": symbol, "date": date, "reason": "价格基准变化，未提供可核实分红/配股现金流"})
            if position["planned_exit"] < date and bar and tradable(bar, symbol, "sell", bar["open"]):
                sell(symbol, bar, bar["open"], date, True)

        report = sessions.get(date)
        if report:
            candidates = {x["stock"]["symbol"]: x for x in report["candidates"]}
            if strategy in ("ai", "ai_entry_band"):
                selected = report["selection"]["picks"]
                slots = 10
            elif strategy == "technical_top10":
                selected = [{"symbol": x["stock"]["symbol"]} for x in sorted(report["candidates"], key=lambda x: (-x["technical"]["factor_score"], x["stock"]["symbol"]))[:10]]
                slots = 10
            else:
                selected = [{"symbol": s} for s in candidates]
                slots = len(selected)
            per_slot = cash / max(slots, 1)
            for pick in selected:
                symbol = pick["symbol"]
                bar = histories[symbol].get(date)
                reason = None
                if symbol in positions:
                    reason = "此前持仓尚未卖出，不重复建仓"
                elif not bar or not tradable(bar, symbol, "buy", bar["open"]):
                    reason = "开盘涨停、无成交或缺失行情，不假定能够买入"
                elif strategy == "ai_entry_band" and not pick["entry"]["low"] <= bar["open"] <= pick["entry"]["high"]:
                    reason = "开盘价不在 AI 观察区间"
                if reason:
                    skips.append({"symbol": symbol, "date": date, "reason": reason})
                    continue
                price = bar["open"]
                quantity = int(per_slot / price / 100) * 100
                while quantity > 0 and quantity * price + fee(quantity * price, "buy", settings) > per_slot:
                    quantity -= 100
                if quantity < (200 if symbol.startswith("688") else 100):
                    skips.append({"symbol": symbol, "date": date, "reason": "预算不足最小买入数量"})
                    continue
                costs = fee(quantity * price, "buy", settings)
                outlay = quantity * price + costs
                cash -= outlay
                positions[symbol] = {"symbol": symbol, "name": candidates[symbol]["stock"]["name"], "entry_date": date,
                                     "entry_price": price, "quantity": quantity, "buy_costs": costs, "outlay": outlay,
                                     "planned_exit": report["dates"][-1], "corporate_action_unresolved": False}

        for symbol, position in list(positions.items()):
            bar = histories[symbol].get(date)
            if position["planned_exit"] == date and bar and tradable(bar, symbol, "sell", bar["close"]):
                sell(symbol, bar, bar["close"], date, False)
        value = cash
        for symbol, position in positions.items():
            known = [b for d, b in histories[symbol].items() if d <= date]
            value += position["quantity"] * known[-1]["close"]
        equity.append({"date": date, "equity": value, "cash": cash, "exposure": 1 - cash / value if value else 0})
    peak = settings["capital"]
    maximum_drawdown = 0.0
    for point in equity:
        peak = max(peak, point["equity"])
        maximum_drawdown = min(maximum_drawdown, point["equity"] / peak - 1)
    valid_trades = [trade for trade in trades if not trade["corporate_action_unresolved"]]
    valid = not action_events
    return {"strategy": strategy, "net_return": equity[-1]["equity"] / settings["capital"] - 1 if valid else None,
            "max_drawdown": -maximum_drawdown if valid else None, "end_equity": equity[-1]["equity"] if valid else None,
            "closed_trades": len(trades), "valid_closed_trades": len(valid_trades), "wins": sum(t["net_pnl"] > 0 for t in valid_trades),
            "win_rate": sum(t["net_pnl"] > 0 for t in valid_trades) / len(valid_trades) if valid_trades else None,
            "average_closed_return": sum(t["net_return"] for t in valid_trades) / len(valid_trades) if valid_trades else None,
            "open_positions": list(positions.values()), "corporate_actions": action_events,
            "trades": trades, "skips": skips, "equity": equity, "portfolio_valid": valid,
            "average_exposure": sum(p["exposure"] for p in equity) / len(equity)}


def report_results(data, output, plan):
    histories = {}
    for file in data.glob("history-*.json"):
        download = json.loads(file.read_text())
        histories[download["stock"]["symbol"]] = {bar["date"]: bar for bar in download["bars"]}
    calendar = sorted(histories["600519"])
    reports, failed = [], []
    for window in plan["windows"]:
        path = output / "backtests" / window["as_of"] / "report.json"
        if path.exists():
            reports.append(json.loads(path.read_text()))
        else:
            failed.append(window)
    if not reports:
        raise ValueError("尚无真实 AI 回测报告")
    summaries = [evaluate(strategy, reports, histories, calendar, plan) for strategy in ("ai", "ai_entry_band", "technical_top10", "pool_equal_weight")]
    results = {"settings": plan, "completed_windows": len(reports), "failed_windows": failed,
               "limitations": ["回溯评估使用当前模型，不是当时运行的实盘报告；匿名化无法证明完全排除模型记忆", "固定仓库候选清单，存在存活者及选池偏差，不代表全市场", "使用当前供应商历史版本，没有历史修订版本归档", "历史模式未使用缺少公告时点的财务、估值及当前新闻", "价格区间策略仅验证开盘价格，未模拟文字量价确认、止损或止盈", "佣金、滑点和资金规模为预先设定假设，不是用户券商实际费率", "发生未解析公司行动时不给出完整组合收益，未平仓按最后已知价格估值并单列"],
               "strategies": summaries}
    (output / "backtest-results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    labels = {"ai": "AI推荐 · 开盘买入", "ai_entry_band": "AI推荐 · 开盘区间过滤", "technical_top10": "技术评分前10", "pool_equal_weight": "同期有效池等权"}
    percent = lambda number: "待补充数据" if number is None else f"{number*100:.2f}%"
    rows = "".join(f"<tr><td>{labels[s['strategy']]}</td><td>{percent(s['net_return'])}</td><td>{percent(s['max_drawdown'])}</td><td>{percent(s['win_rate'])}</td><td>{s['closed_trades']}</td><td>{percent(s['average_exposure'])}</td></tr>" for s in summaries)
    warnings = "".join(f"<li>{html.escape(item)}</li>" for item in results["limitations"])
    windows = "".join(f"<tr><td>{r['as_of']}</td><td>{r['dates'][0]}</td><td>{r['dates'][-1]}</td><td>{len(r['candidates'])}</td><td>{len(r['selection']['picks'])}</td></tr>" for r in reports)
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>AI选股真实收益回测</title><style>body{{font:16px/1.7 system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#183044}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:10px;border-bottom:1px solid #ccd7dd;text-align:left}}h1,h2{{color:#11687a}}.note{{background:#f0f6f8;padding:15px}}a{{color:#11687a}}</style><h1>AI选股真实收益回测</h1><p>模型：GPT-6-Astra / xhigh · 已完成 {len(reports)}/{len(plan['windows'])} 个预先固定窗口。真实行情、真实模型调用，历史窗口关闭联网并匿名化。</p><p>资金100万元；买入/卖出佣金万三、每笔最低5元，过户费万分之0.1双边，卖出印花税万分之5，滑点成本每边10bp。每期分10份，缺少推荐保留现金。次日开盘买入，第三个交易日收盘卖出。</p><table><tr><th>策略</th><th>净收益</th><th>最大回撤</th><th>成交胜率</th><th>已平仓笔数</th><th>平均持仓比例</th></tr>{rows}</table><p class="note">收益是本次回溯样本结果，不是未来上涨概率或收益承诺。涨停开盘不假定能买入，跌停收盘或停牌延迟卖出；保留未完成交易，不用理想止损价补算。</p><h2>回放窗口</h2><table><tr><th>数据截止</th><th>买入日</th><th>计划卖出日</th><th>有效候选</th><th>推荐数</th></tr>{windows}</table><h2>适用范围</h2><ul>{warnings}</ul><p><a href="backtest-results.json">完整逐笔结果与资金曲线 JSON</a> · <a href="backtest-plan.json">运行前固定的回测计划</a></p></html>"""
    (output / "backtest-report.html").write_text(page)
    for summary in summaries:
        print(labels[summary["strategy"]], "net", percent(summary["net_return"]), "trades", summary["closed_trades"], "unresolved_actions", len(summary["corporate_actions"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    plan = json.loads((output / "backtest-plan.json").read_text())
    if args.run:
        run_windows(output / "data", output, plan)
    report_results(output / "backtest-data", output, plan)
