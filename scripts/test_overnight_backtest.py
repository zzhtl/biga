import unittest
from overnight_backtest import evaluate, evaluate_ai_coverage, profitability_timing
from test_screening_backtest import SETTINGS, DATES, bar


class OvernightTests(unittest.TestCase):
    def test_brief_profit_is_not_confused_with_profitable_year_end(self):
        equity = [dict(date=DATES[i],equity=value) for i,value in enumerate([1000,1010,990])]
        result = profitability_timing(equity,1000)
        self.assertEqual(result["first_positive"]["date"],DATES[1])
        self.assertEqual(result["first_positive"]["trading_days"],2)
        self.assertFalse(result["positive_at_end"])
        self.assertFalse(result["remained_positive_after_first"])
        result = profitability_timing([dict(date=d,equity=1000) for d in DATES],1000)
        self.assertIsNone(result["first_positive"])
        self.assertFalse(result["positive_at_end"],"一直空仓不算盈利")

    def test_missing_ai_window_is_not_reported_as_zero_return_cash(self):
        candidate = dict(stock=dict(symbol="600000", name="模拟股份"), overnight=dict(eligible=True))
        sessions = [dict(as_of=DATES[0], candidates=[candidate])]
        histories = {"600000": {d: bar(d) for d in DATES}}
        settings = dict(SETTINGS, slots=10, strategy_version="overnight-rebound-v2-single-stock")
        result = evaluate_ai_coverage({}, sessions, histories, DATES, settings, DATES[1], DATES[3])
        self.assertEqual(result["missing_ai_windows"], [DATES[0]])
        self.assertFalse(result["portfolio_valid"])
        self.assertIsNone(result["net_return"])
        candidate["overnight"]["eligible"] = False
        result = evaluate_ai_coverage({}, sessions, histories, DATES, settings, DATES[1], DATES[3])
        self.assertTrue(result["portfolio_valid"])
        self.assertEqual(result["net_return"], 0)

    def run_case(self, bars, sessions=None, strategy="validated"):
        candidate = dict(stock=dict(symbol="600000", name="模拟股份"), overnight=dict(eligible=True, signal=dict(eligible=True, score=90)))
        sessions = sessions if sessions is not None else [dict(as_of=DATES[0], candidates=[candidate])]
        settings = dict(SETTINGS, slots=10)
        return evaluate(strategy, sessions, {"600000": {b["date"]: b for b in bars}}, DATES, settings, DATES[1], DATES[3])

    def test_signal_precedes_entry_and_next_open_is_mandatory_even_at_loss(self):
        bars = [bar(DATES[0]), bar(DATES[1], 8, 10), bar(DATES[2], 9.8, 10, 0), bar(DATES[3])]
        bars[2]["high"] = 15
        result = self.run_case(bars)
        trade = result["trades"][0]
        self.assertEqual(trade["signal_date"], DATES[0])
        self.assertEqual(trade["entry_date"], DATES[1])
        self.assertEqual(trade["entry_price"], 10)
        self.assertEqual(trade["exit_date"], DATES[2])
        self.assertEqual(trade["exit_price"], 9.8)
        self.assertLess(trade["net_return"], -.02)

    def test_empty_selection_holds_cash_without_fabricating_profit(self):
        result = self.run_case([bar(d) for d in DATES], [])
        self.assertEqual(result["net_return"], 0)
        self.assertEqual(result["closed_trades"], 0)
        self.assertEqual(result["idle_days"], result["total_days"])

    def test_flat_overnight_loses_costs_and_limit_up_is_unfilled(self):
        bars = [bar(d) for d in DATES]
        self.assertLess(self.run_case(bars)["net_return"], 0)
        bars[1] = bar(DATES[1], 10, 11, 1)
        result = self.run_case(bars)
        self.assertEqual(result["closed_trades"], 0)
        self.assertEqual(result["net_return"], 0)

    def test_entry_day_touching_limit_down_is_excluded_even_when_close_recovers(self):
        candidate = dict(stock=dict(symbol="600000",name="模拟股份"),overnight=dict(eligible=True,signal=dict(eligible=True,score=90)))
        sessions = [dict(as_of=DATES[0],candidates=[candidate])]
        bars = {d:bar(d) for d in DATES}
        bars[DATES[1]]["low"]=9
        result = evaluate("validated",sessions,{"600000":bars},DATES,dict(SETTINGS,slots=10,exclude_entry_limit_down=True),DATES[1],DATES[3])
        self.assertEqual(result["closed_trades"],0)
        self.assertIn("触及跌停",result["skips"][0]["reason"])

    def test_limit_down_retains_position_then_defers_until_tradable_open(self):
        bars = [bar(DATES[0]), bar(DATES[1]), bar(DATES[2], 9, 9, -1), bar(DATES[3], 9.2, 9.2, .2)]
        result = self.run_case(bars)
        self.assertEqual(result["trades"][0]["exit_date"], DATES[3])
        self.assertEqual(result["deferred_exits"], 1)
        bars[3] = bar(DATES[3], 8.1, 8.1, -.9)
        result = self.run_case(bars)
        self.assertEqual(len(result["open_positions"]), 1)
        self.assertEqual(result["closed_trades"], 0)

    def test_unknown_corporate_action_invalidates_return(self):
        bars = [bar(DATES[0]), bar(DATES[1]), bar(DATES[2], 5, 5), bar(DATES[3], 5, 5)]
        result = self.run_case(bars)
        self.assertFalse(result["portfolio_valid"])
        self.assertIsNone(result["net_return"])

    def test_future_signal_cannot_buy_today(self):
        candidate = dict(stock=dict(symbol="600000", name="模拟股份"), overnight=dict(eligible=True, signal=dict(eligible=True, score=90)))
        sessions = [dict(as_of=DATES[3], candidates=[candidate])]
        self.assertEqual(self.run_case([bar(d) for d in DATES], sessions)["closed_trades"], 0)

    def test_daily_reselection_rotates_symbols_after_morning_exit(self):
        def candidate(symbol):
            return dict(stock=dict(symbol=symbol, name="模拟股份"), overnight=dict(eligible=True, signal=dict(eligible=True, score=90)))
        sessions = [dict(as_of=DATES[0], candidates=[candidate("600000")]), dict(as_of=DATES[1], candidates=[candidate("600001")])]
        histories = {s: {d: bar(d) for d in DATES} for s in ("600000", "600001")}
        result = evaluate("validated", sessions, histories, DATES, dict(SETTINGS, slots=10), DATES[1], DATES[3])
        self.assertEqual([t["symbol"] for t in result["trades"]], ["600000", "600001"])
        self.assertEqual(result["trades"][0]["exit_date"], result["trades"][1]["entry_date"])

    def test_ai_buys_only_top_rank_and_does_not_replace_unfilled_first_pick(self):
        candidates = [dict(stock=dict(symbol=s, name="模拟股份")) for s in ("600000", "600001")]
        version = "overnight-rebound-v2-single-stock"
        reports = {DATES[0]: dict(discipline=dict(version=version,daily_pick_limit=1), candidates=candidates,
                                 selection=dict(picks=[dict(symbol="600001",entry=dict(low=9.5,high=10.5)),dict(symbol="600000",entry=dict(low=9.5,high=11.5))]))}
        histories = {s: {d: bar(d, opening=11, close=11) for d in DATES} for s in ("600000", "600001")}
        settings = dict(SETTINGS,slots=10,strategy_version=version)
        result = evaluate("ai", [], histories, DATES, settings, DATES[1], DATES[3], reports)
        self.assertEqual(result["closed_trades"], 0, "第一名价格超界，不能替换成第二名")
        self.assertEqual([x["symbol"] for x in result["skips"]], ["600001"])
        histories["600001"] = {d: bar(d) for d in DATES}
        result = evaluate("ai", [], histories, DATES, settings, DATES[1], DATES[3], reports)
        self.assertEqual([t["symbol"] for t in result["trades"]], ["600001"], "按已保存排名选择，不按股票池顺序")

    def test_monthly_ten_percent_pause_is_latched_until_next_month(self):
        dates = ["2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03"]
        candidate = dict(stock=dict(symbol="600000", name="模拟股份"), overnight=dict(eligible=True, signal=dict(eligible=True, score=90)))
        sessions = [dict(as_of=d, candidates=[candidate]) for d in dates[:-2]]
        histories = {"600000": {d: bar(d, opening=9.4, close=10) for d in dates}}
        result = evaluate("validated", sessions, histories, dates, dict(SETTINGS, slots=1, monthly_drawdown_limit=.10), dates[1], dates[-1])
        self.assertEqual(result["risk_pauses"][0]["date"], "2026-10-29")
        self.assertNotIn("2026-10-30", [t["entry_date"] for t in result["trades"]])
        self.assertIn("2026-11-02", [t["entry_date"] for t in result["trades"]])
        self.assertGreater(result["monthly"][0]["max_drawdown"], .10, "跳空亏损不能伪造为刚好10%止损")
        self.assertEqual(len(result["monthly"]), 2)

    def test_monthly_result_allows_losing_trades_without_breaking_exit_rule(self):
        candidate = dict(stock=dict(symbol="600000", name="模拟股份"), overnight=dict(eligible=True, signal=dict(eligible=True, score=90)))
        sessions = [dict(as_of=d, candidates=[candidate]) for d in DATES[:2]]
        histories = {"600000": {d: bar(d, opening=9.8 if i == 2 else 10.8, close=10) for i, d in enumerate(DATES)}}
        result = evaluate("validated", sessions, histories, DATES, dict(SETTINGS, slots=10, monthly_drawdown_limit=.10), DATES[1], DATES[3])
        self.assertLess(result["trades"][0]["net_pnl"], 0)
        self.assertGreater(result["monthly"][0]["net_return"], 0)
        self.assertEqual(result["trades"][0]["exit_date"], DATES[2])


if __name__ == "__main__":
    unittest.main()
