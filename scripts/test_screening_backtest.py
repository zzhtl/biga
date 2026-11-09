import unittest
from screening_backtest import evaluate, fee


SETTINGS = dict(capital=1000000, commission_rate=.0003, commission_min=5,
                stamp_sell_rate=.0005, transfer_rate=.00001, slippage_cost_rate=.001)
DATES = ["2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26"]


def bar(date, opening=10, close=10, change=0):
    return dict(date=date, open=opening, close=close, high=max(opening, close), low=min(opening, close),
                volume=100000, amount=1000000, change=change)


def report(dates=DATES[:3], picks=True):
    return dict(dates=dates, candidates=[dict(stock=dict(symbol="600000", name="模拟股份"), technical=dict(factor_score=80))],
                selection=dict(picks=[dict(symbol="600000", entry=dict(low=9.5, high=10.5))] if picks else []))


class BacktestAccountingTests(unittest.TestCase):
    def test_open_to_third_close_net_return_uses_cash_costs_and_lot_rounding(self):
        history={"600000": {date: bar(date, 10, 10 if i < 2 else 11, 0 if i < 2 else 1) for i, date in enumerate(DATES[:3])}}
        result=evaluate("ai", [report()], history, DATES[:3], SETTINGS)
        trade=result["trades"][0]
        self.assertEqual(trade["quantity"], 9900)
        expected=9900*11-fee(9900*11,"sell",SETTINGS)-9900*10-fee(9900*10,"buy",SETTINGS)
        self.assertAlmostEqual(trade["net_pnl"], expected)
        self.assertAlmostEqual(result["net_return"], expected/SETTINGS["capital"])

    def test_limit_up_open_is_not_assumed_fillable(self):
        history={"600000": {date: bar(date,11,11,1) for date in DATES[:3]}}
        result=evaluate("ai",[report()],history,DATES[:3],SETTINGS)
        self.assertEqual(result["closed_trades"],0)
        self.assertEqual(result["net_return"],0)
        self.assertEqual(len(result["skips"]),1)

    def test_exit_at_limit_down_defers_to_next_tradable_open(self):
        bars=[bar(DATES[0]),bar(DATES[1]),bar(DATES[2],10,9,-1),bar(DATES[3],9.2,9.4,.4),bar(DATES[4],9.4,9.4,0),bar(DATES[5],9.4,9.4,0)]
        history={"600000": {b["date"]:b for b in bars}}
        result=evaluate("ai",[report(),report(DATES[3:],False)],history,DATES,SETTINGS)
        self.assertEqual(result["trades"][0]["exit_date"],DATES[3])
        self.assertEqual(result["trades"][0]["exit_price"],9.2)
        self.assertTrue(result["trades"][0]["deferred_exit"])

    def test_unfilled_exit_stays_open_instead_of_fabricating_a_sale(self):
        history={"600000": {DATES[0]:bar(DATES[0]),DATES[1]:bar(DATES[1]),DATES[2]:bar(DATES[2],10,9,-1)}}
        result=evaluate("ai",[report()],history,DATES[:3],SETTINGS)
        self.assertEqual(result["closed_trades"],0)
        self.assertEqual(len(result["open_positions"]),1)

    def test_unknown_corporate_action_cannot_be_reported_as_complete_portfolio_return(self):
        history={"600000": {DATES[0]:bar(DATES[0]),DATES[1]:bar(DATES[1],5,5,0),DATES[2]:bar(DATES[2],5,5,0)}}
        result=evaluate("ai",[report()],history,DATES[:3],SETTINGS)
        self.assertIsNone(result["net_return"])
        self.assertFalse(result["portfolio_valid"])

    def test_entry_range_filter_preserves_uninvested_cash(self):
        history={"600000": {date:bar(date,11,11,0) for date in DATES[:3]}}
        result=evaluate("ai_entry_band",[report()],history,DATES[:3],SETTINGS)
        self.assertEqual(result["net_return"],0)
        self.assertEqual(result["closed_trades"],0)


if __name__ == "__main__":
    unittest.main()
