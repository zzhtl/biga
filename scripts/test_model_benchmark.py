import unittest
from datetime import date, timedelta
import model_benchmark as benchmark


class BenchmarkTest(unittest.TestCase):
    def test_only_promoted_rule_is_available(self):
        state=benchmark.definition()
        self.assertEqual((state['exit_policy'],state['hold'],state['stop_fraction']),
                         ('leader-swing-daily-profit-tiers-v1',None,.06))
        self.assertEqual(state['entry_policy'],'leader-swing-adaptive-entry-v1')
        self.assertEqual(state['id'],'leader-swing-adaptive-annual-v1')
        self.assertEqual(state['backtest_capital_mode'],'continuous')
        self.assertEqual(set(state['backtest_windows']),set(map(str,range(2018,2027))))
        self.assertTrue(state['strength_stop_reentry'])
        self.assertNotIn('previous_benchmark_reference',state)
        self.assertEqual(set(benchmark.ACTIVE_REFERENCE.parent.glob('model_benchmark*.json')),
                         {benchmark.ACTIVE_REFERENCE})
        self.assertEqual(benchmark.paper_parameters()['switches'],['confirm'])
        pool=benchmark.c.load(benchmark.PROJECT/state['pool_rule_reference'])
        self.assertEqual(pool['market_cap_cny'],{'min':5000000000,'max':70000000000})
        self.assertEqual(pool['large_miner_seats'],0)
        for stage in ('compare-stops','compare-ma5-exit','optimize'):
            with self.assertRaises(ValueError):
                benchmark.entry(stage)

    def test_current_reports_only_the_promoted_continuous_account(self):
        state=benchmark.current("2026-12-02")
        self.assertEqual(state['capital_mode'],'continuous')
        self.assertEqual(state['summary']['base']['ending'],101634.34)
        self.assertEqual(state['summary']['base']['closed'],80)
        self.assertNotIn('comparison',state)
        self.assertEqual(state['annual_selection']['selected'],'baseline')

    def test_before_effective_date_does_not_select_an_old_model(self):
        effective=date.fromisoformat(benchmark.ACTIVE_SPEC['effective_from'])
        with self.assertRaisesRegex(ValueError,'生效日'):
            benchmark.current((effective-timedelta(days=1)).isoformat())
