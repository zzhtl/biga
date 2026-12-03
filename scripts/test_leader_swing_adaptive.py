from copy import deepcopy
import unittest
from unittest.mock import patch

import leader_swing_adaptive as adaptive
from leader_swing_data import CAL


class AdaptiveEntryTest(unittest.TestCase):
    def test_annual_choice_uses_only_completed_previous_year(self):
        for year,expected in [(2018,'baseline'),(2019,'structure'),(2023,'baseline'),(2025,'structure'),(2026,'baseline')]:
            result=adaptive.select_year(year)
            self.assertEqual(result['selected'],expected)
            if result['latest_information']:
                self.assertLess(result['latest_information'],f'{year}-01-01')

    def test_partial_reference_year_blocks_next_year_entry(self):
        with self.assertRaisesRegex(ValueError,'尚未覆盖完整年度'):
            adaptive.select_year(2027)

    def test_future_reference_data_is_rejected_even_if_hash_matches(self):
        manifest=dict(years={'2018':dict(complete=True,start='2018-01-02',end='2019-01-02',
            accounts={'baseline':dict(file='future.json',sha256='ok')})})
        account=dict(days={'2018-01-02':{},'2019-01-02':{}},stats={})
        with patch('pathlib.Path.is_file',return_value=True),patch.object(adaptive,'POLICY',{**adaptive.POLICY,'reference_manifest_sha256':'ok'}),patch.object(
                adaptive.c,'digest',return_value='ok'),patch.object(adaptive.c,'load',side_effect=[manifest,account]):
            with self.assertRaisesRegex(ValueError,'越界数据'):
                adaptive.select_year(2019)

    def sample(self,broken=False):
        day='2025-06-03';i=CAL.index(day);dates=CAL[i-60:i]
        prices=[10.]*44+[12.,11.,10.,9.,10.,11.,12.,11.,10.,11.,12.,13.,14.,15.,16.,17.]
        if broken:prices[-1]=9.5
        rows=[dict(trade_date=d.replace('-',''),low=p-.2,high=p+.2,close=p,prev_close=old,is_paused=False,is_st=False)
              for d,p,old in zip(dates,prices,[prices[0]]+prices[:-1],strict=True)]
        record=dict(order=dict(side='buy',code='s',quantity=100),entry_route='baseline',entry_policy='leader-swing-w-union-v1')
        return record,day,{'s':rows},{'s':dict(close=prices[-1])},dates

    def test_paper_plan_applies_structure_and_keeps_nomination_separate(self):
        args=self.sample();before=deepcopy(args[0])
        result=adaptive.paper_filter(*args)
        self.assertEqual(result['order']['side'],'buy')
        self.assertTrue(result['structure_confirmation']['trend'])
        self.assertTrue(result['structure_confirmation']['structure'])
        self.assertEqual(result['entry_policy'],'leader-swing-adaptive-entry-v1')
        self.assertEqual(result['nomination_policy'],'leader-swing-w-union-v1')
        self.assertLess(result['structure_confirmation']['as_of'],args[1])
        self.assertEqual(args[0],before)

    def test_rejected_nominee_does_not_get_replaced(self):
        result=adaptive.paper_filter(*self.sample(broken=True))
        self.assertEqual(result['order'],{'side':'cash'})
        self.assertEqual(result['rejected_candidate'],'s')
        self.assertIn('当日空仓',result['decision_reason'])


if __name__=='__main__':unittest.main()
