import datetime as dt
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import leader_swing as swing
import leader_swing_paper as paper
import leader_swing_w_live as live
from leader_swing_w_union import arbitrate,downside


class UnionTest(unittest.TestCase):
    def setUp(self):
        self.a=dict(side='buy',code='a',limit=10.)
        self.b=dict(side='buy',code='b',limit=10.)
        self.facts={'a':dict(amount=80.,close=10.),'b':dict(amount=90.,close=10.)}

    def test_one_or_same_stock_needs_no_extra_quotes(self):
        for base,w,expected in ((self.a,{'side':'cash'},'baseline'),({'side':'cash'},self.b,'w'),(self.a,self.a,'baseline+w')):
            order,route,_=arbitrate(base,w,self.facts,self.fail,self.fail)
            self.assertEqual(route,expected)
            self.assertEqual(order['side'],'buy')

    def test_same_decision_when_route_labels_are_swapped(self):
        for price,risk,chosen,why in (({'a':9.99,'b':10.},{'a':.04,'b':.01},'a','below_limit'),
                                     ({'a':9.99,'b':9.99},{'a':.04,'b':.01},'b','downside'),
                                     ({'a':10.1,'b':10.1},{'a':.02,'b':.02},'b','turnover')):
            for left,right in ((self.a,self.b),(self.b,self.a)):
                order,_,decision=arbitrate(left,right,self.facts,price.__getitem__,risk.__getitem__)
                self.assertEqual((order['code'],decision['reason']),(chosen,why))
        self.facts['a']['amount']=90.
        order,_,v=arbitrate(self.b,self.a,self.facts,lambda _:9.8,lambda _:.02)
        self.assertEqual((order['code'],v['reason']),('a','code'))

    def test_downside_only_counts_negative_returns_but_uses_all_sessions(self):
        from math import log,sqrt
        bars=[dict(close=101.,previous=100.) for _ in range(19)]+[dict(close=90.,previous=100.)]
        self.assertAlmostEqual(downside(bars),-log(.9)/sqrt(20))
        with self.assertRaises(ValueError):downside(bars[1:])

    def test_before_cutoff_waits_after_cutoff_uses_shared_selector(self):
        d='2026-11-25';dates=paper.CAL[paper.CAL.index(d)-60:paper.CAL.index(d)]
        k1,k2='sh.600000','sz.000001'
        facts={k1:dict(close=10.,amount=2e8,month=.1,trend=.2,strength=1.,above_ma10=True),
               k2:dict(close=10.,amount=1e8,month=-.1,trend=.2,strength=.5,above_ma10=False)}
        windows={k:[dict(close=10.,prev_close=10.,turnover=2e8,volume=100,is_paused=False,is_st=False,
                         low_limit=9.,high_limit=11.)]*60 for k in facts}
        record=dict(pool_sha256='p',scoreable=2,positive_breadth=1)
        watch=dict(reason='watch_at_1455',left_day=dates[-30],right_day=dates[-10],estimated_upper_limit=11.)
        hit=dict(code=k2,amount=1e8,price=10.15,w=dict(score=1,right_holds=True))
        result=dict(prices={k2:10.15},hits={k2:hit},as_of=d+' 14:55:00')
        def select(book=None):
            return live.decide(d,book or swing.new_book(),record,windows,facts,dates,set(),swing.costs(swing.RULE['fees'],0.),None)
        with patch.object(live,'known_crossings',return_value=set()),patch.object(live,'recover_crossings',return_value=set()),patch.object(
                live,'screen',return_value=watch),patch.object(
                live,'observe',return_value=result) as obs,patch.object(live,'contest_quote',return_value=10.30),patch.object(
                live.c,'digest',return_value='proof'),patch.object(live.c,'now') as now:
            now.return_value=dt.datetime.fromisoformat(d+'T10:00:00+08:00')
            self.assertEqual(select()['order'],{'side':'pending'})
            now.return_value=dt.datetime.fromisoformat('2026-11-24T15:30:00+08:00')
            self.assertEqual(select()['order'],{'side':'pending'})
            obs.assert_not_called()
            now.return_value=dt.datetime.fromisoformat(d+'T14:55:40+08:00')
            chosen=select()
            self.assertEqual((chosen['entry_route'],chosen['order']['code'],chosen['w_evidence']),('w',k2,hit))
            obs.return_value={**result, 'hits':{}}
            self.assertEqual(select()['order']['code'],k1)
            book={**swing.new_book(),'strength_stop_fills':{k1:'2026-11-24'}}
            self.assertIn('止损卖出',select(book)['decision_reason'])
            own_hit={**hit,'code':k1}
            obs.return_value={**result,'hits':{k1:own_hit}}
            chosen=select(book)
            self.assertEqual((chosen['entry_route'],chosen['order']['code'],chosen['w_evidence']),('w',k1,own_hit))

    def test_pending_paper_plan_is_not_an_order_and_cannot_be_backfilled(self):
        d='2026-11-25'
        state=dict(rule='study',style='strength',hold=10,switches=['confirm'],historical_gate_passed=False,selection_sha256='frozen')
        with tempfile.TemporaryDirectory() as folder,patch.object(paper,'FORWARD',Path(folder)),patch.object(
                paper,'current',return_value=state),patch.object(paper,'day_order') as generate,patch.object(paper.c,'now') as now:
            generate.return_value=dict(date=d,status='awaiting_w_cutoff',order={'side':'pending'})
            now.return_value=dt.datetime.fromisoformat(d+'T09:40:00+08:00')
            preview=paper.reference_paper('plan')
            self.assertEqual(preview['recorded_days'],0)
            self.assertEqual(preview['today']['order'],{'side':'pending'})
            now.return_value=dt.datetime.fromisoformat(d+'T14:57:00+08:00')
            self.assertEqual(paper.reference_paper('status')['today']['status'],'missed_cutoff')
            with self.assertRaisesRegex(ValueError,'计划窗口'):paper.reference_paper('plan')
            self.assertFalse((Path(folder)/'book.json').exists())

    def test_w_only_guidance_uses_shape_and_the_fill(self):
        d='2026-11-25'; due=paper.CAL[paper.CAL.index(d)+10]
        record=dict(date=d,market_as_of='2026-11-24',order=dict(code='sh.600000',quantity=100,limit=10.,due=due),
                    entry_route='w',features=dict(low_vol=-.02,close=9.71,month=-.03,trend=.02,above_ma10=False),
                    positive_breadth=10,scoreable=20,w_evidence=dict(price=9.9,w=dict(left_day='2026-10-15',
                    right_day='2026-11-09',neckline=9.8,volume_ratio=1.08)))
        g=paper.entry_guidance(record,dict(style='strength',switches=['confirm']),9.50)
        self.assertIn('颈线9.80元',g['selection_reason'])
        self.assertNotIn('高于10日均线',g['selection_reason'])
        self.assertEqual((g['stop_loss_trigger'],g['max_holding_sessions'],g['planned_exit_date']),(8.93,None,None))
