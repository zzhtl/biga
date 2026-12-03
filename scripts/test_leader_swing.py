import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import leader_swing as swing
import leader_swing_paper as paper

FEES=swing.costs(swing.RULE['fees'],0.)


class SwingTest(unittest.TestCase):
    def test_ex_dividend_does_not_create_a_price_signal(self):
        history=[]
        last=10.
        for i in range(60):
            ref=last/2 if i==56 else last
            last=ref*(1.02 if i%3 else .99)
            history.append(dict(close=last,previous=ref,st=False,paused=False,amount=2e8))
        f=swing.factors(history)
        self.assertTrue(f['above_ma10'])
        self.assertGreater(f['month'],0.)
        self.assertIsNone(swing.factors(history[1:]))

    def test_trend_confirmation_and_market_breadth(self):
        facts={k:dict(month=.04,trend=.12,strength=score,pullback=1,low_vol=-.02,amount=2e8,
                      close=10.,above_ma10=above) for k,score,above in [('a',2,False),('b',1,True)]}
        rank=swing.rank(facts,'strength',set())
        order=swing.plan(swing.new_book(),'d','future',rank,facts,None,set(),FEES,risk=['confirm'])
        self.assertEqual((order['code'],order['limit'],order['quantity']),('b',10.30,2400))
        self.assertEqual(swing.rank(facts,'strength',{'a'}),['b'])
        for r in facts.values():
            r['month']=-.04
        self.assertEqual(swing.rank(facts,'strength',set()),[])

    def test_auction_equality_revoked_sale_and_retry(self):
        book=swing.new_book()
        order=dict(side='buy',code='s',quantity=100,budget=2000.,reference=10.,limit=10.3,due='2026-08-12')
        bar=dict(close=10.3,previous=10.,paused=False,st=False,lower=9.,upper=11.)
        self.assertEqual(swing.settle(book,'2026-08-03',order,bar,self.fail,FEES)['status'],'unfilled')
        bar['close']=10.
        swing.settle(book,'2026-08-04',order,bar,lambda *_:100,FEES)
        sell=dict(side='sell',code='s',quantity=100,reason='stop')
        bar['close']=9.
        blocked=swing.settle(book,'2026-08-06',sell,bar,self.fail,FEES)
        self.assertEqual(blocked['status'],'exit_blocked')
        self.assertIsNotNone(book['position'])
        self.assertEqual(book['position']['sell_reason'],'stop')
        bar['close']=9.3
        sold=swing.settle(book,'2026-08-07',sell,bar,lambda *_:100,FEES)
        self.assertAlmostEqual(book['cash']-50000,sold['pnl'])

    def test_six_percent_stop_on_a_price_tick(self):
        pos=dict(code='s',quantity=100,entry=10.,due='2026-08-20')
        book=dict(position=pos,cash=49000.)
        self.assertEqual(swing.stop_price(10.),9.40)
        self.assertEqual(swing.stop_price(10.36),9.73)

    def test_stop_fill_blocks_first_strength_candidate_for_the_year(self):
        book=swing.new_book(strength_stop_reentry=True)
        book['position']=dict(code='a',date='2026-08-04',quantity=100,entry=10.,entry_cost=5.)
        sell=dict(side='sell',code='a',quantity=100,reason='stop')
        bar=dict(close=9.,paused=False,st=False,lower=9.)
        self.assertEqual(swing.settle(book,'2026-08-06',sell,bar,self.fail,FEES)['status'],'exit_blocked')
        self.assertEqual(book['strength_stop_fills'],{})
        bar['close']=9.3
        self.assertEqual(swing.settle(book,'2026-08-07',sell,bar,lambda *_:100,FEES)['status'],'sold')
        self.assertEqual(book['strength_stop_fills'],{'a':'2026-08-07'})
        facts={k:dict(close=10.,above_ma10=True) for k in ('a','b')}
        blocked=swing.plan(book,'2026-08-10',True,['a','b'],facts,None,set(),FEES,risk=('confirm',))
        self.assertEqual(blocked,dict(side='cash',blocked_strength_after_stop=dict(code='a',stop_day='2026-08-07')))
        self.assertEqual(swing.plan(book,'2026-08-10',True,['a'],facts,None,set(),FEES)['code'],'a')
        for day in ('2026-08-07','2027-01-04'):
            self.assertEqual(swing.plan(book,day,True,['a','b'],facts,None,set(),FEES,risk=('confirm',))['code'],'a')

    def test_paper_uses_only_earlier_settled_stop_sales_in_the_same_year(self):
        def row(code, outcome, reason='stop', status='settled'):
            return dict(status=status, order=dict(code=code,reason=reason),outcome=dict(status=outcome))

        book=dict(days={
            '2025-12-31':row('y','sold'),
            '2026-04-01':row('s','exit_blocked'),
            '2026-04-02':row('s','sold'),
            '2026-05-01':row('pending','sold',status='recorded'),
            '2026-05-04':row('ma','sold',reason='take_profit_ma5'),
            '2026-05-20':row('s','sold'),
            '2026-05-21':row('today','sold'),
            '2026-05-22':row('future','sold'),
        })
        self.assertEqual(paper.stop_fills_before(book,'2026-05-21'),{'s':'2026-05-20'})

    def test_buy_review_reprices_guidance_without_overwriting_intent(self):
        day='2026-11-24'
        due=paper.CAL[paper.CAL.index(day)+10]
        state=dict(rule='study',style='strength',hold=10,switches=['confirm'],historical_gate_passed=False,selection_sha256='same')
        record=dict(date=day,market_as_of='2026-11-23',status='recorded',scoreable=50,positive_breadth=30,selection_rank=2,
                    features=dict(low_vol=-.02,close=9.71,month=.04,trend=.1,ma10=9.5),
                    order=dict(side='buy',code='s',limit=10.,reference=9.71,budget=2000.,quantity=100,due=due))
        # 老计划只保存了选股输入；读取和结算时也能计算价位。
        with tempfile.TemporaryDirectory() as temp, patch.object(paper,'FORWARD',Path(temp)), patch.object(
                paper,'current',return_value=state), patch.object(paper,'day_order',return_value=record), patch.object(
                paper,'daily',return_value=dict(close=9.50,previous=9.71,paused=False,st=False,upper=10.68)), patch.object(
                paper,'AuctionVolume') as volume, patch.object(paper.c,'now') as now:
            volume.return_value.return_value=1000
            now.return_value=dt.datetime.fromisoformat(day+'T10:00:00+08:00')
            original=paper.reference_paper('plan')['today']['exit_plan']
            self.assertEqual((original['entry_price'],original['stop_loss_trigger'],original['take_profit_reference']),(10.,9.40,None))
            self.assertIn('排序第2',original['selection_reason'])
            now.return_value=dt.datetime.fromisoformat(day+'T15:02:00+08:00')
            result=paper.reference_paper('review')
            actual=result['position']['exit_plan']
            self.assertEqual((actual['entry_price'],actual['stop_loss_trigger'],actual['take_profit_reference']),(9.50,8.93,None))
            self.assertEqual(actual,result['today']['outcome']['exit_plan'])
            self.assertEqual(original,result['today']['exit_plan'])
            self.assertEqual(result,paper.reference_paper('status'))

    def test_paper_freeze_once_and_reject_postclose_backfill(self):
        day='2026-11-24'
        state=dict(rule='study',style='strength',hold=10,switches=['confirm'],historical_gate_passed=False,selection_sha256='frozen')
        with tempfile.TemporaryDirectory() as temp, patch.object(paper,'FORWARD',Path(temp)), patch.object(
                paper,'current',return_value=state), patch.object(paper,'day_order',return_value=dict(
                date=day,status='recorded',order=dict(side='cash'))) as build, patch.object(paper.c,'now') as now:
            now.return_value=dt.datetime.fromisoformat(day+'T10:00:00+08:00')
            original=paper.reference_paper('plan')
            self.assertEqual(original,paper.reference_paper('plan'))
            self.assertEqual(build.call_count,1)
            now.return_value=dt.datetime.fromisoformat('2026-11-25T15:02:00+08:00')
            with self.assertRaisesRegex(ValueError,'计划窗口'):
                paper.reference_paper('plan')
            saved=paper.c.load(Path(temp)/'book.json')
            self.assertEqual(list(saved['days']),[day])
            self.assertEqual(saved['days'][day]['status'],'settled')

    def test_postclose_preview_explains_cash_without_freezing_tomorrows_order(self):
        d='2026-11-25'
        state=dict(rule='study',style='strength',hold=10,switches=['confirm'],selection_sha256='frozen')
        record=dict(date=d,status='recorded',order=dict(side='cash'),positive_breadth=11,scoreable=50)
        with tempfile.TemporaryDirectory() as temp, patch.object(paper,'FORWARD',Path(temp)), patch.object(
                paper,'current',return_value=state), patch.object(paper,'day_order',return_value=record) as order, patch.object(
                paper.c,'now',return_value=dt.datetime.fromisoformat('2026-11-24T15:30:00+08:00')):
            view=paper.reference_paper('preview')
            self.assertEqual(order.call_args.args[0],d)
            self.assertEqual((view['date'],view['record']['status'],view['executable_quantity']),(d,'preview',0))
            self.assertIn('至少需要 25 只',view['record']['decision_reason'])
            self.assertFalse((Path(temp)/'book.json').exists())

    def test_promoted_buy_review_and_exit_use_the_frozen_policy(self):
        start='2026-11-25'
        later=paper.CAL[paper.CAL.index(start)+12]
        next_day=paper.CAL[paper.CAL.index(later)+1]
        sell_day=paper.CAL[paper.CAL.index(later)+2]
        state=dict(rule='study',style='strength',hold=10,switches=['confirm'],historical_gate_passed=False,selection_sha256='same')
        record=dict(date=start,market_as_of='2026-11-24',status='recorded',benchmark=paper.ACTIVE_SPEC['id'],
                    exit_policy=paper.ACTIVE_SPEC['exit_policy'],scoreable=10,positive_breadth=8,
                    features=dict(month=.04,trend=.1,close=9.71,ma10=9.5),
                    order=dict(side='buy',code='s',quantity=100,reference=9.71,limit=10.,due=None,budget=2000.))
        def bar(k,d,feed):
            close=9.8 if d<=start else 11. if d<=later else 10.7
            prev=9.71 if d<=start else 9.8 if d==paper.CAL[paper.CAL.index(start)+1] else 11. if d<=next_day else 10.7
            return dict(close=close,previous=prev,paused=False,st=False,lower=8.,upper=12.)
        with tempfile.TemporaryDirectory() as temp, patch.object(paper,'FORWARD',Path(temp)), patch.object(
                paper,'current',return_value=state), patch.object(paper,'daily',side_effect=bar), patch.object(
                paper.dividends,'published_actions',return_value={}),patch.object(paper,'AuctionVolume') as volume, patch.object(
                paper.c,'now') as now:
            volume.return_value.return_value=300
            def at(day,time):
                now.return_value=dt.datetime.fromisoformat(day+'T'+time+':00+08:00')
            at(start,'10:00')
            with patch.object(paper,'day_order',return_value=record):
                paper.reference_paper('plan')
            at(start,'15:04')
            bought=paper.reference_paper('review')['position']
            self.assertEqual(bought['exit_policy'],paper.ACTIVE_SPEC['exit_policy'])
            self.assertIsNone(bought['exit_plan']['max_holding_sessions'])
            self.assertEqual(bought['exit_plan']['stop_loss_trigger'],9.21)
            at(next_day,'10:00')
            self.assertEqual(paper.reference_paper('plan')['today']['order']['side'],'hold')
            at(sell_day,'10:00')
            sale=paper.reference_paper('plan')['today']['order']
            self.assertEqual((sale['reason'],sale['signal_day']),('take_profit_ma5',next_day))
            at(sell_day,'15:04')
            reviewed=paper.reference_paper('review')
            self.assertIsNone(reviewed['position'])
            self.assertGreater(reviewed['realized_net'],0.)
            self.assertEqual(reviewed,paper.reference_paper('status'))
