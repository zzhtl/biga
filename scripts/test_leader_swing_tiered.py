from types import SimpleNamespace
import unittest
from unittest.mock import patch

import leader_swing as swing
from fractions import Fraction
from leader_swing_dividends import apply_dividend, dividends_on_sale, planned_sale_quantity, settle as settle_dividends
from leader_swing_tiered import CAL, choose_entry, closing_average, protection_period, tiered_exit


class TieredExitTest(unittest.TestCase):
    def test_two_route_entry_reads_only_prior_daily_closes(self):
        day='2025-06-03'
        def prior_bar(code, date):
            self.assertLess(date,day)
            return dict(close=10.,previous=10.)
        facts={'a':dict(close=10.,month=.1,trend=.2,strength=1.,above_ma10=True,amount=10e6),
               'b':dict(close=10.,month=-.1,trend=.2,strength=.8,above_ma10=False,amount=20e6)}
        market=SimpleNamespace(facts={day:facts},records={day:set()},cutoff_prices={('a',day):10.30},
                               cutoff_state={day:{'a':{'eligible':True}}},bar=prior_bar)
        hits={'b':dict(code='b',price=10.12,amount=20e6,w=dict(score=1,right_holds=True))}
        order,route=choose_entry(swing.new_book(),day,market,hits,swing.costs(swing.RULE['fees'],0.))
        self.assertEqual((order['code'],route),('b','w'))

    def test_boundaries_use_current_profit_and_include_equality(self):
        self.assertEqual([protection_period(p,1000) for p in (29.99,30,149.99,150,90,-60)], [0,5,5,10,5,0])

    def test_daily_downgrade_uses_todays_line_and_restores_low_tier_stop(self):
        start=CAL.index('2026-03-02')
        dates=CAL[start:start+12]
        prices=[10.]*6+[12.]*6
        bars={d:dict(close=p,previous=prior,paused=False) for d,p,prior in zip(dates,prices,[10.]+prices[:-1])}
        market=SimpleNamespace(bar=lambda _,d:bars[d])
        def signal(close):
            pos=dict(code='s',entry=10.,quantity=1000,entry_cost=13.1,date=dates[0])
            bars[dates[-1]]['close']=close
            return tiered_exit(pos,market,dates[-1],swing.costs(swing.RULE['fees'],0.))
        # 11.80元下穿5日线，但净浮盈仍超过15%且守住10日线。
        self.assertEqual(signal(11.8)['side'],'hold')
        self.assertEqual(signal(11.2)['reason'],'take_profit_ma5')
        self.assertEqual(signal(10.2)['side'],'hold')
        self.assertEqual(signal(9.4)['reason'],'stop')
        for d in dates[:-1]:
            bars[d].update(close=12.,previous=12.)
        self.assertEqual(signal(11.8)['reason'],'take_profit_ma10')

    def test_ma5_uses_five_completed_closes_on_comparable_price_basis(self):
        i = CAL.index('2026-01-21')
        dates = CAL[i-5:i+1]
        bars = {d:dict(close=10., previous=10., paused=False) for d in dates}
        bars[dates[1]]['paused'] = True
        bars[dates[-1]].update(close=5.5, previous=5.)
        market = SimpleNamespace(bar=lambda _,d:bars[d])
        self.assertEqual(closing_average(market,'s',dates[-1]),Fraction(51,10))

    def test_dividend_entitlement_uses_signal_date_and_is_settled_once(self):
        pos = dict(code='s',entry=10.,entry_cost=6.,date='2026-08-10',quantity=100,
                   dividends=[dict(day='2026-09-09',gross=10.)])
        self.assertEqual(dividends_on_sale(pos,'2026-09-08'),(0.,0.))
        self.assertEqual(dividends_on_sale(pos,'2026-09-10'),(10.,2.))
        self.assertEqual(dividends_on_sale(pos,'2026-09-11'),(10.,1.))
        book = dict(cash=50000.-1000.-6.+10.,position=pos)
        order = dict(side='sell',code='s',quantity=100,reason='take_profit_ma5')
        bar = dict(close=11.,lower=9.,paused=False,st=False)
        sale = settle_dividends(book,'2026-09-11',order,bar,lambda *args:200,swing.costs(swing.RULE['fees'],0))
        self.assertAlmostEqual(book['cash']-50000.,sale['pnl'])

    def test_transfer_keeps_entry_principal_and_rebases_stop_and_sale_quantity(self):
        day='2026-06-01'
        pos=dict(code='s',date='2026-05-27',entry=75.10,quantity=100,entry_cost=10.,
                 exit_signal=dict(side='sell',code='s',quantity=100,reason='stop'))
        book=dict(cash=50000.-7510.-10.,position=pos)
        action=dict(code='s',date='2026-05-29',exit_date=day,announced_date='2026-05-26',pay_date=day,
                    shares_available_date=day,cash_per_share=.38,reserve_ratio=.4,dividend_tax_rate=.2,
                    source='announcement.pdf',source_sha256='checked')
        with patch('leader_swing_dividends.cash_actions',return_value={(day,'s'):[action]}), patch(
                'leader_swing_dividends.c.digest',return_value='checked'):
            self.assertEqual(planned_sale_quantity(pos,day),140)
            apply_dividend(book,day,75.10,53.37)
            apply_dividend(book,day,75.10,53.37)
            self.assertEqual(planned_sale_quantity(pos,day),140)
        self.assertEqual((pos['entry_quantity'],pos['exit_signal']['quantity']), (100,140))
        self.assertEqual(swing.stop_price(pos['entry'],pos['entry_quantity'],pos['quantity']),50.42)
        self.assertEqual(dividends_on_sale(pos,day),(38.,7.6))
        bar=dict(close=53.37,lower=48.03,paused=False,st=False)
        sale=settle_dividends(book,day,pos['exit_signal'],bar,lambda *_:200,swing.costs(swing.RULE['fees'],0))
        self.assertAlmostEqual(book['cash']-50000.,sale['pnl'])
