import unittest
from unittest.mock import patch

import leader_swing as swing
from leader_swing_data import CAL
from leader_swing_w_live import decide


class BreadthTest(unittest.TestCase):
    def setUp(self):
        self.d='2026-11-24'
        i=CAL.index(self.d)
        self.dates=CAL[i-60:i]
        self.fs={k:dict(close=10.,month=.03 if k=='a' else -.02,trend=.08,strength=1.,above_ma10=True,
                        amount=3e8,low_vol=-.022,ma10=9.8) for k in 'abcd'}
        self.rates=swing.costs(swing.RULE['fees'],0.)

    def test_weak_market_does_not_nominate_or_observe_a_stock(self):
        rec=dict(positive_breadth=1,scoreable=4)
        states={'a':(10.,False),'b':(10.,False),'c':(9.95,False),'d':(10.,True)}
        with patch('leader_swing_w_live.known_crossings') as crossings:
            view=decide(self.d,swing.new_book(),rec,{},self.fs,self.dates,set(),self.rates,None,states=states)
        crossings.assert_not_called()
        self.assertEqual(view['order'],{'side':'cash'})
        self.assertNotIn('strength_watch',view)
