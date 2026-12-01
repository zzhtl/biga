"""形态的时间边界、真假突破、破底失效及 OR 选股。"""
from datetime import date,timedelta
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.data/volume-price-core'))
import pattern_entries as p


def dates(n):
    return [(date(2026,1,1)+timedelta(days=i)).isoformat() for i in range(n)]


def bottom_points(right=10.1):
    keys=[(0,13.),(18,13.2),(28,10.),(33,11.),(38,right),(45,11.5),(59,11.8)]
    result=[];ds=dates(60)
    for (a,x),(b,y) in zip(keys,keys[1:]):
        for i in range(a,b):
            px=x+(y-x)*(i-a)/(b-a);result.append((ds[i],px-.05,px+.05,px))
    return result+[(ds[-1],11.75,11.85,11.8)]


class EntriesTest(unittest.TestCase):
    def test_double_bottom_waits_for_completed_right_side_and_uses_stop(self):
        pts=bottom_points();day=dates(61)[-1]
        for n in (39,40):
            self.assertFalse(p.confirmed_bottom(pts[:n],day,12,11.4)['confirmed'])
        hit=p.confirmed_bottom(pts[:41],day,12,11.4)
        self.assertTrue(hit['confirmed'])
        self.assertEqual((hit['right_confirmed_at'],hit['first_breakout']),(pts[40][0],day+' 14:55'))
        self.assertEqual(hit['spacing'],10)
        self.assertEqual(hit['stop'],9.94)
        self.assertTrue(p.confirmed_bottom(pts,day,12,9.95)['confirmed'])
        self.assertFalse(p.confirmed_bottom(pts,day,12,9.94)['confirmed'])
        self.assertFalse(p.confirmed_bottom(pts,day,hit['neckline'],11.)['confirmed'])
        invalid=[*pts[:-1],(pts[-1][0],9.93,11.85,11.8)]
        self.assertEqual(p.confirmed_bottom(invalid,day,12,11.4)['state'],'invalidated')

    def test_decline_spacing_and_divergence(self):
        pts=bottom_points(9.95);day=dates(61)[-1]
        a=p.confirmed_bottom(pts,day,12,11.4)
        self.assertTrue(a['confirmed'])
        self.assertFalse(a['right_holds'])
        self.assertTrue(a['macd_divergence'] or a['rsi_divergence'])
        self.assertEqual(a['score'],1)
        self.assertFalse(p.confirmed_bottom(bottom_points(9.5),day,12,11.4)['confirmed'])
        compressed=[(d,10+(l-10)*.05,10+(h-10)*.05,10+(c-10)*.05) for d,l,h,c in pts]
        self.assertFalse(p.confirmed_bottom(compressed,day,12,11.4)['confirmed'])
        short=pts[:30]+pts[36:]
        self.assertLess(p.confirmed_bottom(short,day,12,11.4)['spacing'],5)
        self.assertFalse(p.confirmed_bottom(short,day,12,11.4)['confirmed'])

    def test_w_first_breakout_requires_expansion_and_cannot_repeat(self):
        code='sh.600001';points=bottom_points()[:41]
        def evaluate(pts,price,volume,seen=()):
            ds=[x[0] for x in pts];history=[]
            for i,(d,low,high,close) in enumerate(pts):
                history.append(dict(trade_date=d.replace('-',''),low=low,high=high,close=close,
                               prev_close=pts[i-1][3] if i else close,volume=1000))
            day=(date.fromisoformat(ds[-1])+timedelta(days=1)).isoformat()
            return p.evaluate_w(code,history,ds,day,price,pts[-1][3],pts[-1][3],pts[-1][3]-.01,volume,1000,seen)
        hit=evaluate(points,11.15,1300)
        self.assertTrue(hit['matched'])
        self.assertFalse(evaluate(points,11.05,1300)['matched'])
        for volume in (1000,900):
            missed=evaluate(points,11.15,volume)
            self.assertTrue(missed['fresh_crossing'])
            self.assertFalse(missed['matched'])
        key=p.shape_key(code,hit['double_bottom'])
        self.assertFalse(evaluate(points,11.15,1300,{key})['matched'])
        # 日线此前收盘曾突破，后来跌回并再放量越过也不重新触发。
        later=points+[(dates(43)[41],10.8,11.3,11.2),(dates(43)[42],10.7,11.1,10.99)]
        self.assertFalse(evaluate(later,11.3,1400)['matched'])

    def test_minor_dip_after_a_deeper_left_bottom_is_not_the_w_left_leg(self):
        # 在真正左底和峰顶之间插入一个更高的小凹口，也能通过左右各2根的局部检查。
        keys=[(0,13.),(18,13.2),(28,10.),(31,10.65),(34,10.2),(38,11.3),(44,10.1),(48,11.55),(59,11.8)]
        ds=dates(60);pts=[]
        for (a,x),(b,y) in zip(keys,keys[1:]):
            for i in range(a,b):
                close=x+(y-x)*(i-a)/(b-a);pts.append((ds[i],close-.05,close+.05,close))
        pts.append((ds[-1],11.75,11.85,11.8))
        old=p.confirmed_bottom(pts,dates(61)[-1],12,11.5)
        strict=p.confirmed_bottom(pts,dates(61)[-1],12,11.5,structural=True)
        self.assertEqual(old['left_day'],ds[34])
        self.assertEqual((strict['left_day'],strict['right_day'],strict['neckline_day']),(ds[28],ds[44],ds[38]))
        self.assertTrue(strict['right_holds'])


if __name__=='__main__':unittest.main()
