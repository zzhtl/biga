from types import SimpleNamespace
import unittest

from recovery_confirmation import Features, confirmation


def points(closes):
    return [(f'{i:03}',p-.2,p+.2,p) for i,p in enumerate(closes)]


class RecoveryConfirmationTest(unittest.TestCase):
    def test_bounce_above_falling_average_is_not_confirmed(self):
        prices = [20-i*.1 for i in range(59)]+[17.]
        result = confirmation(points(prices))
        self.assertTrue(result['above_ma20'])
        self.assertFalse(result['trend'])

    def test_higher_low_requires_completed_right_side_and_neckline_break(self):
        prefix = [20-i*.1 for i in range(44)]
        tail = [15,14,13,12,13,14,15,14,13,14,15,16,17,18,19,20]
        result = confirmation(points(prefix+tail))
        self.assertTrue(result['structure'])
        self.assertEqual((result['left_day'],result['right_day'],result['confirmed_at']),('047','052','054'))
        tail[-1] = 14.8
        self.assertFalse(confirmation(points(prefix+tail))['structure'])
        # 最后一个低点尚未得到两个已完成右侧交易日确认。
        self.assertFalse(confirmation(points([20-i*.1 for i in range(52)]+[14,13,12,13,14,13,12.5,13.5]))['structure'])

    def test_falling_second_low_is_rejected(self):
        values = [20-i*.1 for i in range(44)]+[15,14,13,12,13,14,15,14,11,14,15,16,17,18,19,20]
        self.assertFalse(confirmation(points(values))['structure'])

    def test_visible_dates_and_corporate_action_price_basis(self):
        dates = [f'{i:03}' for i in range(61)]
        prices = [10+i*.1 for i in range(60)]
        def market(split):
            def bar(code,day):
                self.assertLess(day,dates[-1])
                i = int(day)
                scale = .5 if split and i>=45 else 1.
                return dict(close=prices[i]*scale,previous=(prices[i-1] if i else prices[0])*scale,
                            low=(prices[i]-.2)*scale,high=(prices[i]+.2)*scale,paused=False,st=False)
            return SimpleNamespace(bar=bar,facts={dates[-1]:{'s':dict(close=prices[-1]*(.5 if split else 1.))}})
        a = Features(market(False),dates).stock('s',dates[-1])
        b = Features(market(True),dates).stock('s',dates[-1])
        self.assertEqual((a['trend'],a['structure']),(b['trend'],b['structure']))
        self.assertAlmostEqual(a['ma20']/2,b['ma20'])
        self.assertEqual(a['as_of'],'059')

    def test_incomplete_history_is_not_cash_or_a_valid_signal(self):
        with self.assertRaises(ValueError):
            confirmation(points([10.]*59))


if __name__=='__main__':
    unittest.main()
