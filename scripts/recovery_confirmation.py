"""年度自适应入口的回升结构确认，只读取决策日前完整日线。"""
from functools import lru_cache
from math import fsum

import baseline_storage as c
from retest_pattern import EPS, prior_points

RULE_FILE = c.PROJECT/'resources/strategies/structure_confirmation.v1.json'
RULE = c.load(RULE_FILE)


def confirmation(points, rule=RULE):
    n, lag, side = rule['ma_sessions'], rule['slope_sessions'], rule['pivot_side']
    if len(points) != rule['history_sessions']:
        raise ValueError('回升确认缺少完整历史窗口')
    ma = fsum(p[3] for p in points[-n:])/n
    old = fsum(p[3] for p in points[-n-lag:-lag])/n
    close = points[-1][3]
    pivots = [i for i in range(side, len(points)-side)
              if all(p[1] >= points[i][1]-EPS for p in points[i-side:i])
              and all(p[1] > points[i][1]+EPS for p in points[i+1:i+side+1])]
    evidence = dict(structure=False)
    if len(pivots) >= 2:
        left, right = pivots[-2:]
        neck = max((p[2] for p in points[left+1:right]), default=points[left][2])
        evidence.update(left_day=points[left][0], left_low=points[left][1],
                        right_day=points[right][0], right_low=points[right][1], neckline=neck,
                        confirmed_at=points[right+side][0])
        evidence['structure'] = (right-left >= rule['min_pivot_spacing']
            and len(points)-1-right <= rule['max_right_pivot_age']
            and points[right][1] > points[left][1]+EPS
            and min(p[1] for p in points[right:]) >= points[right][1]-EPS
            and close > neck+EPS)
    return dict(as_of=points[-1][0], close=close, ma20=ma, ma20_prior5=old,
                above_ma20=close > ma+EPS, trend=close > ma+EPS and ma > old+EPS, **evidence)


class Features:
    def __init__(self, market, calendar):
        self.market = market
        self.calendar = calendar
        self.index = {d:i for i,d in enumerate(calendar)}

    @lru_cache(None)
    def stock(self, code, day):
        i = self.index[day]
        dates = self.calendar[max(0,i-RULE['history_sessions']):i]
        history = {}
        for d in dates:
            row = self.market.bar(code,d)
            if row is None or row['paused'] or row['st']:
                raise ValueError(f'{day} {code} 回升确认历史缺失或不可评分：{d}')
            history[d] = tuple(row[k] for k in ('low','high','close','previous'))
        ref = self.market.facts[day][code]['close']
        return confirmation(prior_points(dates,history,ref))

    def check(self, code, day):
        evidence = dict(self.stock(code,day))
        return evidence['trend'] and evidence['structure'], evidence
