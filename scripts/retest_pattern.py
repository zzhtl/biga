"""日线两次局部低点及14:55转升确认，只读截点前价格。"""
from math import isfinite

EPS=1e-9


def bar(row):
    if str(row.get('tradestatus','1'))=='0' or row.get('is_paused') or not float(row.get('volume') or 0):
        return None
    vals=tuple(float(row[k]) for k in ('low','high','close'))
    prev=float(row.get('preclose',row.get('prev_close')))
    assert all(isfinite(v) and v>0 for v in (*vals,prev)) and vals[0]<=vals[2]<=vals[1]
    return (*vals,prev)


def prior_points(dates,hist,ref):
    points=[];scale=1.
    for d in reversed(dates):
        row=hist[d]
        if row is None:break
        low,high,close,prev=row
        scale*=ref/close
        points.append((d,low*scale,high*scale,close*scale))
        ref=prev
    return points[::-1]
