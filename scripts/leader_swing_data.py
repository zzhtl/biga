"""原80股与现行龙头池的逐日输入，保留权益公告、未复权价格和收盘分钟校验。"""
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

import requests
import leader_swing as strategy

PROJECT = strategy.RULE_FILE.parents[2]
CORE = PROJECT / '.data/volume-price-core'
sys.path.append(str(CORE))
import baseline_storage as c
from sector_pool_data import cached

DATA = CORE / 'data'
LEADERS = DATA / 'leader-pool'
OUT = LEADERS / 'leader-swing-v1'
_manifest = c.load(PROJECT / '.data/baseline-v1/manifest.json')
if (DATA/'full-2024/calendar.json').is_file():
    CAL = sorted(set(c.load(DATA/'calendar.json')['dates']) | set(c.load(DATA/'full-2024/calendar.json')['dates']))
else:
    CAL = sorted(set(_manifest['calendar']) | set(_manifest['paper_calendar']))


def code(symbol):
    return symbol[-2:].lower()+'.'+symbol[:6]


def record_dates(start, end, source_hashes=None):
    url = 'https://datacenter.eastmoney.com/securities/api/data/v1/get'
    page, count, expected = 1, 0, None
    records = defaultdict(set)
    while True:
        params = dict(reportName='RPT_F10_DIVIDEND_MAIN', columns='SECUCODE,NOTICE_DATE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,INFO_CODE',
                      filter=f"(EQUITY_RECORD_DATE>='{start}')(EQUITY_RECORD_DATE<='{end}')", sortColumns='EQUITY_RECORD_DATE,SECUCODE,INFO_CODE',
                      sortTypes='1,1,1', pageSize=500, pageNumber=page, source='HSF10', client='PC')
        path = OUT/'dividends'/f'{start}_{end}_{page}.json.gz'
        def fetch():
            resp = requests.get(url, params=params, timeout=25)
            resp.raise_for_status()
            data = resp.json()
            if data.get('code') == 9201 and '暂无' in data.get('message',''):
                return dict(params=params, received=c.now().isoformat(), count=0, pages=1, rows=[])
            if not data['success']:
                raise ValueError(data.get('message'))
            body = data['result']
            return dict(params=params, received=c.now().isoformat(), count=body['count'], pages=body['pages'], rows=body['data'])
        block = cached(path, fetch)
        if source_hashes is not None:
            source_hashes[str(path.relative_to(PROJECT))] = c.digest(path)
        if expected is None:
            expected = block['count']
        if block['params'] != params or expected != block['count']:
            raise ValueError('登记日公告参数或分页总数不符')
        for r in block['rows']:
            d = r['EQUITY_RECORD_DATE'][:10]
            if not start <= d <= end:
                raise ValueError(f'登记日公告日期越界 {d}')
            # 同一次公告可有多条方案明细；风控只使用当日登记的证券集合。
            count += 1
            if r['NOTICE_DATE'] and r['NOTICE_DATE'][:10] < d:
                records[d].add(code(r['SECUCODE']))
        if page >= block['pages']:
            if count != expected:
                raise ValueError('登记日公告缺页')
            return records
        page += 1


def sector_bar(row):
    return dict(close=row['close'], previous=row['prev_close'], amount=row['turnover'], volume=row['volume'],
                paused=bool(row['is_paused']), st=bool(row['is_st']), lower=row['low_limit'], upper=row['high_limit'])


class Market:
    def __init__(self, year, *, leader_rosters=None, excluded=()):
        self.calendar = CAL
        self.prior = dict(zip(CAL[1:], CAL))
        self.data = defaultdict(dict)
        self.daily_rows = defaultdict(dict)
        self.files = {}
        spans = {2023:('2023-07-10','2023-12-29'), 2026:('2026-04-27','2026-11-23')}
        start, end = spans.get(year, (f'{year}-01-01', f'{year}-12-31'))
        if leader_rosters is not None:
            if year!=2026:raise ValueError('逐日龙头池回测只覆盖2026')
            start='2026-01-01'
        self.days = [d for d in CAL if start <= d <= end]
        warmup = CAL[CAL.index(self.days[0])-60:CAL.index(self.days[-1])+1]
        self.pool = self.load_leaders(warmup,leader_rosters) if year == 2026 else self.load_core(year,warmup,excluded)
        self.record_sources = {}
        self.records = record_dates(start, end, self.record_sources)
        self.facts = {}
        self.coverage = {}
        for day in self.days:
            idx = CAL.index(day)
            dates = CAL[idx-60:idx]
            members = self.pool[day]
            rows = {}
            for k in members:
                bars = [self.bar(k, t) for t in dates]
                if any(b is None for b in bars):
                    raise ValueError(f'{k} {day} 信号日线有缺口')
                f = strategy.factors(bars)
                if f is not None:
                    rows[k] = f
            self.facts[day] = rows
            self.coverage[day] = [len(members),len(rows)]

    def read(self, path):
        self.files[str(path.relative_to(PROJECT))] = c.digest(path)
        return c.load(path)

    def load_core(self, year, warmup, excluded):
        parts = [DATA/'full-2024/scenarios/ZZShare/dataset.json']
        if year == 2025:
            parts.extend([DATA/'cross-year/2025/dataset.json', DATA/'entry-time-2026/parts/warm-tail/1455.json'])
        prev_pools = {}
        for path in parts:
            raw = self.read(path)
            prev_pools.update(raw['pools']['technology80'])
        pool = {d:prev_pools[self.prior[d]]['codes'] for d in self.days}
        if any(len(set(members)) != 80 for members in pool.values()):
            raise ValueError('原80股逐日名单不完整')
        pool = {d:[k for k in members if k not in excluded] for d,members in pool.items()}
        store = c.Store()
        try:
            for k in sorted({k for members in pool.values() for k in members}):
                for r in store.get_bars('BaoStock',k,'1d',warmup[0],warmup[-1]):
                    if not r.get('close') or not r.get('preclose'):
                        continue
                    if r['adjustflag'] != '3':
                        raise ValueError(f'{k} 非未复权行情')
                    ref = float(r['preclose'])
                    st = r['isST']=='1'
                    pct = 5 if st else 10
                    p = strategy.cents(ref)
                    self.data[k][r['date']] = dict(close=float(r['close']), previous=ref, paused=r['tradestatus']!='1',
                        open=float(r['open'] or 0), low=float(r['low'] or 0), high=float(r['high'] or 0),
                        st=st, amount=float(r.get('amount') or 0), volume=float(r.get('volume') or 0),
                        lower=((p*(100-pct)+50)//100)/100, upper=((p*(100+pct)+50)//100)/100)
        finally:
            store.db.close()
        return pool

    def load_leaders(self, warmup, roster):
        if roster is None or sorted(roster)!=self.days:
            raise ValueError('逐日龙头池与交易日历不符')
        pool = {}
        for d in self.days:
            if roster[d]['prior'] != self.prior[d]:
                raise ValueError(f'{d} 盘前龙头名单缺失')
            pool[d] = roster[d]['pool']
        universe = {k for members in pool.values() for k in members}
        for day in warmup:
            path = DATA/'sector-200/daily'/(day.replace('-','')+'.json.gz')
            self.files[str(path.relative_to(PROJECT))] = c.digest(path)
            with gzip.open(path,'rt') as f:
                response = json.load(f)['response']
            if len(response['list']) != response['count']:
                raise ValueError(f'{day} 日线不完整')
            for r in response['list']:
                k = code(r['ts_code'])
                if k in universe:
                    if r['trade_date'] != day.replace('-','') or day in self.data[k]:
                        raise ValueError(f'{k} {day} 日期或唯一性异常')
                    self.daily_rows[k][day] = r
                    self.data[k][day] = {**sector_bar(r), 'open':r['open'], 'low':r['low'], 'high':r['high']}
        return pool

    def bar(self, k, day):
        return self.data[k].get(day)


class AuctionVolume:
    def __init__(self):
        from public_history import HOST
        sys.path.insert(0, str(PROJECT/'.tools/tdx-deps'))
        from pytdx.hq import TdxHq_API
        self.host = HOST
        self.api = TdxHq_API()
        self.files = {}

    @lru_cache(None)
    def minute(self, k, d):
        path = OUT/'auction'/d/(k+'.json.gz')
        def fetch():
            for _ in range(3):
                if self.api.client is None:
                    self.api.connect(self.host, 7709, time_out=5)
                rows = self.api.get_history_minute_time_data(int(k.startswith('sh.')),k[3:],int(d.replace('-','')))
                if rows and len(rows)==240:
                    return dict(code=k, date=d, provider='TDX历史分时', received=c.now().isoformat(), rows=rows)
                self.api.disconnect()
            raise ValueError(f'{d} {k} 通达信缺少完整240个时点')
        record = cached(path, fetch)
        if record['code']!=k or record['date']!=d or len(record['rows'])!=240:
            raise ValueError(f'{d} {k} 分钟档案不符')
        self.files[str(path.relative_to(PROJECT))] = c.digest(path)
        return record['rows'][-1]

    def __call__(self, k, d, bar):
        last = self.minute(k,d)
        shares = last['vol']*100
        if abs(last['price']-bar['close']) > .00001 or not 0 <= shares <= bar['volume']+100:
            raise ValueError(f'{d} {k} 收盘分钟与未复权独立日线不符')
        return shares

    def close(self):
        self.api.disconnect()
