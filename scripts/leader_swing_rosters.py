"""用归档日线、指数调样和已披露财务数据重建不设市值门槛的龙头池。"""
from collections import defaultdict, deque
from functools import lru_cache
import gzip
import json

import industry_leaders as leaders
from leader_swing_data import CAL, DATA, LEADERS, OUT, PROJECT, c, code
from sector_pool_data import THEMES


def rebuild_2026(days, path):
    archives = {}

    def read(file):
        archives[str(file.relative_to(PROJECT))] = c.digest(file)
        if file.suffix == '.gz':
            with gzip.open(file, 'rt') as stream:
                return json.load(stream)
        return c.load(file)

    capture = LEADERS/'sources/2026-11-19'
    history = LEADERS/'swing-low-2026/financial'
    original = history/'originals'
    supplements = OUT/'w-union-5pct/coverage'
    corrections = read(original/'corrections.json')
    receipts = read(supplements/'original-receipts.json')['records']
    for addition in (read(supplements/'row-receipts.json'), read(supplements/'bse-receipts.json')['records']):
        for period, rows in addition.items():
            receipts.setdefault(period, {}).update(rows)
    industries = {r['SECUCODE']:r['EM2016'] for r in read(capture/'industry.json.gz')['response']
                  if r.get('SECUCODE') and r.get('EM2016')}
    memberships = read(DATA/'sector-200/june-november/memberships.json')
    fields = ('TOTAL_OPERATE_INCOME','PARENT_NETPROFIT')

    @lru_cache(None)
    def period_rows(period):
        name = period+'.json.gz'
        file = next(p for p in (capture/name, history/name,
                    LEADERS/'backtest-20260701-20261119/financial'/name) if p.exists())
        rows = {r['SECUCODE']:r for r in read(file)['response']}
        source = original/name
        proofs = {k:v for k,v in read(source).items() if v} if source.exists() else {}
        proofs.update({k:v for k,v in receipts.get(period, {}).items() if v})
        return rows, proofs

    def confirmed_statements(period, day):
        rows, proofs = period_rows(period)
        selected = dict(rows)
        for symbol, proof in proofs.items():
            row = rows.get(symbol, {})
            if (row.get('NOTICE_DATE') and row.get('UPDATE_DATE')
                    and max(row['NOTICE_DATE'][:10], row['UPDATE_DATE'][:10]) < day):
                continue
            changes = corrections.get(period, {})
            events = changes.get(symbol[:6], [])+changes.get(proof.get('filing_code',''), [])
            notice = proof['notice']
            if (notice >= day or any(notice < e['date'] <= day for e in events)
                    or not all(field in proof['fields'] for field in fields)):
                continue
            selected[symbol] = {**row, 'SECUCODE':symbol, 'REPORTDATE':period,
                                'SECURITY_NAME_ABBR':row.get('SECURITY_NAME_ABBR') or symbol,
                                'NOTICE_DATE':notice, 'UPDATE_DATE':notice,
                                **{field:proof['fields'][field]['value'] for field in fields}}
        return selected

    rosters = {}
    windows = defaultdict(lambda: deque(maxlen=60))
    start = CAL.index(days[0])
    for i in range(start-60, CAL.index(days[-1])):
        prior = CAL[i]
        stamp = prior.replace('-', '')
        response = read(DATA/'sector-200/daily'/(stamp+'.json.gz'))['response']
        rows = {r['ts_code']:r for r in response['list']}
        if len(rows) != len(response['list']) or len(rows) != response['count']:
            raise ValueError(f'{prior} 全市场日线记录数不符')
        for symbol, row in rows.items():
            if row['trade_date'] != stamp:
                raise ValueError(f'{prior} {symbol} 全市场日线日期不符')
            if symbol.startswith(('60','00')) and symbol.endswith(('.SH','.SZ')):
                windows[symbol].append(row)
        if i < start-1:
            continue
        day = CAL[i+1]
        first = CAL[i-59].replace('-', '')
        history_by_symbol = {k:list(windows[k]) for k in rows if k in windows
                             and len(windows[k])==60 and windows[k][0]['trade_date']==first}
        tags = defaultdict(list)
        for name, index in THEMES.items():
            visible = [r for r in memberships[index] if r['published'] < day and r['as_of'] <= prior]
            if not visible:
                raise ValueError(f'{day} 缺少当时已生效主题名单 {index}')
            for symbol in max(visible, key=lambda r:r['as_of'])['codes']:
                tags[symbol].append(name)
        periods = leaders.periods(day)
        statements = [confirmed_statements(period,day) for period in periods]
        pool, coverage = leaders.build(day,history_by_symbol,rows,industries,statements,tags)
        rosters[day] = dict(prior=prior, pool=[code(r['symbol']) for r in pool], coverage=coverage, periods=periods)
    if list(rosters) != days:
        raise ValueError('龙头池与回测交易日历不符')
    c.save(path, dict(rule_sha256=c.digest(leaders.CURRENT_FILE), days=rosters, sources=archives,
                      industry_scope='归档东方财富行业快照；财报按公告和更新日期过滤，主题用已公布已生效名单'))
    return rosters
