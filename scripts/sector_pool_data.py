"""200股池的时点数据。缓存全市场日线、披露记录和流通A股本的原始响应。"""
import datetime as dt
import gzip
import json
import os
import tempfile
import time
from pathlib import Path

import requests

import baseline_storage as core
from baseline_storage import ZZShare

ROOT = core.ROOT / 'data/sector-200'
EM = 'https://datacenter-web.eastmoney.com/api/data/v1/get'


def cached(path, fetch):
    if path.exists():
        with gzip.open(path, 'rt') as f:
            return json.load(f)['response']
    obj = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with gzip.open(temp, 'wt') as f:
            json.dump({'received_at': core.now().isoformat(), 'response': obj}, f, ensure_ascii=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return obj


def zz_get(source, endpoint, params):
    for attempt in range(3):
        try:
            return source.get(endpoint,params)
        except requests.HTTPError as err:
            if err.response.status_code != 429 or attempt == 2:
                raise
            time.sleep(max(12*(attempt+1),int(err.response.headers.get('Retry-After','0'))))
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
            time.sleep(3*(attempt+1))


def daily(day, source):
    date = day.replace('-', '')
    def fetch():
        archive = core.ROOT / 'data/live-baseline/2026-11-18' / (date + '.json')
        rec = core.load(archive) if archive.exists() else zz_get(source,
            'day', {'trade_date': date, 'candle_mode': 0, 'limit': 6500})
        data = rec['response']['data']
        rows = data['list']
        if (not rows or len(rows) != data['count'] or len(rows) != len({r['ts_code'] for r in rows})
                or any(r['trade_date'] != date for r in rows)):
            raise ValueError('全市场日线不完整 ' + day)
        return data
    return cached(ROOT / 'daily' / (date + '.json.gz'), fetch)['list']


def pages(report, columns, where, order, page_size=500):
    rows = []
    page = 1
    expected = None
    while True:
        params = dict(reportName=report, columns=columns, filter=where, pageSize=page_size,
                      pageNumber=page, sortColumns=order, sortTypes=','.join('1' for _ in order.split(',')))
        response = requests.get(EM, params=params, timeout=25)
        response.raise_for_status()
        obj = response.json()
        if obj.get('code') == 9201 and '暂无' in obj.get('message', ''):
            return []
        if not obj.get('success'):
            raise ValueError(f"{report}: {obj.get('message')}")
        data = obj['result']
        if expected is None:
            expected = data['count']
        if data['count'] != expected:
            raise ValueError('数据分页期间发生变化')
        rows.extend(data['data'])
        if page >= data['pages']:
            if len(rows) != expected:
                raise ValueError('分页结果不完整')
            return rows
        page += 1


def share_capital(symbols, day):
    import hashlib
    result = {}
    symbols = sorted(symbols)
    for i in range(0, len(symbols), 20):
        chunk = symbols[i:i+20]
        key = hashlib.sha256(','.join(chunk).encode()).hexdigest()[:20]
        def fetch():
            codes = ','.join(f'"{s}"' for s in chunk)
            return pages('RPT_F10_EH_EQUITY', 'SECUCODE,END_DATE,NOTICE_DATE,LISTED_A_SHARES',
                         f"(SECUCODE in ({codes}))(END_DATE<='{day}')(NOTICE_DATE<'{day}')",
                         'SECUCODE,END_DATE,NOTICE_DATE')
        try:
            rows = cached(ROOT / 'shares' / day / (key+'.json.gz'), fetch)
        except requests.RequestException:
            # 换手率只供展示；服务不可用的证券保留在 missing_shares。
            continue
        for r in rows:
            s = r['SECUCODE']
            if s not in chunk or r['END_DATE'][:10] > day or r['NOTICE_DATE'][:10] >= day:
                raise ValueError('流通股本时点不符')
            result[s] = r
    return result


def calendar_window(day):
    dates = core.load(core.ROOT / 'data/calendar.json')['dates']
    i = dates.index(day)
    if i < 60 or i+1 >= len(dates):
        raise ValueError('交易日历覆盖不足')
    return dates[i-60:i], dates[i+1]


def prepare_history(day):
    history = {}
    source = ZZShare()
    try:
        dates, _ = calendar_window(day)
        for d in dates:
            for r in daily(d, source):
                s = r['ts_code']
                if s.startswith(('60','00')) and s.endswith(('.SH','.SZ')):
                    history.setdefault(s, []).append(r)
    finally:
        source.session.close()
    return history


THEMES = {'半导体芯片': '980017', '人工智能': '980112', '算力': '399363', '机器人': '980022'}


def theme_members(day, live):
    tags = {}
    sources = {}
    for name, idx in THEMES.items():
        folder = ROOT / 'themes' / idx
        if live:
            r = requests.get('https://www.cnindex.com.cn/sample-detail/detail', params={
                'indexcode':idx,'date':'','pageNum':1,'rows':1000}, timeout=12)
            r.raise_for_status()
            raw = r.json()
            if raw.get('code') != 200:
                raise ValueError('国证成分查询失败 ' + idx)
            rows = raw['data']['rows']
            if not rows or len({x['dateStr'] for x in rows}) != 1 or len(rows) != raw['data']['total']:
                raise ValueError('国证成分快照不完整 ' + idx)
            stamp = rows[0]['dateStr']
            path = folder / (stamp+'.json')
            if not path.exists():
                core.save(path, {'received_at':core.now().isoformat(), 'response':raw})
        options = []
        old = core.PROJECT / '.tools/future-focus-20261105' / (idx+'.json')
        if old.exists():
            options.append(('2026-11-05',core.load(old)))
        for path in sorted(folder.glob('*.json')):
            rec = core.load(path)
            if rec['received_at'][:10] < day or (live and rec['received_at'][:10] == day and rec['received_at'][11:19] < '14:55:00'):
                options.append((rec['received_at'][:10],rec['response']))
        choices = [(o['data']['rows'][0]['dateStr'],o) for received,o in options
                   if received <= day and o['data']['rows'][0]['dateStr'] < day]
        if not choices:
            raise ValueError('缺少决策前可见的主题名单 '+name)
        stamp, raw = max(choices,key=lambda x:x[0])
        if (dt.date.fromisoformat(day)-dt.date.fromisoformat(stamp)).days > 35:
            raise ValueError('主题名单过期 '+name)
        rows = raw['data']['rows']
        if (len({r['seccode'] for r in rows}) != raw['data']['total']
                or any(r['dateStr'] != stamp for r in rows)):
            raise ValueError('主题名单不完整 '+name)
        sources[name] = {'index':idx,'date':stamp}
        for r in rows:
            tags.setdefault(r['seccode'],[]).append(name)
    return tags, sources
