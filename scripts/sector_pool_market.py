"""复用通达信5分钟和第二来源的实际午间/截点报价，保留日期和来源。"""
import threading
from concurrent.futures import ThreadPoolExecutor

import baseline_storage as c
from baseline_storage import GRID, ZZShare, quotes
from sector_pool_data import daily, zz_get


def sec_code(symbol):
    return symbol[-2:].lower()+'.'+symbol[:6]


def status(pool, day, live, folder):
    if not live:
        source = ZZShare()
        try:
            # 回放仅取开盘前确定的前收和ST标记，停牌以分钟是否存在另行核实。
            return {r['ts_code']:{'ref':r['prev_close'],'st':bool(r['is_st']),'halt':bool(r['is_paused'])}
                    for r in daily(day,source)}
        finally:
            source.session.close()
    path = folder/'status.json'
    if not path.exists():
        if c.now().strftime('%H:%M:%S') >= '14:55:00':
            raise ValueError('缺少14:55前交易状态，不能补作盘前决定')
        c.save(path, quotes([sec_code(r['symbol']) for r in pool]))
    state = {}
    for block in c.load(path):
        if block['received_at'][:10] != day or block['received_at'][11:19] >= '14:55:00':
            raise ValueError('交易状态快照超出截点')
        for line in block['body'].splitlines():
            symbol = line[4:10]+'.'+line[2:4].upper()
            q = line.split('"')[1].split('~')
            if len(q)>38 and q[30][:8] == day.replace('-','') and q[30][8:14]<'145500':
                state[symbol] = dict(ref=float(q[4]),st='ST' in q[1].upper() or '退' in q[1],halt=float(q[6])<=0)
    return state


def native(code, day, source, folder, morning=False):
    path = folder/('morning' if morning else 'witness')/day/(code+'.json')
    old = c.ROOT/'data/live-baseline'/day/'independent'/(code+'.json')
    if path.exists() or old.exists():
        r = c.load(path if path.exists() else old)
        return r['rows']
    symbol = code[3:]+'.'+code[:2].upper()
    rec = zz_get(source,'minute/'+symbol,{'freq':'5min','trade_time':day.replace('-','')})
    rows = []
    for b in rec['response']['data']['list']:
        stamp = b['trade_time']
        if b['code'] != symbol or stamp[:8] != day.replace('-',''):
            raise ValueError('第二行情源日期或证券不符')
        hhmm = stamp[8:10]+':'+stamp[10:12]+':00'
        if hhmm <= ('11:30:00' if morning else '14:55:00'):
            rows.append(dict(day=day+' '+hhmm,code=code,volume=b['vol'],**{k:b[k] for k in ('open','high','low','close','amount')}))
    expected = GRID[:24] if morning else GRID
    if [b['day'][11:] for b in rows] != expected:
        raise ValueError('第二来源时点不完整 '+code)
    c.save(path, {'received_at':rec['received_at'],'rows':rows})
    return rows


def bars(pool, days, calendar, folder):
    import public_history as tdx
    clients = []
    local = threading.local()
    def fetch(row):
        code = sec_code(row['symbol'])
        path = folder/'tdx'/(code+'.json')
        if path.exists():
            return c.load(path)['rows']
        if not hasattr(local,'client'):
            local.client = tdx.RecordedClient(tdx.HOST)
            local.client.connect()
            clients.append(local.client)
        current = c.now().date().isoformat()
        gap = len([d for d in calendar if days[0]<=d<=current])
        if gap>15:
            rec,_,_ = tdx.fetch(code,days,calendar,{d:'14:55' for d in days})
            fetched = rec['rows']
        else:
            raw = local.client.bars(0,code[3:],0,min(800,(gap+2)*48),market=int(code.startswith('sh.')))
            fetched = tdx.normalize(raw,code)
        selected = [b for b in fetched if b['day'][:10] in days and b['day'][11:]<='14:55:00']
        standard = list(GRID)
        shifted = standard.copy()
        shifted[23] = '13:00:00'
        for d in days:
            seq = [b['day'][11:] for b in selected if b['day'][:10]==d]
            if seq not in (standard,shifted):
                raise ValueError('通达信5分钟序列不完整 '+code+' '+d)
        c.save(path,{'received_at':c.now().isoformat(),'rows':selected})
        return selected
    try:
        with ThreadPoolExecutor(max_workers=6) as ex:
            return dict(zip((r['symbol'] for r in pool),ex.map(fetch,pool),strict=True))
    finally:
        for client in clients:
            client.close()


def confirmed_secondary(code, day, rows, folder):
    """主源与第二来源冲突时，逐根核对智兔原始记录及其量额精度。"""
    import zhitu
    stamp = day.replace('-', '')
    rec, path = zhitu.history(code,'5',stamp+'093500',stamp+'145500')
    proof = rec['data']
    times = [day+' '+t for t in GRID]
    if ([r['day'] for r in rows] != times or [z['t'] for z in proof] != times
            or any(r['code'] != code or any(r[k] != z[field] for k,field in (
                ('open','o'),('high','h'),('low','l'),('close','c')))
                or not (0<r['low']<=min(r['open'],r['close'])<=max(r['open'],r['close'])<=r['high']
                        and min(r['volume'],r['amount'],z['v'],z['a'])>=0
                        and abs(r['volume']-100*z['v'])<=100 and abs(r['amount']-z['a'])<=1)
                for r,z in zip(rows,proof,strict=True))):
        raise ValueError('第三来源未能确认完整截点行情 '+code)
    c.save(folder/'reconciled'/day/(code+'.json'),dict(source='Zhitu',verified_rows=len(rows),
           used='ZZShare',received_at=rec['received_at'],evidence=str(path.relative_to(c.ROOT)),sha256=c.digest(path)))
    return rows


def canonical(rows, day, code, source, folder, reconcile=False):
    target = [b for b in rows if b['day'][:10]==day and b['day']<=day+' 14:55:00']
    shifted = GRID.copy()
    shifted[23] = '13:00:00'
    if ([b['day'][11:] for b in target] not in (GRID,shifted) or
            any(b['code'] != code for b in target)):
        raise ValueError('截点网格或股票代码不符 '+code)
    if target[23]['day'][11:] == '13:00:00':
        proof = native(code,day,source,folder,morning=True)[:24]
        if ([b['day'][11:] for b in proof]!=GRID[:24] or any(
                (a['open'],a['high'],a['low'],a['close'])!=(b['open'],b['high'],b['low'],b['close'])
                for a,b in zip(target[:24],proof,strict=True))):
            if reconcile:
                return confirmed_secondary(code,day,native(code,day,source,folder),folder)
            raise ValueError('午间报价冲突 '+code)
        target = proof+target[24:]
    return target


def daily_bar(bar):
    stamp = bar['trade_date']
    return dict(date=stamp[:4]+'-'+stamp[4:6]+'-'+stamp[6:],volume=bar['volume'],amount=bar['turnover'],
                **{k:bar[k] for k in ('open','high','low','close')})
