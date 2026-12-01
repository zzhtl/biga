"""正式基准的行情存储、公开报价与序列化。"""
import concurrent.futures
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from zoneinfo import ZoneInfo
import requests

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT/'.data/volume-price-core'
sys.path.append(str(ROOT))
ZONE = ZoneInfo('Asia/Shanghai')
def now():
    return dt.datetime.now(ZONE)


def load(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("w") as file:
        file.write(encoded(value) + "\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def same_bar(provider, frequency, previous, incoming):
    if previous == incoming:
        return True
    if provider != 'BaoStock' or frequency != '1d':
        return False
    optional = {'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM'}
    # 两个已核实日线入口请求的估值列不同；共有字段仍须逐项完全相同。
    return (set(previous) ^ set(incoming)) <= optional and all(
        previous[k] == incoming[k] for k in set(previous) & set(incoming))

def timeline(interval):
    return [f"{clock // 60:02}:{clock % 60:02}:00" for clock in list(range(570 + interval, 691, interval)) + list(range(780 + interval, 901, interval))]

class Store:
    def __init__(self):
        self.db = sqlite3.connect((ROOT/"data/core.sqlite3").as_uri()+"?mode=rw", uri=True)

    def get_bars(self, provider, code, frequency, start, end):
        key = (provider, code, frequency, start, end)
        conflicts = self.db.execute("SELECT b.payload,c.payload FROM conflicts c JOIN bars b USING(provider,code,frequency,time) WHERE c.provider=? AND c.code=? AND c.frequency=? AND c.time>=? AND c.time<=?", key)
        if any(not same_bar(provider, frequency, json.loads(a), json.loads(b)) for a,b in conflicts):
            raise ValueError(f"行情冲突待核验：{provider} {code} {start}—{end}")
        return [json.loads(r[0]) for r in self.db.execute("SELECT payload FROM bars WHERE provider=? AND code=? AND frequency=? AND time>=? AND time<=? ORDER BY time", key)]


@contextlib.contextmanager
def locked(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'run.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield

GRID=timeline(5)[:-1]

class ZZShare:
    def __init__(self):
        self.session=requests.Session()
        self.session.headers.update({'sdk-key':'anonymous'})
        self.next_request=0.

    def get(self,endpoint,params):
        time.sleep(max(0,self.next_request-time.monotonic()))
        self.next_request=time.monotonic()+2.05
        at=now().isoformat()
        response=self.session.get('https://api.zizizaizai.com/v3/market/kline/'+endpoint,params=params,timeout=10)
        response.raise_for_status();obj=response.json()
        if obj.get('code')!=200:raise ValueError('ZZShare 未返回成功状态')
        return {'request_at':at,'received_at':now().isoformat(),'endpoint':endpoint,'params':params,'response':obj}

    def minute_pool(self,codes,day,output):
        results={}
        for code in codes:
            symbol=code[3:]+'.'+code[:2].upper()
            record=self.get('minute/'+symbol,{'freq':'5min','trade_time':day.replace('-','')})
            rows=[]
            for r in record['response']['data']['list']:
                stamp=dt.datetime.strptime(r['trade_time'],'%Y%m%d%H%M').strftime('%Y-%m-%d %H:%M:%S')
                if r['code']!=symbol or stamp[:10]!=day:raise ValueError('第二来源代码或日期不符')
                if stamp<=day+' 14:55:00':
                    rows.append({'code':code,'day':stamp,'adjustflag':'3',
                                 **{k:float(r[k]) for k in ('open','high','low','close','amount')},'volume':float(r['vol'])})
            record['rows']=rows;save(output/(code+'.json'),record);results[code]=record
        return results


def quotes(codes):
    symbols=sorted(code.replace('.','') for code in codes)
    def fetch(chunk):
        res=requests.get('https://qt.gtimg.cn/q='+','.join(chunk),timeout=10)
        res.raise_for_status()
        return {'received_at':now().isoformat(),'body':res.content.decode('gb18030'),'codes':chunk}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fetch,[symbols[i:i+60] for i in range(0,len(symbols),60)]))
