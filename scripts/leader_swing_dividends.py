"""核对持仓分红和转增，按实际卖出日核算股息税。"""
from calendar import monthrange
from datetime import date
from fractions import Fraction
from functools import lru_cache
import re
import requests

from leader_swing_data import DATA, OUT, PROJECT, c
from leader_swing_corporate_reference import resolve
import leader_swing as swing
from sector_pool_data import cached


def published_actions(code, start, end):
    """核对已持有日期的除息公告，留存当次接口响应。"""
    symbol = code[3:]+'.'+code[:2].upper()
    params = dict(reportName='RPT_F10_DIVIDEND_MAIN', columns='SECUCODE,NOTICE_DATE,IMPL_PLAN_PROFILE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,PAY_CASH_DATE,INFO_CODE',
                  filter=f'''(SECUCODE="{symbol}")(EX_DIVIDEND_DATE>='{start}')(EX_DIVIDEND_DATE<='{end}')''',
                  sortColumns='EX_DIVIDEND_DATE,INFO_CODE',sortTypes='1,1',pageNumber=1,pageSize=500,source='HSF10',client='PC')
    file = OUT/'dividends/forward'/code/f'{start}_{end}.json.gz'
    def fetch():
        response = requests.get('https://datacenter.eastmoney.com/securities/api/data/v1/get',params=params,timeout=25)
        response.raise_for_status()
        data = response.json()
        empty = data.get('code')==9201 and (data.get('message')=='返回数据为空' or '暂无' in data.get('message',''))
        if not (data.get('success') or empty):
            raise ValueError(f'{code} 缺少可核的分派公告：{data.get("message")}')
        return dict(params=params,body=data)
    raw = cached(file,fetch)
    result = raw['body'].get('result') or {'data':[], 'count':0}
    if raw['params']!=params or len(result['data'])!=result['count']:
        raise ValueError(f'{code} 分派公告范围或记录数不符')
    events = {}
    for row in result['data']:
        d = row['EX_DIVIDEND_DATE'][:10]
        if row['SECUCODE']!=symbol or not start<=d<=end:
            raise ValueError('分派公告日期或证券错误')
        cash = re.fullmatch(r'10派(\d+(?:\.\d+)?)元(?:\(含税\)|（含税）)?',row['IMPL_PLAN_PROFILE'] or '')
        if not cash:
            verified = [r for r in cash_actions().get((d,code),[]) if r['reserve_ratio']>0
                        and r['announced_date']==(row['NOTICE_DATE'] or '')[:10]
                        and r['date']==(row['EQUITY_RECORD_DATE'] or '')[:10]]
            if verified:
                events.setdefault(d,[]).extend(verified)
                continue
        if not cash or not row['PAY_CASH_DATE'] or not row['NOTICE_DATE'] or not row['EQUITY_RECORD_DATE']:
            raise ValueError(f'{d} {code} 分派方案待核，持仓保留')
        events.setdefault(d,[]).append(dict(code=code,date=row['EQUITY_RECORD_DATE'][:10],exit_date=d,
            announced_date=row['NOTICE_DATE'][:10],pay_date=row['PAY_CASH_DATE'][:10],cash_per_share=float(cash[1])/10,
            reserve_ratio=0.,dividend_tax_rate=.2,source=str(file.relative_to(PROJECT)),source_sha256=c.digest(file)))
    return events


@lru_cache(None)
def cash_actions():
    actions = {}
    for path in sorted(DATA.rglob('corporate-actions.json')):
        for row in c.load(path).get('actions',[]):
            actions.setdefault((row['exit_date'],row['code']),[]).append(row)
    return actions


def adjusted_quantity(quantity, ratio):
    shares = quantity*(1+Fraction(str(ratio)))
    if shares.denominator != 1:
        raise ValueError('转增的零股分配待核')
    return int(shares)


def planned_sale_quantity(pos, day):
    quantity = pos['quantity']
    if any(event['day']==day for event in pos.get('dividends',())):
        return quantity
    matches = [r for r in cash_actions().get((day,pos['code']),[])
               if r['reserve_ratio']>0 and pos['date']<=r['date']<day
               and r['announced_date']<=r['date'] and r['shares_available_date']<=day]
    if not matches:
        return quantity
    ratios = {r['reserve_ratio'] for r in matches}
    if len(ratios)!=1 or any(c.digest(PROJECT/r['source'])!=r['source_sha256'] for r in matches):
        raise ValueError(f'{day} {pos["code"]} 待核转增股数')
    return adjusted_quantity(quantity,ratios.pop())


def apply_dividend(book, day, previous, reference, *, published=()):
    pos = book['position']
    matches = []
    eligible_new = [r for r in published if pos['date']<=r['date']<day]
    for row in [*cash_actions().get((day,pos['code']),[]), *eligible_new]:
        if (pos['date'] <= row['date'] < day and row['announced_date'] <= row['date']
                and resolve(row,previous,reference,day)):
            matches.append(row)
    if not matches:
        if eligible_new or abs(previous-reference)>.005001:
            raise ValueError(f'{day} {pos["code"]} 持仓权益待核')
        return
    row = matches[0]
    if (any((r['cash_per_share'],r['reserve_ratio'],r['pay_date']) !=
            (row['cash_per_share'],row['reserve_ratio'],row['pay_date']) for r in matches)
            or row['reserve_ratio']<0 or row['pay_date']!=day or row['cash_per_share']<0
            or c.digest(PROJECT/row['source'])!=row['source_sha256']):
        raise ValueError(f'{day} {pos["code"]} 分派条款或来源待核')
    if any(event['day']==day for event in pos.get('dividends',())):
        return
    quantity = pos['quantity']
    gross = round(row['cash_per_share']*quantity,2)
    if row['reserve_ratio']:
        pos['quantity'] = adjusted_quantity(quantity,row['reserve_ratio'])
        pos.setdefault('entry_quantity',quantity)
        if 'exit_signal' in pos:
            pos['exit_signal']['quantity'] = pos['quantity']
    pos.setdefault('dividends',[]).append(dict(day=day,gross=gross,per_share=row['cash_per_share'],
                                              shares_added=pos['quantity']-quantity,source=row['source'],sha256=row['source_sha256']))
    book['cash'] += gross


def dividends_on_sale(pos, day):
    gross = sum(v['gross'] for v in pos.get('dividends',[]) if v['day']<=day)
    if not gross:
        return 0.,0.
    bought = date.fromisoformat(pos['date'])
    sale = date.fromisoformat(day)
    y,m = divmod(bought.year*12+bought.month,12)
    month = date(y,m+1,min(bought.day,monthrange(y,m+1)[1]))
    year = bought.replace(year=bought.year+1,day=min(bought.day,monthrange(bought.year+1,bought.month)[1]))
    rate = 0.2 if sale<=month else 0.1 if sale<=year else 0.
    return gross,round(gross*rate,2)


def settle(book, day, order, bar, volume, rates):
    pos = book['position']
    result = swing.settle(book,day,order,bar,volume,rates)
    if result['status']=='sold' and pos.get('dividends'):
        gross,tax = dividends_on_sale(pos,day)
        book['cash'] -= tax
        result.update(pnl=result['pnl']+gross-tax, dividends=pos['dividends'], dividend_tax=tax)
    return result
