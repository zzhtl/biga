"""动态龙头池。行业财务名次独立于收益预测和当日股价涨跌。"""
from collections import Counter, defaultdict
import csv
from datetime import date
import fcntl
import gzip
import json
from math import ceil, isfinite
import os
from statistics import mean
import tempfile

import sector_pool_data as data
import leader_market_cap

c = data.core
CURRENT_FILE = c.PROJECT/'resources/strategies/industry_leaders.v7.json'
CURRENT = c.load(CURRENT_FILE)
ROOT = data.ROOT.parent/'leader-pool'
TECH = '核心科技'
# 名额缺口相同按原基准的组别顺序处理，JSON键排序不改变入池结果。
TARGET = {name:CURRENT['target_seats'][name] for name in
          (TECH,'银行','矿业与有色','煤炭油气','电力公用','先进制造','医药健康','食品农业')}


def pool_rule(day=None):
    return CURRENT


def periods(day):
    """使用已过统一披露期限的同期累计数，TTM = 本期 + 上年全年 - 上年同期。"""
    d = date.fromisoformat(day)
    year = d.year
    if d.month >= 11:
        suffix = '09-30'
    elif d.month >= 9:
        suffix = '06-30'
    elif d.month >= 5:
        suffix = '03-31'
    else:
        year -= 1
        suffix = '09-30'
    return [f'{year}-{suffix}',f'{year-1}-12-31',f'{year-1}-{suffix}']


def inputs(day):
    now = c.now()
    capture = min(now.date().isoformat(),day)
    folder = ROOT/'sources'/capture
    evidence = {}
    def table(file,report,columns,where):
        path = folder/file
        if not path.is_file() and now.strftime('%Y-%m-%d %H:%M:%S') >= day+' 14:55:00':
            raise ValueError('缺少截点前的龙头池快照 '+str(path))
        rows = data.cached(path,lambda:data.pages(report,columns,where,'SECUCODE'))
        with gzip.open(path,'rt') as stream:
            received = json.load(stream)['received_at']
        if received[:19].replace('T',' ') >= day+' 14:55:00':
            raise ValueError('龙头池数据接收时间晚于截点 '+str(path))
        evidence[file] = dict(report=report,filter=where,path=str(path.relative_to(c.ROOT)),received_at=received,sha256=c.digest(path))
        return rows
    fin = []
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'sources.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        profiles=table('industry.json.gz','RPT_F10_BASIC_ORGINFO','SECUCODE,SECURITY_NAME_ABBR,EM2016,SECURITY_TYPE','')
        sectors={r['SECUCODE']:r['EM2016'] for r in profiles if r.get('EM2016') and r.get('SECUCODE')}
        for period in periods(day):
            rows=table(period+'.json.gz','RPT_LICO_FN_CPD',
                       'SECUCODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE,UPDATE_DATE,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT',
                       f"(REPORTDATE='{period}')(SECURITY_TYPE=\"A股\")")
            indexed={r['SECUCODE']:r for r in rows}
            if not rows or len(rows)!=len(indexed) or any(r['REPORTDATE'][:10]!=period for r in rows):
                raise ValueError('同期A股财报覆盖或唯一性异常 '+period)
            fin.append(indexed)
    return sectors,fin,evidence


def category(industry,tags):
    first,second,third = industry.split('-',2)
    if (first in ('电子设备','信息技术') or second in ('机器人','互联网技术') or
            (tags and first in ('机械设备','电气设备','国防与装备','交运设备'))):
        return TECH
    if second=='银行':return '银行'
    if second in ('贵金属','基本金属','稀有金属','铁矿石'):return '矿业与有色'
    if first=='化石能源' and third in ('煤炭开采洗选','石油天然气开采','石油加工'):return '煤炭油气'
    if first=='公用事业' and second=='电力':return '电力公用'
    if first in ('机械设备','电气设备','交运设备','国防与装备'):return '先进制造'
    if first=='医药生物':return '医药健康'
    if first in ('食品饮料','农林牧渔'):return '食品农业'
    return None


def ttm_ranks(symbols,industries,statements,day):
    groups=defaultdict(list); values={}; evidence={}
    for symbol in sorted(symbols):
        industry=industries.get(symbol)
        if not industry or len(industry.split('-',2))!=3:continue
        groups[industry].append(symbol)
        if industry.startswith('金融-银行-'):groups['全部银行'].append(symbol)
        rows=[s.get(symbol) for s in statements]
        if not all(r and r.get('NOTICE_DATE') and r.get('UPDATE_DATE') and
                   max(r['NOTICE_DATE'][:10],r['UPDATE_DATE'][:10])<day and
                   all(isinstance(r.get(k),(int,float)) and isfinite(r[k]) for k in ('TOTAL_OPERATE_INCOME','PARENT_NETPROFIT'))
                   for r in rows):continue
        values[symbol]=tuple(rows[0][k]+rows[1][k]-rows[2][k] for k in ('TOTAL_OPERATE_INCOME','PARENT_NETPROFIT'))
    for group,peers in groups.items():
        ready=[k for k in peers if k in values]; n=len(peers); missing=n-len(ready)
        # 并列取相同名次；未知同行全部排在候选前仍须能达标。
        ranks=[]
        for i in (0,1):
            amounts=sorted((values[k][i] for k in ready),reverse=True)
            rank={}
            for j,v in enumerate(amounts,1):rank.setdefault(v,j)
            ranks.append(rank)
        for k in ready:
            revenue,profit=values[k]
            a,b=ranks[0][revenue],ranks[1][profit]
            if group=='全部银行':
                passes=max(a,b)+missing<=10
            elif n<5:
                passes=n>=3 and max(a,b)+missing==1
            else:
                passes=(min(a,b)+missing<=max(3,ceil(n*.10)) and max(a,b)+missing<=max(3,ceil(n*.25)))
            proof=dict(peer_group=group,peer_count=n,missing_peers=missing,revenue_rank=a,profit_rank=b,qualified=passes)
            evidence.setdefault(k,{})['bank' if group=='全部银行' else 'industry']=proof
    return values,evidence


def allocate(groups):
    target=TARGET
    assert sum(target.values())==CURRENT['max_size']==100 and target[TECH]==CURRENT['core_tech_percent']==60
    others=[g for g in target if g!=TECH]
    blocks=min(20,len(groups[TECH])//3,sum(len(groups[g]) for g in others)//2)
    seats={g:0 for g in others}
    for _ in range(2*blocks):
        g=max((g for g in others if seats[g]<len(groups[g])),
              key=lambda g:2*blocks*target[g]-40*seats[g])
        seats[g]+=1
    seats[TECH]=3*blocks
    return [r for g in target for r in groups[g][:seats[g]]]


def build(day,history,market_symbols,industries,statements,tags,*,rule=None,valuations=None):
    rule = CURRENT if rule is None else rule
    band = rule.get('market_cap_cny')
    if band and not valuations:
        raise ValueError('缺少前一交易日总市值 '+day)
    values,ranks=ttm_ranks(market_symbols,industries,statements,day)
    groups=defaultdict(list)
    missing_caps=[]
    outside=0
    for symbol,bars in history.items():
        if symbol in rule['excluded_symbols']:continue
        if not ((symbol.startswith('60') and symbol.endswith('.SH')) or (symbol.startswith('00') and symbol.endswith('.SZ'))):continue
        if symbol not in ranks or not any(p['qualified'] for p in ranks[symbol].values()):continue
        revenue,profit=values[symbol];r=statements[0][symbol]
        if (profit<=0 or r['PARENT_NETPROFIT']<=0 or revenue<=0 or
                (revenue<rule['min_ttm_revenue'] and profit<rule['min_ttm_parent_profit'])):continue
        industry=industries[symbol];themes=tags.get(symbol[:6],[]);sector=category(industry,themes)
        if sector is None or len(bars)!=60:continue
        if any(b['close']<=0 or b['low']<=0 or not b['factor'] or b['factor']<=0 for b in bars) or any(
                b['is_paused'] or b['is_st'] or b['volume']<=0 for b in bars[-20:]):continue
        amount=mean(b['turnover'] for b in bars[-20:])
        if bars[-1]['close']<2 or amount<1e8 or any(abs(a['close']-b['prev_close'])>.011 for a,b in zip(bars[-21:-1],bars[-20:])):continue
        cap_fields={}
        if band:
            v=valuations.get(symbol)
            if v and (v['TRADE_DATE'][:10]>=day or v['TRADE_DATE'][:10].replace('-','')!=bars[-1]['trade_date']):
                raise ValueError('市值与上一交易日行情日期不符 '+symbol)
            cap=leader_market_cap.value(v,bars[-1]['close'])
            if cap is None:
                missing_caps.append(symbol)
                continue
            large_miner=sector=='矿业与有色' and cap>band['max'] and rule.get('large_miner_seats',0)>0
            if not band['min']<=cap<=band['max'] and not large_miner:
                outside+=1
                continue
            cap_fields=dict(market_cap_cny=cap, market_cap_date=v['TRADE_DATE'][:10])
            if rule.get('large_miner_seats'):
                cap_fields['large_miner_exception']=large_miner
        basis=ranks[symbol]['industry']
        if not basis['qualified']:basis=ranks[symbol]['bank']
        peak=0.;drawdown=0.
        for b in bars:
            p=b['close']*b['factor'];peak=max(peak,p);drawdown=max(drawdown,1-p/peak)
        groups[sector].append(dict(symbol=symbol,name=r['SECURITY_NAME_ABBR'],sector=sector,industry=industry,themes=themes,
                  average_amount=amount,financial=dict(period=r['REPORTDATE'][:10],notice=r['NOTICE_DATE'][:10],profit=r['PARENT_NETPROFIT']),
                  leadership_basis=basis,industry_ranks=ranks[symbol],ttm_revenue=revenue,ttm_profit=profit,drawdown60=drawdown,**cap_fields))
    for members in groups.values():members.sort(key=lambda r:(-r['ttm_profit'],-r['ttm_revenue'],-r['average_amount'],r['symbol']))
    if rule.get('large_miner_seats'):
        miners=groups['矿业与有色']
        large=[r for r in miners if r['large_miner_exception']]
        slots=rule['large_miner_seats']
        groups['矿业与有色']=large[:slots]+[r for r in miners if not r['large_miner_exception']]
        outside+=max(0,len(large)-slots)
    pool=allocate(groups)
    coverage=dict(financially_ranked=len(values),market_symbols=len(market_symbols),
                     unclassified=sum(s not in industries or len(industries[s].split('-',2))!=3 for s in market_symbols),
                     qualified_by_sector={g:len(groups[g]) for g in TARGET})
    if band:coverage.update(missing_or_conflicting_caps=sorted(missing_caps),outside_cap_band=outside)
    return pool,coverage


def constituents(day,live_sources,with_shares=True):
    history=data.prepare_history(day);dates,_=data.calendar_window(day);prior=dates[-1]
    src=data.ZZShare()
    with src.session: market_symbols={r['ts_code'] for r in data.daily(prior,src)}
    industries,statements,sources=inputs(day)
    tags,themes=data.theme_members(day,live_sources)
    rule=pool_rule(day)
    valuations=None
    rule_path=CURRENT_FILE
    if rule.get('market_cap_cny'):
        valuations=leader_market_cap.valuations(prior)
        path=leader_market_cap.path(prior)
        sources['market_cap']=dict(date=prior,path=str(path.relative_to(c.ROOT)),sha256=c.digest(path))
        rule_path=CURRENT_FILE
    pool,coverage=build(day,history,market_symbols,industries,statements,tags,rule=rule,valuations=valuations)
    if with_shares:
        shares=data.share_capital([r['symbol'] for r in pool],day)
        for r in pool:r['share_record']=shares.get(r['symbol'])
    counts=dict(Counter(r['sector'] for r in pool))
    assert len({r['symbol'] for r in pool})==len(pool)<=100 and counts.get(TECH,0)*5==len(pool)*3
    day_files=[data.ROOT/'daily'/(d.replace('-','')+'.json.gz') for d in dates]
    sources['daily_history']={str(p.relative_to(c.ROOT)):c.digest(p) for p in day_files}
    meta=dict(pool_version=rule['id'],rule_sha256=c.digest(rule_path),date=day,market_as_of=prior,report_periods=periods(day),
              size=len(pool),counts=counts,targets=TARGET,themes=themes,sources=sources,coverage=coverage,pool=pool)
    return meta,history


def preview(day=None):
    now=c.now();today=now.date().isoformat()
    calendar=c.load(c.ROOT/'data/calendar.json')['dates']
    target=next((d for d in calendar if d>=CURRENT['effective_from'] and
                 (d>today or (d==today and now.hour<15))),None)
    day=day or target
    if not day or day not in calendar or day<CURRENT['effective_from']:
        raise ValueError('目标日期不在龙头池生效交易日内')
    if day>today and (day!=target or (today in calendar and now.hour<15)):
        raise ValueError('只能在前一交易日收盘后预览下一交易日')
    if day<today:
        raise ValueError('历史龙头名单请读取对应交易日冻结的pool.json')
    plan,_=constituents(day,True,with_shares=False)
    plan.update(generated_at=c.now().isoformat(),mode='pool_preview')
    folder=ROOT/'preview'/day/plan['pool_version']
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'preview.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        c.save(folder/'pool.json',plan)
        target_csv=export_csv(day,folder,plan)
    return {k:v for k,v in plan.items() if k not in ('pool','sources')}|dict(csv=str(target_csv),record=str(folder/'pool.json'))


def export_csv(day,folder,plan):
    target_csv=folder/'行业龙头名单.csv'
    with tempfile.NamedTemporaryFile(dir=folder,mode='w',encoding='utf-8-sig',newline='',delete=False) as f:
        w=csv.writer(f);w.writerow(['适用交易日','行情截止','证券代码','简称','配额组','细分行业','TTM营收（亿元）','TTM归母净利润（亿元）',
            '资格比较范围','同行数','缺报同行','营收排名','归母净利排名','20日均成交额（亿元）','近60日最大回撤（%）',
            '最新报告期','公告日','总市值（亿元）','估值日期'])
        for r in plan['pool']:
            basis=r['leadership_basis'];fin=r['financial']
            w.writerow([day,plan['market_as_of'],r['symbol'],r['name'],r['sector'],r['industry'],round(r['ttm_revenue']/1e8,3),
                round(r['ttm_profit']/1e8,3),basis['peer_group'],basis['peer_count'],basis['missing_peers'],basis['revenue_rank'],
                basis['profit_rank'],round(r['average_amount']/1e8,3),round(100*r['drawdown60'],2),fin['period'],fin['notice'],
                round(r['market_cap_cny']/1e8,4),r['market_cap_date']])
    os.replace(f.name,target_csv)
    return target_csv
