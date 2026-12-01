"""唯一正式基准的连续账户、逐年和逐月报告。"""
from collections import Counter, defaultdict
from datetime import date

import baseline_storage as c
from model_benchmark import ACTIVE_REFERENCE, FOLDER, definition


def accounts(spec):
    return {mode:[c.load(FOLDER/y/f'{mode}.json') for y in sorted(spec['backtest_windows'])]
            for mode in ('base','stress')}


def summary(series):
    days={d:r for a in series for d,r in a['days'].items()}
    ledger=[r for a in series for r in a['ledger']]
    opening=series[0]['stats']['start_equity'];peak=opening;dd=0.
    for r in days.values():
        peak=max(peak,r['equity']);dd=max(dd,100*(1-r['equity']/peak))
    sales=[r for r in ledger if r['status']=='sold'];pnls=sorted((r['pnl'] for r in sales),reverse=True)
    buys={(r['code'],r['day']):r for r in ledger if r['status']=='bought'}
    returns=[100*r['pnl']/(b['price']*b['quantity']+b['costs']) for r in sales if (b:=buys.get((r['code'],r['entry_day'])))]
    ending=next(reversed(days.values()))['equity']
    elapsed=(date.fromisoformat(max(days))-date.fromisoformat(min(days))).days
    return dict(start=min(days),end=max(days),opening=round(opening,2),ending=round(ending,2),net=round(ending-opening,2),
                ret=round(100*(ending/opening-1),4),cagr=round(100*((ending/opening)**(365.25/elapsed)-1),4),
                drawdown=round(dd,4),closed=len(sales),wins=sum(p>0 for p in pnls),stops=sum(r.get('reason')=='stop' for r in sales),
                worst=round(min(pnls,default=0.),2),worst_pct=round(min(returns,default=0.),4),realized=round(sum(pnls),2),
                without_best=round(sum(pnls[1:]),2),without_best3=round(sum(pnls[3:]),2),
                fees=round(sum(r.get('costs',0.) for r in ledger),2),
                status_counts=dict(Counter(r['status'] for r in days.values())),pending=series[-1]['book']['position'])


def load_verified():
    spec=definition()
    with c.locked(FOLDER):
        proof=c.load(FOLDER/'verification.json');result=c.load(FOLDER/'results.json')
        if (proof['benchmark_sha256']!=c.digest(ACTIVE_REFERENCE) or proof['results_sha256']!=c.digest(FOLDER/'results.json')
                or result['rule']!=spec['id'] or set(result['years'])!=set(spec['backtest_windows'])):
            raise ValueError('正式基准结果登记不符')
        for y in spec['backtest_windows']:
            for mode in ('base','stress'):
                key=f'{y}/{mode}.json'
                if c.digest(FOLDER/key)!=proof['accounts'][key]:raise ValueError(f'{key}账本指纹不符')
        if c.digest(c.PROJECT/result['workbook'])!=result['workbook_sha256']:
            raise ValueError('正式基准工作簿指纹不符')
    return result


def publish(*,backtest_verified_at=None,reference_accounts_verified=0):
    from leader_swing_adaptive import select_year
    from leader_swing_monthly import write_sheets
    spec=definition();groups=accounts(spec)
    inputs=c.load(c.PROJECT/spec['source_inputs_reference']);source=c.load(c.PROJECT/inputs['report'])
    yearly={};summaries={m:summary(a) for m,a in groups.items()}
    annual_rows,monthly_rows,trades,curves,decisions=[],[],[],[],[]
    for y,window in sorted(spec['backtest_windows'].items()):
        selection=select_year(int(y));yearly[y]=dict(start=window[0],end=window[1],selection=selection)
        labels={'baseline':'基础双路','structure':'结构确认'}
        scores=selection['scores']
        decisions.append([y,labels[selection['selected']],selection['latest_information'],
                          100*scores['baseline'] if scores else None,100*scores['structure'] if scores else None])
    for mode,series in groups.items():
        monthly=defaultdict(list);orders=defaultdict(list)
        for y,a in zip(sorted(yearly),series,strict=True):
            if [min(a['days']),max(a['days'])]!=spec['backtest_windows'][y]:raise ValueError('年度区间与登记不符')
            s=a['stats'];yearly[y][mode]=s
            annual_rows.append([y,mode,s['start_equity'],s['end_equity'],s['pnl'],s['ret'],s['drawdown'],s['closed'],s['wins'],s['pending']])
            for d,r in a['days'].items():monthly[d[:7]].append((d,r));curves.append([mode,d,r['equity'],r['status']])
            for t in a['ledger']:
                orders[t['day'][:7]].append(t);e=t.get('adaptive_selection',{})
                trades.append([mode,t['day'],t['code'],t['side'],t['status'],t['quantity'],t.get('limit'),t.get('price'),
                               t.get('costs'),t.get('pnl'),t.get('reason'),e.get('selected'),e.get('latest_information')])
        opening=spec['capital']
        for month,rows in sorted(monthly.items()):
            end=rows[-1][1]['equity'];sales=[t for t in orders[month] if t['status']=='sold'];peak=opening;dd=0.
            for _,r in rows:peak=max(peak,r['equity']);dd=max(dd,100*(1-r['equity']/peak))
            monthly_rows.append([month,mode,opening,end,end-opening,len(sales),sum(t['pnl'] for t in sales),dd])
            opening=end
    workbook=FOLDER/'优化基准逐年逐月明细.xlsx'
    total_rows=[[mode]+[s[k] for k in ('ending','net','ret','cagr','drawdown','closed','wins','fees','worst_pct','without_best','without_best3')]
                for mode,s in summaries.items()]
    notes=[['资金口径','同一笔5万元连续账户；现金、持仓和止损记录跨年结转，不逐年重置本金。'],
           ['年度收益','按年初至年末净值变化计算，包含年末未平仓浮盈浮亏；已实现盈亏按实际平仓日记录。'],
           ['回撤','逐年表为年内最大回撤；全程跨年最大回撤见总览。'],
           ['费用','base为原佣金、过户费、印花税和每边10bp滑点；stress再增加每边10bp。'],
           ['评分','年初只读取前一完整年度两套参考账户；它们是新模型的输入，不是独立生效基准。'],
           ['范围','2026截至11月26日；该年行业快照偏差和2018年早期沪市成交代理沿用冻结数据口径。'],
           ['证据','历史规则回放；无真实委托，也不等于独立前向验证。']]
    write_sheets(workbook,[('总览','成本 期末净值 净盈亏 收益率% 年化% 全程最大回撤% 平仓笔数 盈利笔数 费用 最差单笔% 去最佳1笔盈亏 去最佳3笔盈亏',total_rows),
        ('逐年','年份 成本 年初净值 年末净值 年内盈亏 收益率% 年内最大回撤% 平仓笔数 盈利笔数 年末持仓',annual_rows),
        ('逐月','月份 成本 月初净值 月末净值 月度盈亏 平仓笔数 已实现盈亏 月内最大回撤%',monthly_rows),
        ('逐笔','成本 日期 证券 方向 状态 数量 限价 成交价 费用 净盈亏 原因 年度入口 信息截止日',trades),
        ('逐日净值','成本 日期 净值 状态',curves),('年度裁决','年份 入口 信息截止日 基础入口参考收益% 结构入口参考收益%',decisions),
        ('统计口径','项目 说明',notes)],summaries['base']['end'])
    result=dict(rule=spec['id'],capital_mode='continuous',summary=summaries,years=yearly,coverage=source['coverage'],
                workbook=str(workbook.relative_to(c.PROJECT)),workbook_sha256=c.digest(workbook),
                backtest_verified_at=backtest_verified_at,independent_forward_validated=False)
    with c.locked(FOLDER):
        c.save(FOLDER/'results.json',result)
        c.save(FOLDER/'verification.json',dict(benchmark_sha256=c.digest(ACTIVE_REFERENCE),results_sha256=c.digest(FOLDER/'results.json'),
            accounts={f'{y}/{m}.json':c.digest(FOLDER/y/f'{m}.json') for y in yearly for m in groups},
            backtest_verified_at=backtest_verified_at,reference_accounts_verified=reference_accounts_verified,
            implementation_sha256={p:c.digest(c.PROJECT/p) for p in ('scripts/leader_swing_adaptive.py','scripts/recovery_confirmation.py','scripts/leader_swing_adaptive_backtest.py')}))
    return result


def report():
    result=load_verified()
    proof=c.load(FOLDER/'verification.json')
    return publish(backtest_verified_at=result['backtest_verified_at'],reference_accounts_verified=proof['reference_accounts_verified'])
