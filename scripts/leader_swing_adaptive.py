"""正式年度自适应入口；历史回放和纸面计划共用同一裁决与结构过滤。"""
from types import SimpleNamespace

import baseline_storage as c
from recovery_confirmation import Features

POLICY_FILE=c.PROJECT/'resources/strategies/adaptive_entry.v1.json'
POLICY=c.load(POLICY_FILE)


def select_year(year):
    if year<POLICY['first_reference_year']:
        raise ValueError('该年度早于参考账户覆盖范围')
    selected,scores,sources='baseline',{},{}
    if year>POLICY['first_reference_year']:
        manifest_path=c.PROJECT/POLICY['reference_manifest']
        archive = None
        if manifest_path.is_file():
            if c.digest(manifest_path)!=POLICY['reference_manifest_sha256']:
                raise ValueError('年度参考账户登记指纹不符')
            manifest = c.load(manifest_path)
        else:
            import gzip
            import json
            portable = c.load(c.PROJECT/'.data/baseline-v1/manifest.json')
            manifest = portable['reference_manifest']
            src = c.PROJECT/f'.data/baseline-v1/expected/{year-1}.json.gz'
            if str(year-1) in portable['years']:
                if c.digest(src) != portable['years'][str(year-1)]['expected_sha256']:
                    raise ValueError('年度参考账本指纹不符')
                with gzip.open(src,'rt') as f:
                    archive = json.load(f)
        row=manifest['years'].get(str(year-1))
        if not row or not row['complete']:
            raise ValueError(f'{year-1}年参考账户尚未覆盖完整年度，不能确定{year}年新入场规则')
        for name in ('baseline','structure'):
            ref=row['accounts'][name];file=c.PROJECT/ref['file']
            if archive is None and c.digest(file)!=ref['sha256']:
                raise ValueError(f'{year-1}年{name}参考账户指纹不符')
            account=archive[name] if archive is not None else c.load(file)
            if (min(account['days'])!=row['start'] or max(account['days'])!=row['end']
                    or not row['start'].startswith(str(year-1)) or row['end']>=f'{year}-01-01'):
                raise ValueError('年度评分包含未结束年度或越界数据')
            scores[name]=account['stats']['end_equity']/account['stats']['start_equity']-1
            sources[name]=ref
        selected=max(scores,key=lambda k:(scores[k],k=='baseline'))
    return dict(year=year,lookback_years=1,selected=selected,scores=scores,
                latest_information=f'{year-1}-12-31' if scores else None,sources=sources)


def selection_fields(selection):
    return {k:selection[k] for k in ('selected','lookback_years','latest_information','scores')}


def apply_order(order,day,features,selection=None):
    selection=selection or select_year(int(day[:4]))
    if selection['year']!=int(day[:4]):
        raise ValueError('年度规则与决策日期不一致')
    evidence=None
    if order['side']=='buy':
        if selection['selected']=='structure':
            allowed,evidence=features.check(order['code'],day)
            if not allowed:
                return dict(side='cash'),selection,evidence
            order['confirmation']=evidence
        order['adaptive_selection']=selection_fields(selection)
    return order,selection,evidence


def paper_filter(record,day,history,facts,dates):
    """先完成原双路提名；结构不通过时当天空仓，不递补。"""
    by_day={k:{d:{**r,'previous':r['prev_close'],'paused':bool(r['is_paused']),'st':bool(r['is_st'])}
               for d,r in zip(dates,rows,strict=True)} for k,rows in history.items()}
    for bars in by_day.values():
        if any(r['trade_date'].replace('-','')!=d.replace('-','') for d,r in bars.items()):
            raise ValueError('结构确认历史日期与日线不一致')
    features=Features(SimpleNamespace(bar=lambda k,d:by_day[k].get(d),facts={day:facts}),[*dates,day])
    before=record['order']
    try:
        order,selection,evidence=apply_order(dict(before),day,features)
    finally:
        features.stock.cache_clear()
    result={**record,'nomination_policy':record.get('entry_policy'),
            'entry_policy':POLICY['id'],'entry_policy_sha256':c.digest(POLICY_FILE),
            'order':order,'annual_selection':selection}
    if evidence is not None:result['structure_confirmation']=evidence
    if before['side']=='buy' and order['side']=='cash':
        result.update(entry_route='cash',rejected_candidate=before['code'],
                      decision_reason=f"年度采用结构确认入口，{before['code']}尚未满足均线转升、低点抬高及突破颈线条件，当日空仓。")
    return result


def describe(selection):
    if not selection['scores']:
        return '首次无完整参考年度，采用基础双路入口。'
    labels={'baseline':'基础双路入口','structure':'结构确认入口'}
    scores=selection['scores'];year=selection['year']-1
    return (f"{year}年两套参考账户收益分别为{scores['baseline']:+.2%}、{scores['structure']:+.2%}，"
            f"本年固定采用{labels[selection['selected']]}。")
