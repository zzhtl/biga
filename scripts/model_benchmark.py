"""唯一生效的研究与纸面基准；历史纸面决定直接读取冻结记录。"""
import baseline_storage as c

PROJECT = c.PROJECT
POLICY = c.ROOT/'policy.json'
ACTIVE_REFERENCE = PROJECT/'resources/strategies/model_benchmark.v10.json'
ACTIVE_SPEC = c.load(ACTIVE_REFERENCE)
OUT = c.ROOT/'data/leader-pool/leader-swing-v1'
FOLDER = OUT/ACTIVE_SPEC['backtest_folder']


def definition():
    spec=ACTIVE_SPEC
    policy=c.load(POLICY)
    if (policy['active_benchmark']!=spec['id'] or PROJECT/policy['active_benchmark_reference']!=ACTIVE_REFERENCE
            or c.digest(ACTIVE_REFERENCE)!=policy['active_benchmark_sha256']
            or policy['active_benchmark_effective_from']!=spec['effective_from']
            or policy['paper_exit_effective_from']!=spec['effective_from']
            or policy['paper_exit_policy_reference']!=spec['exit_rule_reference']
            or policy['paper_exit_policy_sha256']!=spec['exit_rule_sha256']
            or policy['paper_entry_effective_from']!=spec['effective_from']
            or policy['paper_entry_policy_reference']!=spec['entry_rule_reference']
            or policy['candidate_pool_reference']!=spec['pool_rule_reference']
            or policy['paper_entry_policy_sha256']!=spec['entry_rule_sha256']):
        raise ValueError('正式基准登记不符')
    for path,expected in ((PROJECT/spec['exit_rule_reference'],spec['exit_rule_sha256']),
                          (PROJECT/spec['entry_rule_reference'],spec['entry_rule_sha256']),
                          (ACTIVE_REFERENCE.with_name('w_breakout.v1.json'),spec['w_rule_sha256']),
                          (PROJECT/spec['pool_rule_reference'],spec['pool_rule_sha256'])):
        if c.digest(path)!=expected:raise ValueError(f'{path.name} 指纹不符')
    entry=c.load(PROJECT/spec['entry_rule_reference'])
    for path,key in (('nomination_reference','nomination_sha256'),('structure_reference','structure_sha256'),
                     ('reference_manifest','reference_manifest_sha256')):
        if c.digest(PROJECT/entry[path])!=entry[key]:
            raise ValueError(f'{entry[path]} 指纹不符')
    if c.digest(PROJECT/spec['source_inputs_reference'])!=spec['source_inputs_sha256']:
        raise ValueError('冻结历史输入指纹不符')
    return spec


def paper_parameters():
    spec=definition()
    return dict(rule=spec['id'],style='strength',switches=['confirm'],hold=None,
                selection_sha256=spec['account_selection_sha256'],historical_gate_passed=False)


def current(day=None):
    spec=definition()
    if day and day<spec['effective_from']:
        raise ValueError('该交易日早于当前基准生效日；已冻结的决定可通过 replay 查看')
    from leader_swing_adaptive_report import load_verified
    from leader_swing_adaptive import select_year
    result=load_verified()
    year=int((day or c.now().date().isoformat())[:4])
    try:
        selection=select_year(year)
    except ValueError as error:
        selection=dict(year=year,status='incomplete',reason=str(error))
    return {**spec,'rule':spec['id'],'version':spec['id'],'paper_entry_rule':spec['entry_policy'],
            'paper_exit_rule':spec['exit_policy'],'paper_only':True,'real_orders':0,'independent_forward_validated':False,
            'selection_sha256':c.digest(ACTIVE_REFERENCE),'plan_deadline':'14:57',
            'position_budget':spec['capital']*spec['budget_fraction'],
            'w_policy':c.load(ACTIVE_REFERENCE.with_name('w_breakout.v1.json')),
            'entry_policy_details':c.load(PROJECT/spec['entry_rule_reference']),
            'candidate_pool':c.load(PROJECT/spec['pool_rule_reference']),
            'annual_selection':selection,'summary':result['summary'],'years':result['years'],
            'capital_mode':'continuous','historical_coverage':result['coverage'],
            'monthly_report':result['workbook'],'backtest_verified_at':result.get('backtest_verified_at')}


def entry(stage, day=None):
    from leader_swing_data import CAL
    from leader_swing_paper import FORWARD,paper
    spec=definition()
    if stage in ('backtest','monthly'):
        if day is not None:raise ValueError('按基准登记区间复算')
        if stage=='monthly':
            from leader_swing_adaptive_report import report
            return report()
        from leader_swing_adaptive_backtest import run
        return run()
    if stage=='current':return current(day)
    if stage in ('pool','prepare'):
        import industry_leaders
        return industry_leaders.preview(day)
    if stage=='replay':
        day=day or c.now().date().isoformat()
        with c.locked(FORWARD):
            path=FORWARD/'book.json'
            book=c.load(path) if path.exists() else {}
            if book.get('selection_sha256')!=spec['account_selection_sha256'] or day not in book.get('days',{}):
                raise ValueError(f'{day} 缺少事前冻结的计划')
            record=book['days'][day]
            return dict(rule=record.get('benchmark',record.get('entry_policy','leader-swing-risk-v1')),paper_only=True,record=record)
    if day is not None and (day not in CAL or day!=c.now().date().isoformat() or stage=='preview'):
        raise ValueError('历史决定使用 replay --date，盘后预览自动选择下一交易日')
    if stage not in ('run','plan','review','status','preview'):raise ValueError('未知基准操作 '+stage)
    current()
    result=paper('plan' if stage=='run' else stage)
    result.update(rule=spec['id'],benchmark=spec['id'])
    if stage in ('plan','run') and result.get('today'):
        record=result['today'];order=record['order'];buy=order['side']=='buy'
        result.update(date=record['date'],model_signal=order['side'],selected_code=order.get('code') if buy else None,
                      selected=dict(code=order['code'],name=record['name'],exit_plan=record['exit_plan']) if buy else None,
                      quantity=order.get('quantity',0),budget=order.get('budget',0.),real_orders=0)
    return result
