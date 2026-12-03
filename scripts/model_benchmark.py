"""唯一生效的研究与纸面基准；历史纸面决定直接读取冻结记录。"""
import baseline_storage as c

PROJECT = c.PROJECT
ACTIVE_REFERENCE = PROJECT/'resources/strategies/model_benchmark.v10.json'
ACTIVE_SPEC = c.load(ACTIVE_REFERENCE)
OUT = c.ROOT/'data/leader-pool/leader-swing-v1'
FOLDER = OUT/ACTIVE_SPEC['backtest_folder']


def definition():
    spec=ACTIVE_SPEC
    for path,expected in ((PROJECT/spec['exit_rule_reference'],spec['exit_rule_sha256']),
                          (PROJECT/spec['entry_rule_reference'],spec['entry_rule_sha256']),
                          (ACTIVE_REFERENCE.with_name('w_breakout.v1.json'),spec['w_rule_sha256']),
                          (PROJECT/spec['pool_rule_reference'],spec['pool_rule_sha256'])):
        if c.digest(path)!=expected:raise ValueError(f'{path.name} 指纹不符')
    entry=c.load(PROJECT/spec['entry_rule_reference'])
    for path,key in (('nomination_reference','nomination_sha256'),('structure_reference','structure_sha256')):
        if c.digest(PROJECT/entry[path])!=entry[key]:
            raise ValueError(f'{entry[path]} 指纹不符')
    return spec


def paper_parameters():
    spec=definition()
    return dict(rule=spec['id'],style='strength',switches=['confirm'],hold=None,
                selection_sha256=spec['account_selection_sha256'],historical_gate_passed=False)


def entry(stage, day=None):
    """Run the same native command used by the public CLI."""
    import json
    import subprocess
    args = ['cargo','run','--locked','--quiet','--release','--manifest-path',
            str(PROJECT/'baseline/Cargo.toml'),'--',stage]
    if day is not None:
        args.extend(['--date',day])
    result = subprocess.run(args, cwd=PROJECT, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return json.loads(result.stdout)


def current(day=None):
    return entry('current',day)
