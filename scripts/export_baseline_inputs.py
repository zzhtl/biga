"""One-time export from the original 31a5747 research checkout and its frozen archive.

Usage: python3 scripts/export_baseline_inputs.py OLD_CHECKOUT OUTPUT
The Rust runtime does not import or execute this migration tool.
"""
import gzip
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def export(project, output):
    sys.path.insert(0, str(project / 'scripts'))
    import baseline_storage as storage
    from model_benchmark import FOLDER, definition
    from leader_swing_adaptive import select_year, apply_order
    from recovery_confirmation import Features
    spec = definition()
    inputs = storage.load(project / spec['source_inputs_reference'])
    sys.path.insert(0, str(project / inputs['archive'] / 'continuous'))
    import replay_continuous as replay

    source = storage.load(project / inputs['report'])
    config = storage.load(FOLDER / inputs['definition'])
    calendar = source['calendar']
    replay.data.CAL[:] = calendar
    proof = storage.load(FOLDER / 'verification.json')
    refs = storage.load(FOLDER / 'references/manifest.json')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'expected').mkdir(exist_ok=True)
    manifest = dict(rule=spec['id'], benchmark_sha256=proof['benchmark_sha256'],
                    calendar=calendar, coverage=source['coverage'], years={})
    manifest['paper_calendar'] = storage.load(storage.ROOT / 'data/calendar.json')['dates']
    manifest['reference_manifest'] = refs
    manifest['historical_summary'] = storage.load(FOLDER / 'results.json')['summary']
    manifest['source_inputs_sha256'] = spec['source_inputs_sha256']

    def save(name, obj):
        raw = (storage.encoded(obj) + '\n').encode()
        path = output / name
        path.write_bytes(gzip.compress(raw, compresslevel=8, mtime=0))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    modes = ['baseline', 'structure', 'base', 'stress']
    states = {k: (replay.swing.new_book(strength_stop_reentry=True), 50000., 0.) for k in modes}
    index = {d: i for i, d in enumerate(calendar)}
    with TemporaryDirectory() as temp:
        for year in sorted(spec['backtest_windows']):
            print('export', year, flush=True)
            selection = select_year(int(year))
            with replay.season(year, config, calendar, sources_folder=Path(temp)) as ctx, replay.correction(ctx, year):
                market = ctx.market
                bars, sessions, auctions, observed = {}, {}, {}, {}
                original_bar, original_volume, signals = market.bar, ctx.volume, ctx.signals
                fields = ('open','high','low','close','previous','upper','lower','amount','paused','st')
                def record_bar(code, day):
                    row = original_bar(code, day)
                    if row is not None:
                        target = bars.setdefault(code,{})
                        if day not in target:
                            target[day] = [row[k] for k in fields]
                    return row
                def volume(code, day, bar):
                    result = original_volume(code,day,bar)
                    auctions.setdefault(day,{})[code] = result
                    return result
                class Observations:
                    def __init__(self):
                        self.source = signals()
                    def __getitem__(self, day):
                        hits = self.source[day]
                        if day in observed and observed[day] != hits:
                            raise ValueError(f'{day}: account-dependent market observations')
                        observed[day] = hits
                        return hits
                for day in market.days:
                    members = list(market.facts.get(day,{}))
                    sessions[day] = dict(pool=members, records=sorted(market.records.get(day,())),
                                         ineligible=[k for k in members if not market.cutoff_state[day][k]['eligible']])
                    for code in members:
                        captured = bars.setdefault(code,{})
                        for d in calendar[index[day]-60:index[day]+1]:
                            if d not in captured: record_bar(code,d)
                expected = {}
                features = Features(market,calendar)
                original = replay.tiers.choose_entry
                def adaptive(book, day, m, hits, rates):
                    order, route = original(book,day,m,hits,rates)
                    was_buy = order['side']=='buy'
                    order,_,_ = apply_order(order,day,features,selection)
                    return order, 'adaptive_structure_rejected' if was_buy and order['side']=='cash' else route
                def structural(book, day, m, hits, rates):
                    order, route = original(book,day,m,hits,rates)
                    if order['side']=='buy' and not features.check(order['code'],day)[0]:
                        return dict(side='cash'),'confirmation_rejected'
                    return order,route
                with patch.object(market,'bar',record_bar), patch.object(ctx,'volume',volume), patch.object(ctx,'signals',Observations):
                    for mode in modes:
                        ref = FOLDER / year / (mode+'.json') if mode in ('base','stress') else project / refs['years'][year]['accounts'][mode]['file']
                        digest = proof['accounts'][f'{year}/{mode}.json'] if mode in ('base','stress') else refs['years'][year]['accounts'][mode]['sha256']
                        if storage.digest(ref) != digest: raise ValueError(f'{ref}: ledger digest mismatch')
                        frozen = storage.load(ref)
                        with patch.object(replay.tiers,'choose_entry',{'structure':structural,'baseline':original}.get(mode,adaptive)):
                            account = replay.segment(ctx,spec['stress_extra_per_side'] if mode=='stress' else 0.,*states[mode],spec['backtest_last_entry'])
                        if any(account[k]!=frozen[k] for k in account): raise ValueError(f'{ref}: replay differs')
                        expected[mode] = {k:frozen[k] for k in account}
                        states[mode] = account['book'],account['stats']['end_equity'],account['cumulative_realized']
                features.stock.cache_clear()
                for day, hits in observed.items(): sessions[day]['w'] = hits
                for (code,day), price in market.cutoff_prices.items():
                    sessions[day].setdefault('quotes',{})[code] = price
                for day, shares in auctions.items(): sessions[day]['auction'] = shares
                actions = [rs for (day,k),rs in replay.dividends.cash_actions().items()
                           if day in sessions and k in bars]
                # Include verified published actions used by the original simulator, absent from its static index.
                for (mode, account) in expected.items():
                    for row in account['ledger']:
                        for div in row.get('dividends',[]):
                            if not any(any(a['exit_date']==div['day'] and a['code']==row['code'] and a['source_sha256']==div['sha256'] for a in rs) for rs in actions):
                                events = replay.dividends.published_actions(row['code'],div['day'],div['day'])
                                actions.append(events[div['day']])
                market_hash = save(year+'.json.gz',dict(sessions=sessions,bars=bars,actions=[a for rs in actions for a in rs]))
                oracle_hash = save('expected/'+year+'.json.gz',expected)
                manifest['years'][year] = dict(market_sha256=market_hash,expected_sha256=oracle_hash,window=spec['backtest_windows'][year])
            print('verified all four accounts', year, flush=True)
    # Before the annual paper strategy took effect, the same two pivots could
    # already have consumed a first crossing in one of the frozen observations.
    from collections import defaultdict
    seen = defaultdict(set)
    leader = storage.ROOT / 'data/leader-pool'
    file = leader / 'w-first-volume-2026/features.json'
    if storage.digest(file) != storage.load(file.parent/'verification.json')['sha256'][str(file.relative_to(project))]:
        raise ValueError('historical W evidence digest mismatch')
    for day, rows in storage.load(file)['days'].items():
        for code, row in rows.items():
            w = row['buy_patterns']
            if w['fresh_crossing']:
                seen[day].add(' '.join([code,w['double_bottom']['left_day'],w['double_bottom']['right_day']]))
    files = list((storage.ROOT/'data/sector-200/hybrid/forward').glob('*/result.json'))
    files.extend((leader/'leader-swing-v1').glob('*/live/*/observation.json'))
    for file in files:
        row = storage.load(file)
        if row.get('as_of') == file.parent.name+' 14:55:00':
            for key in row.get('pattern_signals', row).get('fresh_crossings',[]):
                seen[file.parent.name].add(' '.join(key))
    manifest['prior_crossings_sha256'] = save('prior-crossings.json.gz',{d:sorted(v) for d,v in seen.items()})
    for year, info in manifest['years'].items():
        info['original_accounts'] = {m:proof['accounts'][f'{year}/{m}.json'] for m in ('base','stress')}
        info['original_accounts'].update({m:r['sha256'] for m,r in refs['years'][year]['accounts'].items()})
    storage.save(output/'manifest.json',manifest)


if __name__ == '__main__':
    export(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
