<script lang="ts">
    import type { VolumePriceEvidence } from '../types/screening';
    import VolumePriceRules from './volume_price_rules.svelte';
    let { evidence }: { evidence: VolumePriceEvidence } = $props();
    let expanded = $state(false);
    const fmt = (value: number | null | undefined) => value == null || !Number.isFinite(value) ? '—' : value.toFixed(2);
    const clock = (value: string) => `${value.slice(0, 2)}:${value.slice(2)}`;
</script>

<details ontoggle={(event) => expanded = event.currentTarget.open}>
    <summary>昨日开盘至收盘 {fmt(evidence.previous.from_open_pct)}% · 今日{evidence.current ? `截至${clock(evidence.current.through)}，开盘以来${fmt(evidence.current.from_open_pct)}%，同刻量比${fmt(evidence.current.same_time_volume_ratio)}` : '尚无完整交易分钟'}</summary>
    {#if expanded}
        {#each [evidence.previous, evidence.current] as session}
            {#if session}
                {#if session.basis_warning}<p>{session.basis_warning}</p>{/if}
                {#if session.missing_minutes}<p>缺少 {session.missing_minutes} 个分钟记录，未补造缺失路径。</p>{/if}
                <p><strong>{session.date} {session.complete ? '完整交易日' : `截至 ${clock(session.through)}`}</strong>：开盘 {fmt(session.open)} → {fmt(session.last)}，较前收盘 {fmt(session.change_pct)}%；分钟采样最高 {fmt(session.high)}（{clock(session.high_at)}），采样最低 {fmt(session.low)}（{clock(session.low_at)}）。</p>
                <p>同刻成交量比 {fmt(session.same_time_volume_ratio)}，成交额比 {fmt(session.same_time_amount_ratio)}；距采样高点 {fmt(session.from_high_pct)}%。{#if session.vwap != null}成交均价 {fmt(session.vwap)}，现价相对均价 {fmt(session.above_vwap_pct)}%；已观察分钟中位于均价以上 {fmt((session.minutes_above_vwap_fraction ?? 0) * 100)}%。{/if}</p>
                {#if session.afternoon}<p>午后 {clock(session.afternoon.from)}—{clock(session.afternoon.through)}：价格变化 {fmt(session.afternoon.change_pct)}%，相同区间成交量比 {fmt(session.afternoon.same_interval_volume_ratio)}。</p>{/if}
                <p>最近交易时段 {clock(session.last_30_minutes.from)}—{clock(session.last_30_minutes.through)}：价格变化 {fmt(session.last_30_minutes.change_pct)}%，相同区间成交量比 {fmt(session.last_30_minutes.same_interval_volume_ratio)}。</p>
                <VolumePriceRules evidence={session.second_retest} />
                <table><thead><tr><th>时间</th><th>价格</th><th>同刻量比</th><th>成交均价</th></tr></thead><tbody>{#each session.checkpoints as point}<tr><td>{clock(point.time)}</td><td>{fmt(point.price)}</td><td>{fmt(point.same_time_volume_ratio)}</td><td>{fmt(point.vwap)}</td></tr>{/each}</tbody></table>
            {/if}
        {/each}
        <p>{evidence.limitation}</p>
        {#if evidence.source}<p><a href={evidence.source.url} target="_blank" rel="noopener noreferrer">分时来源</a> · 抓取时间 {new Date(evidence.source.fetched_at).toLocaleString()}</p>{/if}
    {/if}
</details>

<style>
    summary { cursor: pointer; }
    p { margin: .5rem 0; }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: .35rem; text-align: left; border-bottom: 1px solid var(--border); }
</style>
