<script lang="ts">
    interface Rule {
        id: string; label: string; state: string; observed_at?: string | null; triggered_at?: string | null;
        facts: {
            sessions?: Array<{ date: string; close: number; volume: number }>;
            consecutive_joint_up_days?: number; price_steps_pct?: Array<number | null>; volume_step_ratios?: Array<number | null>;
            first_low?: { at: string; price: number; confirmed_at: string };
            second_low?: { at: string; price: number; confirmed_at: string };
            rebound_high?: { at: string; price: number }; support_still_holds?: boolean;
            pullback_vs_rise_average_volume?: number | null; breakout_age_samples?: number | null;
            ma5?: number; ma10?: number; previous_ma5?: number; previous_ma10?: number;
            new_cross_up?: boolean; close_below_ma5?: boolean; distance_from_ma5_pct?: number | null;
        };
    }
    interface Evidence { version?: string; as_of?: string | null; warnings?: string[]; signals?: Rule[]; id?: string }
    let { evidence }: { evidence: unknown } = $props();
    let expanded = $state(false);
    const data = $derived(evidence && typeof evidence === 'object' ? evidence as Evidence : null);
    const signals = $derived(Array.isArray(data?.signals) ? data.signals : data?.id ? [data as unknown as Rule] : []);
    const states: Record<string, string> = { insufficient_data:'数据不足', not_matched:'未匹配', forming:'形成中', triggered:'新触发', active:'延续中', invalidated:'已失效' };
    const fmt = (v: number | null | undefined) => v == null || !Number.isFinite(v) ? '—' : v.toFixed(3);
</script>

{#if signals.length}
    <details ontoggle={(event) => expanded = event.currentTarget.open}>
        <summary>量价规则：{signals.map(s => `${s.label} · ${states[s.state] ?? s.state}`).join('；')}</summary>
        {#if expanded}
            {#if data?.as_of}<p>完整日线截至 {data.as_of}；规则条件成立不表示盈利概率。</p>{/if}
            {#each data?.warnings ?? [] as warning}<p>{warning}</p>{/each}
            {#each signals as rule}
                <section>
                    <strong>{rule.label}：{states[rule.state] ?? rule.state}</strong>
                    {#if rule.triggered_at}<p>确认触发：{rule.triggered_at}；观察截至：{rule.observed_at ?? '—'}。</p>{/if}
                    {#if rule.id === 'three_session_rise'}
                        {#if rule.facts.sessions}<table><thead><tr><th>交易日</th><th>收盘</th><th>成交量（万股）</th></tr></thead><tbody>{#each rule.facts.sessions as day}<tr><td>{day.date}</td><td>{fmt(day.close)}</td><td>{fmt(day.volume / 10000)}</td></tr>{/each}</tbody></table>{/if}
                        <p>逐日同时涨价、增量已连续 {rule.facts.consecutive_joint_up_days ?? '—'} 天。三根日线递升与连续三天每天同比上涨分开统计；是否平缓由 AI 结合波幅与量能突变复核。</p>
                    {:else if rule.id === 'second_retest'}
                        <p>第一低点 {fmt(rule.facts.first_low?.price)}（{rule.facts.first_low?.at ?? '未确认'}）；第二低点 {fmt(rule.facts.second_low?.price)}（{rule.facts.second_low?.at ?? '未确认'}）。</p>
                        <p>第二低点可确认时间：{rule.facts.second_low?.confirmed_at ?? '—'}；反弹突破位 {fmt(rule.facts.rebound_high?.price)}；前低{rule.facts.support_still_holds === true ? '仍守住' : rule.facts.support_still_holds === false ? '已失守' : '待确认'}。</p>
                        <p>回踩段相对上涨段的平均成交量：{fmt(rule.facts.pullback_vs_rise_average_volume)} 倍。</p>
                    {:else if rule.id === 'ma5_cross_ma10'}
                        <p>MA5 {fmt(rule.facts.ma5)}，MA10 {fmt(rule.facts.ma10)}；前一日分别为 {fmt(rule.facts.previous_ma5)}、{fmt(rule.facts.previous_ma10)}。</p>
                        <p>新金叉：{rule.facts.new_cross_up ? '是' : '否'}；收盘跌破MA5：{rule.facts.close_below_ma5 ? '是' : '否'}；收盘偏离MA5 {fmt(rule.facts.distance_from_ma5_pct)}%。</p>
                        <p>MA5收盘退出用于波段规则；本笔实际退出仍以交易计划约定为准。</p>
                    {/if}
                </section>
            {/each}
            {#if data?.version}<p class="muted">规则版本：{data.version}</p>{/if}
        {/if}
    </details>
{/if}

<style>
    details { margin: .5rem 0; }
    summary { cursor: pointer; }
    section { margin-top: .8rem; padding-top: .5rem; border-top: 1px solid var(--border); }
    p { margin: .4rem 0; }
    table { width: 100%; border-collapse: collapse; }
    td, th { text-align: left; padding: .35rem; border-bottom: 1px solid var(--border); }
    .muted { color: var(--text-secondary); font-size: .85rem; }
</style>
