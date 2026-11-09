<script lang="ts">
    import { onMount } from 'svelte';
    import { ScanSearch, Play, Square, Settings } from 'lucide-svelte';
    import { listAiConnections, getAiScreeningPool, listAiScreenings, startAiScreening, getAiPrediction, cancelAiPrediction } from '../services/ai';
    import { errorMessage } from '../services/core';
    import { canonicalAiSymbol, isActiveJob, sourceLabels, usedQuotaFallback, type AiConnectionConfig, type AiJob } from '../types/ai';
    import type { ScreeningReport } from '../types/screening';
    import type { NavTarget, StockInfo } from '../types';
    import { discipline } from '../stores/discipline.svelte';
    import VolumePrice from './volume_price.svelte';
    import VolumePriceRules from './volume_price_rules.svelte';

    let { onNavigate }: { onNavigate: (target: NavTarget) => void } = $props();
    let connections = $state<AiConnectionConfig[]>([]);
    let connectionId = $state('');
    let poolSource = $state<'liquid' | 'watchlist' | 'custom'>('liquid');
    let pool = $state<StockInfo[]>([]);
    let custom = $state('');
    let jobs = $state<AiJob[]>([]);
    let job = $state<AiJob | null>(null);
    let report = $state<ScreeningReport | null>(null);
    let error = $state('');
    let notice = $state('');
    let loading = $state(true);
    let poolLoading = $state(false);
    let disposed = false;
    let poolVersion = 0;
    let selection = 0;
    let active = $derived(isActiveJob(job));
    let clockNow = $state(Date.now());
    let clockAge = $derived(clockNow - Date.parse(discipline.board?.overnight_clock?.checked_at ?? ''));
    let clockFresh = $derived(Number.isFinite(clockAge) && clockAge >= -5000 && clockAge <= 45000);
    let rankedPicks = $derived(report?.ranking ?? report?.selection.picks ?? []);
    let referenceOnly = $derived(report?.discipline?.reference_only === true);
    let tokens = $derived(custom.trim().split(/[\s,，;；]+/).filter(Boolean));
    let invalid = $derived(tokens.filter(t => !canonicalAiSymbol(t)));
    let symbols = $derived(poolSource === 'custom' ? [...new Set(tokens.map(canonicalAiSymbol).filter(Boolean))] : pool.map(s => s.symbol));
    let canStart = $derived(!loading && !poolLoading && !active && !!connectionId && symbols.length >= 10 && symbols.length <= 100 && (poolSource !== 'custom' || invalid.length === 0));
    const fmt = (n: number) => Number.isFinite(n) ? n.toFixed(2) : '—';
    const percent = (n: number) => `${n > 0 ? '+' : ''}${fmt(n)}%`;
    const statusLabels: Record<string, string> = { preparing:'准备数据', running:'分析中', completed:'已完成', failed:'失败', cancelled:'已取消', interrupted:'已中断' };
    const triggerLabels: Record<string, string> = { drawdown120:'120日高点回撤', nine_declines:'九连跌止跌' };

    function apply(value: AiJob) {
        job = value;
        report = null;
        if (value.report_json) {
            try { report = JSON.parse(value.report_json); }
            catch { error = '选股报告无法读取，请重新生成'; }
        }
        if (value.error) error = value.error;
        jobs = [value, ...jobs.filter(j => j.id !== value.id)].map(j => ({ ...j, report_json:null }));
    }

    async function loadPool() {
        const version = ++poolVersion;
        pool = []; error = '';
        if (poolSource === 'custom') { poolLoading = false; return; }
        poolLoading = true;
        try {
            const result = await getAiScreeningPool(poolSource);
            if (!disposed && version === poolVersion) pool = result;
        } catch (e) { if (!disposed && version === poolVersion) error = errorMessage(e, '股票池读取失败'); }
        finally { if (!disposed && version === poolVersion) poolLoading = false; }
    }

    async function start(regenerate = false) {
        if (!canStart) return;
        const version = ++selection;
        loading = true; error = ''; notice = ''; report = null; job = null;
        try {
            const result = await startAiScreening(symbols, connectionId, regenerate);
            if (disposed || version !== selection) return;
            apply(result);
            localStorage.setItem('biga-ai-connection', connectionId);
            const latest = await getAiPrediction(result.id);
            if (!disposed && version === selection && result.id === latest.id) apply(latest);
        } catch (e) { if (!disposed && version === selection) error = errorMessage(e, '启动选股失败'); }
        finally { if (!disposed && version === selection) loading = false; }
    }

    async function open(id: string) {
        const version = ++selection;
        loading = true; error = ''; notice = '';
        try {
            const result = await getAiPrediction(id);
            if (!disposed && version === selection) apply(result);
        } catch (e) { if (!disposed && version === selection) error = errorMessage(e, '读取选股报告失败'); }
        finally { if (!disposed && version === selection) loading = false; }
    }

    async function cancel() {
        if (!job) return;
        try { await cancelAiPrediction(job.id); notice = '已请求取消，已经发出的请求仍计入用量'; }
        catch (e) { error = errorMessage(e, '取消失败'); }
    }

    onMount(() => {
        let polling = false;
        const timer = setInterval(async () => {
            clockNow = Date.now();
            if (!job || !active || polling) return;
            polling = true;
            const id = job.id;
            const version = selection;
            try {
                const value = await getAiPrediction(id);
                if (!disposed && version === selection && job?.id === value.id) apply(value);
            } catch (e) { if (!disposed && version === selection) error = errorMessage(e, '读取任务进度失败'); }
            finally { polling = false; }
        }, 2000);
        void (async () => {
            try {
                const [loaded, history] = await Promise.all([listAiConnections(), listAiScreenings()]);
                if (disposed) return;
                connections = loaded; jobs = history;
                const remembered = localStorage.getItem('biga-ai-connection');
                connectionId = loaded.find(c => c.id === remembered)?.id ?? loaded[0]?.id ?? '';
                const running = history.find(isActiveJob);
                if (running) await open(running.id);
                await loadPool();
            } catch (e) { if (!disposed) error = errorMessage(e, '初始化选股失败'); }
            finally { if (!disposed) loading = false; }
        })();
        return () => { disposed = true; clearInterval(timer); };
    });
</script>

<div class="screening-page">
    <header class="page-header">
        <div><h1><ScanSearch size={25} aria-hidden="true" />AI 选股 · 尾买早卖</h1><p>聚焦人工智能、算力、半导体芯片与机器人，筛选沪深主板隔夜机会。</p></div>
        <span class="horizon">100 只候选 → 20 只复核 → 评分排序 → 最多选 1 只</span>
    </header>

    <section class="panel controls" aria-label="选股设置">
        <div class="fields">
            <label>AI 连接<select bind:value={connectionId} disabled={loading || active}><option value="" disabled>选择已配置的连接</option>{#each connections as c}<option value={c.id}>{c.name}</option>{/each}</select></label>
            <label>候选池来源<select bind:value={poolSource} onchange={loadPool} disabled={loading || active}><option value="liquid">科技为主 · 防御≤20%</option><option value="watchlist">我的收藏 · 候选范围内主板股</option><option value="custom">自定义股票代码</option></select></label>
        </div>
        {#if poolSource === 'custom'}
            <label class="custom">候选股票代码<textarea rows="4" bind:value={custom} disabled={active || loading} placeholder="输入 10—100 只股票代码；科技为主，银行及非科技大盘股合计最多20%"></textarea></label>
            {#if invalid.length}<p class="warning">无效代码：{invalid.join('、')}</p>{/if}
        {:else}
            <p class="muted">{poolSource === 'liquid' ? '按AI应用、算力、芯片、机器人、国证银行、巨潮大盘指数最新公布成分建池，科技为主、防御候选合计不超过实际池20%，去重后最多100只。' : '按收藏顺序保留范围内的主板股票，防御候选合计不超过实际池20%，最多100只。'} 排除创业板、科创板、北交所、ST及退市股。科技指数中的大盘股按科技归类；仅有防御依据时考虑银行或非科技大盘股，也可空仓。</p>
            <details><summary>{poolLoading ? '读取候选池…' : `查看候选池（${pool.length} 只）`}</summary><div class="pool-list">{#each pool as stock}<span>{stock.name} <small>{stock.symbol}</small></span>{/each}</div></details>
        {/if}
        <div class="actions">
            <button class="primary" disabled={!canStart} onclick={() => start()}><Play size={16} aria-hidden="true" />开始 AI 选股</button>
            {#if active}<button onclick={cancel}><Square size={15} aria-hidden="true" />取消选股</button>{/if}
            {#if report}<button disabled={!canStart} onclick={() => start(true)}>重新分析当前池</button>{/if}
            <span class="muted">{symbols.length} 只 · 尾盘买入 / 次日早盘卖出 · 含初筛及最终决策前两次分时核验、最多3轮AI</span>
        </div>
        {#if !loading && !connections.length}<p>先配置 AI 连接，再开始选股。<button onclick={() => onNavigate({ view:'settings' })}><Settings size={15} aria-hidden="true" />配置 AI 连接</button></p>{/if}
        {#if !poolLoading && symbols.length < 10}<p class="warning">候选不足 10 只，请核查指数来源，或在成长与防御范围内补充收藏、自定义代码。</p>{/if}
    </section>

    {#if error}<div class="message error" role="alert">{error}</div>{/if}
    {#if notice}<p class="message" role="status">{notice}</p>{/if}
    {#if job}<div class="progress" role="status"><strong>{job.stage}</strong><span>行情请求 {job.requests} 次 · 缓存命中 {job.cache_hits} 次</span></div>{/if}

    <p class="boundary">仅沪深主板，每笔约5万元；北京时间 14:50–14:57 以实时有效报价模拟买入，下一交易日09:30开始退出、09:45前完成。判断只关注开盘及前15分钟，日线回测用收盘买入、次日开盘卖出代理，不等同分钟成交。不追价、不补仓，不向券商自动下单。</p>
    <section class="panel execution-guard" aria-label="固定交易纪律">
        <h2>先守纪律，再看机会</h2>
        <p>每天重新评分排名，只选第一名一只股票，当天尾盘买、下一交易日早盘卖；第一名不满足条件则空仓，不临时改买第二名，不因亏损改为长期持有。</p>
        <p class="warning">{clockFresh ? discipline.board?.overnight_clock?.entry_message : '尚未核实或时间检查已过期：不执行新买入，请先刷新交易纪律看板。'}</p>
        {#if report && discipline.board?.overnight_clock && report.dates[0] !== discipline.board.overnight_clock.date}<p class="warning">这份报告的买入日不是今天，只能回看；禁止沿用过期推荐。</p>{/if}
        {#if discipline.board?.positions.some(p => p.overnight_exit?.status === 'overdue')}<p class="warning">存在超时持仓：先处理原持仓，不执行新买入计划。</p>{/if}
        {#if discipline.board?.positions.length}<p class="warning">已有持仓：不新增第二只股票、不加仓，按既定早盘计划退出。</p>{/if}
        <p class="muted">月内账户净值从高点回撤达到 10% 后，本月暂停新买入。回测自动执行这一规则；实盘账户净值历史尚未接入，执行前须核实券商账户，不能把“未触发提醒”当作已通过风险检查。</p>
    </section>

    {#if report}
        <section class="panel report-summary">
            <div class="report-meta"><span>日线截至 <strong>{report.as_of}</strong></span><span>预测：{report.dates.join(' / ')}</span><span>{report.connection_name} · {new Date(report.generated_at).toLocaleString()}</span></div>
            <h2>{report.selection.picks.length ? (report.discipline?.daily_pick_limit === 1 ? '今日唯一候选' : `优先观察 ${report.selection.picks.length} 只`) : '空仓 · 等待合适机会'}</h2>
            {#if report.discipline}
                <p><strong>买入：</strong>{report.dates[0]} {report.discipline.entry_window}；<strong>卖出：</strong>{report.dates[1]} {report.discipline.exit_window}</p>
                <p class="muted">{report.discipline.position}。{report.discipline.execution}。</p>
                {#if report.discipline.focus}<p class="muted">研究方向：{report.discipline.focus}</p>{:else}<p class="warning">这是未记录候选范围的旧报告，只供回看，请按当前规则重新分析。</p>{/if}
                {#if report.discipline.oversold}<p class="muted">{referenceOnly ? '指标参考' : '旧规则口径'}：{report.discipline.oversold}。</p>{/if}
                {#if report.discipline.prediction_target}<p class="muted">预测目标：{report.discipline.prediction_target}。</p>{/if}
            {:else}<p class="warning">这是旧版三日策略历史报告，不适用于当前尾买早卖纪律，请重新分析。</p>{/if}
            {#if report.discipline && report.discipline.daily_pick_limit !== 1}<p class="warning">这是旧版多股策略记录；当前规则每天最多选一只，请重新分析。</p>{/if}
            {#if report.discipline && !referenceOnly}<p class="warning">这是采用旧硬门槛的历史报告，只供回看；当前规则由 AI 综合判断，技术与收益统计仅作参考。</p>{/if}
            {#if report.discipline?.daily_pick_limit === 1 && !report.discipline.oversold}<p class="warning">这是旧版超跌条件的记录，请重新分析后使用近120日高点回撤规则。</p>{/if}
            {#if usedQuotaFallback(report.usage)}<p class="warning">OpenAI API 额度耗尽，本次已自动使用 Codex，保持原模型和推理强度。</p>{/if}
            <p>{report.selection.summary}</p>
            <p class="muted">候选 {report.requested_symbols.length} 只 / 有效 {report.candidates.length} 只 / 重点复核 {report.details.length} 只 · {report.provider} / {report.model}。报告和参考价不会随行情自动更新。</p>
            {#if report.selection.shortage_reason}<p class="warning">{report.selection.shortage_reason}</p>{/if}
            <details><summary>初筛逻辑与共同风险</summary><p>{report.shortlist.summary}</p><ul>{#each report.selection.market_risks as risk}<li>{risk}</li>{/each}</ul></details>
            {#if report.web_research}
                <details class="web-research"><summary>联网资料与本地存档（{report.web_research.sources.length} 条{report.web_research.cache_hit ? ' · 使用缓存' : ''}）</summary>
                    <p>{report.web_research.summary}</p>
                    <ul>{#each report.web_research.sources as source}<li><a href={source.url} target="_blank" rel="noopener noreferrer">{source.title}</a> · {source.symbol === 'market' ? '共同信息' : source.symbol}<p>{source.excerpt || '已保存来源记录，未取得可展示的工具摘录。'}</p><p class="muted">AI 解读：{source.interpretation}</p></li>{/each}</ul>
                    <ul>{#each report.web_research.warnings as warning}<li class="warning">{warning}</li>{/each}</ul>
                    <p class="muted">抓取于 {new Date(report.web_research.fetched_at * 1000).toLocaleString()}，原始搜索结果和内容指纹已入库。</p>
                </details>
            {/if}
        </section>

        {#if report.market_context}
            <section class="panel" aria-label="完整分时量价与市场环境">
                <h2>量价与市场环境</h2>
                <p>{report.market_context.rules}</p>
                <p>当前主题候选池：昨日 {report.market_context.previous_breadth.advancing}/{report.market_context.previous_breadth.covered} 只上涨；今日截至已观察时点 {report.market_context.current_breadth.advancing}/{report.market_context.current_breadth.covered} 只上涨，{report.market_context.current_breadth.price_up_volume_up} 只开盘以来上涨且同刻量比大于1。此处为当前候选池统计，不是全市场宽度。</p>
                {#each report.market_context.benchmarks as benchmark}<h3>{benchmark.name}</h3><VolumePrice evidence={benchmark.evidence} />{/each}
                <div class="table-wrap"><table><thead><tr><th>股票</th><th>昨日完整路径与今日截至决策时点的量价</th></tr></thead><tbody>{#each report.candidates as candidate}{#if candidate.technical.volume_price}<tr><td>{candidate.stock.name} {candidate.stock.symbol}</td><td><VolumePrice evidence={candidate.technical.volume_price} /><VolumePriceRules evidence={candidate.technical.volume_price_setups} /></td></tr>{/if}{/each}</tbody></table></div>
            </section>
        {:else}<p class="warning">这份历史报告未保存完整分时和指数量价环境，不能据此声称已充分评估盘中走势。</p>{/if}

        {#if rankedPicks.length}
            <section class="panel ranking" aria-label="筛选后评分排行榜">
                <h2>筛选后评分排行榜</h2>
                <p class="muted">{referenceOnly ? '由 AI 综合评估机会与扣费收益40分、风险25分、趋势与入场时机20分、流动性15分；技术与历史收益均作参考，无自动否决阈值，也不以历史模型覆盖 AI 分数。' : '旧报告按当时的历史收益与止跌规则评分。'} 总分降序，同分优先风险得分更高者，再按代码排序。评分不是盈利概率，尚未验证评分能提高收益。</p>
                <p>每天只执行第一名的有效计划，其余股票仅供比较；第一名价格超界或纪律未通过时空仓，不自动递补。</p>
                <div class="table-wrap"><table><thead><tr><th>排名</th><th>股票</th><th>总分 / 100</th><th>收益 / 40</th><th>风险 / 25</th><th>{referenceOnly ? '趋势与时机' : '止跌'} / 20</th><th>流动性 / 15</th><th>用途</th></tr></thead><tbody>
                    {#each rankedPicks as pick, index (pick.symbol)}
                        <tr><td>{index + 1}</td><td>{report.candidates.find(c => c.stock.symbol === pick.symbol)?.stock.name ?? pick.symbol} {pick.symbol}</td><td>{fmt(pick.score)}</td><td>{fmt(pick.score_breakdown?.profitability.points ?? NaN)}</td><td>{fmt(pick.score_breakdown?.risk.points ?? NaN)}</td><td>{fmt(pick.score_breakdown?.rebound.points ?? NaN)}</td><td>{fmt(pick.score_breakdown?.liquidity.points ?? NaN)}</td><td>{report.discipline?.daily_pick_limit === 1 ? (index === 0 ? '唯一候选 · 仍需检查' : '仅比较 · 不递补') : '历史评分'}</td></tr>
                    {/each}
                </tbody></table></div>
                {#if rankedPicks.some(p => !p.score_breakdown)}<p class="muted">旧报告仅保存 AI 总分，未补造分项；重新分析后使用统一评分。</p>{/if}
            </section>
        {/if}

        {#if report.discipline}
            <section class="panel backtest">
                <h2>{referenceOnly ? '技术与历史收益参考' : '旧规则回测与当时决策依据'}</h2>
                <p class="muted">{report.discipline.backtest}。{report.discipline.costs}。{report.discipline.sample}。</p>
                <p class="muted">{referenceOnly ? '回撤45%、九连跌、RSI、形态、历史交易笔数、收益正负及滑点压力均不作为准入门槛。下表保留旧超跌模型统计供比较，由AI结合产业、趋势量价、催化与风险作综合判断；没有旧信号样本不等于没有机会。' : '下表为历史报告当时采用的超跌与收益硬门槛结果，不适用于当前决策。'} 历史胜率不是未来盈利概率。</p>
                <div class="table-wrap"><table><thead><tr><th>股票</th><th>120日高点</th><th>距高点回撤</th><th>连续下跌</th><th>{referenceOnly ? '参考形态' : '旧候选路径'}</th><th>全窗口交易</th><th>扣费均值</th><th>胜率</th><th>最差单笔</th><th>近期交易</th><th>近期扣费均值</th><th>{referenceOnly ? '参考说明' : '当时判断'}</th></tr></thead><tbody>
                    {#each report.candidates as candidate}
                        {#if candidate.overnight}
                            {@const result = candidate.overnight}
                            <tr><td>{candidate.stock.name} {candidate.stock.symbol}{#if candidate.technical.focus?.length}<details><summary>行业方向与来源</summary>{#each candidate.technical.focus as source}<p>{source.theme} · <a href={source.url} target="_blank" rel="noopener noreferrer">{source.index_name}</a> · 成分日期 {source.as_of}</p>{/each}</details>{/if}</td><td>{fmt(result.signal?.high_120d ?? NaN)}</td><td>{percent(result.signal?.drawdown_120d ?? NaN)}</td><td>{result.signal?.decline_streak ?? '—'} 天</td><td>{result.signal?.triggers?.map(t => triggerLabels[t] ?? t).join(' / ') || '未触发'}</td><td>{result.full.trades}</td><td>{percent((result.full.average_net_return ?? NaN) * 100)}</td><td>{percent((result.full.win_rate ?? NaN) * 100)}</td><td>{percent((result.full.worst_net_return ?? NaN) * 100)}</td><td title={`从 ${result.recent_from} 起`}>{result.recent.trades}</td><td>{percent((result.recent.average_net_return ?? NaN) * 100)}</td><td>{referenceOnly ? '技术与历史统计仅供参考，由 AI 综合评估；未匹配旧规则不限制推荐。' : (result.eligible ? '当时通过旧规则' : result.reasons.join('；'))}
                                {#if result.opening}<details class="opening-evidence"><summary>近期早盘证据</summary>
                                    <p>近20次开盘：样本 {result.opening.recent_20.samples}，平均跳空 {percent((result.opening.recent_20.average_gap ?? NaN)*100)}，扣费代理均值 {percent((result.opening.recent_20.mean_net_proxy_return ?? NaN)*100)}，最差跳空 {percent((result.opening.recent_20.worst_gap ?? NaN)*100)}。</p>
                                    <p>近60次开盘：样本 {result.opening.recent_60.samples}，扣费代理均值 {percent((result.opening.recent_60.mean_net_proxy_return ?? NaN)*100)}。无法核实成交：20次窗口 {result.opening.recent_20.unverified_executions} 个，60次窗口 {result.opening.recent_60.unverified_executions} 个。</p>
                                    <p>{result.opening.limitation}</p>
                                </details>{/if}
                                {#if result.profit}<details><summary>扣费盈利证据</summary>
                                    <p>保守净收益估计 {percent((result.profit.conservative_net_return ?? NaN) * 100)} · 额外滑点压力后 {percent((result.profit.stressed_net_return ?? NaN) * 100)}</p>
                                    <p>去最佳单笔均值 {percent((result.profit.mean_without_best ?? NaN) * 100)} · 最差10%样本均值 {percent((result.profit.downside_tail_mean ?? NaN) * 100)}</p>
                                    <p>{referenceOnly ? '历史模型参考买价（非上限）' : '旧模型买入上限'} ¥{fmt(result.profit.max_entry_price ?? NaN)} · 隔离相邻标签的前推 {result.profit.walk_forward_trades} 笔，净均值 {percent((result.profit.walk_forward_net_mean ?? NaN) * 100)}</p>
                                    <p class="muted">{result.profit.limitation}</p>
                                </details>{/if}
                            </td></tr>
                        {/if}
                    {/each}
                </tbody></table></div>
            </section>
        {/if}

        <div class="recommendations">
            {#each report.selection.picks as pick, index (pick.symbol)}
                {@const fact = report.candidates.find(c => c.stock.symbol === pick.symbol)}
                {@const data = report.details.find(d => d.symbol === pick.symbol)}
                <article class="panel pick">
                    <div class="pick-title"><div class="stock-title"><span class="rank">{index + 1}</span><div><h2>{fact?.stock.name ?? pick.symbol}</h2><span class="muted">{pick.symbol} · 参考收盘 ¥{fmt(fact?.close ?? NaN)}</span></div></div><div class="score"><strong>{fmt(pick.score)}</strong><span>{pick.score_breakdown ? '综合评分 / 100' : '旧版 AI 评分 / 100'}</span></div></div>
                    <p class="thesis">{pick.thesis}</p>
                    <p><strong>为什么优先：</strong>{pick.comparison}</p>
                    <VolumePriceRules evidence={data?.technical.volume_price_setups ?? fact?.technical.volume_price_setups} />
                    {#if pick.score_breakdown}
                        <details class="score-details"><summary>查看评分明细</summary><ul>
                            <li>扣费收益证据 {fmt(pick.score_breakdown.profitability.points)} / 40：{pick.score_breakdown.profitability.reason}</li>
                            <li>风险控制 {fmt(pick.score_breakdown.risk.points)} / 25：{pick.score_breakdown.risk.reason}</li>
                            <li>{referenceOnly ? '趋势与入场时机' : '超跌止跌质量'} {fmt(pick.score_breakdown.rebound.points)} / 20：{pick.score_breakdown.rebound.reason}</li>
                            <li>流动性 {fmt(pick.score_breakdown.liquidity.points)} / 15：{pick.score_breakdown.liquidity.reason}</li>
                        </ul></details>
                    {/if}
                    <div class="facts"><span>近 3 日 {percent(fact?.change_3d ?? NaN)}</span><span>近 20 日 {percent(fact?.change_20d ?? NaN)}</span><span>20 日均成交额 {fmt((fact?.average_amount_20d ?? NaN) / 100000000)} 亿元</span></div>
                    <h3>推荐依据</h3>
                    <ul class="evidence">{#each pick.factors as factor}<li>{factor.text}<span class="source">{factor.sources.map(s => sourceLabels[s] ?? s).join(' / ')}</span></li>{/each}</ul>
                    <div class="entry-plan"><h3>{report.discipline ? '尾盘买入 / 次日早盘退出计划' : '早盘观察计划'}</h3><div class="price-grid"><div><span>观察区间</span><strong>¥{fmt(pick.entry.low)}—{fmt(pick.entry.high)}</strong></div><div><span>止损参考</span><strong>¥{fmt(pick.entry.stop_loss)}</strong></div><div><span>目标参考</span><strong>¥{fmt(pick.entry.take_profit)}</strong></div></div><p><strong>确认条件：</strong>{pick.entry.condition}</p><p><strong>放弃条件：</strong>{pick.entry.abandon}</p>{#if report.discipline}<p class="warning">无论盈亏，次日早盘到时退出；止盈止损参考不延长持仓。T+1 当天无法止损，停牌或跌停可能无法如期退出。</p>{/if}</div>
                    <details><summary>{report.discipline ? '隔夜价格情景、风险与数据来源' : '三个交易日情景、风险与数据来源'}</summary>
                        <div class="table-wrap"><table><thead><tr><th>交易日</th><th>下行情景</th><th>基准情景</th><th>上行情景</th><th>相对参考收盘</th></tr></thead><tbody>{#each pick.forecast as point}<tr><td>{report.dates[point.day - 1]}</td><td>{fmt(point.lower)}</td><td>{fmt(point.expected)}</td><td>{fmt(point.upper)}</td><td>{percent((point.expected / (fact?.close ?? NaN) - 1) * 100)}</td></tr>{/each}</tbody></table></div>
                        <p class="muted">情景范围未经概率校准；涨幅基于参考收盘价，实际收益取决于买卖成交价格及费用。{report.discipline ? '第一点为买入日尾盘，第二点为次日早盘，不使用全天最高价作为卖价。' : ''}</p>
                        <h3>风险</h3><ul>{#each pick.risks as risk}<li>{risk}</li>{/each}</ul>
                        <h3>判断失效条件</h3><ul>{#each pick.invalidation as risk}<li>{risk}</li>{/each}</ul>
                        {#if data}<h3>数据来源与缺口</h3><ul>{#each data.sources as source}<li>{sourceLabels[source.resource] ?? source.resource} · {source.fetched_at > 0 ? new Date(source.fetched_at * 1000).toLocaleString() : '未成功获取'}{source.stale ? ' · 缓存过期 / 更新失败' : ''}</li>{/each}{#each data.warnings as warning}<li class="warning">{warning}</li>{/each}</ul>{/if}
                    </details>
                    <div class="actions"><button onclick={() => onNavigate({ view:'realtime', symbol:pick.symbol })}>查看实时行情</button><button onclick={() => onNavigate({ view:'ai', symbol:pick.symbol })}>单股深入分析</button></div>
                </article>
            {/each}
        </div>
        {#if report.excluded.length}<section class="panel"><details><summary>未参与比较的股票（{report.excluded.length} 只）</summary><ul>{#each report.excluded as item}<li>{item.symbol}：{item.reason}</li>{/each}</ul></details></section>{/if}
    {/if}

    {#if jobs.length}<section class="panel history"><h2>选股记录</h2><p class="muted">打开记录不会调用行情或 AI；历史结果不代表今天的推荐。</p>{#each jobs as item}<button disabled={active || loading} onclick={() => open(item.id)}><span>{new Date(item.created_at).toLocaleString()}</span><span>{statusLabels[item.status] ?? item.status}</span></button>{/each}</section>{/if}
</div>

<style>
    .screening-page { max-width: 1440px; margin: 0 auto; }
    h1, .actions, .stock-title, .pick-title, .report-meta, .progress, .facts { display: flex; align-items: center; gap: .65rem; }
    h1 { font-size: 1.5rem; margin: 0; }
    h2 { font-size: 1.15rem; margin: 0 0 .45rem; }
    h3 { font-size: .9rem; margin: 1.1rem 0 .5rem; }
    p, li { line-height: 1.7; overflow-wrap: anywhere; }
    .page-header { margin-bottom: 1.4rem; flex-wrap: wrap; gap: .7rem; }
    .page-header p { color: var(--text-secondary); margin: .45rem 0 0; }
    .horizon { color: var(--accent-hover); font-size: .8rem; }
    .panel { border: 1px solid var(--border); border-radius: 8px; background: var(--surface-1); padding: 1.2rem; margin-bottom: 1rem; }
    .fields { display: grid; grid-template-columns: 1fr 1.5fr; gap: 1rem; }
    label { display: flex; flex-direction: column; gap: .5rem; font-size: .85rem; color: var(--text-secondary); }
    select, textarea { width: 100%; min-width: 0; box-sizing: border-box; }
    textarea { resize: vertical; padding: .7rem; border: 1px solid var(--border-strong); border-radius: 6px; background: var(--surface-2); color: var(--text-primary); font: inherit; }
    .custom { margin-top: 1rem; }
    .muted, .boundary, .progress span { color: var(--text-secondary); font-size: .8rem; }
    .actions, .report-meta, .facts { flex-wrap: wrap; }
    .actions { margin-top: 1rem; }
    button { display: inline-flex; align-items: center; justify-content: center; gap: .4rem; min-height: 36px; padding: .45rem .75rem; border: 1px solid var(--border-strong); border-radius: 6px; background: var(--surface-2); color: var(--text-primary); cursor: pointer; font: inherit; font-size: .82rem; }
    button:hover:not(:disabled) { border-color: var(--accent); }
    button:disabled { opacity: .5; cursor: not-allowed; }
    button.primary { background: var(--accent); color: var(--app-bg); border-color: var(--accent); }
    .warning { color: var(--warning, #e8b567); }
    .message { padding: .8rem; border: 1px solid var(--border); border-radius: 6px; overflow-wrap: anywhere; }
    .error { color: var(--danger, #ef7070); }
    .progress { justify-content: space-between; flex-wrap: wrap; padding: .7rem 0; font-size: .85rem; }
    .boundary { border-left: 2px solid var(--accent); padding-left: .8rem; margin: 1rem 0; }
    summary { cursor: pointer; color: var(--text-secondary); font-size: .85rem; line-height: 1.6; }
    .pool-list { display: flex; flex-wrap: wrap; gap: .5rem; padding-top: .7rem; }
    .pool-list span { padding: .3rem .5rem; background: var(--surface-2); border-radius: 4px; font-size: .8rem; }
    small { color: var(--text-secondary); }
    .report-meta { font-size: .78rem; color: var(--text-secondary); margin-bottom: 1rem; }
    .recommendations { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; align-items: start; }
    .pick { min-width: 0; margin-bottom: 0; }
    .pick-title { justify-content: space-between; }
    .rank { display: grid; place-items: center; width: 2rem; height: 2rem; flex-shrink: 0; border-radius: 6px; background: var(--accent-muted); color: var(--accent-hover); font-weight: 700; }
    .score { display: flex; flex-direction: column; text-align: right; flex-shrink: 0; }
    .score strong { font-size: 1.4rem; color: var(--accent-hover); }
    .score span { font-size: .7rem; color: var(--text-secondary); }
    .thesis { font-weight: 550; }
    .pick p, .pick li { font-size: .86rem; }
    .facts { padding: .6rem 0; font-size: .75rem; color: var(--text-secondary); border-block: 1px solid var(--border); }
    ul { padding-left: 1.25rem; }
    li { margin-bottom: .5rem; }
    .source { display: block; font-size: .7rem; color: var(--accent-hover); }
    .entry-plan { background: var(--surface-2); border-radius: 6px; padding: .9rem; margin: 1rem 0; }
    .entry-plan h3 { margin-top: 0; }
    .price-grid { display: grid; grid-template-columns: 1.5fr 1fr 1fr; gap: .5rem; }
    .price-grid div { display: flex; flex-direction: column; gap: .35rem; font-size: .85rem; }
    .price-grid span { color: var(--text-secondary); font-size: .75rem; }
    .table-wrap { overflow-x: auto; margin-top: .8rem; }
    .opening-evidence { white-space: normal; min-width: 18rem; max-width: 30rem; text-align: left; }
    table { width: 100%; font-size: .75rem; white-space: nowrap; }
    th, td { padding: .55rem; text-align: right; }
    .history { margin-top: 1rem; }
    .history button { width: 100%; justify-content: space-between; margin-top: .4rem; text-align: left; }
    @media (max-width: 1250px) { .recommendations { grid-template-columns: 1fr; } }
    @media (max-width: 650px) { .fields { grid-template-columns: 1fr; } .panel { padding: .9rem; } .price-grid { grid-template-columns: 1fr; } h1 { font-size: 1.2rem; } }
</style>
