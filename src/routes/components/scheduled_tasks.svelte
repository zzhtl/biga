<script lang="ts">
    import { onMount } from 'svelte';
    import { open } from '@tauri-apps/plugin-dialog';
    import { errorMessage } from '../services/core';
    import { listScheduledTasks, isSchedulerReadOnly, saveScheduledTask, setScheduledTaskEnabled, deleteScheduledTask, runScheduledTask, cancelScheduledTask, listScheduledTaskRuns, listPaperTradeRecords, getPaperTaskTemplate } from '../services/scheduler';
    import type { ScheduledTask, ScheduledTaskView, ScheduledRun, PaperTradeRecord } from '../types/scheduler';

    const empty = (): ScheduledTask => ({ id: '', name: '', enabled: false, schedule: { kind: 'weekly', times: ['14:15'], weekdays: [1, 2, 3, 4, 5] }, start_date: null, end_date: null, executable: '', args: [], working_directory: '', input_json: '', timeout_seconds: 3600, runner: 'external' });
    const weekdays = ['周一', '周二', '周三', '周四', '周五', '周六', '周日'];
    const statuses: Record<ScheduledRun['status'], string> = { running: '执行中', succeeded: '执行成功', failed: '执行失败', timed_out: '已超时', cancelled: '已取消', interrupted: '执行中断' };
    let tasks = $state<ScheduledTaskView[]>([]);
    let runs = $state<ScheduledRun[]>([]);
    let trades = $state<PaperTradeRecord[]>([]);
    const tradeStatuses: Record<string, string> = { selecting: 'AI 与工具选股中', ready: '选股完成，等待尾盘', cash: '空仓', bought: '已买入，等待早盘卖出', closed: '已卖出', closed_late: '逾期后卖出', exit_overdue: '未按时卖出，持仓保留', invalid: '未完成，查看原因' };
    const amount = (value: number | null) => value === null ? '—' : value.toFixed(2);
    let form = $state<ScheduledTask>(empty());
    let historyTask = $state('');
    let busy = $state(false);
    let error = $state('');
    let message = $state('');
    let deleting = $state('');
    let loaded = $state(false);
    let readOnly = $state(false);
    let refreshVersion = 0;
    const editingRunning = $derived(tasks.some(v => v.task.id === form.id && v.last_run?.status === 'running'));

    function time(value: string | null) {
        return value ? new Intl.DateTimeFormat('zh-CN', { timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(new Date(value)) : '—';
    }
    function description(task: ScheduledTask) {
        return task.runner === 'native_paper_trading' || task.schedule.kind === 'trading_day' ? '交易日 14:15 选股一次 → 14:50–14:57 模拟买入 → 下一交易日 09:30–09:45 模拟卖出' : task.schedule.kind === 'interval' ? `每天零点起，每 ${task.schedule.minutes} 分钟` : `${task.schedule.weekdays.map(d => weekdays[d - 1]).join('、')} · ${task.schedule.times.join(' / ')}`;
    }
    function edit(task: ScheduledTask) {
        form = structuredClone($state.snapshot(task)); error = ''; message = ''; deleting = '';
    }
    async function load() {
        const version = ++refreshVersion;
        try {
            const [nextTasks, nextRuns, nextReadOnly, nextTrades] = await Promise.all([listScheduledTasks(), listScheduledTaskRuns(historyTask || null), isSchedulerReadOnly(), listPaperTradeRecords(historyTask || null)]);
            if (version !== refreshVersion) return;
            tasks = nextTasks; runs = nextRuns; readOnly = nextReadOnly; trades = nextTrades; loaded = true;
        } catch (e) { if (version === refreshVersion) error = errorMessage(e, '无法读取定时任务'); }
    }
    async function perform(action: () => Promise<void>) {
        busy = true; error = ''; message = '';
        try { await action(); await load(); }
        catch (e) { error = errorMessage(e, '操作失败'); }
        finally { busy = false; }
    }
    async function save() {
        await perform(async () => {
            const value = $state.snapshot(form);
            value.start_date ||= null; value.end_date ||= null;
            form = await saveScheduledTask(value);
            message = form.enabled ? '已保存并启用，将按计划执行' : '已保存，任务尚未启用';
        });
    }
    function frequency(kind: string) {
        form.schedule = kind === 'interval' ? { kind: 'interval', minutes: 5 } : { kind: 'weekly', times: ['14:15'], weekdays: [1, 2, 3, 4, 5] };
    }
    async function choose(field: 'executable' | 'working_directory' | 'script') {
        try {
            const result = await open({ directory: field === 'working_directory', multiple: false });
            if (typeof result !== 'string') return;
            if (field === 'script') {
                form.args = [result, ...form.args.slice(1)];
            } else form[field] = result;
        } catch (e) { error = errorMessage(e, '无法选择路径'); }
    }
    async function importPaper() {
        await perform(async () => {
            const project = await open({ directory: true, multiple: false, title: '选择保存现有模拟计划的 BigA 项目目录' });
            if (typeof project !== 'string') return;
            form = await getPaperTaskTemplate(project);
            message = '已载入 BigA 内置 Rust 模拟任务，保存后可启用；不依赖 Python 或项目目录';
        });
    }
    onMount(() => {
        void load();
        const timer = setInterval(() => { if (!busy) void load(); }, 5000);
        return () => { clearInterval(timer); refreshVersion++; };
    });
</script>

<section class="scheduler" aria-labelledby="scheduler-heading">
    <header>
        <div><h1 id="scheduler-heading">定时任务</h1><p>AI 结合工具选股，尾盘模拟买入，下一交易日 09:45 前模拟卖出。</p></div>
        <div class="actions">
            <button disabled={busy || !loaded || readOnly} onclick={() => edit(empty())}>＋ 新建任务</button>
            <button disabled={busy || !loaded || readOnly} onclick={importPaper}>导入现有模拟交易</button>
        </div>
    </header>
    {#if readOnly}<p class="notice">后台服务正在管理定时任务。此窗口可查看计划和执行记录，关闭窗口不会影响后台测试。所有时间均为北京时间。</p>
    {:else}<p class="notice">所有时间均为北京时间。内置模拟跳过休市日，仅处理待执行的交易阶段；错过窗口不补造成交。自定义脚本按各自配置执行。</p>{/if}
    {#if error}<p role="alert" class="error">{error}</p>{/if}
    {#if message}<p role="status" class="success">{message}</p>{/if}

    <div class="workspace">
        <section class="task-list" aria-label="任务列表">
            <h2>我的任务 <span>{tasks.length}</span></h2>
            {#if loaded && !tasks.length}<p>还没有任务。新建任务或导入现有模拟计划后，即可设置自动执行。</p>{/if}
            {#each tasks as view (view.task.id)}
                <article class:chosen={view.task.id === form.id}>
                    <div class="task-title"><h3>{view.task.name}</h3><span class:enabled={view.task.enabled}>{view.task.enabled ? '已启用' : '已停用'}</span></div>
                    <p>{description(view.task)}</p>
                    <p class="meta">有效日期：{view.task.start_date || '不限'} 至 {view.task.end_date || '不限'}<br />下次计划：{time(view.next_run)}</p>
                    {#if view.last_run}<p class:error={['failed', 'timed_out', 'interrupted'].includes(view.last_run.status)}>最近：{statuses[view.last_run.status]} · {time(view.last_run.started_at)}</p>{/if}
                    <div class="actions">
                        <button disabled={busy || readOnly || view.last_run?.status === 'running'} onclick={() => edit(view.task)}>编辑</button>
                        <button disabled={busy || readOnly} onclick={() => perform(async () => { await setScheduledTaskEnabled(view.task.id, !view.task.enabled); if (form.id === view.task.id) form.enabled = !view.task.enabled; message = view.task.enabled ? '已停用后续调度，当前执行可单独取消' : '已启用自动调度'; })}>{view.task.enabled ? '停用' : '启用'}</button>
                        {#if view.last_run?.status === 'running'}
                            <button disabled={busy || readOnly} onclick={() => perform(async () => { await cancelScheduledTask(view.task.id); message = '已请求取消执行'; })}>取消执行</button>
                        {:else}
                            <button disabled={busy || readOnly} onclick={() => perform(async () => { await runScheduledTask(view.task.id); message = '已提交当前阶段，执行记录会自动更新'; })}>{view.task.runner === 'native_paper_trading' ? '执行当前阶段' : '立即执行'}</button>
                        {/if}
                        <button disabled={busy} onclick={() => { historyTask = view.task.id; void load(); }}>执行记录</button>
                        <button class="danger" disabled={busy || readOnly || view.last_run?.status === 'running'} onclick={() => deleting = view.task.id}>删除</button>
                    </div>
                    {#if deleting === view.task.id}
                        <div class="confirm"><p>删除此任务？脚本、执行记录和原有结果会保留。</p><button class="danger" disabled={busy || readOnly} onclick={() => perform(async () => { await deleteScheduledTask(view.task.id); if (form.id === view.task.id) form = empty(); if (historyTask === view.task.id) historyTask = ''; deleting = ''; message = '任务已删除，历史记录保留'; })}>确认删除</button> <button onclick={() => deleting = ''}>保留任务</button></div>
                    {/if}
                </article>
            {/each}
        </section>

        <form class="editor" onsubmit={(event) => { event.preventDefault(); void save(); }}>
            <h2>{form.id ? '编辑任务' : '新建任务'}</h2>
            {#if editingRunning}<p class="notice">此任务正在执行，结束后可修改配置。</p>{/if}
            <fieldset disabled={busy || !loaded || readOnly || editingRunning}>
                {#if form.runner === 'native_paper_trading'}<p class="notice">每日只选股一次；无合适股票则空仓。买入报价最多尝试 3 次，卖出报价最多尝试 8 次，失败间隔至少 2 分钟。成交后停止；卖出超过 09:45 保留持仓并记录异常，下一交易日早盘继续处理，旧仓未退出不买新股。</p>{/if}
                <label>任务名称<input bind:value={form.name} maxlength="100" required placeholder="例如：尾买早卖模拟" /></label>
                {#if form.runner !== 'native_paper_trading'}
                <div class="fields">
                    <label>执行频率<select value={form.schedule.kind} onchange={(e) => frequency(e.currentTarget.value)}><option value="weekly">指定星期和时间</option><option value="interval">固定分钟间隔</option></select></label>
                    {#if form.schedule.kind === 'interval'}<label>间隔（分钟）<input type="number" min="1" max="1440" required bind:value={form.schedule.minutes} /></label>{/if}
                </div>
                {#if form.schedule.kind === 'weekly'}
                    <div class="weekdays" aria-label="执行星期">
                        {#each weekdays as day, index}<label><input type="checkbox" value={index + 1} bind:group={form.schedule.weekdays} />{day}</label>{/each}
                    </div>
                    <div class="times">
                        {#each form.schedule.times as _, index}<label>执行时间 {index + 1}<input type="time" required bind:value={form.schedule.times[index]} /></label>{/each}
                        <button type="button" disabled={form.schedule.times.length >= 24} onclick={() => { if (form.schedule.kind === 'weekly') form.schedule.times.push('15:00'); }}>＋ 时间</button>
                        {#if form.schedule.times.length > 1}<button type="button" onclick={() => { if (form.schedule.kind === 'weekly') form.schedule.times.pop(); }}>移除末个时间</button>{/if}
                    </div>
                {/if}
                {/if}
                <div class="fields">
                    <label>开始日期（可选）<input type="date" bind:value={form.start_date} /></label>
                    <label>结束日期（可选）<input type="date" bind:value={form.end_date} /></label>
                </div>
                {#if form.runner !== 'native_paper_trading'}<label>可执行文件<div class="path"><input aria-label="可执行文件" bind:value={form.executable} required placeholder="例如 python3，或解释器的绝对路径" /><button type="button" onclick={() => choose('executable')}>选择</button></div></label>
                <label>工作目录<div class="path"><input aria-label="工作目录" bind:value={form.working_directory} required placeholder="脚本运行所在目录的绝对路径" /><button type="button" onclick={() => choose('working_directory')}>选择</button></div></label>
                <div class="arguments">
                    <div class="actions"><strong>脚本与参数</strong><button type="button" onclick={() => choose('script')}>选择脚本作为首个参数</button></div>
                    {#each form.args as _, index}<div class="argument"><label>参数 {index + 1}<input bind:value={form.args[index]} placeholder={index === 0 ? '例如 /path/to/task.py' : '单个参数，包含空格时无需加引号'} /></label><button type="button" aria-label={`移除参数 ${index + 1}`} onclick={() => form.args.splice(index, 1)}>移除</button></div>{/each}
                    <button type="button" onclick={() => form.args.push('')}>＋ 参数</button>
                </div>{/if}
                {#if form.runner !== 'native_paper_trading'}<details><summary>自定义 JSON 配置（可选）</summary><p class="meta">运行时通过标准输入传给脚本。脚本需主动读取；不会自动改写原有策略或计划文件。</p><label>JSON 配置<textarea bind:value={form.input_json} rows="7" spellcheck="false" placeholder={'{"symbols": ["600000"], "budget": 50000}'}></textarea></label></details>{/if}
                <div class="fields"><label>执行超时（秒）<input type="number" min="1" max="86400" required bind:value={form.timeout_seconds} /></label><label class="check"><input type="checkbox" bind:checked={form.enabled} />启用自动执行</label></div>
                <p class="meta">任务执行中不会重叠启动。内置模拟的手动执行同样遵守交易时段和次数限制；自定义脚本手动执行不受启停和日期限制。</p>
                <button type="submit" class="primary">{busy ? '处理中…' : '保存任务'}</button>
            </fieldset>
        </form>
    </div>

    <section class="history" aria-label="执行记录">
        <div class="history-heading"><h2>执行记录</h2><label>筛选任务<select bind:value={historyTask} onchange={() => void load()}><option value="">全部任务（含已删除）</option>{#each tasks as view}<option value={view.task.id}>{view.task.name}</option>{/each}</select></label></div>
        <p class="meta">每个交易日一条记录，买入和卖出关联展示。净盈亏已扣除双边费用及滑点；未卖出时不计算已实现盈利。</p>
        {#if loaded && !trades.length}<p>暂无模拟交易记录。</p>{/if}
        {#if trades.length}
            <div class="trade-table"><table>
                <thead><tr><th>交易日 / 状态</th><th>股票 / 数量</th><th>买入价 / 时间</th><th>卖出价 / 时间</th><th>费用（买 / 卖）</th><th>净盈亏 / 收益率</th></tr></thead>
                <tbody>{#each trades as trade (`${trade.task_id}:${trade.date}`)}
                    <tr>
                        <td>{trade.date}<br /><strong>{tradeStatuses[trade.status] || trade.status}</strong><br /><small>{trade.task_name}</small></td>
                        <td>{trade.name || '—'} {trade.symbol || ''}<br />{trade.quantity === null ? '未买入' : `${trade.quantity} 股`}</td>
                        <td>{amount(trade.entry_price)}<br /><small>{time(trade.entry_at)}</small></td>
                        <td>{amount(trade.exit_price)}<br /><small>{trade.exit_at ? time(trade.exit_at) : trade.planned_exit ? `计划 ${trade.planned_exit} 09:45 前` : '—'}</small></td>
                        <td>{amount(trade.buy_costs)} / {amount(trade.sell_costs)}</td>
                        <td class:profit={(trade.net_pnl ?? 0) > 0} class:loss={(trade.net_pnl ?? 0) < 0}>{amount(trade.net_pnl)}<br />{trade.net_return === null ? '—' : `${(trade.net_return * 100).toFixed(2)}%`}</td>
                    </tr>
                    {#if trade.reason}<tr><td colspan="6" class="trade-reason">{trade.reason}</td></tr>{/if}
                {/each}</tbody>
            </table></div>
        {/if}
        <details class="technical"><summary>阶段执行日志（最近 100 次）</summary>
        <p class="meta">选股、成交尝试及截止异常的技术详情。空检查不生成日志；执行成功不代表已买入或已盈利。</p>
        {#if loaded && !runs.length}<p>暂无阶段执行日志。</p>{/if}
        {#each runs as run (run.id)}
            <details class="run"><summary><span class:error={['failed', 'timed_out', 'interrupted'].includes(run.status)}>{statuses[run.status]}</span> · {time(run.started_at)} · {run.trigger === 'manual' ? '手动' : '定时'} · {tasks.find(t => t.task.id === run.task_id)?.task.name || '已删除任务'}</summary>
                <p class="meta">结束：{time(run.finished_at)} · 退出码：{run.exit_code ?? '—'}</p>
                {#if run.error}<p class="error">{run.error}</p>{/if}
                {#if run.stdout}<h3>标准输出</h3><pre>{run.stdout}</pre>{/if}
                {#if run.stderr}<h3>错误输出</h3><pre>{run.stderr}</pre>{/if}
                <details><summary>执行时的配置</summary><pre>{run.definition}</pre></details>
            </details>
        {/each}
        </details>
    </section>
</section>

<style>
    .scheduler { max-width: 1440px; margin: 0 auto; padding: 1.5rem; }
    header, .history-heading, .task-title { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; }
    h1 { font-size: 1.6rem; margin: 0; } h2 { font-size: 1.1rem; margin: 0 0 1rem; } h3 { font-size: .95rem; margin: 0; }
    p { color: var(--text-secondary); line-height: 1.6; } .meta { font-size: .8rem; }
    .notice { padding: .9rem 1rem; background: var(--accent-muted); border-radius: 8px; }
    .workspace { display: grid; grid-template-columns: minmax(250px, .85fr) minmax(0, 1.3fr); gap: 1.2rem; align-items: start; margin: 1.5rem 0; }
    .task-list, .editor, .history { min-width: 0; padding: 1.1rem; border: 1px solid var(--border); border-radius: 10px; background: var(--surface-1); }
    article { padding: 1rem; border: 1px solid var(--border); border-radius: 8px; margin-top: .8rem; overflow-wrap: anywhere; }
    article.chosen { border-color: var(--accent); } .task-title span { font-size: .75rem; color: var(--text-secondary); } .task-title span.enabled { color: var(--success); }
    .actions { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; }
    button { color: var(--text-primary); background: var(--surface-2); border: 1px solid var(--border-strong); border-radius: 6px; padding: .5rem .7rem; cursor: pointer; }
    button:disabled { opacity: .5; cursor: default; } .primary { background: var(--accent-muted); border-color: var(--accent); }
    .error, .danger { color: var(--danger); } .success { color: var(--success); }
    fieldset { border: 0; margin: 0; padding: 0; min-width: 0; display: grid; gap: 1rem; }
    label { display: flex; flex-direction: column; gap: .4rem; font-size: .85rem; min-width: 0; }
    input, select, textarea { min-width: 0; width: 100%; box-sizing: border-box; } input[type='checkbox'] { width: auto; }
    .fields { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .8rem; }
    .weekdays, .times { display: flex; flex-wrap: wrap; gap: .65rem; align-items: end; }
    .weekdays label, .check { flex-direction: row; align-items: center; }
    .path, .argument { display: flex; gap: .5rem; align-items: end; } .path input, .argument label { flex: 1; } .path button { flex-shrink: 0; }
    .arguments { display: grid; gap: .6rem; } .arguments > button { justify-self: start; }
    summary { cursor: pointer; overflow-wrap: anywhere; line-height: 1.7; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; font-size: .8rem; padding: .8rem; background: var(--surface-2); border-radius: 6px; max-height: 360px; overflow: auto; }
    .run { border-top: 1px solid var(--border); padding: .9rem 0; }
    .trade-table { overflow-x: auto; } table { width: 100%; border-collapse: collapse; font-size: .85rem; }
    th, td { padding: .8rem; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { white-space: nowrap; } small, .trade-reason { color: var(--text-secondary); } .trade-reason { padding-top: 0; }
    .profit { color: #ef4444; } .loss { color: #22c55e; } .technical { margin-top: 1.2rem; }
    .confirm { padding: .6rem; margin-top: .8rem; background: var(--surface-2); border-radius: 6px; }
    @media (max-width: 1050px) { .workspace { grid-template-columns: 1fr; } }
    @media (max-width: 600px) { .scheduler { padding: .75rem; } .fields { grid-template-columns: 1fr; } .task-list, .editor, .history { padding: .8rem; } }
</style>
