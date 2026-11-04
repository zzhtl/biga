import { expect, test, type Page } from '@playwright/test';

async function mockScreening(page: Page, running = false, overnight = false, empty = false, overdue = false) {
  await page.addInitScript(({ running, overnight, empty, overdue }) => {
    const calls: Array<{ command: string; args: any }> = [];
    const stocks = Array.from({ length: 100 }, (_, i) => ({ symbol: `600${String(i).padStart(3, '0')}`, name: `候选股票${i + 1}`, exchange: 'sh' }));
    const connection = { id: 'local', name: '本地 Codex', provider: 'codex', transport: 'local', executable: 'codex', model: null, host: null, user: null, port: null, identity_file: null };
    const openingEvidence = { recent_20: { sessions: 20, samples: 20, average_gap: .004, worst_gap: -.03, mean_net_proxy_return: .0008, net_positive_rate: .55, unverified_executions: 0 }, recent_60: { sessions: 60, samples: 60, average_gap: .003, worst_gap: -.04, mean_net_proxy_return: .0001, net_positive_rate: .5, unverified_executions: 0 }, limitation: '日线开盘代理，无09:45/10:00分钟数据，不是未来盈利概率' };
    let jobs: any[] = [];
    const report = (symbols: string[]) => {
      const result = {
      connection_name: connection.name, provider: 'codex', model: '测试模型', generated_at: '2026-10-29T01:00:00Z', as_of: '2026-10-28', dates: ['2026-10-29', '2026-10-30', '2026-11-02'], requested_symbols: symbols,
      discipline: overnight ? { version: 'overnight-rebound-v5-opening-focus', daily_pick_limit: 1, oversold: '近120日高点回撤至少45%，或首次九连跌后止跌；近10条记录触及跌停排除', entry_window: '14:50–14:57（北京时间）', exit_window: '09:30–09:45优先退出，10:00硬截止', backtest: '收盘买入、次日开盘卖出；日线代理', costs: '包括佣金、印花税与滑点', position: '不足持仓保留现金', execution: '尾盘复核实时行情', sample: '规则回测不是 AI 预测业绩' } : null,
      candidates: symbols.map(symbol => ({ stock: stocks.find(s => s.symbol === symbol), as_of: '2026-10-28', close: 20, change_3d: 1.5, change_5d: 2, change_20d: 5, average_amount_20d: 500000000, technical: {}, warnings: [], overnight: overnight ? { eligible: !empty, signal: { high_120d: 40, drawdown_120d: -50, decline_streak: 9, triggers: ['drawdown120', 'nine_declines'] }, full: { trades: 10, average_net_return: .004, win_rate: .6, worst_net_return: -.02 }, recent: { trades: 3, average_net_return: empty ? -.002 : .003 }, recent_from: '2026-08-01', opening: openingEvidence, reasons: empty ? ['近期扣费收益为负，等待合适机会'] : [] } : null })),
      excluded: [], shortlist: { summary: '综合比较全部候选的量价与波动。', symbols: symbols.slice(0, 20) },
      details: symbols.slice(0, 20).map(symbol => ({ symbol, as_of: '2026-10-28', bars: [], valuation: null, fundamentals: [], technical: {}, sources: [{ resource: 'history', fetched_at: 1793232000, stale: false, warning: null }], warnings: ['未取得财务数据，不作为推荐依据'] })),
      selection: {
        summary: empty ? '空仓：暂无合适隔夜机会。' : '依据上涨机会与风险综合排序。', market_risks: ['没有实时盘口，买入前需确认。'], shortage_reason: empty ? '不凑数，近期验证未通过。' : '',
        picks: symbols.slice(0, empty ? 0 : 10).map((symbol, i) => ({ symbol, score: 90 - i, score_breakdown: overnight ? { profitability: { points: 35 - i, reason: '全窗口及近期扣费收益为正，仍需谨慎评估样本' }, risk: { points: 25, reason: '模拟风险评分依据' }, rebound: { points: 20, reason: '模拟止跌评分依据' }, liquidity: { points: 10, reason: '均成交额为5亿元，未核实实时盘口' } } : null, thesis: '价格稳步走高，成交量提供支持。', comparison: '相较其他候选，趋势与流动性更均衡。', factors: [{ text: '近三日收盘上涨 1.5%。', sources: ['history'] }, { text: '均成交额为 5 亿元。', sources: ['history'] }, { text: '技术指标趋势向上。', sources: ['technical'] }], forecast: (overnight ? [1, 2] : [1, 2, 3]).map(day => ({ day, lower: 19, expected: 20 + day * .2, upper: 22 })), entry: { low: 19.8, high: 20.2, stop_loss: 19, take_profit: 22, condition: '量价确认，不追高。', abandon: '跳空超过观察上限则放弃。' }, risks: ['量能可能回落。'], invalidation: ['跌破支撑。'] })),
      },
      };
      return overnight ? { ...result, ranking: result.selection.picks, selection: { ...result.selection, picks: result.selection.picks.slice(0, 1) } } : result;
    };
    (window as any).__screeningTest = { calls };
    (window as any).__TAURI_INTERNALS__ = {
      transformCallback: () => 1, unregisterCallback: () => {},
      invoke: async (command: string, args: any = {}) => {
        calls.push({ command, args });
        switch (command) {
          case 'get_discipline_positions': return { positions: overdue ? [{ id: 'overdue-position', symbol: '600000', name: '逾期测试股份', quantity: 100, overnight_exit: { exit_date: '2026-10-29', deadline: '2026-10-29 10:00 北京时间（优先09:45前）', status: 'overdue', message: '早盘退出已超时，不能因亏损延期' } }] : [], pending_events: [], overnight_clock: { date: '2026-10-29', checked_at: new Date().toISOString(), entry_window_open: false, entry_message: '非尾盘买入时段：只做研究，不执行新买入' } };
          case 'get_stock_infos': return stocks;
          case 'list_ai_connections': return [connection];
          case 'list_ai_predictions': return [];
          case 'get_ai_screening_pool': return args.source === 'watchlist' ? stocks.slice(0, 6) : stocks;
          case 'list_ai_screenings': return jobs.map(j => ({ ...j, report_json: null }));
          case 'start_ai_screening': {
            const job = { id: `screening-${jobs.length}`, symbol: '@screening', connection_id: 'local', status: running ? 'running' : 'completed', stage: running ? 'AI 初筛中' : '选股报告已完成', created_at: '2026-10-29T01:00:00Z', error: null, requests: 0, cache_hits: 140, report_json: running ? null : JSON.stringify(report(args.request.symbols)) };
            jobs.push(job); return { ...job };
          }
          case 'get_ai_prediction': return { ...jobs.find(j => j.id === args.id) };
          case 'cancel_ai_prediction': {
            const job = jobs.find(j => j.id === args.id); job.status = 'cancelled'; job.stage = '任务已取消'; return;
          }
          case 'plugin:event|listen': return 1;
          case 'plugin:event|unlisten': return;
          default: throw new Error(`Unexpected command: ${command}`);
        }
      },
    };
  }, { running, overnight, empty, overdue });
  await page.goto('/');
  await page.getByRole('button', { name: 'AI 选股 · 尾买早卖', exact: true }).click();
}

test('100-stock selection shows ten detailed reports and reopens history without generating again', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await mockScreening(page);
  await expect(page.getByText('查看候选池（100 只）')).toBeVisible();
  expect(await page.evaluate(() => (window as any).__screeningTest.calls.filter((c: any) => c.command === 'start_ai_screening').length)).toBe(0);
  await page.getByRole('button', { name: '开始 AI 选股', exact: true }).click();
  await expect(page.getByRole('heading', { name: '优先观察 10 只' })).toBeVisible();
  await expect(page.locator('article.pick')).toHaveCount(10);
  const first = page.locator('article.pick').first();
  await expect(first).toContainText('早盘观察计划');
  await expect(first).toContainText('跳空超过观察上限则放弃');
  await first.getByText('三个交易日情景、风险与数据来源').click();
  await expect(first.getByRole('cell', { name: '2026-11-02', exact: true })).toBeVisible();
  await expect(first).toContainText('未取得财务数据');
  await page.locator('.history button').first().click();
  const starts = await page.evaluate(() => (window as any).__screeningTest.calls.filter((c: any) => c.command === 'start_ai_screening'));
  expect(starts).toHaveLength(1);
  expect(starts[0].args.request.symbols).toHaveLength(100);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: '.tools/screening-desktop.png' });
  await page.setViewportSize({ width: 600, height: 900 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await expect(first.getByText('早盘观察计划')).toBeVisible();
  expect(errors).toEqual([]);
});

test('overnight reports show mandatory exit, costed evidence and explicit cash decision', async ({ page }) => {
  await mockScreening(page, false, true, true);
  await page.getByRole('button', { name: '开始 AI 选股', exact: true }).click();
  await expect(page.getByRole('heading', { name: '空仓 · 等待合适机会' })).toBeVisible();
  await expect(page.locator('article.pick')).toHaveCount(0);
  await expect(page.getByRole('region', { name: '筛选后评分排行榜' })).toHaveCount(0);
  await expect(page.getByRole('heading', { name: '候选股规则回测与空仓依据' })).toBeVisible();
  await expect(page.locator('.backtest')).toContainText('-0.20%');
  await expect(page.locator('.backtest')).toContainText('近期扣费收益为负');
  await expect(page.locator('.backtest')).toContainText('-50.00%');
  await expect(page.locator('.backtest')).toContainText('9 天');
  await expect(page.locator('.backtest')).toContainText('九连跌止跌');
  await expect(page.locator('.report-summary')).toContainText('09:30–09:45');
  await expect(page.locator('.report-summary')).toContainText('10:00硬截止');
  const opening = page.locator('.opening-evidence').first();
  await opening.getByText('近期早盘证据').click();
  await expect(opening).toContainText('+0.08%');
  await expect(opening).toContainText('无09:45/10:00分钟数据');
  await page.setViewportSize({ width: 600, height: 900 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('overnight picks cannot display the old morning buy plan', async ({ page }) => {
  await mockScreening(page, false, true);
  await page.getByRole('button', { name: '开始 AI 选股', exact: true }).click();
  await expect(page.getByRole('heading', { name: '今日唯一候选' })).toBeVisible();
  await expect(page.locator('article.pick')).toHaveCount(1);
  const ranking = page.getByRole('region', { name: '筛选后评分排行榜' });
  await expect(ranking.locator('tbody tr')).toHaveCount(10);
  await expect(ranking.locator('tbody tr').first()).toContainText('90.00');
  await expect(ranking.locator('tbody tr').last()).toContainText('81.00');
  await expect(ranking.getByText('唯一候选 · 仍需检查')).toHaveCount(1);
  await expect(ranking.getByText('仅比较 · 不递补')).toHaveCount(9);
  const first = page.locator('article.pick').first();
  await first.getByText('查看评分明细').click();
  await expect(first).toContainText('扣费收益证据 35.00 / 40');
  await expect(first).toContainText('全窗口及近期扣费收益为正');
  await expect(first).toContainText('尾盘买入 / 次日早盘退出计划');
  await expect(first).toContainText('无论盈亏，次日早盘到时退出');
  await first.getByText('隔夜价格情景、风险与数据来源').click();
  await expect(first.getByRole('cell', { name: '2026-11-02', exact: true })).toHaveCount(0);
  await page.locator('.history button').first().click();
  await expect(page.locator('article.pick')).toHaveCount(1);
  await expect(ranking.locator('tbody tr')).toHaveCount(10);
  await page.setViewportSize({ width: 600, height: 900 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('overdue positions keep a non-dismissible time warning even without pending events', async ({ page }) => {
  await mockScreening(page, false, true, true, true);
  const banner = page.getByRole('region', { name: '尾买早卖固定退出纪律' });
  await expect(banner).toContainText('超时持仓');
  await expect(banner).toContainText('2026-10-29 10:00');
  await expect(banner.getByRole('button')).toHaveCount(0);
  await expect(page.getByRole('region', { name: '固定交易纪律' })).toContainText('不执行新买入');
  await expect(page.getByRole('region', { name: '固定交易纪律' })).toContainText('存在超时持仓');
});

test('watchlist shortage and invalid custom symbols do not start jobs; aliases are deduplicated', async ({ page }) => {
  await mockScreening(page);
  await page.getByLabel('候选池来源').selectOption('watchlist');
  await expect(page.getByText('查看候选池（6 只）')).toBeVisible();
  await expect(page.getByRole('button', { name: '开始 AI 选股', exact: true })).toBeDisabled();
  await page.getByLabel('候选池来源').selectOption('custom');
  const symbols = Array.from({ length: 10 }, (_, i) => `600${String(i).padStart(3, '0')}`);
  await page.getByLabel('候选股票代码').fill([...symbols, 'invalid'].join(','));
  await expect(page.getByRole('button', { name: '开始 AI 选股', exact: true })).toBeDisabled();
  await page.getByLabel('候选股票代码').fill([...symbols, 'sh600000', '600000.SH'].join('，'));
  await page.getByRole('button', { name: '开始 AI 选股', exact: true }).click();
  await expect(page.getByRole('heading', { name: '优先观察 10 只' })).toBeVisible();
  const starts = await page.evaluate(() => (window as any).__screeningTest.calls.filter((c: any) => c.command === 'start_ai_screening'));
  expect(starts).toHaveLength(1);
  expect(starts[0].args.request.symbols).toEqual(symbols);
});

test('running screening survives navigation and can be cancelled without a second task', async ({ page }) => {
  await mockScreening(page, true);
  await page.getByRole('button', { name: '开始 AI 选股', exact: true }).click();
  await expect(page.getByText('AI 初筛中', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: '开始 AI 选股', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'AI 股票预测', exact: true }).click();
  await page.getByRole('button', { name: 'AI 选股 · 尾买早卖', exact: true }).click();
  await expect(page.getByText('AI 初筛中', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: '取消选股', exact: true }).click();
  await expect(page.getByText('任务已取消', { exact: true })).toBeVisible();
  expect(await page.evaluate(() => (window as any).__screeningTest.calls.filter((c: any) => c.command === 'start_ai_screening').length)).toBe(1);
  await expect(page.locator('article.pick')).toHaveCount(0);
});
