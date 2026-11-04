import { expect, test, type Page } from '@playwright/test';

async function setup(page: Page) {
  await page.addInitScript(() => {
    const calls: Array<{ command: string; args: any }> = [];
    const tasks: any[] = [];
    const runs: any[] = [];
    (window as any).__schedulerTest = { calls, tasks, runs, readOnly: false };
    (window as any).__TAURI_INTERNALS__ = {
      transformCallback: () => 1, unregisterCallback: () => {},
      invoke: async (command: string, args: any = {}) => {
        calls.push({ command, args });
        switch (command) {
          case 'get_discipline_positions': return { positions: [], pending_events: [] };
          case 'get_stock_infos': case 'list_ai_connections': case 'list_ai_predictions': return [];
          case 'plugin:event|listen': return 1;
          case 'plugin:event|unlisten': return;
          case 'list_scheduled_tasks': return tasks.map(task => ({ task, next_run: task.enabled ? '2026-11-02T14:15:00+08:00' : null, last_run: runs.find(r => r.task_id === task.id) || null }));
          case 'list_scheduled_task_runs': return args.taskId ? runs.filter(r => r.task_id === args.taskId) : runs;
          case 'list_paper_trade_records': return [];
          case 'is_scheduler_read_only': return (window as any).__schedulerTest.readOnly;
          case 'save_scheduled_task': {
            const task = { ...args.task, id: args.task.id || `task-${tasks.length + 1}` };
            const previous = tasks.findIndex(t => t.id === task.id);
            if (previous >= 0) tasks[previous] = task; else tasks.push(task);
            return task;
          }
          case 'set_scheduled_task_enabled': tasks.find(t => t.id === args.id).enabled = args.enabled; return;
          case 'run_scheduled_task': {
            const task = tasks.find(t => t.id === args.id);
            const run = { id: `run-${runs.length}`, task_id: task.id, slot: 'manual:test', trigger: 'manual', started_at: '2026-11-02T06:15:00Z', finished_at: null, status: 'running', exit_code: null, stdout: '', stderr: '', error: null, definition: JSON.stringify(task) };
            runs.unshift(run); return run.id;
          }
          case 'cancel_scheduled_task': {
            const run = runs.find(r => r.task_id === args.id && r.status === 'running');
            run.status = 'cancelled'; run.finished_at = '2026-11-02T06:16:00Z'; run.error = '任务被取消'; return;
          }
          case 'delete_scheduled_task': tasks.splice(tasks.findIndex(t => t.id === args.id), 1); return;
          default: throw new Error(`Unexpected command: ${command}`);
        }
      },
    };
  });
  await page.goto('/');
  await page.getByRole('button', { name: '定时任务', exact: true }).click();
}

async function createTask(page: Page) {
  await page.getByLabel('任务名称').fill('我的自定义模拟');
  await page.getByLabel('可执行文件', { exact: true }).fill('/usr/bin/python3');
  await page.getByLabel('工作目录', { exact: true }).fill('/home/test/project with spaces');
  await page.getByRole('button', { name: '＋ 参数', exact: true }).click();
  await page.getByLabel('参数 1', { exact: true }).fill('/home/test/project with spaces/task.py');
  await page.getByRole('button', { name: '保存任务', exact: true }).click();
  await expect(page.getByRole('status')).toContainText('尚未启用');
}

test('desktop reads background tasks and blocks duplicate execution or edits', async ({ page }) => {
  await setup(page);
  await createTask(page);
  await page.evaluate(() => { (window as any).__schedulerTest.readOnly = true; });
  const card = page.getByRole('region', { name: '任务列表' }).locator('article');
  await card.getByRole('button', { name: '执行记录', exact: true }).click();
  await expect(page.getByText('关闭窗口不会影响后台测试', { exact: false })).toBeVisible();
  for (const name of ['编辑', '启用', '立即执行', '删除']) await expect(card.getByRole('button', { name, exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: '保存任务', exact: true })).toBeDisabled();
  expect(await page.evaluate(() => (window as any).__schedulerTest.runs.length)).toBe(0);
});

test('custom script configuration saves without execution and survives navigation', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  await setup(page);
  await createTask(page);
  const card = page.getByRole('region', { name: '任务列表' }).locator('article');
  await expect(card).toContainText('我的自定义模拟');
  await expect(card).toContainText('已停用');
  const saved = await page.evaluate(() => (window as any).__schedulerTest.tasks[0]);
  expect(saved.args).toEqual(['/home/test/project with spaces/task.py']);
  expect(saved.schedule).toEqual({ kind: 'weekly', times: ['14:15'], weekdays: [1, 2, 3, 4, 5] });
  expect(await page.evaluate(() => (window as any).__schedulerTest.runs.length)).toBe(0);
  await card.getByRole('button', { name: '启用', exact: true }).click();
  await expect(card).toContainText('已启用');
  await page.getByRole('button', { name: 'AI 股票预测', exact: true }).click();
  await page.getByRole('button', { name: '定时任务', exact: true }).click();
  await expect(card).toContainText('我的自定义模拟');
  await expect(card).toContainText('已启用');
  expect(await page.evaluate(() => (window as any).__schedulerTest.runs.length)).toBe(0);
  await page.screenshot({ path: '.tools/scheduler-validation/desktop.png' });
  await page.setViewportSize({ width: 600, height: 900 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  expect(errors).toEqual([]);
});

test('running task can be cancelled and deleted without removing execution history', async ({ page }) => {
  await setup(page);
  await createTask(page);
  const card = page.getByRole('region', { name: '任务列表' }).locator('article');
  await card.getByRole('button', { name: '立即执行', exact: true }).click();
  await expect(card).toContainText('执行中');
  await expect(card.getByRole('button', { name: '编辑', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: '保存任务', exact: true })).toBeDisabled();
  await card.getByRole('button', { name: '取消执行', exact: true }).click();
  await expect(card).toContainText('已取消');
  await card.getByRole('button', { name: '删除', exact: true }).click();
  await card.getByRole('button', { name: '确认删除', exact: true }).click();
  await expect(card).toHaveCount(0);
  const history = page.getByRole('region', { name: '执行记录', exact: true });
  await history.locator('details.technical > summary').click();
  await expect(history).toContainText('已取消');
  await expect(history).toContainText('已删除任务');
  await history.locator('details.run > summary').click();
  await expect(history).toContainText('任务被取消');
  expect(await page.evaluate(() => (window as any).__schedulerTest.runs.length)).toBe(1);
});

test('interval dates and stdin JSON are editable and failures show actual output', async ({ page }) => {
  await setup(page);
  await createTask(page);
  await page.getByLabel('执行频率').selectOption('interval');
  await page.getByLabel('间隔（分钟）').fill('3');
  await page.getByLabel('开始日期（可选）').fill('2026-11-02');
  await page.getByLabel('结束日期（可选）').fill('2026-11-16');
  await page.getByText('自定义 JSON 配置（可选）', { exact: true }).click();
  await page.getByLabel('JSON 配置', { exact: true }).fill('{"budget":50000}');
  await page.getByRole('button', { name: '保存任务', exact: true }).click();
  await expect(page.getByRole('status')).toContainText('已保存');
  const saved = await page.evaluate(() => (window as any).__schedulerTest.tasks[0]);
  expect(saved.schedule).toEqual({ kind: 'interval', minutes: 3 });
  expect(saved.start_date).toBe('2026-11-02');
  expect(saved.end_date).toBe('2026-11-16');
  expect(saved.input_json).toBe('{"budget":50000}');
  const card = page.getByRole('region', { name: '任务列表' }).locator('article');
  await card.getByRole('button', { name: '立即执行', exact: true }).click();
  await page.evaluate(() => {
    Object.assign((window as any).__schedulerTest.runs[0], { status: 'failed', exit_code: 7, finished_at: '2026-11-02T06:16:00Z', stdout: '已读取真实配置', stderr: '行情请求失败', error: '脚本执行失败：退出码 7' });
  });
  await card.getByRole('button', { name: '执行记录', exact: true }).click();
  const history = page.getByRole('region', { name: '执行记录', exact: true });
  await history.locator('details.technical > summary').click();
  await expect(history).toContainText('执行失败');
  await history.locator('details.run > summary').click();
  await expect(history).toContainText('行情请求失败');
  await expect(history).toContainText('退出码：7');
});
