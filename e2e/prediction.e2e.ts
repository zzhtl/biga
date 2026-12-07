import { expect, test } from '@playwright/test';

test('model predictions keep the risk notice visible before running and alongside results', async ({ page }) => {
  await page.addInitScript(() => {
    const point = { target_date: '2026-10-22', predicted_price: 10.2, predicted_change_percent: 2, confidence: 0.5 };
    (window as any).__TAURI_INTERNALS__ = {
      transformCallback: () => 1,
      unregisterCallback: () => {},
      invoke: async (command: string) => {
        if (command === 'get_discipline_positions') return { positions: [], pending_events: [] };
        if (command === 'get_valuation_context') return null;
        if (command === 'list_stock_prediction_models') {
          return [{ id: 'model', name: '测试模型', model_type: 'candle_mlp_horizon', prediction_days: 5, accuracy: 0.5, created_at: 1792500000 }];
        }
        if (command === 'predict_with_candle') return [point];
        if (command === 'predict_with_professional_strategy') {
          const warning = { code: 'MODEL_SMALL_TEST_SET', category: 'model', severity: 'medium', title: '模型测试样本不足' };
          return { predictions: { predictions: [point], diagnostics: { risk_summary: { level: 'medium', warnings: [warning] } } } };
        }
        return [];
      },
    };
  });
  await page.goto('/');
  await page.getByRole('button', { name: '量化预测' }).click();
  await page.getByLabel('股票代码', { exact: true }).fill('600000');
  const notice = page.getByRole('note');
  await expect(notice).toHaveCount(0);
  await page.getByRole('button', { name: '模型实验' }).click();
  await expect(notice).toBeVisible();
  const quick = page.getByRole('button', { name: '快速预测' });
  const professional = page.getByRole('button', { name: '模型 + 风险分析' });
  await expect(quick).toHaveAccessibleDescription(/实际价格可能超出预测区间/);
  await expect(professional).toHaveAccessibleDescription(/实际价格可能超出预测区间/);

  await quick.click();
  await expect(page.getByRole('heading', { name: '分析结果' })).toBeVisible();
  await page.getByRole('button', { name: '训练模型', exact: true }).click();
  await expect(notice).toBeVisible();
  await page.getByRole('button', { name: '模型预测', exact: true }).click();
  await professional.click();
  await expect(page.getByRole('region', { name: '风险警示' })).toContainText('模型测试样本不足');
  await expect(notice).toBeVisible();
});
