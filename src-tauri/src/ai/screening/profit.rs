//! 可核验的隔夜收益估计。固定规则，不以 AI 自报目标价代替收益证据。
use serde::{Deserialize, Serialize};
use super::overnight::{fee, SLOT_CAPITAL};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfitEvidence {
    pub conservative_net_return: Option<f64>,
    pub stressed_net_return: Option<f64>,
    pub mean_without_best: Option<f64>,
    pub downside_tail_mean: Option<f64>,
    pub historical_win_interval: Option<[f64; 2]>,
    pub expected_exit_price: Option<f64>,
    pub max_entry_price: Option<f64>,
    pub profitability_points: f64,
    pub walk_forward_trades: usize,
    pub walk_forward_net_mean: Option<f64>,
    pub limitation: String,
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn conservative(returns: &[f64], recent: &[f64]) -> Option<f64> {
    if returns.len() < 2 { return None; }
    let without_best = (returns.iter().sum::<f64>() - returns.iter().copied().reduce(f64::max)?) / (returns.len() - 1) as f64;
    // 固定 8 笔零收益先验，避免小样本被当成稳定优势；不从回测寻优。
    Some(mean(returns)?.min(mean(recent)?).min(without_best) * returns.len() as f64 / (returns.len() + 8) as f64)
}

pub fn net_at(entry: f64, exit: f64) -> Option<f64> {
    if !entry.is_finite() || !exit.is_finite() || entry <= 0.0 || exit <= 0.0 { return None; }
    let mut quantity = (SLOT_CAPITAL / entry / 100.0).floor() * 100.0;
    while quantity > 0.0 && quantity * entry + fee(quantity * entry, false) > SLOT_CAPITAL { quantity -= 100.0; }
    if quantity < 100.0 { return None; }
    Some((quantity * exit - fee(quantity * exit, true)) / (quantity * entry + fee(quantity * entry, false)) - 1.0)
}

pub fn assess(returns: &[f64], recent: &[f64], exit_ratios: &[f64], reference: f64) -> ProfitEvidence {
    let estimate = conservative(returns, recent);
    let mut sorted = returns.to_vec();
    sorted.sort_by(f64::total_cmp);
    let without_best = (sorted.len() > 1).then(|| mean(&sorted[..sorted.len()-1])).flatten();
    let tail = mean(&sorted[..sorted.len().div_ceil(10)]);
    let interval = (!returns.is_empty()).then(|| {
        let n = returns.len() as f64;
        let p = returns.iter().filter(|r| **r > 0.0).count() as f64 / n;
        let z2 = 1.96_f64.powi(2);
        let center = (p + z2 / (2.0 * n)) / (1.0 + z2 / n);
        let width = 1.96 * (p * (1.0-p) / n + z2 / (4.0*n*n)).sqrt() / (1.0+z2/n);
        [(center-width).max(0.0), (center+width).min(1.0)]
    });
    // 信号日到退出日开盘的价格比，包含中间买入日；不是次日全天最高价。
    let expected_exit = mean(exit_ratios).zip(mean(&exit_ratios[exit_ratios.len().saturating_sub(recent.len())..]))
        .map(|(full, recent)| reference * full.min(recent)).filter(|v| v.is_finite() && *v > 0.0);
    let max_entry = expected_exit.and_then(|price| {
        let mut cents = (price * 100.0).floor() as i64;
        // 只向下寻找能覆盖全部成本及额外滑点的价格，不反过来抬高卖价。
        while cents > 0 && cents as f64 / 100.0 >= price * 0.9 {
            let entry = cents as f64 / 100.0;
            if net_at(entry, price).is_some_and(|r| r > 0.002) { return Some(entry); }
            cents -= 1;
        }
        None
    });
    let edge = estimate.unwrap_or(0.0).max(0.0);
    let risk = tail.unwrap_or(0.0).min(0.0).abs().max(0.002);
    let mut walk_forward = Vec::new();
    for index in 9..returns.len() {
        // 相邻信号可能在上一笔卖出前一天生成，隔离最近一笔尚不可知的标签。
        let prior = &returns[..index-1];
        if conservative(prior, &prior[prior.len() * 2 / 3..]).is_some_and(|r| r > 0.002) {
            walk_forward.push(returns[index]);
        }
    }
    ProfitEvidence { conservative_net_return:estimate, stressed_net_return:estimate.map(|v| v-0.002), mean_without_best:without_best,
        downside_tail_mean:tail, historical_win_interval:interval, expected_exit_price:expected_exit, max_entry_price:max_entry,
        profitability_points:(40.0 * edge / (edge+risk) * 100.0).round()/100.0,
        walk_forward_trades:walk_forward.len(), walk_forward_net_mean:mean(&walk_forward),
        limitation:"同股规则信号的日线代理估计；胜率区间是 Wilson 95% 样本区间，未校准为未来盈利概率。逐笔前推只用此前已结算样本，仍存在选池和多重比较偏差；不是独立分钟实测，不能证明09:45盈利。".into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_lucky_outlier_does_not_create_a_positive_edge() {
        let mut returns = vec![-0.005; 8]; returns.push(0.1);
        let result = assess(&returns, &returns[6..], &[1.01; 9], 10.0);
        assert!(mean(&returns).unwrap() > 0.0);
        assert!(result.conservative_net_return.unwrap() < 0.0);
        assert_eq!(result.profitability_points, 0.0);
        assert!(result.historical_win_interval.unwrap()[1] < 0.5);
    }
    #[test]
    fn future_outcomes_cannot_make_an_earlier_walk_forward_trade_eligible() {
        let mut returns = vec![-0.01; 8]; returns.push(0.5);
        assert_eq!(assess(&returns, &returns, &[1.01; 9], 10.0).walk_forward_trades, 0);
        let positive = vec![0.01; 12];
        assert_eq!(assess(&positive, &positive[8..], &[1.02; 12], 10.0).walk_forward_trades, 3);
    }
    #[test]
    fn price_cap_covers_lot_fees_and_slippage_without_raising_exit_price() {
        let result = assess(&[0.01; 12], &[0.01; 4], &[1.02; 12], 10.0);
        let cap = result.max_entry_price.unwrap();
        let exit = result.expected_exit_price.unwrap();
        assert!((exit-10.2).abs()<1e-9);
        assert!(net_at(cap, exit).unwrap() > 0.002);
        assert!(net_at(cap+0.01, exit).unwrap() <= 0.002);
        assert!(assess(&[], &[], &[], 10.0).conservative_net_return.is_none());
    }
}
