//! 隔夜反弹观察：仅用已完成日线，信号后下一交易日尾盘买入，再下一交易日开盘退出。
use crate::{db::models::HistoricalData, utils::date::get_next_trading_day};
use serde::{Deserialize, Serialize};

pub const VERSION: &str = "overnight-volume-price-v10-mainboard";
pub const SLOT_CAPITAL: f64 = 50_000.0;
pub const HIGH_LOOKBACK: usize = 120;
pub const MIN_DRAWDOWN_PCT: f64 = 45.0;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReboundSignal {
    /// 旧超跌模型的形态匹配结果，仅用于参考统计，不控制当前 AI 推荐。
    pub eligible: bool,
    pub score: f64,
    pub drawdown_20d: f64,
    #[serde(default)]
    pub high_120d: Option<f64>,
    #[serde(default)]
    pub drawdown_120d: Option<f64>,
    #[serde(default)]
    pub decline_streak: usize,
    #[serde(default)]
    pub prior_decline_streak: usize,
    #[serde(default)]
    pub recent_limit_down: bool,
    #[serde(default)]
    pub triggers: Vec<String>,
    pub change_5d: f64,
    pub rsi14: f64,
    pub close_location: f64,
    pub reasons: Vec<String>,
}

/// RSI 使用近 14 个价格变动的简单平均，避免与其他模块的平滑 RSI 混淆。
pub fn signal(bars: &[HistoricalData]) -> ReboundSignal {
    let mut result = ReboundSignal::default();
    if bars.len() < 60 {
        result.reasons.push("同一价格基准的有效日线不足 60 根".into());
        return result;
    }
    let last = &bars[bars.len() - 1];
    let recent = &bars[bars.len() - 20..];
    let high = recent.iter().map(|b| b.high).fold(0.0, f64::max);
    result.drawdown_20d = (last.close / high - 1.0) * 100.0;
    if bars.len() >= HIGH_LOOKBACK {
        let high_120d = bars[bars.len() - HIGH_LOOKBACK..].iter().map(|b| b.high).fold(0.0, f64::max);
        result.high_120d = Some(high_120d);
        result.drawdown_120d = Some((last.close / high_120d - 1.0) * 100.0);
    }
    result.decline_streak = decline_streak(bars);
    result.prior_decline_streak = decline_streak(&bars[..bars.len()-1]);
    if result.drawdown_120d.is_some_and(|v| v <= -MIN_DRAWDOWN_PCT + 1e-9) { result.triggers.push("drawdown120".into()); }
    if result.decline_streak == 9 || (result.prior_decline_streak == 9 && last.change >= 0.0) { result.triggers.push("nine_declines".into()); }
    result.recent_limit_down = bars[bars.len()-10..].iter().any(|b| !tradable(b, false, b.low));
    result.change_5d = (last.close / bars[bars.len() - 6].close - 1.0) * 100.0;
    let (mut gains, mut losses, mut range) = (0.0, 0.0, 0.0);
    for pair in bars[bars.len() - 15..].windows(2) {
        let change = pair[1].close - pair[0].close;
        gains += change.max(0.0);
        losses += (-change).max(0.0);
        range += (pair[1].high - pair[1].low).max((pair[1].high - pair[0].close).abs()).max((pair[1].low - pair[0].close).abs());
    }
    result.rsi14 = if gains + losses > 0.0 { 100.0 * gains / (gains + losses) } else { 50.0 };
    result.close_location = if last.high > last.low { (last.close - last.low) / (last.high - last.low) } else { 0.0 };
    if result.triggers.is_empty() {
        result.reasons.push(if result.high_120d.is_none() { "不足 120 根同基准日线且未出现首次九连跌或其后首个止跌日" } else { "近 120 日高点回撤不足 45%，且未出现首次九连跌或其后首个止跌日" }.into());
    }
    if result.recent_limit_down {
        result.reasons.push("近 10 个交易记录中存在盘中触及跌停或不可交易日，排除高风险反弹".into());
    }
    if result.rsi14 > 45.0 {
        result.reasons.push("RSI 超过 45，不满足反弹观察条件".into());
    }
    if last.close <= last.open || result.close_location < 0.6 || last.change_percent < -2.0 {
        result.reasons.push("尚无收阳且收于日内较高位置的止跌迹象".into());
    }
    if recent.iter().map(|b| b.amount).sum::<f64>() / 20.0 < 100_000_000.0 || last.volume <= 0 {
        result.reasons.push("20 日均成交额不足 1 亿元或无成交".into());
    }
    if range / 14.0 / last.close > 0.06 {
        result.reasons.push("日均真实波幅超过 6%，隔夜风险偏高".into());
    }
    result.eligible = result.reasons.is_empty();
    result.score = (-result.drawdown_20d * 2.0 + (45.0 - result.rsi14) + result.close_location * 20.0).clamp(0.0, 100.0);
    result
}

fn decline_streak(bars: &[HistoricalData]) -> usize {
    bars.windows(2).rev().take_while(|pair| pair[1].date == get_next_trading_day(pair[0].date)
        && pair[1].volume > 0 && pair[1].amount > 0.0 && pair[1].change < 0.0).count()
}

pub fn fee(value: f64, sell: bool) -> f64 {
    (value * 0.0003).max(5.0) + value * (0.00001 + 0.001 + if sell { 0.0005 } else { 0.0 })
}

pub fn tradable(bar: &HistoricalData, buy: bool, price: f64) -> bool {
    let previous = bar.close - bar.change;
    if bar.volume <= 0 || bar.amount <= 0.0 || previous <= 0.0 || price <= 0.0 { return false; }
    let limit = if bar.symbol.starts_with("688") || bar.symbol.starts_with("30") { 0.2 }
        else if bar.symbol.starts_with(['4', '8']) || bar.symbol.starts_with("920") { 0.3 } else { 0.1 };
    let bound = (previous * (1.0 + if buy { limit } else { -limit }) * 100.0).round() / 100.0;
    if buy { price < bound - 0.005 } else { price > bound + 0.005 }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SampleStats {
    pub trades: usize,
    pub win_rate: Option<f64>,
    pub average_net_return: Option<f64>,
    pub worst_net_return: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpeningStats {
    pub sessions: usize,
    pub samples: usize,
    pub average_gap: Option<f64>,
    pub worst_gap: Option<f64>,
    pub mean_net_proxy_return: Option<f64>,
    pub net_positive_rate: Option<f64>,
    pub unverified_executions: usize,
}

/// 最近的开盘价格证据；不读取当日开盘后的最高价或收盘走势作为卖出收益。
pub fn opening_stats(bars: &[HistoricalData], sessions: usize) -> OpeningStats {
    let mut result = OpeningStats { sessions, ..OpeningStats::default() };
    let mut gaps = Vec::new();
    let mut net_returns = Vec::new();
    for pair in bars[bars.len().saturating_sub(sessions + 1)..].windows(2) {
        let (entry, exit) = (&pair[0], &pair[1]);
        if exit.date != get_next_trading_day(entry.date) || exit.volume <= 0 || exit.open <= 0.0
            || ((exit.close - exit.change) / entry.close - 1.0).abs() > 0.005 {
            result.unverified_executions += 1;
            continue;
        }
        gaps.push(exit.open / entry.close - 1.0);
        let mut quantity = (SLOT_CAPITAL / entry.close / 100.0).floor() * 100.0;
        while quantity > 0.0 && quantity * entry.close + fee(quantity * entry.close, false) > SLOT_CAPITAL { quantity -= 100.0; }
        if !tradable(entry, true, entry.close) || !tradable(entry, false, entry.low) || !tradable(exit, false, exit.open)
            || quantity < if entry.symbol.starts_with("688") { 200.0 } else { 100.0 } {
            result.unverified_executions += 1;
            continue;
        }
        let paid = quantity * entry.close + fee(quantity * entry.close, false);
        let value = quantity * exit.open;
        net_returns.push((value - fee(value, true)) / paid - 1.0);
    }
    result.samples = gaps.len();
    result.average_gap = (!gaps.is_empty()).then(|| gaps.iter().sum::<f64>() / gaps.len() as f64);
    result.worst_gap = gaps.into_iter().reduce(f64::min);
    // 不能删掉跌停等无法成交样本后，再把剩下的正收益包装成完整开盘策略收益。
    if result.unverified_executions == 0 && !net_returns.is_empty() {
        result.mean_net_proxy_return = Some(net_returns.iter().sum::<f64>() / net_returns.len() as f64);
        result.net_positive_rate = Some(net_returns.iter().filter(|r| **r > 0.0).count() as f64 / net_returns.len() as f64);
    }
    result
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpeningEvidence {
    pub recent_20: OpeningStats,
    pub recent_60: OpeningStats,
    pub limitation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OvernightAssessment {
    #[serde(default)]
    pub reference_only: bool,
    pub signal: ReboundSignal,
    pub full: SampleStats,
    pub recent: SampleStats,
    pub recent_from: String,
    pub unresolved: usize,
    pub deferred_exits: usize,
    /// 旧超跌与收益规则的匹配结果；reference_only=true 时不是交易准入标记。
    pub eligible: bool,
    pub reasons: Vec<String>,
    #[serde(default)]
    pub opening: Option<OpeningEvidence>,
    #[serde(default)]
    pub profit: Option<super::profit::ProfitEvidence>,
}

impl OvernightAssessment {
    /// 保留历史样本口径，但不把旧规则的准入标记、否决措辞或价格上限交给 AI 当指令。
    pub fn reference(&self) -> serde_json::Value {
        let mut value = serde_json::json!(self);
        if let Some(object) = value.as_object_mut() { object.remove("eligible"); object.remove("reasons"); }
        if let Some(signal) = value["signal"].as_object_mut() {
            signal.remove("eligible"); signal.remove("reasons"); signal.remove("score");
        }
        if let Some(profit) = value["profit"].as_object_mut() {
            if let Some(price) = profit.remove("max_entry_price") { profit.insert("historical_entry_reference".into(), price); }
            if let Some(price) = profit.remove("expected_exit_price") { profit.insert("historical_exit_reference".into(), price); }
            profit.remove("profitability_points");
        }
        value["interpretation"] = serde_json::json!("全部仅为参考。回撤45%、九连跌、RSI、波动、成交额及旧超跌模型的样本数、历史收益、价格估计均不限制推荐、评分或预测区间。无历史信号样本不等于没有投资机会；历史unresolved包含窗口末尚未结算或价格基准变化，不等于当前有持仓。结合产业关联、趋势量价、催化与隔夜风险独立综合判断。");
        value
    }
}

fn stats(returns: &[f64]) -> SampleStats {
    SampleStats {
        trades: returns.len(),
        win_rate: (!returns.is_empty()).then(|| returns.iter().filter(|r| **r > 0.0).count() as f64 / returns.len() as f64),
        average_net_return: (!returns.is_empty()).then(|| returns.iter().sum::<f64>() / returns.len() as f64),
        worst_net_return: returns.iter().copied().reduce(f64::min),
    }
}

/// 每次信号按固定 5 万元仓位核算；只统计截止日已退出的交易。
/// 无法退出的仓位保留 unresolved，期间不重复开仓，不用日内最高价代替早盘卖价。
pub fn assess(bars: &[HistoricalData]) -> OvernightAssessment {
    let current = signal(bars);
    let split = bars.len().saturating_mul(2) / 3;
    let mut all = Vec::new();
    let mut recent = Vec::new();
    let mut exit_ratios = Vec::new();
    let mut unresolved = 0;
    let mut deferred_exits = 0;
    let mut i = 59;
    while i + 1 < bars.len() {
        if !signal(&bars[..=i]).eligible { i += 1; continue; }
        let entry = &bars[i + 1];
        if entry.date != get_next_trading_day(bars[i].date) || !tradable(entry, true, entry.close) || !tradable(entry, false, entry.low) { i += 1; continue; }
        // 信号日至成交日发生除权，不能沿用旧价格基准。
        if ((entry.close - entry.change) / bars[i].close - 1.0).abs() > 0.005 { i += 1; continue; }
        let mut quantity = (SLOT_CAPITAL / entry.close / 100.0).floor() * 100.0;
        while quantity > 0.0 && quantity * entry.close + fee(quantity * entry.close, false) > SLOT_CAPITAL { quantity -= 100.0; }
        if quantity < if entry.symbol.starts_with("688") { 200.0 } else { 100.0 } { i += 1; continue; }
        let mut exit_index = i + 2;
        let mut basis_changed = false;
        while exit_index < bars.len() {
            let exit = &bars[exit_index];
            if ((exit.close - exit.change) / bars[exit_index - 1].close - 1.0).abs() > 0.005 { basis_changed = true; }
            if tradable(exit, false, exit.open) { break; }
            exit_index += 1;
        }
        if exit_index == bars.len() { unresolved += 1; break; }
        let exit = &bars[exit_index];
        if exit.date != get_next_trading_day(entry.date) { deferred_exits += 1; }
        if basis_changed { unresolved += 1; }
        else {
            let outlay = quantity * entry.close + fee(quantity * entry.close, false);
            let value = quantity * exit.open;
            let net_return = (value - fee(value, true)) / outlay - 1.0;
            all.push(net_return);
            exit_ratios.push(exit.open / bars[i].close);
            if i >= split { recent.push(net_return); }
        }
        // 当日早盘卖出后，可以根据上一交易日信号在当日尾盘重新入场。
        i = exit_index - 1;
    }
    let full = stats(&all);
    let profit = super::profit::assess(&all, &recent, &exit_ratios, bars.last().map_or(0.0, |b| b.close));
    let recent = stats(&recent);
    let mut reasons = current.reasons.clone();
    if full.trades < 8 || recent.trades < 3 { reasons.push("历史有效交易不足 8 笔或最近三分之一窗口不足 3 笔，暂不推荐".into()); }
    if full.average_net_return.is_none_or(|r| r <= 0.0) || recent.average_net_return.is_none_or(|r| r <= 0.0) {
        reasons.push("全窗口或近期窗口扣费后平均收益未证实为正".into());
    }
    if unresolved > 0 || deferred_exits > 0 { reasons.push("历史存在未解决持仓、公司行动或未能次日早盘退出的情况".into()); }
    if profit.mean_without_best.is_none_or(|v| v <= 0.0) { reasons.push("去掉最佳单笔后扣费收益未证实为正，不能依赖偶然大涨推荐".into()); }
    if profit.stressed_net_return.is_none_or(|v| v <= 0.0) { reasons.push("增加双边各 10bp 滑点后，保守收益估计不足以覆盖成本".into()); }
    let opening = OpeningEvidence { recent_20:opening_stats(bars,20), recent_60:opening_stats(bars,60),
        limitation:"仅为已知日线的前收盘到次日开盘统计，不是筛选信号回测或未来胜率。存在缺失/无法成交样本时不报完整净均值；没有分钟序列，不能推断09:45/10:00实测收益或用全天最高价代替卖价。".into() };
    OvernightAssessment { reference_only:true, signal:current, full, recent, recent_from:bars.get(split).map(|b| b.date.to_string()).unwrap_or_default(), unresolved, deferred_exits, eligible:reasons.is_empty(), reasons, opening:Some(opening), profit:Some(profit) }
}

pub fn discipline() -> serde_json::Value {
    serde_json::json!({"version":VERSION,"entry_window":"14:50–14:57（北京时间）","exit_window":"下一交易日 09:30–09:45（不含09:45）退出，不因未盈利延长持仓",
        "research_policy":{"version":crate::ai::volume_price_rules::VERSION,"sha256":crate::ai::volume_price_rules::policy_hash()},
        "prediction_target":"仅判断下一交易日开盘及前15分钟的退出机会；最近20/60次开盘价格证据供AI比较，午后或收盘上涨不作为持仓理由。分钟数据缺失时只报告开盘代理，不能虚构09:45/10:00预测命中率",
        "execution":"观察计划；入场前须复核实时价格、停牌、涨跌停及公告，无分钟数据时不确认可成交",
        "backtest":"旧超跌模型参考统计：前一交易日信号 → 下一交易日收盘价代理买入 → 再下一交易日开盘价卖出；仅作参考，不是当前AI决策策略的回测业绩",
        "costs":"单股每笔约 5 万元、100 股整手；双边佣金万三/最低 5 元、过户费万分之 0.1、每边滑点 10bp，卖出印花税万分之 5",
        "universe":"仅沪深主板普通 A 股，不操作创业板、科创板、北交所及风险警示股票",
        "focus":super::focus::DESCRIPTION,
        "volume_price":super::intraday::RULES,
        "reference_only":true,
        "profit_model":"历史收益、去最佳单笔、额外滑点压力、前推样本与历史价格估计均为参考，不设样本数、收益正负或价格上限门槛，不覆盖AI评分。AI须结合新证据说明价格情景与扣费收益依据；历史胜率不是未来概率",
        "daily_pick_limit":1,
        "oversold":"回撤45%、九连跌、RSI、止跌形态、波动与历史成交额只作参考，不作为入选或否决条件。可以评估趋势延续、回调企稳、突破等机会，按全部可用证据综合比较；跌得多或历史胜率高都不代表次日必涨",
        "position":"每天重新排名，只选第一名一只沪深主板股票，每笔最多约 5 万元并按100股整手核算费用，其余保留现金；第一名不满足尾盘入场条件则空仓，不改买第二名；账户月内从高点回撤 10% 后暂停本月新买入",
        "sample":"仅使用截至信号日的历史；最近三分之一窗口为近期检验，不是独立样本外收益或 AI 历史预测"})
}
