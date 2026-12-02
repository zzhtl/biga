//! 多周期分析策略

use crate::prediction::indicators::{macd, kdj};
use serde::{Deserialize, Serialize};

/// 多周期信号
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiTimeframeSignal {
    pub date: String,
    pub daily_trend: String,
    pub weekly_trend: String,
    pub monthly_trend: String,
    pub resonance_level: i32,
    pub resonance_direction: String,
    pub signal_quality: f64,
    pub buy_signal: bool,
    pub sell_signal: bool,
}

/// 生成多周期信号
pub fn generate_multi_timeframe_signals(
    prices: &[f64],
    highs: &[f64],
    lows: &[f64],
    dates: &[String],
) -> Vec<MultiTimeframeSignal> {
    let mut signals = Vec::new();
    let len = prices.len();
    
    if len < 60 {
        return signals;
    }
    
    // 分析最近30天的信号
    for i in (len - 30)..len {
        if i < 60 {
            continue;
        }
        
        let signal = analyze_single_day(
            &prices[..=i],
            &highs[..=i],
            &lows[..=i],
            &dates[i],
        );
        
        signals.push(signal);
    }
    
    signals
}

/// 获取最新的多周期信号
pub fn get_latest_signal(
    prices: &[f64],
    highs: &[f64],
    lows: &[f64],
    date: &str,
) -> Option<MultiTimeframeSignal> {
    if prices.len() < 60 {
        return None;
    }
    
    Some(analyze_single_day(prices, highs, lows, date))
}

fn analyze_single_day(
    prices: &[f64],
    highs: &[f64],
    lows: &[f64],
    date: &str,
) -> MultiTimeframeSignal {
    let len = prices.len();
    
    // 日线分析
    let daily_data = &prices[len.saturating_sub(30)..];
    let daily_highs = &highs[len.saturating_sub(30)..];
    let daily_lows = &lows[len.saturating_sub(30)..];
    let daily_trend = analyze_timeframe_trend(daily_data, daily_highs, daily_lows);
    
    // 周线 / 月线：按 5 / 20 个交易日从最新一根往前切块聚合。
    // 窗口要留够：MACD 需要 ≥26 根、KDJ 需要 ≥9 根聚合 K 线，原来只取 12 周 / 6 月，
    // 月线永远不足 9 根恒为「中性」，周线永远不足 26 根 MACD 恒为 0，共振实际只看日线和周线 KDJ。
    let (weekly_data, weekly_highs, weekly_lows) =
        aggregate_bars(prices, highs, lows, WEEK_BARS, WEEKLY_PERIODS);
    let weekly_trend = analyze_timeframe_trend(&weekly_data, &weekly_highs, &weekly_lows);

    let (monthly_data, monthly_highs, monthly_lows) =
        aggregate_bars(prices, highs, lows, MONTH_BARS, MONTHLY_PERIODS);
    let monthly_trend = analyze_timeframe_trend(&monthly_data, &monthly_highs, &monthly_lows);
    
    // 计算共振
    let (resonance_level, resonance_direction) = 
        calculate_resonance(&daily_trend, &weekly_trend, &monthly_trend);
    
    // 信号质量
    let signal_quality = calculate_signal_quality(resonance_level, &daily_trend);
    
    // 买卖信号
    let buy_signal = resonance_level >= 2 && resonance_direction == "看涨";
    let sell_signal = resonance_level >= 2 && resonance_direction == "看跌";
    
    MultiTimeframeSignal {
        date: date.to_string(),
        daily_trend,
        weekly_trend,
        monthly_trend,
        resonance_level,
        resonance_direction,
        signal_quality,
        buy_signal,
        sell_signal,
    }
}

fn analyze_timeframe_trend(prices: &[f64], highs: &[f64], lows: &[f64]) -> String {
    if prices.len() < 9 {
        return "中性".to_string();
    }
    
    // MACD 分析
    let (dif, dea, hist) = if prices.len() >= 26 {
        macd::calculate_macd_full(prices)
    } else {
        (0.0, 0.0, 0.0)
    };
    
    // KDJ 分析
    let (k, d, _j) = kdj::calculate_kdj(highs, lows, prices, 9);
    
    let macd_bullish = dif > dea && hist > 0.0;
    let macd_bearish = dif < dea && hist < 0.0;
    let kdj_bullish = k > d;
    let kdj_bearish = k < d;
    
    if macd_bullish && kdj_bullish {
        "强势看涨".to_string()
    } else if macd_bullish || kdj_bullish {
        "看涨".to_string()
    } else if macd_bearish && kdj_bearish {
        "强势看跌".to_string()
    } else if macd_bearish || kdj_bearish {
        "看跌".to_string()
    } else {
        "中性".to_string()
    }
}

/// 一根周线 / 月线包含的交易日数
const WEEK_BARS: usize = 5;
const MONTH_BARS: usize = 20;
/// 聚合时最多回看的周期数：40 周 ≈ 200 个交易日，36 月 ≈ 720 个交易日
const WEEKLY_PERIODS: usize = 40;
const MONTHLY_PERIODS: usize = 36;
/// 计算多周期信号时建议读取的日线根数（够 36 根月线）
pub const MULTI_TIMEFRAME_HISTORY_BARS: usize = MONTH_BARS * MONTHLY_PERIODS;

/// 把日线按 `step` 根一组、从最新一根往前切块，聚合成 (收盘, 最高, 最低) 三条等长序列，
/// 按时间正序返回。收盘取块内最后一根，最高 / 最低取块内极值；不足一整块的最早残块丢弃。
fn aggregate_bars(
    closes: &[f64],
    highs: &[f64],
    lows: &[f64],
    step: usize,
    periods: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let len = closes.len().min(highs.len()).min(lows.len());
    let closes = &closes[closes.len() - len..];
    let highs = &highs[highs.len() - len..];
    let lows = &lows[lows.len() - len..];

    let blocks = (len / step).min(periods);
    let mut agg_closes = Vec::with_capacity(blocks);
    let mut agg_highs = Vec::with_capacity(blocks);
    let mut agg_lows = Vec::with_capacity(blocks);
    for block in (0..blocks).rev() {
        let end = len - block * step;
        let start = end - step;
        agg_closes.push(closes[end - 1]);
        agg_highs.push(highs[start..end].iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)));
        agg_lows.push(lows[start..end].iter().fold(f64::INFINITY, |a, &b| a.min(b)));
    }
    (agg_closes, agg_highs, agg_lows)
}

fn calculate_resonance(daily: &str, weekly: &str, monthly: &str) -> (i32, String) {
    let is_daily_bullish = daily.contains("涨");
    let is_weekly_bullish = weekly.contains("涨");
    let is_monthly_bullish = monthly.contains("涨");
    
    let is_daily_bearish = daily.contains("跌");
    let is_weekly_bearish = weekly.contains("跌");
    let is_monthly_bearish = monthly.contains("跌");
    
    let bullish_count = [is_daily_bullish, is_weekly_bullish, is_monthly_bullish]
        .iter().filter(|&&b| b).count();
    let bearish_count = [is_daily_bearish, is_weekly_bearish, is_monthly_bearish]
        .iter().filter(|&&b| b).count();
    
    if bullish_count >= 2 {
        (bullish_count as i32, "看涨".to_string())
    } else if bearish_count >= 2 {
        (bearish_count as i32, "看跌".to_string())
    } else {
        (0, "中性".to_string())
    }
}

fn calculate_signal_quality(resonance_level: i32, daily_trend: &str) -> f64 {
    let base: f64 = match resonance_level {
        3 => 90.0,
        2 => 70.0,
        1 => 50.0,
        _ => 30.0,
    };
    
    let boost: f64 = if daily_trend.contains("强势") { 5.0 } else { 0.0 };
    
    (base + boost).min(100.0)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn rising(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let closes: Vec<f64> = (0..n).map(|i| 10.0 + i as f64 * 0.05).collect();
        let highs = closes.iter().map(|c| c + 0.1).collect();
        let lows = closes.iter().map(|c| c - 0.1).collect();
        (closes, highs, lows)
    }

    #[test]
    fn aggregated_bars_close_on_the_last_day_of_each_block() {
        let closes: Vec<f64> = (1..=12).map(|i| i as f64).collect();
        let (c, h, l) = aggregate_bars(&closes, &closes, &closes, 5, 10);
        // 12 根 → 两整块 [3..8) 与 [8..13)，最早的 2 根残块丢弃
        assert_eq!(c, vec![7.0, 12.0]);
        assert_eq!(h, vec![7.0, 12.0]);
        assert_eq!(l, vec![3.0, 8.0]);
    }

    #[test]
    fn monthly_and_weekly_trends_are_evaluated_with_enough_history() {
        let (closes, highs, lows) = rising(MULTI_TIMEFRAME_HISTORY_BARS);
        let signal = get_latest_signal(&closes, &highs, &lows, "2026-12-01").unwrap();
        assert_ne!(signal.monthly_trend, "中性", "月线有 36 根时不应恒为中性");
        assert!(signal.weekly_trend.contains("涨"), "稳步上涨的周线应看涨：{}", signal.weekly_trend);
        assert_eq!(signal.resonance_direction, "看涨");
    }
}
