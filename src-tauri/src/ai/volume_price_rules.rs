//! 连续量价结构事实。只用完整、连续、同基准日线，规则状态不表示上涨概率。
use crate::{
    db::models::HistoricalData,
    discipline::facts::detect_basis_change,
    prediction::indicators::atr::calculate_atr,
    utils::{date::{get_next_trading_day, is_trading_day}, math::calculate_ma},
};
use chrono::NaiveDate;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const VERSION: &str = "volume-price-setups-v1";
pub const POLICY: &str = include_str!("../../../resources/strategies/overnight_volume_price.md");
const PIVOT_SIDE: usize = 2;
const STRUCTURE_WINDOW: usize = 60;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RuleState {
    InsufficientData,
    NotMatched,
    Forming,
    Triggered,
    Active,
    Invalidated,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuleSignal {
    pub id: String,
    pub label: String,
    pub state: RuleState,
    pub observed_at: Option<String>,
    pub triggered_at: Option<String>,
    pub facts: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct SetupEvidence {
    pub version: String,
    pub policy_hash: String,
    pub as_of: Option<String>,
    pub input_bars: usize,
    pub warnings: Vec<String>,
    pub signals: Vec<RuleSignal>,
    pub additional: Value,
}

#[derive(Debug, Clone)]
pub struct StructurePoint {
    pub time: String,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

pub fn policy_hash() -> String {
    format!("{:x}", Sha256::digest(POLICY.as_bytes()))
}

fn ratio(a: f64, b: f64) -> Option<f64> {
    (b > 0.0).then(|| a / b).filter(|v| v.is_finite())
}

fn change(a: f64, b: f64) -> Option<f64> {
    ratio(a, b).map(|v| (v - 1.0) * 100.0)
}

fn signal(id: &str, label: &str, state: RuleState, at: Option<&str>, facts: Value) -> RuleSignal {
    RuleSignal { id: id.into(), label: label.into(), state, observed_at: at.map(str::to_owned), triggered_at: None, facts }
}

/// 最近两个已确认低点。右侧确认只使用实际已经出现的样本，不能提前回标信号。
pub fn second_retest(points: &[StructurePoint], basis: &str) -> RuleSignal {
    let at = points.last().map(|p| p.time.as_str());
    let mut result = signal("second_retest", "二次回踩后突破", RuleState::InsufficientData, at,
        json!({"basis":basis,"confirmation_samples":PIVOT_SIDE,"lookback_samples":STRUCTURE_WINDOW}));
    if points.len() < PIVOT_SIDE * 2 + 3 { return result; }
    let start = points.len().saturating_sub(STRUCTURE_WINDOW);
    let visible = &points[start..];
    let mut lows = Vec::new();
    for i in PIVOT_SIDE..visible.len().saturating_sub(PIVOT_SIDE) {
        let price = visible[i].low;
        if visible[i-PIVOT_SIDE..i].iter().all(|p| p.low >= price)
            && visible[i+1..=i+PIVOT_SIDE].iter().all(|p| p.low > price) {
            lows.push(i);
        }
    }
    if lows.len() < 2 {
        result.state = if lows.is_empty() { RuleState::NotMatched } else { RuleState::Forming };
        result.facts["confirmed_low_count"] = json!(lows.len());
        return result;
    }
    let first = lows[lows.len()-2];
    let second = lows[lows.len()-1];
    let peak = (first+1..second).max_by(|a,b| visible[*a].high.total_cmp(&visible[*b].high));
    let Some(peak) = peak else { result.state = RuleState::NotMatched; return result; };
    let confirmed = second + PIVOT_SIDE;
    let floor = visible[first].low;
    let broken_at = (second..visible.len()).find(|i| visible[*i].low + 1e-9 < floor);
    let held = broken_at.is_none();
    let boundary = visible[peak].high;
    let latest = &visible[visible.len()-1];
    let breakout = (confirmed..broken_at.unwrap_or(visible.len())).rev().find(|i| {
        visible[*i].close > boundary + 1e-9 && (*i == confirmed || visible[*i-1].close <= boundary + 1e-9)
    });
    let mean_volume = |from: usize, through: usize| {
        (from <= through).then(|| visible[from..=through].iter().map(|p| p.volume).sum::<f64>() / (through-from+1) as f64)
    };
    let up_volume = mean_volume(first+1, peak);
    let down_volume = mean_volume(peak+1, second);
    result.state = if !held { RuleState::Invalidated }
        else if latest.close > boundary + 1e-9 {
            if breakout == Some(visible.len()-1) { RuleState::Triggered } else { RuleState::Active }
        } else { RuleState::Forming };
    result.triggered_at = breakout.map(|i| visible[i].time.clone());
    result.facts = json!({"basis":basis,"confirmation_samples":PIVOT_SIDE,"lookback_samples":STRUCTURE_WINDOW,
        "first_low":{"at":visible[first].time,"price":floor,"confirmed_at":visible[first+PIVOT_SIDE].time},
        "rebound_high":{"at":visible[peak].time,"price":boundary},
        "second_low":{"at":visible[second].time,"price":visible[second].low,"confirmed_at":visible[confirmed].time},
        "second_low_not_below_first":visible[second].low + 1e-9 >= floor,"support_still_holds":held,
        "support_broken_at":broken_at.map(|i|visible[i].time.clone()),
        "close":latest.close,"above_rebound_high":latest.close>boundary+1e-9,
        "breakout_age_samples":breakout.map(|i|visible.len()-1-i),
        "returned_below_breakout":breakout.is_some()&&latest.close<=boundary,
        "pullback_vs_rise_average_volume":down_volume.zip(up_volume).and_then(|(down,up)|ratio(down,up)),
        "distance_from_second_low_pct":change(latest.close,visible[second].low),
        "distance_from_breakout_pct":change(latest.close,boundary)});
    result
}

fn three_sessions(bars: &[&HistoricalData]) -> RuleSignal {
    let at = bars.last().map(|b| b.date.to_string());
    let mut result = signal("three_session_rise", "三日量价递升", RuleState::InsufficientData, at.as_deref(), json!({}));
    if bars.len() < 3 { return result; }
    let recent = &bars[bars.len()-3..];
    let price_up = recent.windows(2).all(|p| p[1].close > p[0].close);
    let volume_up = recent.windows(2).all(|p| p[1].volume > p[0].volume);
    let steps = bars.windows(2).rev().take_while(|p| p[1].close > p[0].close && p[1].volume > p[0].volume).count();
    let prior = &bars[..bars.len()-3];
    let mean_volume = (prior.len()>=20).then(|| prior[prior.len()-20..].iter().map(|b|b.volume as f64).sum::<f64>()/20.0);
    let atr = if prior.len()>=15 {
        Some(calculate_atr(&prior.iter().map(|b|b.high).collect::<Vec<_>>(),
            &prior.iter().map(|b|b.low).collect::<Vec<_>>(),&prior.iter().map(|b|b.close).collect::<Vec<_>>(),14)).filter(|v|*v>0.0)
    } else { None };
    result.state = if price_up && volume_up {
        if steps == 2 { RuleState::Triggered } else { RuleState::Active }
    } else if recent[2].close > recent[0].close && recent[2].volume > recent[0].volume { RuleState::Forming }
    else { RuleState::NotMatched };
    if price_up && volume_up { result.triggered_at = Some(bars[bars.len()-1-steps.saturating_sub(2)].date.to_string()); }
    result.facts = json!({"sessions":recent.iter().map(|b|json!({"date":b.date,"close":b.close,"volume":b.volume})).collect::<Vec<_>>(),
        "price_monotonic":price_up,"volume_monotonic":volume_up,"consecutive_joint_up_days":steps,
        "signal_age_sessions":(price_up&&volume_up).then_some(steps.saturating_sub(2)),
        "price_steps_pct":recent.windows(2).map(|p|change(p[1].close,p[0].close)).collect::<Vec<_>>(),
        "volume_step_ratios":recent.windows(2).map(|p|ratio(p[1].volume as f64,p[0].volume as f64)).collect::<Vec<_>>(),
        "three_point_price_gain_pct":change(recent[2].close,recent[0].close),
        "prior_20_average_volume":mean_volume,"prior_atr14":atr,
        "price_steps_in_prior_atr":recent.windows(2).map(|p|atr.and_then(|a|ratio(p[1].close-p[0].close,a))).collect::<Vec<_>>(),
        "volume_vs_prior_average":recent.iter().map(|b|mean_volume.and_then(|m|ratio(b.volume as f64,m))).collect::<Vec<_>>(),
        "gentleness_requires_review":true});
    result
}

fn ma_cross(bars: &[&HistoricalData]) -> RuleSignal {
    let at = bars.last().map(|b|b.date.to_string());
    let mut result = signal("ma5_cross_ma10", "MA5上穿MA10", RuleState::InsufficientData, at.as_deref(), json!({}));
    if bars.len()<11 { return result; }
    let closes: Vec<f64> = bars.iter().map(|b|b.close).collect();
    let n=closes.len();
    let ma5=calculate_ma(&closes,5); let ma10=calculate_ma(&closes,10);
    let previous_ma5=calculate_ma(&closes[..n-1],5); let previous_ma10=calculate_ma(&closes[..n-1],10);
    let crossed=previous_ma5<=previous_ma10 && ma5>ma10;
    let below=closes[n-1]<ma5;
    let latest_cross=(10..n).rev().find(|i| calculate_ma(&closes[..*i],5)<=calculate_ma(&closes[..*i],10)
        && calculate_ma(&closes[..=*i],5)>calculate_ma(&closes[..=*i],10));
    result.state=if below {RuleState::Invalidated} else if crossed {RuleState::Triggered}
        else if ma5>ma10 {RuleState::Active} else {RuleState::NotMatched};
    result.triggered_at=latest_cross.map(|i|bars[i].date.to_string());
    result.facts=json!({"ma5":ma5,"ma10":ma10,"previous_ma5":previous_ma5,"previous_ma10":previous_ma10,
        "new_cross_up":crossed,"bullish_alignment":ma5>ma10,"close":closes[n-1],"close_below_ma5":below,
        "new_close_cross_below_ma5":closes[n-2]>=previous_ma5&&below,
        "ma5_change_pct":change(ma5,previous_ma5),"ma10_change_pct":change(ma10,previous_ma10),
        "distance_from_ma5_pct":change(closes[n-1],ma5),"cross_age_sessions":latest_cross.map(|i|n-1-i),
        "exit_scope":"swing_close_confirmed_next_sellable_session"});
    result
}

pub fn analyze(history: &[HistoricalData], as_of: NaiveDate) -> Result<SetupEvidence, String> {
    let visible: Vec<&HistoricalData> = history.iter().filter(|b| b.date<=as_of&&is_trading_day(b.date)).collect();
    if visible.windows(2).any(|p|p[1].date<=p[0].date || p[1].symbol!=p[0].symbol) {
        return Err("量价规则需要同一股票、严格时间正序的真实日线".into());
    }
    if visible.iter().any(|b| ![b.open,b.high,b.low,b.close,b.amount,b.change].iter().all(|v|v.is_finite())
        || b.low<=0.0 || b.low>b.open.min(b.close) || b.high<b.open.max(b.close) || b.volume<0 || b.amount<0.0) {
        return Err("量价规则收到无效日线，不能生成信号".into());
    }
    let mut warnings=Vec::new();
    let mut start=0;
    for (i,b) in visible.iter().enumerate() {
        if b.volume==0 || b.amount==0.0 { start=i+1; }
        else if i>0 && get_next_trading_day(visible[i-1].date)!=b.date { start=i; }
    }
    let copied:Vec<HistoricalData>=visible.iter().map(|b|(*b).clone()).collect();
    if let Some(date)=detect_basis_change(&copied) {
        if let Some(i)=visible.iter().position(|b|b.date.to_string()==date) { start=start.max(i); }
        warnings.push(format!("检测到价格基准变化，仅使用{date}及之后的日线"));
    }
    if start>0 { warnings.push("窗口已经在最近的缺口、无成交或价格基准变化后重新开始".into()); }
    let bars=&visible[start..];
    if bars.last().is_some_and(|b|b.date<as_of) { warnings.push("日线早于所需截点，信号只对应标注日期".into()); }
    let points:Vec<StructurePoint>=bars.iter().map(|b|StructurePoint{time:b.date.to_string(),high:b.high,low:b.low,close:b.close,volume:b.volume as f64}).collect();
    let mut signals=vec![three_sessions(bars),second_retest(&points,"daily_ohlc"),ma_cross(bars)];
    if bars.is_empty() { for s in &mut signals {s.state=RuleState::InsufficientData;} }
    let additional=if let Some(last)=bars.last() {
        let previous=bars.get(bars.len().saturating_sub(2)).filter(|_|bars.len()>=2);
        let prior_high=(bars.len()>20).then(||bars[bars.len()-21..bars.len()-1].iter().map(|b|b.high).fold(f64::NEG_INFINITY,f64::max));
        json!({"price_up_volume_down":previous.map(|p|last.close>p.close&&last.volume<p.volume),
            "price_down_volume_up":previous.map(|p|last.close<p.close&&last.volume>p.volume),
            "close_location":ratio(last.close-last.low,last.high-last.low),
            "prior_20_session_high":prior_high,"above_prior_20_high":prior_high.map(|h|last.close>h),
            "distance_from_prior_20_high_pct":prior_high.and_then(|h|change(last.close,h))})
    } else {json!({})};
    Ok(SetupEvidence{version:VERSION.into(),policy_hash:policy_hash(),as_of:bars.last().map(|b|b.date.to_string()),input_bars:bars.len(),warnings,signals,additional})
}

/// 旧量价打分仅作为启发式参考，不把未校准的confidence或涨幅区间交给AI当作事实。
pub fn legacy_volume_context(signal: &crate::prediction::analysis::volume::VolumePriceSignal) -> Value {
    json!({"kind":"heuristic_reference","signal":signal.signal,"price_trend":signal.price_trend,
        "volume_trend":signal.volume_trend,"volume_ratio":signal.volume_ratio,"key_factors":signal.key_factors})
}
