use super::types::{Candidate, ScreeningRequest};
use crate::{ai::types::Snapshot, db::{repository, models::{HistoricalData, StockInfo}, DbPool}, discipline::facts::detect_basis_change, prediction::model::inference::{analyze, AnalysisOptions}, services::market_data::{canonical_symbol, DataReceipt, Resource}, utils::date::is_trading_day};
use chrono::{DateTime, Duration, NaiveDate, Timelike, Utc};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashSet;

pub fn normalize_request(request: &mut ScreeningRequest) -> Result<(), String> {
    if request.symbols.len() > 100 { return Err("候选池最多 100 只股票".into()); }
    let mut seen = HashSet::new();
    let mut symbols = Vec::new();
    for symbol in &request.symbols {
        let symbol = canonical_symbol(symbol).map_err(|e| e.to_string())?;
        if seen.insert(symbol.clone()) { symbols.push(symbol); }
    }
    if symbols.len() < 10 { return Err("候选池至少需要 10 只不重复的股票".into()); }
    request.symbols = symbols;
    Ok(())
}

pub(super) fn eligible_stock(stock: &StockInfo) -> bool {
    let name = stock.name.to_uppercase();
    // 只接收已知 A 股板块代码，避免股票清单中的基金、指数和 B 股混入。
    let a_share = match stock.exchange.to_ascii_lowercase().as_str() {
        "sh" => ["600", "601", "603", "605"].iter().any(|p| stock.symbol.starts_with(p)),
        "sz" => ["000", "001", "002", "003"].iter().any(|p| stock.symbol.starts_with(p)),
        _ => false,
    };
    a_share && !name.contains("ST") && !name.contains('退') && name != stock.symbol && !name.trim().is_empty()
}

pub async fn stock_pool(pool: &DbPool, source: &str) -> Result<Vec<StockInfo>, String> {
    if !["liquid", "watchlist"].contains(&source) { return Err("未知股票池来源".into()); }
    let universe = super::focus::universe(pool, Utc::now()).await?;
    stock_pool_from(pool, source, universe).await
}

pub(super) async fn stock_pool_from(pool: &DbPool, source: &str, universe: super::focus::Universe) -> Result<Vec<StockInfo>, String> {
    if source == "liquid" { return Ok(universe.stocks); }
    let stocks: Vec<StockInfo> = sqlx::query_as("SELECT s.symbol,s.name,s.exchange FROM stock_info s JOIN watchlist w ON s.symbol=w.symbol ORDER BY w.sort_order,s.symbol")
        .fetch_all(pool).await.map_err(|e| e.to_string())?;
    let stocks = stocks.into_iter().filter(|s| eligible_stock(s) && universe.sources.contains_key(&s.symbol)).collect();
    Ok(super::focus::limit_defensive_pool(stocks, &universe.sources))
}

pub fn completed_session(now: DateTime<Utc>) -> NaiveDate {
    let local = now + Duration::hours(8);
    let mut date = local.date_naive();
    if local.hour() < 16 { date -= Duration::days(1); }
    while !is_trading_day(date) { date -= Duration::days(1); }
    date
}

pub fn prepare_history(stock: &StockInfo, mut bars: Vec<HistoricalData>, as_of: NaiveDate) -> Result<Vec<HistoricalData>, String> {
    if !eligible_stock(stock) { return Err("仅支持沪深主板普通 A 股；排除创业板、科创板、北交所、风险警示/退市股票及无有效名称股票".into()); }
    // 盘中返回的今日 K 线不能混入盘前分析，未来数据也不参与。
    bars.retain(|b| b.date <= as_of && is_trading_day(b.date));
    let last = bars.last().ok_or("没有可用日线")?;
    if last.date != as_of { return Err(format!("日线仅截至 {}，需要 {as_of} 的已完成行情", last.date)); }
    if last.volume <= 0 || last.amount <= 0.0 { return Err("最新日线无成交，可能停牌".into()); }
    if bars.iter().any(|b| ![b.open,b.close,b.high,b.low,b.amount,b.change].iter().all(|n| n.is_finite())
        || b.low <= 0.0 || b.low > b.open.min(b.close) || b.high < b.open.max(b.close) || b.volume < 0 || b.amount < 0.0) {
        return Err("日线存在无效价格或成交数据".into());
    }
    // 不复权数据只使用最近一次基准变更之后的窗口。
    if let Some(change) = detect_basis_change(&bars) {
        bars.retain(|b| b.date.to_string() >= change);
    }
    if bars.len() < 60 { return Err("有效日线不足 60 根（上市时间短或除权后窗口不足）".into()); }
    Ok(bars)
}

pub fn analyze_candidate(stock: StockInfo, bars: Vec<HistoricalData>, receipt: DataReceipt) -> Result<(Candidate, Snapshot), String> {
    let last = bars.last().ok_or("没有日线")?;
    let analysis = analyze(
        &bars.iter().map(|b| b.close).collect::<Vec<_>>(),
        &bars.iter().map(|b| b.high).collect::<Vec<_>>(),
        &bars.iter().map(|b| b.low).collect::<Vec<_>>(),
        &bars.iter().map(|b| b.volume).collect::<Vec<_>>(),
        &bars.iter().map(|b| b.open).collect::<Vec<_>>(),
        AnalysisOptions { turnover_rate:last.turnover_rate, prediction_days:3, stock_code:Some(&stock.symbol) },
    );
    let mut warnings = Vec::new();
    if let Some(warning) = &receipt.warning { warnings.push(format!("行情更新提示：{warning}")); }
    if bars.len() < 120 { warnings.push("有效日线不足 120 根，趋势分析能力受限".into()); }
    let change = |days: usize| (last.close / bars[bars.len() - 1 - days].close - 1.0) * 100.0;
    let indicators = &analysis.tech_indicators;
    let setups = serde_json::to_value(crate::ai::volume_price_rules::analyze(&bars, last.date)?).map_err(|e| e.to_string())?;
    let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&bars).map_err(|e| e.to_string())?));
    let overnight = super::overnight::assess(&bars);
    let candidate = Candidate {
        stock:stock.clone(), as_of:last.date.to_string(), close:last.close,
        change_3d:change(3), change_5d:change(5), change_20d:change(20),
        average_amount_20d:bars[bars.len()-20..].iter().map(|b| b.amount).sum::<f64>() / 20.0,
        technical:json!({"rsi":indicators.rsi,"macd_histogram":indicators.macd_histogram,"atr":indicators.atr,"volume_ratio":indicators.volume_ratio,"trend":analysis.trend_analysis.overall_trend,"factor_score":analysis.multi_factor_score.total_score,"support_resistance":analysis.support_resistance,"volume_price_setups":setups}),
        warnings:warnings.clone(), data_hash:hash.clone(), overnight:Some(overnight.clone()),
    };
    let technical = json!({"indicators":analysis.tech_indicators,"trend":analysis.trend_analysis,"support_resistance":analysis.support_resistance,"volume":crate::ai::volume_price_rules::legacy_volume_context(&analysis.volume_signal),"factors":analysis.multi_factor_score,"patterns":analysis.patterns,"market_regime":analysis.regime_analysis,"overnight":overnight.reference(),"volume_price_setups":setups});
    let snapshot = Snapshot {
        symbol:stock.symbol, as_of:last.date.to_string(), data_hash:hash,
        // 指标使用最多 250 根日线；AI 复核最近 30 根，完整窗口通过 hash 留痕。
        bars:bars[bars.len().saturating_sub(30)..].to_vec(), technical,
        valuation:None, fundamentals:Vec::new(), sources:vec![receipt], warnings,
    };
    Ok((candidate, snapshot))
}

pub async fn supplement(pool: &DbPool, data: &mut Snapshot, receipts: Vec<DataReceipt>) -> Result<(), String> {
    for receipt in receipts {
        if let Some(warning) = &receipt.warning { data.warnings.push(warning.clone()); }
        if !receipt.stale {
            match receipt.resource {
                Resource::Valuation => {
                    data.valuation = repository::get_stock_capital(&data.symbol, pool).await.map_err(|e| e.to_string())?
                        .filter(|v| v.pe != 0.0 || v.pb != 0.0 || v.circulating_market_cap > 0.0)
                        .map(|v| {
                            let known = |n: f64| if n.is_finite() && n != 0.0 { Some(n) } else { None };
                            json!({"pe":known(v.pe),"pb":known(v.pb),"circulating_market_cap":known(v.circulating_market_cap)})
                        });
                }
                Resource::Fundamentals => {
                    data.fundamentals = repository::get_stock_fundamentals(&data.symbol, pool).await.map_err(|e| e.to_string())?;
                    data.fundamentals.retain(|f| f.report_date <= data.as_of);
                    data.fundamentals.sort_by(|a,b| a.report_date.cmp(&b.report_date));
                    if data.fundamentals.len() > 4 { data.fundamentals.drain(..data.fundamentals.len()-4); }
                }
                Resource::History => {}
            }
        }
        data.sources.push(receipt);
    }
    if data.valuation.is_none() { data.warnings.push("未取得新鲜估值，不作为推荐依据".into()); }
    if data.fundamentals.is_empty() { data.warnings.push("未取得财务数据，不作为推荐依据".into()); }
    Ok(())
}
