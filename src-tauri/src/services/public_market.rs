//! 无行情密钥时的公开日线入口。只请求缺口附近的 K 线，不重写已完成历史。
use crate::{db::models::HistoricalData, error::AppError, services::market_data::QueryBudget, utils::date::is_trading_day};
use chrono::{Duration, NaiveDate, Timelike, Utc};
use serde_json::{json, Value};

pub async fn history(symbol: &str, since: Option<NaiveDate>, budget: &QueryBudget) -> Result<Value, AppError> {
    match eastmoney_history(symbol, since, budget).await {
        // 只对连接/传输失败使用独立来源；明确限流及数据校验错误仍原样返回。
        Err(AppError::ApiError(_)) => super::public_history_fallback::history(symbol, since, budget).await,
        result => result,
    }
}

async fn eastmoney_history(symbol: &str, since: Option<NaiveDate>, budget: &QueryBudget) -> Result<Value, AppError> {
    let local=Utc::now()+Duration::hours(8);
    let mut end=local.date_naive();
    if local.hour()<16 { end-=Duration::days(1); }
    while !is_trading_day(end) { end-=Duration::days(1); }
    let count=since.map(|date| ((end-date).num_days()+3).clamp(2,640)).unwrap_or(640);
    let market=if symbol.starts_with('6') { "1" } else { "0" };
    let url=format!("https://push2his.eastmoney.com/api/qt/stock/kline/get?secid={market}.{symbol}&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61&klt=101&fqt=0&end=20500101&lmt={count}");
    budget.reserve()?;
    let response=reqwest::Client::new().get(&url).header("User-Agent","Mozilla/5.0").timeout(std::time::Duration::from_secs(30)).send().await?;
    if response.status()==reqwest::StatusCode::TOO_MANY_REQUESTS { return Err(AppError::MarketRateLimited(60)); }
    if !response.status().is_success() { return Err(AppError::InvalidInput(format!("公开行情接口返回 HTTP {}",response.status().as_u16()))); }
    let raw=response.text().await?;
    let value:Value=serde_json::from_str(&raw).map_err(|e|AppError::DeserializationError(e.to_string()))?;
    let bars=parse(symbol,&value,since,end)?;
    Ok(json!({"data":bars,"stock_name":value["data"]["name"],"_raw":{"provider":"eastmoney","url":url,"body":raw,"fetched_at":Utc::now().timestamp()}}))
}

fn parse(symbol:&str,value:&Value,since:Option<NaiveDate>,end:NaiveDate)->Result<Vec<HistoricalData>,AppError> {
    let lines=value["data"]["klines"].as_array().ok_or_else(||AppError::InvalidInput("公开行情未返回日线".into()))?;
    let mut result=Vec::new();
    for line in lines {
        let row:Vec<_>=line.as_str().ok_or_else(||AppError::InvalidInput("日线格式无效".into()))?.split(',').collect();
        if row.len()!=11 { return Err(AppError::InvalidInput("公开行情日线字段数量变化".into())); }
        let date=NaiveDate::parse_from_str(row[0],"%Y-%m-%d").map_err(|_|AppError::InvalidInput("日线日期无效".into()))?;
        if date>end || since.is_some_and(|start|date<start) { continue; }
        let numbers=row[1..].iter().map(|s|s.parse::<f64>()).collect::<Result<Vec<_>,_>>().map_err(|_|AppError::InvalidInput("日线数值无效".into()))?;
        if numbers.iter().any(|v|!v.is_finite()) || numbers[3]<=0.0 || numbers[2]<numbers[0].max(numbers[1]) || numbers[3]>numbers[0].min(numbers[1]) || numbers[4]<0.0 || numbers[5]<0.0 {
            return Err(AppError::InvalidInput("公开行情存在非法价格或成交数据".into()));
        }
        result.push(HistoricalData {symbol:symbol.into(),date,open:numbers[0],close:numbers[1],high:numbers[2],low:numbers[3],volume:(numbers[4]*100.0).round() as i64,amount:numbers[5],amplitude:numbers[6],change_percent:numbers[7],change:numbers[8],turnover_rate:numbers[9],volume_ratio:0.0});
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_history_preserves_units_and_only_fills_completed_missing_dates() {
        let value=json!({"data":{"klines":["2026-10-28,10,11,12,9,200,220000,30,10,1,2","2026-10-29,11,12,13,10,300,360000,27.27,9.09,1,3","2026-10-30,12,13,14,11,400,520000,25,8.33,1,4"]}});
        let date=NaiveDate::from_ymd_opt(2026,10,29).unwrap();
        let bars=parse("600000",&value,Some(date),date).unwrap();
        assert_eq!(bars.len(),1); assert_eq!(bars[0].date,date); assert_eq!(bars[0].volume,30000); assert_eq!(bars[0].amount,360000.0);
    }
}
