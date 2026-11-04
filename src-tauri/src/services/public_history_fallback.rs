//! 东方财富传输失败时读取搜狐不复权日线；当日未发布时只补充腾讯已收盘快照。
//! 搜狐历史行情表明确标注成交量为手、成交金额为万元，入库统一为股、元。
use crate::{db::models::HistoricalData, error::AppError, services::market_data::QueryBudget, utils::date::is_trading_day};
use chrono::{Duration, NaiveDate, Timelike, Utc};
use serde_json::{json, Value};

fn invalid(message: impl Into<String>) -> AppError { AppError::InvalidInput(message.into()) }

async fn fetch(url: &str, budget: &QueryBudget) -> Result<String, AppError> {
    budget.reserve()?;
    let response = reqwest::Client::new().get(url).header("User-Agent","Mozilla/5.0").timeout(std::time::Duration::from_secs(30)).send().await?;
    if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS { return Err(AppError::MarketRateLimited(60)); }
    if !response.status().is_success() { return Err(invalid(format!("备用行情返回 HTTP {}",response.status().as_u16()))); }
    let bytes = response.bytes().await?;
    let (text,_,errors) = encoding_rs::GB18030.decode(&bytes);
    if errors { return Err(invalid("备用行情响应编码无效")); }
    Ok(text.to_string())
}

fn archive(provider: &str, url: &str, body: &str) -> Value {
    json!({"provider":provider,"url":url,"body":body,"fetched_at":Utc::now().timestamp()})
}

pub async fn history(symbol: &str, since: Option<NaiveDate>, budget: &QueryBudget) -> Result<Value, AppError> {
    let local = Utc::now()+Duration::hours(8);
    let mut end = local.date_naive();
    if local.hour()<16 { end-=Duration::days(1); }
    while !is_trading_day(end) { end-=Duration::days(1); }
    let start = since.unwrap_or(end-Duration::days(950));
    let url = format!("https://q.stock.sohu.com/hisHq?code=cn_{symbol}&start={}&end={}&stat=0&order=A&period=d",start.format("%Y%m%d"),end.format("%Y%m%d"));
    let raw = fetch(&url,budget).await?;
    let value: Value = serde_json::from_str(&raw).map_err(|e| invalid(format!("备用日线 JSON 无效：{e}")))?;
    let mut bars = parse_sohu(symbol,&value,start,end)?;
    let mut extra = Vec::new();
    let mut name = Value::Null;
    if bars.last().is_none_or(|b| b.date<end) && end==local.date_naive() && local.hour()>=16 {
        let prefix = if symbol.starts_with('6') { "sh" } else { "sz" };
        let url = format!("https://qt.gtimg.cn/q={prefix}{symbol}");
        let raw = fetch(&url,budget).await?;
        let (bar, stock_name) = parse_close(symbol,&raw,end)?;
        bars.push(bar); name=json!(stock_name); extra.push(archive("tencent",&url,&raw));
    }
    Ok(json!({"data":bars,"stock_name":name,"_raw":archive("sohu",&url,&raw),"_extra_raw":extra}))
}

fn number(text: &str) -> Result<f64,AppError> {
    let value: f64 = text.trim_end_matches('%').parse().map_err(|_| invalid("备用行情数值无效"))?;
    if !value.is_finite() { return Err(invalid("备用行情数值非有限数")); }
    Ok(value)
}

fn validate(bar: &HistoricalData) -> Result<(),AppError> {
    if bar.low<=0.0 || bar.low>bar.open.min(bar.close) || bar.high<bar.open.max(bar.close) || bar.volume<0 || bar.amount<0.0 { return Err(invalid("备用行情价格或成交量无效")); }
    Ok(())
}

fn parse_sohu(symbol: &str, value: &Value, start: NaiveDate, end: NaiveDate) -> Result<Vec<HistoricalData>,AppError> {
    let item = value.as_array().and_then(|rows| rows.first()).ok_or_else(||invalid("备用日线未返回股票结果"))?;
    if item["status"]!=0 || item["code"]!=format!("cn_{symbol}") { return Err(invalid("备用日线代码或状态不匹配")); }
    let mut bars = Vec::new();
    for row in item["hq"].as_array().ok_or_else(||invalid("备用日线缺少 hq"))? {
        let fields = row.as_array().ok_or_else(||invalid("备用日线格式无效"))?;
        if fields.len()<10 { return Err(invalid("备用日线字段不足")); }
        let text = |index:usize| fields[index].as_str().ok_or_else(||invalid("备用日线字段类型无效"));
        let date=NaiveDate::parse_from_str(text(0)?,"%Y-%m-%d")?;
        if date<start || date>end || !is_trading_day(date) { continue; }
        let n = |index| number(text(index)?);
        let close=n(2)?; let change=n(3)?; let previous=close-change;
        if previous<=0.0 { return Err(invalid("备用日线前收盘价无效")); }
        let bar=HistoricalData {symbol:symbol.into(),date,open:n(1)?,close,high:n(6)?,low:n(5)?,volume:(n(7)?*100.0).round() as i64,amount:n(8)?*10000.0,amplitude:(n(6)?-n(5)?)/previous*100.0,change_percent:n(4)?,change,turnover_rate:if text(9)?=="-" {0.0} else {n(9)?},volume_ratio:0.0};
        validate(&bar)?; bars.push(bar);
    }
    bars.sort_by_key(|bar| bar.date);
    Ok(bars)
}

fn parse_close(symbol: &str, raw: &str, end: NaiveDate) -> Result<(HistoricalData,String),AppError> {
    let fields: Vec<_>=raw.split('"').nth(1).ok_or_else(||invalid("收盘快照格式无效"))?.split('~').collect();
    let text = |index:usize| fields.get(index).copied().ok_or_else(||invalid("收盘快照字段不足"));
    let timestamp=chrono::NaiveDateTime::parse_from_str(text(30)?,"%Y%m%d%H%M%S").map_err(|_|invalid("收盘快照时间无效"))?;
    if text(2)?!=symbol || timestamp.date()!=end || timestamp.hour()<15 { return Err(invalid("未取得目标交易日已收盘快照")); }
    let n = |index| number(text(index)?);
    // 第35字段同时给出价格/手数/成交金额（元），避免第37字段的万元取整损失。
    let amount=number(text(35)?.split('/').nth(2).ok_or_else(||invalid("收盘快照缺少成交金额"))?)?;
    let bar=HistoricalData {symbol:symbol.into(),date:end,open:n(5)?,close:n(3)?,high:n(33)?,low:n(34)?,volume:(n(6)?*100.0).round() as i64,amount,amplitude:n(43)?,change_percent:n(32)?,change:n(31)?,turnover_rate:n(38)?,volume_ratio:0.0};
    validate(&bar)?;
    if bar.volume==0 || bar.amount==0.0 { return Err(invalid("收盘快照无成交，不能补造日线")); }
    Ok((bar,text(1)?.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sohu_units_dates_and_symbol_are_checked() {
        let end=NaiveDate::from_ymd_opt(2026,11,2).unwrap();
        let value=json!([{"status":0,"code":"cn_600519","hq":[["2026-11-03","1450.00","1480.00","40.90","2.84%","1435.10","1480.00","74121","1082578.05","0.59%"],["2026-11-02","1410.00","1439.10","47.05","3.38%","1395.02","1447.00","82691","1184925.75","0.66%"]]}]);
        let bars=parse_sohu("600519",&value,end,end).unwrap();
        assert_eq!(bars.len(),1); assert_eq!(bars[0].volume,8269100); assert_eq!(bars[0].amount,11849257500.0);
        assert_eq!(bars[0].close,1439.1); assert!(parse_sohu("600000",&value,end,end).is_err());
    }
    #[test]
    fn close_snapshot_must_be_after_close_on_requested_day() {
        let mut fields=vec!["0".to_string();49];
        for (index,value) in [(1,"Example"),(2,"600519"),(3,"1480"),(5,"1450"),(6,"74121"),(30,"20261103150003"),(31,"40.90"),(32,"2.84"),(33,"1480"),(34,"1435.10"),(35,"1480/74121/10825780463"),(38,"0.59"),(43,"3.12")] {fields[index]=value.into();}
        let end=NaiveDate::from_ymd_opt(2026,11,3).unwrap();
        let response=|f:&Vec<String>| format!("v_sh600519=\"{}\";",f.join("~"));
        let (bar,_)=parse_close("600519",&response(&fields),end).unwrap();
        assert_eq!(bar.amount,10825780463.0);assert_eq!(bar.volume,7412100);
        fields[30]="20261103145959".into();assert!(parse_close("600519",&response(&fields),end).is_err());
        fields[30]="20261102150003".into();assert!(parse_close("600519",&response(&fields),end).is_err());
    }
}
