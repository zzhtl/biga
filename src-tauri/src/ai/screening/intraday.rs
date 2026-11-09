//! 使用完整分时路径构建量价证据；只截取决策时点前已完成的分钟，不补造报价。
use crate::{
    db::DbPool,
    services::market_data::QueryBudget,
    utils::date::{get_next_trading_day, is_trading_day},
};
use chrono::{DateTime, NaiveDate, Timelike, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const RULES: &str = "量价为判断主线。比较昨日开盘至收盘、今日开盘至最新已完成分钟的完整路径，关注价升量增、价格相对成交均价、回调缩量、放量滞涨/下跌、冲高回落、午后与尾盘持续性，并结合指数和当前主题池广度。同刻量比只比较相邻交易日相同时间，不能把半日量与前日全天量直接相比。指标和形态只提供正反证据，不设置机械准入阈值；量价齐升不是经过校准的上涨概率，也不保证隔夜获利。";

const BENCHMARKS: [&str; 2] = ["sh000001", "sz399001"];

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Point {
    time: String,
    price: f64,
    volume: f64,
    amount: f64,
}

#[derive(Deserialize)]
struct Day {
    date: String,
    data: Vec<String>,
}

pub struct Context {
    pub stocks: BTreeMap<String, Value>,
    pub market: Value,
    pub errors: BTreeMap<String, String>,
}

fn minute(time: &str) -> Result<u32, String> {
    if time.len() != 4 || !time.bytes().all(|b| b.is_ascii_digit()) {
        return Err("分时时间格式无效".into());
    }
    let hour: u32 = time[..2].parse().map_err(|_| "分时小时无效")?;
    let min: u32 = time[2..].parse().map_err(|_| "分时分钟无效")?;
    if hour > 23 || min > 59 {
        return Err("分时时间超出范围".into());
    }
    Ok(hour * 60 + min)
}

fn session_minute(clock: u32) -> bool {
    (570..=690).contains(&clock) || (780..=900).contains(&clock)
}
fn trading_minute(clock: u32) -> u32 {
    if clock <= 690 {
        clock.saturating_sub(570)
    } else {
        clock.saturating_sub(780) + 120
    }
}
fn ratio(a: f64, b: f64) -> Option<f64> {
    (b > 0.0).then(|| a / b).filter(|v| v.is_finite())
}
fn change(a: f64, b: f64) -> Option<f64> {
    ratio(a, b).map(|v| (v - 1.0) * 100.0)
}

fn points(day: &Day, cutoff: u32) -> Result<Vec<Point>, String> {
    let mut result: Vec<Point> = Vec::new();
    for row in &day.data {
        let fields: Vec<_> = row.split_whitespace().collect();
        if fields.len() != 4 {
            return Err("分时字段数量变化，缺少价格/累计量/累计额".into());
        }
        let clock = minute(fields[0])?;
        // 15:00后的盘后记录不是连续竞价分时，不能混入收盘前决策。
        if !session_minute(clock) || clock > cutoff {
            continue;
        }
        let numbers = fields[1..]
            .iter()
            .map(|s| s.parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "分时数值无效")?;
        if numbers.iter().any(|v| !v.is_finite() || *v < 0.0) || numbers[0] <= 0.0 {
            return Err("分时价格或成交数据无效".into());
        }
        let point = Point {
            time: fields[0].into(),
            price: numbers[0],
            volume: numbers[1],
            amount: numbers[2],
        };
        if let Some(last) = result.last() {
            if point.time <= last.time || point.volume < last.volume || point.amount < last.amount {
                return Err("分时顺序或累计成交数据不一致".into());
            }
        }
        result.push(point);
    }
    if result.first().is_none_or(|p| p.time != "0930")
        || result
            .last()
            .is_none_or(|p| p.volume <= 0.0 || p.amount <= 0.0)
    {
        return Err("缺少开盘分时或有效成交，不能生成完整量价判断".into());
    }
    Ok(result)
}

fn phase(data: &[Point], previous: &[Point], start: usize) -> Value {
    let Some(first) = data.get(start) else {
        return Value::Null;
    };
    let Some(last) = data.last() else {
        return Value::Null;
    };
    let volume = last.volume - first.volume;
    let same = previous
        .iter()
        .find(|p| p.time == first.time)
        .zip(previous.iter().find(|p| p.time == last.time));
    json!({"from":first.time,"through":last.time,"change_pct":change(last.price,first.price),"volume_lots":volume,
        "amount":last.amount-first.amount,"same_interval_volume_ratio":same.and_then(|(a,b)|ratio(volume,b.volume-a.volume))})
}

fn summary(
    date: NaiveDate,
    data: &[Point],
    previous: &[Point],
    index: bool,
) -> Result<Value, String> {
    summary_with_bars(date, data, previous, index, None)
}

fn summary_with_bars(
    date: NaiveDate,
    data: &[Point],
    previous: &[Point],
    index: bool,
    bar_layout: Option<(u32, f64)>,
) -> Result<Value, String> {
    let first = data.first().ok_or("缺少开盘分时")?;
    let last = data.last().ok_or("缺少结束分时")?;
    let open = bar_layout.map_or(first.price, |(_, open)| open);
    let high = data
        .iter()
        .max_by(|a, b| a.price.total_cmp(&b.price))
        .ok_or("缺少高点")?;
    let low = data
        .iter()
        .min_by(|a, b| a.price.total_cmp(&b.price))
        .ok_or("缺少低点")?;
    let previous_close = previous
        .last()
        .filter(|p| p.time == "1500")
        .map(|p| p.price);
    let same = previous.iter().find(|p| p.time == last.time);
    let vwap = if index {
        None
    } else {
        ratio(last.amount, last.volume * 100.0)
    };
    let mut above = 0usize;
    let mut usable = 0usize;
    if !index {
        for p in data {
            if let Some(avg) = ratio(p.amount, p.volume * 100.0) {
                usable += 1;
                if p.price >= avg {
                    above += 1;
                }
            }
        }
    }
    let clocks = [
        "0930", "1000", "1030", "1100", "1130", "1330", "1400", "1430", "1450", "1500",
    ];
    let checkpoints = data.iter().filter(|p|clocks.contains(&p.time.as_str()) || p.time==last.time).map(|p| {
        let old = previous.iter().find(|old|old.time==p.time);
        json!({"time":p.time,"price":p.price,"same_time_volume_ratio":old.and_then(|old|ratio(p.volume,old.volume)),
            "vwap":if index {None} else {ratio(p.amount,p.volume*100.0)}})
    }).collect::<Vec<_>>();
    let afternoon = data
        .iter()
        .position(|p| p.time == "1300")
        .or_else(|| bar_layout.and_then(|_| {
            data.iter().any(|p| p.time.as_str() > "1300")
                .then(|| data.iter().rposition(|p| p.time.as_str() <= "1130")).flatten()
        }))
        .map(|i| phase(data, previous, i))
        .unwrap_or(Value::Null);
    let clock = trading_minute(minute(&last.time)?);
    let trailing = data
        .iter()
        .position(|p| minute(&p.time).is_ok_and(|t| trading_minute(t) >= clock.saturating_sub(30)))
        .unwrap_or(0);
    let end_clock = minute(&last.time)?;
    let expected_points = if let Some((interval, _)) = bar_layout {
        trading_minute(end_clock) / interval
    } else if end_clock <= 690 {
        end_clock - 570 + 1
    } else {
        121 + end_clock - 780 + 1
    };
    let missing_minutes = (expected_points as usize).saturating_sub(data.len());
    let second_retest = if !index && missing_minutes == 0 {
        let structure: Vec<crate::ai::volume_price_rules::StructurePoint> = data.iter().enumerate().map(|(i,p)| {
            crate::ai::volume_price_rules::StructurePoint { time:format!("{date} {}:{}",&p.time[..2],&p.time[2..]),
                high:p.price,low:p.price,close:p.price,volume:p.volume-data.get(i.wrapping_sub(1)).map_or(0.0,|old|old.volume) }
        }).collect();
        Some(crate::ai::volume_price_rules::second_retest(&structure,"intraday_close_samples"))
    } else { None };
    Ok(
        json!({"date":date,"through":last.time,"complete":last.time=="1500"&&missing_minutes==0,"points":data.len(),"missing_minutes":missing_minutes,"open":open,"last":last.price,
        "previous_close":previous_close,"change_pct":previous_close.and_then(|p|change(last.price,p)),"from_open_pct":change(last.price,open),
        "high":high.price,"high_at":high.time,"low":low.price,"low_at":low.time,"from_high_pct":change(last.price,high.price),
        "range_position":ratio(last.price-low.price,high.price-low.price),"volume_lots":last.volume,"amount":last.amount,
        "same_time_volume_ratio":same.and_then(|p|ratio(last.volume,p.volume)),"same_time_amount_ratio":same.and_then(|p|ratio(last.amount,p.amount)),
        "vwap":vwap,"above_vwap_pct":vwap.and_then(|v|change(last.price,v)),"minutes_above_vwap_fraction":ratio(above as f64,usable as f64),
        "afternoon":afternoon,"last_30_minutes":phase(data,previous,trailing),"checkpoints":checkpoints,"second_retest":second_retest}),
    )
}

#[derive(Deserialize)]
struct HistoricalMinuteBar {
    day: String,
    open: String,
    high: String,
    low: String,
    close: String,
    volume: String,
    amount: String,
}

/// 历史分钟K线：量按股、额按元输入，保留真实周期，不补造09:30或缺失分钟。
/// 与实时分时复用量价计算；只接受决策时刻之前已经结束的K线。
pub fn analyze_bars(code: &str, raw: &str, interval: u32, now: DateTime<Utc>) -> Result<Value, String> {
    if ![1, 5, 15, 30, 60].contains(&interval) {
        return Err("历史分钟周期不受支持".into());
    }
    let bars: Vec<HistoricalMinuteBar> = serde_json::from_str(raw).map_err(|e| format!("历史分钟格式无效：{e}"))?;
    let local = now + chrono::Duration::hours(8);
    let today = local.date_naive();
    let clock = local.hour() * 60 + local.minute();
    let cutoff = if clock > 690 && clock <= 780 { 690 } else if clock > 900 { 900 } else { clock.saturating_sub(1) };
    let mut sessions: BTreeMap<NaiveDate, (f64, Vec<Point>)> = BTreeMap::new();
    for bar in bars {
        let at = chrono::NaiveDateTime::parse_from_str(&bar.day, "%Y-%m-%d %H:%M:%S")
            .map_err(|_| "历史分钟时间无效")?;
        let date = at.date();
        let minute = at.hour() * 60 + at.minute();
        if date > today || !is_trading_day(date) || date == today && minute > cutoff { continue; }
        if !((570 < minute && minute <= 690) || (780 < minute && minute <= 900))
            || !trading_minute(minute).is_multiple_of(interval) || at.second() != 0 {
            return Err("历史分钟不在已声明的交易周期边界上".into());
        }
        let fields = [&bar.open, &bar.high, &bar.low, &bar.close, &bar.volume, &bar.amount];
        let values: Vec<f64> = fields.iter().map(|s| s.parse::<f64>()).collect::<Result<_, _>>()
            .map_err(|_| "历史分钟数值无效")?;
        if values.iter().any(|v| !v.is_finite()) || values[2] <= 0.0
            || values[2] > values[0].min(values[3]) || values[1] < values[0].max(values[3])
            || values[4] < 0.0 || values[5] < 0.0 {
            return Err("历史分钟价格或成交数据不满足约束".into());
        }
        let session = sessions.entry(date).or_insert_with(|| (values[0], Vec::new()));
        let points = &mut session.1;
        let time = at.format("%H%M").to_string();
        if points.last().is_some_and(|p| p.time >= time) {
            return Err("历史分钟重复或顺序错误".into());
        }
        let (volume, amount) = points.last().map_or((0.0, 0.0), |p| (p.volume, p.amount));
        points.push(Point { time, price:values[3], volume:volume + values[4] / 100.0, amount:amount + values[5] });
    }
    let (&previous_date, (previous_open, previous)) = sessions.range(..today).next_back().ok_or("缺少前一交易日历史分钟")?;
    if get_next_trading_day(previous_date) != today { return Err("历史分钟前一交易日不连续".into()); }
    let (current_open, current) = sessions.get(&today).ok_or("缺少当日已完成分钟")?;
    let first_clock = format!("{:02}{:02}", (570 + interval) / 60, (570 + interval) % 60);
    if [previous, current].iter().any(|rows| rows.first().is_none_or(|p| p.time != first_clock)) {
        return Err("缺少交易日第一根完整分钟K线".into());
    }
    let index = BENCHMARKS.contains(&code);
    let mut prior = summary_with_bars(previous_date, previous, &[], index, Some((interval, *previous_open)))?;
    let mut latest = summary_with_bars(today, current, previous, index, Some((interval, *current_open)))?;
    if prior["complete"] != true || latest["missing_minutes"] != 0 {
        return Err("历史分钟存在缺口，不能把缺失K线补成真实成交".into());
    }
    let last = minute(&current.last().ok_or("没有有效分钟")?.time)?;
    if cutoff.saturating_sub(last) >= interval { return Err("历史分钟未覆盖决策截止时点".into()); }
    for value in [&mut prior, &mut latest] {
        if let Some(object) = value.as_object_mut() {
            if let Some(fraction) = object.remove("minutes_above_vwap_fraction") { object.insert("bars_above_vwap_fraction".into(), fraction); }
            if let Some(missing) = object.remove("missing_minutes") { object.insert("missing_bars".into(), missing); }
            object.insert("interval_minutes".into(), json!(interval));
        }
    }
    Ok(json!({"reference_only":true,"source_format":"historical_minute_bars","interval_minutes":interval,
        "previous":prior,"current":latest,
        "limitation":"历史分钟K线按真实周期计算，成交量由股换算为手、成交额为元；无缺失补值。高低点和回撤基于K线收盘采样价，样本比例不代表每分钟状态。午后以11:30已知价格及累计量额为基点，不补造13:00报价。指数不计算股票VWAP。"}))
}

/// 历史复核与实时选股共用同一计算入口；忽略响应中决策日之后的分时和实时快照。
pub fn analyze(code: &str, raw: &str, now: DateTime<Utc>) -> Result<Value, String> {
    let response: Value = serde_json::from_str(raw).map_err(|e| format!("分时响应无效：{e}"))?;
    if response["code"] != 0 {
        return Err("分时接口返回失败".into());
    }
    let days: Vec<Day> = serde_json::from_value(response["data"][code]["data"].clone())
        .map_err(|e| format!("分时证券或日序列缺失：{e}"))?;
    let local = now + chrono::Duration::hours(8);
    let today = local.date_naive();
    let clock = local.hour() * 60 + local.minute();
    let mut historical = BTreeMap::new();
    let mut current = None;
    let cutoff = if clock > 690 && clock <= 780 {
        690
    } else if clock > 900 {
        900
    } else {
        clock.saturating_sub(1)
    };
    for day in days {
        let date = NaiveDate::parse_from_str(&day.date, "%Y%m%d").map_err(|_| "分时日期无效")?;
        if date > today || !is_trading_day(date) {
            continue;
        }
        if date == today {
            if cutoff >= 570 {
                current = Some(points(&day, cutoff)?);
            }
        } else {
            if historical.insert(date, day).is_some() {
                return Err("分时日期重复".into());
            }
        }
    }
    let (&previous_date, previous_day) = historical
        .last_key_value()
        .ok_or("缺少前一交易日完整分时")?;
    let previous = points(previous_day, 900)?;
    if previous.last().is_none_or(|p| p.time != "1500") {
        return Err(format!("{previous_date} 缺少完整收盘分时"));
    }
    let mut expected = today - chrono::Duration::days(1);
    while !is_trading_day(expected) {
        expected -= chrono::Duration::days(1);
    }
    if previous_date != expected {
        return Err("前一交易日分时过期".into());
    }
    let prior = historical
        .range(..previous_date)
        .next_back()
        .filter(|(date, _)| get_next_trading_day(**date) == previous_date)
        .and_then(|(_, day)| points(day, 900).ok())
        .filter(|p| p.last().is_some_and(|p| p.time == "1500"))
        .unwrap_or_default();
    let index = BENCHMARKS.contains(&code);
    let previous_summary = summary(previous_date, &previous, &prior, index)?;
    let mut current_summary = if is_trading_day(today) && clock > 570 {
        let data = current.ok_or("缺少当日开盘至决策时点的分时")?;
        let last = minute(&data.last().ok_or("当日分时为空")?.time)?;
        if cutoff.saturating_sub(last) > 2 {
            return Err(format!(
                "当日分时仅到 {}，未覆盖决策时点",
                data.last().map(|p| p.time.as_str()).unwrap_or_default()
            ));
        }
        summary(today, &data, &previous, index)?
    } else {
        Value::Null
    };
    // 今日报价中的前收盘价在开盘前已知；只用它核实基准，不读取当前价或未来快照价格。
    let quote = &response["data"][code]["qt"][code];
    let quote_date = quote[30].as_str().and_then(|s| s.get(..8));
    let reference_close = quote[4]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let basis_changed = quote_date == Some(today.format("%Y%m%d").to_string().as_str())
        && reference_close
            .zip(previous.last())
            .is_some_and(|(price, last)| (price / last.price - 1.0).abs() > 0.005);
    if basis_changed && !current_summary.is_null() {
        for key in [
            "change_pct",
            "same_time_volume_ratio",
            "same_time_amount_ratio",
        ] {
            current_summary[key] = Value::Null;
        }
        current_summary["basis_warning"]=json!("今日前收盘基准与昨日分时收盘不一致，暂停跨日涨幅/量比比较；核实除权、公司行动或数据口径后再解释，不作量价齐升信号");
        if let Some(checkpoints) = current_summary["checkpoints"].as_array_mut() {
            for point in checkpoints {
                point["same_time_volume_ratio"] = Value::Null;
            }
        }
        for phase in ["afternoon", "last_30_minutes"] {
            if !current_summary[phase].is_null() {
                current_summary[phase]["same_interval_volume_ratio"] = Value::Null;
            }
        }
    }
    Ok(
        json!({"reference_only":true,"previous":previous_summary,"current":current_summary,
        "limitation":"仅使用已完成分钟；量比按相邻交易日同一时刻计算，只有单日前日基线，不是未来胜率。分时不复权，除权/拆股等基准变化须单独核实。高低点和回撤基于分钟采样价，可能未覆盖分钟内极值；分钟价格与累计量额不等于逐笔成交或盘口。指数不计算股票成交均价。"}),
    )
}

async fn fetch(
    pool: &DbPool,
    client: &reqwest::Client,
    code: &str,
    now: DateTime<Utc>,
    budget: &QueryBudget,
) -> Result<Value, String> {
    budget.reserve().map_err(|e| e.to_string())?;
    let url = format!("https://web.ifzq.gtimg.cn/appstock/app/day/query?code={code}");
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("分时获取失败：{e}"))?;
    if !response.status().is_success() {
        return Err(format!("分时接口返回 HTTP {}", response.status()));
    }
    let raw = response.text().await.map_err(|e| e.to_string())?;
    if raw.len() > 2 * 1024 * 1024 {
        return Err("分时响应过大".into());
    }
    let mut evidence = analyze(code, &raw, now)?;
    let hash = format!("{:x}", Sha256::digest(raw.as_bytes()));
    sqlx::query("INSERT OR IGNORE INTO market_raw_responses(id,provider,resource,symbol,url,raw_json,fetched_at) VALUES(?,'tencent','intraday_volume_price',?,?,?,?)")
        .bind(&hash).bind(code).bind(&url).bind(raw).bind(Utc::now().timestamp()).execute(pool).await.map_err(|e|e.to_string())?;
    evidence["source"] = json!({"url":url,"sha256":hash,"fetched_at":Utc::now().to_rfc3339()});
    Ok(evidence)
}

pub(super) fn breadth(stocks: &BTreeMap<String, Value>, session: &str) -> Value {
    let rows = stocks
        .values()
        .filter_map(|v| v[session].as_object())
        .collect::<Vec<_>>();
    let value =
        |row: &&serde_json::Map<String, Value>, field: &str| row.get(field).and_then(Value::as_f64);
    json!({"scope":"当前候选池，非全市场或历史成分回测","covered":rows.len(),
        "advancing":rows.iter().filter(|r|value(r,"change_pct").is_some_and(|v|v>0.0)).count(),
        "declining":rows.iter().filter(|r|value(r,"change_pct").is_some_and(|v|v<0.0)).count(),
        "price_up_volume_up":rows.iter().filter(|r|value(r,"from_open_pct").is_some_and(|v|v>0.0)&&value(r,"same_time_volume_ratio").is_some_and(|v|v>1.0)).count(),
        "above_vwap":rows.iter().filter(|r|value(r,"above_vwap_pct").is_some_and(|v|v>0.0)).count()})
}

pub async fn collect(
    pool: &DbPool,
    symbols: &[String],
    now: DateTime<Utc>,
    budget: &QueryBudget,
) -> Result<Context, String> {
    let client = reqwest::Client::builder()
        .user_agent("Mozilla/5.0")
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| e.to_string())?;
    let mut codes = symbols
        .iter()
        .map(|s| format!("{}{}", if s.starts_with('6') { "sh" } else { "sz" }, s))
        .collect::<Vec<_>>();
    codes.extend(BENCHMARKS.iter().map(|s| s.to_string()));
    let mut all = BTreeMap::new();
    let mut errors = BTreeMap::new();
    for chunk in codes.chunks(4) {
        let client = &client;
        let one = |index: usize| async move {
            match chunk.get(index) {
                Some(code) => Some((code.clone(), fetch(pool, client, code, now, budget).await)),
                None => None,
            }
        };
        let (a, b, c, d) = tokio::join!(one(0), one(1), one(2), one(3));
        for (code, result) in [a, b, c, d].into_iter().flatten() {
            match result {
                Ok(value) => {
                    all.insert(code, value);
                }
                Err(error) => {
                    errors.insert(code, error);
                }
            }
        }
    }
    let mut benchmarks = Vec::new();
    for (code, name) in [("sh000001", "上证指数"), ("sz399001", "深证成指")] {
        let evidence = all.remove(code).ok_or_else(|| {
            format!(
                "缺少{name}量价环境：{}",
                errors.get(code).map(String::as_str).unwrap_or("未取得")
            )
        })?;
        benchmarks.push(json!({"symbol":code,"name":name,"evidence":evidence}));
    }
    let stocks = all
        .into_iter()
        .map(|(code, value)| (code[2..].to_string(), value))
        .collect::<BTreeMap<_, _>>();
    let errors = errors
        .into_iter()
        .map(|(code, error)| (code[2..].to_string(), error))
        .collect();
    let market = json!({"benchmarks":benchmarks,"previous_breadth":breadth(&stocks,"previous"),"current_breadth":breadth(&stocks,"current"),"rules":RULES});
    Ok(Context {
        stocks,
        market,
        errors,
    })
}

/// 去掉抓取时间与原文指纹等可变元数据，缓存按实际量价内容失效。
pub fn for_ai(value: &Value, detailed: bool) -> Value {
    match value {
        Value::Object(object) => Value::Object(
            object
                .iter()
                .filter(|(k, _)| {
                    k.as_str() != "source" && (detailed || k.as_str() != "checkpoints")
                })
                .map(|(k, v)| (k.clone(), for_ai(v, detailed)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|v| for_ai(v, detailed)).collect()),
        _ => value.clone(),
    }
}
