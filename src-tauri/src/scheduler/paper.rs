//! BigA 内置的尾买早卖纸面模拟任务。
//!
//! 这条路径不启动 Python 或外部脚本：选股调用应用内的 Rust AI 服务，
//! 行情由 Rust 请求，账本和执行快照存入应用数据库。AI 任务本身异步运行，
//! 仅在待处理的选股、买入、卖出和截止结算阶段推进账本。

use super::{execute::Outcome, types::Task};
use crate::{ai::{screening::{self, types::ScreeningRequest}, service::{self, AiState}}, db::DbPool, utils::date::{get_next_trading_day, is_trading_day}};
use chrono::{DateTime, Duration, FixedOffset, NaiveDate, Timelike, Utc};
use encoding_rs::GB18030;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{future::Future, pin::Pin, sync::Arc};
use tauri::AppHandle;
use tokio::sync::watch;

const CAPITAL: f64 = 50_000.0;
const DEFAULT_DAYS: usize = 10;

#[derive(Clone, Copy)]
pub(super) enum Action { Prepare, Buy, Sell, Settle }

impl Action {
    fn key(self) -> &'static str {
        match self { Self::Prepare => "prepare", Self::Buy => "buy", Self::Sell => "sell", Self::Settle => "settle" }
    }

    pub(super) fn slot(self, now: DateTime<Utc>) -> String {
        let local = local_now(now);
        // 选股每天最多一次，交易重试按分钟去重，手动执行也复用相同 slot。
        if matches!(self, Self::Prepare) { format!("{}:prepare", local.date_naive()) }
        else { format!("{}:{}", local.format("%Y-%m-%dT%H:%M"), self.key()) }
    }
}

fn zone() -> FixedOffset { FixedOffset::east_opt(8 * 3600).expect("北京时间固定为 UTC+8") }
fn local_now(now: DateTime<Utc>) -> DateTime<FixedOffset> { now.with_timezone(&zone()) }

fn text(value: &Value, key: &str) -> Result<String, String> {
    value[key].as_str().map(str::to_string).ok_or_else(|| format!("内置模拟计划缺少 {key}"))
}

fn dates(task: &Task, now: DateTime<FixedOffset>) -> Result<Vec<String>, String> {
    let start = task.start_date.as_deref().and_then(|v| NaiveDate::parse_from_str(v, "%Y-%m-%d").ok())
        .unwrap_or_else(|| now.date_naive());
    let end = task.end_date.as_deref().and_then(|v| NaiveDate::parse_from_str(v, "%Y-%m-%d").ok());
    let mut out = Vec::new();
    let mut date = start;
    while out.len() < DEFAULT_DAYS && end.is_none_or(|last| date <= last) {
        if is_trading_day(date) { out.push(date.to_string()); }
        date += Duration::days(1);
    }
    if out.len() != DEFAULT_DAYS { return Err("内置模拟任务需要完整的 10 个买入观察日".into()); }
    Ok(out)
}

async fn state(pool: &DbPool, task: &Task, now: DateTime<FixedOffset>) -> Result<Value, String> {
    if let Some(book) = load_state(pool, &task.id).await? { return Ok(book); }
    let value = initial_state(task, now)?;
    save_state(pool, &task.id, &value).await?;
    Ok(value)
}

async fn load_state(pool: &DbPool, task_id: &str) -> Result<Option<Value>, String> {
    let existing: Option<String> = sqlx::query_scalar("SELECT state_json FROM native_paper_state WHERE task_id=?")
        .bind(task_id).fetch_optional(pool).await.map_err(|e| e.to_string())?;
    if let Some(value) = existing {
        let book: Value = serde_json::from_str(&value).map_err(|e| format!("内置模拟账本损坏：{e}"))?;
        if book["version"] != "paper-mainboard-native-v2-before0945" { return Err("旧模拟账本需保留归档，请使用新任务开始 09:45 前退出实验".into()); }
        return Ok(Some(book));
    }
    Ok(None)
}

fn initial_state(task: &Task, now: DateTime<FixedOffset>) -> Result<Value, String> {
    let buy_dates = dates(task, now)?;
    let last = NaiveDate::parse_from_str(buy_dates.last().ok_or("缺少买入日期")?, "%Y-%m-%d").map_err(|e| e.to_string())?;
    let value = json!({
        "version": "paper-mainboard-native-v2-before0945", "timezone": "Asia/Shanghai", "paper_only": true,
        "capital": CAPITAL, "allocation": CAPITAL, "buy_dates": buy_dates,
        "initial_buy_dates": buy_dates, "required_valid_days": DEFAULT_DAYS,
        "prepare_time": "14:15", "buy_window": "14:50–14:57", "sell_window": "09:30–09:45（不含09:45）",
        "fees": {"commission_rate":0.0003,"minimum_commission":5,"transfer_rate":0.00001,"sell_stamp_rate":0.0005,"slippage_each_side":0.001},
        "final_exit_date": get_next_trading_day(last).to_string(), "cash": CAPITAL, "position": Value::Null,
        "days": {}, "trades": [], "errors": [], "status": "scheduled", "screening_job_id": Value::Null,
        "monthly_drawdown_limit": 0.1, "month": now.format("%Y-%m").to_string(), "month_peak": CAPITAL,
    });
    Ok(value)
}

pub async fn initialize(pool: &DbPool, task: &Task) -> Result<(), String> {
    state(pool, task, local_now(Utc::now())).await.map(|_| ())
}

/// 每个观察日一行，持仓与卖出结果由同一账本关联，查询不产生行情或 AI 请求。
pub async fn history(pool: &DbPool, task_id: Option<&str>) -> Result<Vec<super::types::PaperRecord>, String> {
    let rows: Vec<(String, String, Option<String>)> = sqlx::query_as("SELECT p.task_id,p.state_json,t.definition FROM native_paper_state p LEFT JOIN scheduled_tasks t ON t.id=p.task_id WHERE (? IS NULL OR p.task_id=?)")
        .bind(task_id).bind(task_id).fetch_all(pool).await.map_err(|e| e.to_string())?;
    let mut records = Vec::new();
    for (id, raw, definition) in rows {
        let book: Value = serde_json::from_str(&raw).map_err(|e| format!("模拟账本损坏：{e}"))?;
        let task_name = definition.as_deref().and_then(|raw| serde_json::from_str::<Task>(raw).ok()).map(|task| task.name).unwrap_or_else(|| "已删除任务".into());
        let days = book["days"].as_object().ok_or("模拟账本 days 损坏")?;
        for (date, day) in days {
            let trade = book["trades"].as_array().and_then(|trades| trades.iter().find(|trade| trade["entry_date"].as_str() == Some(date)));
            let position = trade.unwrap_or(&day["position"]);
            let outlay = position["outlay"].as_f64().or_else(|| Some(position["entry_price"].as_f64()? * position["quantity"].as_f64()? + position["buy_costs"].as_f64()?));
            let string = |value: &Value| value.as_str().map(str::to_string);
            let mut status = day["status"].as_str().unwrap_or("selecting").to_string();
            if status == "bought" && day["valid"] == false { status = "exit_overdue".into(); }
            if day["status"].is_null() {
                if let Some(job_id) = day["screening_job_id"].as_str() {
                    let job_status: Option<String> = sqlx::query_scalar("SELECT status FROM ai_prediction_jobs WHERE id=?").bind(job_id).fetch_optional(pool).await.map_err(|e| e.to_string())?;
                    status = match job_status.as_deref() { Some("completed") => "ready", Some("failed" | "cancelled" | "interrupted") => "invalid", _ => "selecting" }.into();
                }
            }
            records.push(super::types::PaperRecord {
                task_id: id.clone(), task_name: task_name.clone(), date: date.clone(), status,
                reason: string(&day["reason"]), screening_job_id: string(&day["screening_job_id"]),
                symbol: string(&position["symbol"]), name: string(&position["name"]).or_else(|| string(&position["entry_quote"]["name"])),
                quantity: position["quantity"].as_f64(), entry_at: string(&position["entry_quote"]["received_at"]), entry_price: position["entry_price"].as_f64(),
                planned_exit: string(&position["planned_exit"]).or_else(|| date.parse::<NaiveDate>().ok().filter(|_| !position.is_null()).map(|date| get_next_trading_day(date).to_string())),
                exit_at: string(&position["exit_quote"]["received_at"]), exit_price: position["exit_price"].as_f64(),
                buy_costs: position["buy_costs"].as_f64(), sell_costs: position["sell_costs"].as_f64(), net_pnl: position["net_pnl"].as_f64(),
                net_return: position["net_return"].as_f64().or_else(|| Some(position["net_pnl"].as_f64()? / outlay.filter(|value| *value > 0.0)?)),
            });
        }
    }
    records.sort_by(|a, b| b.date.cmp(&a.date).then(a.task_id.cmp(&b.task_id)));
    records.truncate(100);
    Ok(records)
}

fn retry_due(book: &Value, date: &str, action: Action, now: DateTime<FixedOffset>, limit: u64) -> bool {
    let attempt = &book["attempts"][date][action.key()];
    attempt["count"].as_u64().unwrap_or(0) < limit
        && attempt["at"].as_str().and_then(|at| DateTime::parse_from_rfc3339(at).ok())
            .is_none_or(|at| (now - at).num_seconds() >= 120)
}

fn action_for(book: &Value, task: &Task, now: DateTime<FixedOffset>) -> Option<Action> {
    if book["status"] == "completed" { return None; }
    let date = now.date_naive().to_string(); let clock = minute(now);
    if task.start_date.as_ref().is_some_and(|start| &date < start) { return None; }
    let position = &book["position"];
    let exit_due = position["planned_exit"].as_str().is_some_and(|exit| exit <= date.as_str());
    if exit_due && is_trading_day(now.date_naive()) && (570..585).contains(&clock) && retry_due(book, &date, Action::Sell, now, 8) {
        return Some(Action::Sell);
    }
    // 超时只结算异常状态，不在 09:45 后继续请求报价或假定卖出。
    if exit_due && clock >= 585 {
        if let Some(entry) = position["entry_date"].as_str() {
            if book["days"][entry]["valid"] != false { return Some(Action::Settle); }
        }
    }
    let planned = book["buy_dates"].as_array()?;
    if planned.iter().filter_map(Value::as_str).any(|day| (day < date.as_str() || day == date && clock >= 897) && book["days"][day]["status"].is_null()) {
        return Some(Action::Settle);
    }
    if !is_trading_day(now.date_naive()) || task.end_date.as_ref().is_some_and(|end| &date > end)
        || !planned.iter().any(|day| day.as_str() == Some(date.as_str()))
        || !book["days"][&date]["status"].is_null() || !position.is_null() { return None; }
    let day = &book["days"][&date];
    if (855..890).contains(&clock) && day["screening_job_id"].is_null() && day["screening_attempted_at"].is_null() {
        return Some(Action::Prepare);
    }
    if (890..897).contains(&clock) && !day["screening_job_id"].is_null() && retry_due(book, &date, Action::Buy, now, 3) {
        return Some(Action::Buy);
    }
    None
}

pub(super) async fn due_action(pool: &DbPool, task: &Task, now: DateTime<Utc>) -> Result<Option<Action>, String> {
    let book = match load_state(pool, &task.id).await? { Some(book) => book, None => initial_state(task, local_now(now))? };
    let action = action_for(&book, task, local_now(now));
    if matches!(action, Some(Action::Buy)) {
        let date = local_now(now).date_naive().to_string();
        let id = text(&book["days"][&date], "screening_job_id")?;
        let job = service::get_job(pool, &id).await?;
        if matches!(job.status.as_str(), "preparing" | "running") { return Ok(None); }
    }
    Ok(action)
}

pub(super) async fn next_run(pool: &DbPool, task: &Task, now: DateTime<Utc>) -> Result<Option<String>, String> {
    if !task.enabled { return Ok(None); }
    let local = local_now(now);
    let book = match load_state(pool, &task.id).await? { Some(book) => book, None => initial_state(task, local)? };
    let mut date = local.date_naive();
    if let Some(start) = task.start_date.as_deref().and_then(|d| NaiveDate::parse_from_str(d, "%Y-%m-%d").ok()) { date = date.max(start); }
    for _ in 0..40 {
        if is_trading_day(date) {
            for clock in (570..=585).chain(855..=897) {
                let candidate = date.and_hms_opt(clock / 60, clock % 60, 0).and_then(|t| t.and_local_timezone(zone()).single()).ok_or("交易时点无效")?;
                if candidate > local && action_for(&book, task, candidate).is_some() { return Ok(Some(candidate.to_rfc3339())); }
            }
        }
        date += Duration::days(1);
    }
    Ok(None)
}

async fn save_state(pool: &DbPool, task_id: &str, value: &Value) -> Result<(), String> {
    sqlx::query("INSERT INTO native_paper_state(task_id,state_json,updated_at) VALUES(?,?,?) ON CONFLICT(task_id) DO UPDATE SET state_json=excluded.state_json,updated_at=excluded.updated_at")
        .bind(task_id).bind(value.to_string()).bind(Utc::now().to_rfc3339()).execute(pool).await.map_err(|e| e.to_string())?;
    Ok(())
}

fn set_error(state: &mut Value, now: DateTime<FixedOffset>, message: impl Into<String>) {
    if let Some(errors) = state["errors"].as_array_mut() {
        errors.push(json!({"at": now.to_rfc3339(), "error": message.into()}));
        if errors.len() > 100 { errors.remove(0); }
    }
}

fn fee(value: f64, sell: bool) -> f64 {
    (value * 0.0003).max(5.0) + value * (0.00001 + 0.001 + if sell { 0.0005 } else { 0.0 })
}

#[derive(Debug, Clone, serde::Serialize)]
struct Quote { symbol: String, name: String, price: f64, previous_close: f64, volume_lots: f64, low: f64, quoted_at: String, received_at: String, limit_up: f64, limit_down: f64, source_url: String, raw_response: String, sha256: String }

trait QuoteSource: Sync {
    fn get<'a>(&'a self, symbol: &'a str, side: &'a str, now: DateTime<FixedOffset>) -> Pin<Box<dyn Future<Output=Result<Quote,String>> + Send + 'a>>;
}

struct LiveQuotes;
impl QuoteSource for LiveQuotes {
    fn get<'a>(&'a self, symbol: &'a str, side: &'a str, _now: DateTime<FixedOffset>) -> Pin<Box<dyn Future<Output=Result<Quote,String>> + Send + 'a>> { Box::pin(quote(symbol, side)) }
}

async fn quote(symbol: &str, side: &str) -> Result<Quote, String> {
    let prefix = if symbol.starts_with('6') { "sh" } else { "sz" };
    let url = format!("https://qt.gtimg.cn/q={prefix}{symbol}");
    let response = reqwest::Client::new().get(&url).header("User-Agent", "Mozilla/5.0").timeout(std::time::Duration::from_secs(15)).send().await.map_err(|e| format!("行情请求失败：{e}"))?;
    if !response.status().is_success() { return Err(format!("行情接口返回 HTTP {}", response.status().as_u16())); }
    let bytes = response.bytes().await.map_err(|e| format!("行情响应读取失败：{e}"))?;
    parse_quote(symbol, &bytes, url, local_now(Utc::now()), side)
}

fn minute(now: DateTime<FixedOffset>) -> u32 { now.hour() * 60 + now.minute() }

fn mainboard(symbol: &str) -> bool {
    symbol.len() == 6 && symbol.bytes().all(|c| c.is_ascii_digit())
        && ["600", "601", "603", "605", "000", "001", "002", "003"].iter().any(|prefix| symbol.starts_with(prefix))
}

fn parse_quote(symbol: &str, bytes: &[u8], url: String, now: DateTime<FixedOffset>, side: &str) -> Result<Quote, String> {
    if !mainboard(symbol) || !is_trading_day(now.date_naive()) { return Err("仅在交易日模拟沪深主板股票".into()); }
    let (decoded, _, had_errors) = GB18030.decode(bytes);
    if had_errors { return Err("行情响应编码无效".into()); }
    let fields: Vec<_> = decoded.split('"').nth(1).ok_or("行情响应格式无效")?.split('~').collect();
    let field = |index: usize| fields.get(index).copied().unwrap_or("");
    let quoted_at = field(30).to_string();
    let stamp = chrono::NaiveDateTime::parse_from_str(&quoted_at, "%Y%m%d%H%M%S").map_err(|_| "行情时间无效".to_string())?.and_local_timezone(zone()).single().ok_or("行情时区无效")?;
    if stamp.date_naive() != now.date_naive() { return Err("报价不属于当前北京时间交易日".into()); }
    if !(0..=60).contains(&(now - stamp).num_seconds()) { return Err("报价时间超前或已过期，不能模拟成交".into()); }
    let window = match side { "buy" => 890..897, "sell" => 570..585, _ => return Err("未知成交方向".into()) };
    if !window.contains(&minute(stamp)) || !window.contains(&minute(now)) { return Err("报价或接收时间不在允许的成交窗口".into()); }
    let number = |index: usize| field(index).parse::<f64>().map_err(|_| format!("行情字段 {} 无效", index));
    let result = Quote { symbol: field(2).to_string(), name: field(1).to_string(), price: number(3)?, previous_close: number(4)?, volume_lots: number(6)?, low: number(34)?, quoted_at: stamp.to_rfc3339(), received_at: now.to_rfc3339(), limit_up: number(47)?, limit_down: number(48)?, source_url: url, raw_response: decoded.to_string(), sha256: format!("{:x}", Sha256::digest(bytes)) };
    if result.symbol != symbol || [result.price, result.previous_close, result.volume_lots, result.low, result.limit_up, result.limit_down].iter().any(|v| !v.is_finite() || *v <= 0.0) { return Err("报价缺失、无成交或股票代码不匹配".into()); }
    if result.name.to_uppercase().contains("ST") || result.name.contains('退') { return Err("风险警示或退市股票不能模拟成交".into()); }
    Ok(result)
}

fn quote_json(quote: &Quote) -> Value { json!(quote) }

/// 根据当日行情排除停牌、无成交和风险警示股票；保留完整响应，不能静默忽略缺失的代码。
pub async fn trading_pool(pool: &DbPool) -> Result<(Vec<crate::db::models::StockInfo>, Value), String> {
    let stocks = screening::stock_pool(pool, "liquid").await?;
    if stocks.len()<10 { return Err("成长与防御方向的主板候选少于 10 只".into()); }
    let codes = stocks.iter().map(|s|format!("{}{}",if s.symbol.starts_with('6') {"sh"} else {"sz"},s.symbol)).collect::<Vec<_>>().join(",");
    let url = format!("https://qt.gtimg.cn/q={codes}");
    let response = reqwest::Client::new().get(&url).header("User-Agent","Mozilla/5.0").timeout(std::time::Duration::from_secs(30)).send().await.map_err(|e|format!("候选池交易状态查询失败：{e}"))?;
    if !response.status().is_success() { return Err(format!("候选池报价返回 HTTP {}",response.status().as_u16())); }
    let bytes = response.bytes().await.map_err(|e|e.to_string())?;
    let (raw,_,errors) = GB18030.decode(&bytes);
    if errors { return Err("候选池报价编码无效".into()); }
    let now = local_now(Utc::now());
    let (available,excluded) = select_trading_stocks(stocks,&raw,now)?;
    let hash = format!("{:x}",Sha256::digest(raw.as_bytes()));
    sqlx::query("INSERT OR IGNORE INTO market_raw_responses(id,provider,resource,symbol,url,raw_json,fetched_at) VALUES(?,'tencent','pool_quote','@screening',?,?,?)")
        .bind(&hash).bind(&url).bind(raw.as_ref()).bind(now.timestamp()).execute(pool).await.map_err(|e|e.to_string())?;
    Ok((available,json!({"sha256":hash,"url":url,"fetched_at":now.to_rfc3339(),"excluded":excluded})))
}

fn select_trading_stocks(stocks: Vec<crate::db::models::StockInfo>, raw: &str, now: DateTime<FixedOffset>) -> Result<(Vec<crate::db::models::StockInfo>,Vec<Value>),String> {
    let rows = raw.split(';').filter_map(|row|row.split('"').nth(1)).map(|row|row.split('~').collect::<Vec<_>>()).collect::<Vec<_>>();
    let mut available = Vec::new(); let mut excluded = Vec::new();
    for mut stock in stocks {
        let fields = rows.iter().find(|row|row.get(2)==Some(&stock.symbol.as_str())).ok_or_else(||format!("候选池缺少 {} 的行情，不能确认交易状态",stock.symbol))?;
        let field = |index:usize| fields.get(index).copied().ok_or("候选池报价字段不足");
        let stamp = chrono::NaiveDateTime::parse_from_str(field(30)?,"%Y%m%d%H%M%S").map_err(|_|"候选池报价时间无效")?.and_local_timezone(zone()).single().ok_or("报价时区无效")?;
        if stamp.date_naive()!=now.date_naive() { return Err(format!("{} 缺少当日交易状态",stock.symbol)); }
        let volume: f64 = field(6)?.parse().map_err(|_|"候选池成交量无效")?;
        if !volume.is_finite() || volume<0.0 { return Err("候选池成交量无效".into()); }
        stock.name = field(1)?.into();
        if volume==0.0 || stock.name.to_uppercase().contains("ST") || stock.name.contains('退') {
            excluded.push(json!({"symbol":stock.symbol,"name":stock.name,"reason":"当日无成交、停牌或风险警示/退市，不进入当日候选池","quoted_at":stamp.to_rfc3339()}));
        } else {
            if (855..897).contains(&minute(now)) && !(0..=60).contains(&(now-stamp).num_seconds()) { return Err(format!("{} 的盘中交易状态已过期",stock.symbol)); }
            available.push(stock);
        }
    }
    if available.len()<10 { return Err("当日可交易候选不足 10 只，未启动 AI 选股".into()); }
    Ok((available,excluded))
}

async fn begin_screening(pool: &DbPool, state: &mut Value, date: &str, ai_state: &Arc<AiState>, app: Option<&AppHandle>) -> Result<String, String> {
    if let Some(id) = state["days"][date]["screening_job_id"].as_str() { return Ok(format!("今日固定使用 AI 任务 {id}")); }
    let (stocks, evidence) = trading_pool(pool).await?;
    day_status(state, date)["pool_evidence"] = evidence;
    let symbols: Vec<_> = stocks.into_iter().map(|s| s.symbol).take(100).collect();
    if symbols.len() < 10 { return Err("成长与防御方向的可交易主板候选少于 10 只，请核查来源与交易状态".into()); }
    let connection = service::connections(pool).await?.into_iter().next().ok_or("请先配置 AI 连接")?;
    let job = screening::start(pool.clone(), ai_state.clone(), app.cloned(), ScreeningRequest { connection_id: connection.id, symbols, regenerate: false }).await?;
    day_status(state, date)["screening_job_id"] = json!(job.id);
    state["screening_job_id"] = json!(job.id);
    Ok(format!("已启动 Rust AI 选股任务 {}", job.id))
}

async fn screening_report(pool: &DbPool, state: &mut Value, date: &str) -> Result<Option<Value>, String> {
    let Some(id) = state["days"][date]["screening_job_id"].as_str() else { return Ok(None); };
    let job = service::get_job(pool, id).await?;
    if job.status == "completed" {
        let report: Value = serde_json::from_str(job.report_json.as_deref().ok_or("AI 选股完成但没有报告")?).map_err(|e| e.to_string())?;
        if report["dates"][0].as_str() != Some(date) { return Err("AI 选股日期与模拟买入日不一致".into()); }
        return Ok(Some(report));
    }
    if matches!(job.status.as_str(), "failed" | "cancelled" | "interrupted") { return Err(job.error.unwrap_or_else(|| format!("AI 选股任务状态为 {}", job.status))); }
    Ok(None)
}

fn day_status<'a>(state: &'a mut Value, date: &str) -> &'a mut Value {
    state["days"].as_object_mut().expect("模拟账本 days 对象").entry(date.to_string()).or_insert_with(|| json!({}))
}

async fn buy(state: &mut Value, report: &Value, now: DateTime<FixedOffset>, date: &str, quotes: &impl QuoteSource) -> Result<String, String> {
    if !state["position"].is_null() { return Err("旧持仓未退出，禁止新增或覆盖持仓".into()); }
    if !(890..897).contains(&minute(now)) { return Err("不在 14:50–14:57 买入窗口".into()); }
    let generated = DateTime::parse_from_rfc3339(&text(report, "generated_at")?).map_err(|_| "AI 报告生成时间无效")?;
    if generated > now || report["dates"][0].as_str() != Some(date) { return Err("AI 报告时间或计划日期无效".into()); }
    if report["discipline"]["version"].as_str() != Some(screening::overnight::VERSION) { return Err("选股规则版本已变更，请使用当前规则重新分析，旧报告只供回看".into()); }
    let requested = report["requested_symbols"].as_array().ok_or("AI 报告缺少原始候选池")?;
    let candidates = report["candidates"].as_array().ok_or("AI 报告缺少行情覆盖信息")?;
    if requested.len()<10 || candidates.len()!=requested.len() { return Err("候选池行情未完整覆盖，不把数据缺失计作有效空仓或交易日".into()); }
    // 完整候选与 AI 来源已保存在对应 job 中，账本只保存执行计划，避免每分钟重复复制大报告。
    day_status(state, date)["decision"] = json!({"generated_at":report["generated_at"],"dates":report["dates"],"selection":report["selection"],"research_policy":report["discipline"]["research_policy"]});
    let picks = report["selection"]["picks"].as_array().ok_or("AI 报告缺少候选")?;
    if picks.is_empty() { record_cash(state, date, report["selection"]["summary"].as_str().unwrap_or("AI 选择空仓")); return Ok("AI 选择空仓".into()); }
    let pick = &picks[0]; let symbol = text(pick, "symbol")?;
    let quote = quotes.get(&symbol, "buy", now).await?;
    apply_buy(state, pick, &quote, now, date)
}

fn record_cash(state: &mut Value, date: &str, reason: &str) {
    let day = day_status(state, date);
    day["status"] = json!("cash"); day["valid"] = json!(true); day["reason"] = json!(reason);
}

fn apply_buy(state: &mut Value, pick: &Value, quote: &Quote, now: DateTime<FixedOffset>, date: &str) -> Result<String, String> {
    if !state["position"].is_null() { return Err("旧持仓未退出，禁止新增或覆盖持仓".into()); }
    let symbol = text(pick, "symbol")?;
    day_status(state, date)["entry_quote"] = quote_json(quote);
    if quote.price >= quote.limit_up - 0.005 {
        record_cash(state, date, "涨停报价不假定买入，不递补");
        return Ok("成交条件不符，空仓".into());
    }
    let low = pick["entry"]["low"].as_f64().ok_or("AI 买入区间无效")?; let high = pick["entry"]["high"].as_f64().ok_or("AI 买入区间无效")?;
    if !(low..=high).contains(&quote.price) { record_cash(state, date, "第一名实时价格超出预定买入区间，不递补"); return Ok("尾盘价超出买入区间，空仓".into()); }
    let cash = state["cash"].as_f64().unwrap_or(CAPITAL); let budget = cash.min(CAPITAL);
    let mut quantity = (budget / quote.price / 100.0).floor() * 100.0;
    while quantity >= 100.0 && quantity * quote.price + fee(quantity * quote.price, false) > budget { quantity -= 100.0; }
    if quantity < 100.0 { return Err("可用资金不足以覆盖一手及费用".into()); }
    let value = quantity * quote.price; let costs = fee(value, false);
    state["cash"] = json!(cash - value - costs);
    state["position"] = json!({"symbol":symbol,"name":quote.name,"quantity":quantity,"entry_price":quote.price,"entry_date":date,"entry_at":quote.received_at,"planned_exit":get_next_trading_day(now.date_naive()).to_string(),"buy_costs":costs,"outlay":value+costs,"prediction":pick,"entry_quote":quote_json(quote)});
    day_status(state, date)["status"] = json!("bought"); day_status(state, date)["valid"] = Value::Null; day_status(state, date)["position"] = state["position"].clone();
    Ok(format!("已模拟买入 {}（{symbol}）{quantity:.0} 股，买入价 {:.2} 元，费用 {costs:.2} 元", quote.name, quote.price))
}

async fn sell(state: &mut Value, now: DateTime<FixedOffset>, quotes: &impl QuoteSource) -> Result<String, String> {
    let position = state["position"].clone(); if position.is_null() { return Ok("当前无持仓".into()); }
    let symbol = text(&position, "symbol")?;
    if text(&position, "planned_exit")? > now.date_naive().to_string() { return Err("尚未到次一交易日，禁止 T+0 卖出".into()); }
    let quote = quotes.get(&symbol, "sell", now).await?;
    apply_sell(state, &quote, now)
}

fn apply_sell(state: &mut Value, quote: &Quote, now: DateTime<FixedOffset>) -> Result<String, String> {
    let position = state["position"].clone();
    let symbol = text(&position, "symbol")?;
    if text(&position, "planned_exit")? > now.date_naive().to_string() { return Err("尚未到次一交易日，禁止 T+0 卖出".into()); }
    if quote.symbol != symbol { return Err("卖出报价代码与持仓不符".into()); }
    let received = DateTime::parse_from_rfc3339(&quote.received_at).map_err(|_| "报价接收时间无效")?.with_timezone(&zone());
    if !(570..585).contains(&minute(received)) { return Err("已过 09:45 卖出截止时间，保留持仓并记录异常".into()); }
    let entry_date = text(&position, "entry_date")?;
    day_status(state, &entry_date)["last_exit_quote"] = quote_json(quote);
    if quote.price <= quote.limit_down + 0.005 { return Err("跌停不假定卖出，保留持仓".into()); }
    let quantity = position["quantity"].as_f64().ok_or("持仓股数无效")?; let value = quantity * quote.price; let costs = fee(value, true);
    let outlay = position["outlay"].as_f64().ok_or("持仓成本无效")?; let pnl = value - costs - outlay; let cash = state["cash"].as_f64().unwrap_or(0.0);
    state["cash"] = json!(cash + value - costs); state["position"] = Value::Null;
    let on_time = position["planned_exit"].as_str() == Some(received.date_naive().to_string().as_str()) && (570..585).contains(&minute(received));
    if let Some(trades) = state["trades"].as_array_mut() { trades.push(json!({"symbol":symbol,"name":quote.name,"quantity":quantity,"entry_date":position["entry_date"],"entry_at":position["entry_quote"]["received_at"],"exit_date":received.date_naive().to_string(),"exit_at":quote.received_at,"planned_exit":position["planned_exit"],"entry_price":position["entry_price"],"exit_price":quote.price,"buy_costs":position["buy_costs"],"sell_costs":costs,"net_pnl":pnl,"net_return":pnl/outlay,"entry_quote":position["entry_quote"],"exit_quote":quote_json(quote),"on_time_before0945":on_time,"paper_only":true})); }
    let day = day_status(state, &entry_date);
    day["status"] = json!(if on_time { "closed" } else { "closed_late" }); day["valid"] = json!(on_time); day["net_pnl"] = json!(pnl);
    let peak = state["month_peak"].as_f64().unwrap_or(CAPITAL).max(cash + value - costs);
    state["month_peak"] = json!(peak);
    state["monthly_drawdown"] = json!(1.0 - (cash + value - costs) / peak);
    Ok(format!("已模拟卖出 {}（{symbol}），卖出价 {:.2} 元，扣费净盈亏 {pnl:.2} 元（{:.2}%）", quote.name, quote.price, pnl / outlay * 100.0))
}

fn reconcile(book: &mut Value, now: DateTime<FixedOffset>) -> Result<(), String> {
    let today = now.date_naive().to_string();
    let planned: Vec<String> = serde_json::from_value(book["buy_dates"].clone()).map_err(|e| format!("模拟日期损坏：{e}"))?;
    for date in &planned {
        if date < &today || date == &today && minute(now) >= 897 {
            let day = day_status(book, date);
            if day["status"].is_null() {
                day["status"] = json!("invalid"); day["valid"] = json!(false);
                let reason = day["reason"].as_str().unwrap_or("未在尾盘窗口完成有效决策或成交");
                day["reason"] = json!(format!("{reason}；已结束当日尝试，不倒填，自动补测"));
            }
        }
    }
    if let Some(exit) = book["position"]["planned_exit"].as_str() {
        if exit < today.as_str() || exit == today && minute(now) >= 585 {
            let entry = text(&book["position"], "entry_date")?;
            let day = day_status(book, &entry);
            day["valid"] = json!(false); day["reason"] = json!("未在次日 09:45 前卖出，保留持仓和真实盈亏，不计有效日");
        }
    }
    let days = book["days"].as_object().ok_or("模拟账本 days 损坏")?;
    let valid = days.values().filter(|d| d["valid"] == true).count();
    let invalid = days.values().filter(|d| d["valid"] == false).count();
    let pending = planned.iter().filter(|date| book["days"][*date]["valid"].is_null()).count();
    let mut last = NaiveDate::parse_from_str(planned.last().ok_or("缺少模拟日期")?, "%Y-%m-%d").map_err(|e| e.to_string())?;
    let mut remaining = DEFAULT_DAYS.saturating_sub(valid + pending);
    while remaining > 0 {
        last = get_next_trading_day(last.max(now.date_naive()));
        book["buy_dates"].as_array_mut().ok_or("模拟日期损坏")?.push(json!(last.to_string()));
        remaining -= 1;
    }
    book["final_exit_date"] = json!(get_next_trading_day(last).to_string());
    book["valid_days"] = json!(valid); book["invalid_days"] = json!(invalid);
    book["realized_pnl"] = json!(book["trades"].as_array().ok_or("模拟成交账本损坏")?.iter().filter_map(|t| t["net_pnl"].as_f64()).sum::<f64>());
    let complete = valid >= DEFAULT_DAYS && book["position"].is_null();
    book["status"] = json!(if complete { "completed" } else if today < planned[0] { "scheduled" } else { "running" });
    book["final_net_return"] = if complete { json!(book["cash"].as_f64().ok_or("现金余额无效")? / CAPITAL - 1.0) } else { Value::Null };
    book["updated_at"] = json!(now.to_rfc3339());
    Ok(())
}

pub async fn tick(pool: &DbPool, task: &Task, ai_state: &Arc<AiState>, app: Option<&AppHandle>, now: DateTime<Utc>, cancel: watch::Receiver<bool>) -> Outcome {
    tick_with_quotes(pool, task, ai_state, app, now, cancel, &LiveQuotes).await
}

async fn tick_with_quotes(pool: &DbPool, task: &Task, ai_state: &Arc<AiState>, app: Option<&AppHandle>, now: DateTime<Utc>, mut cancel: watch::Receiver<bool>, quotes: &impl QuoteSource) -> Outcome {
    let local = local_now(now); let mut result = Outcome { status: "succeeded", exit_code: Some(0), stdout: String::new(), stderr: String::new(), error: None };
    if *cancel.borrow() { result.status = "cancelled"; result.error = Some("任务被取消".into()); return result; }
    let mut book = match state(pool, task, local).await { Ok(value) => value, Err(error) => { result.status="failed"; result.error=Some(error); return result; } };
    let date = local.date_naive().to_string(); let mut messages = Vec::new();
    let action = action_for(&book, task, local);
    let execute = async {
        let Some(action) = action else { return Ok(()); };
        if book["position"].is_null() && book["month"].as_str() != Some(local.format("%Y-%m").to_string().as_str()) {
            book["month"] = json!(local.format("%Y-%m").to_string()); book["month_peak"] = book["cash"].clone(); book["monthly_drawdown"] = json!(0.0);
        }
        let count = book["attempts"][&date][action.key()]["count"].as_u64().unwrap_or(0) + 1;
        book["attempts"][&date][action.key()] = json!({"count":count,"at":local.to_rfc3339()});
        if matches!(action, Action::Prepare) { day_status(&mut book, &date)["screening_attempted_at"] = json!(local.to_rfc3339()); }
        // 网络调用前持久化尝试次数，崩溃、重启和手动点击均不能重新消耗预算。
        save_state(pool, &task.id, &book).await?;
        match action {
            Action::Prepare => {
                if book["monthly_drawdown"].as_f64().unwrap_or(0.0) >= 0.1 { record_cash(&mut book, &date, "月度已实现回撤达到 10%，暂停新增买入和选股"); }
                else { messages.push(begin_screening(pool, &mut book, &date, ai_state, app).await?); }
            }
            Action::Buy => {
                let report = match screening_report(pool, &mut book, &date).await {
                    Ok(report) => report,
                    Err(error) => {
                        day_status(&mut book, &date)["status"] = json!("invalid"); day_status(&mut book, &date)["valid"] = json!(false);
                        return Err(error);
                    }
                };
                if let Some(report) = report { messages.push(buy(&mut book, &report, local, &date, quotes).await?); }
            }
            Action::Sell => messages.push(sell(&mut book, local, quotes).await?),
            Action::Settle => {
                if let Some(days) = book["days"].as_object() {
                    for (day, value) in days {
                        if day < &date || day == &date && minute(local) >= 897 {
                            if let Some(id) = value["screening_job_id"].as_str() {
                                let running = ai_state.running.lock().await.contains_key(id);
                                if running {
                                    service::cancel(ai_state, id).await?;
                                    messages.push(format!("已取消过期选股任务 {id}，不再消耗 AI 调用"));
                                }
                            }
                        }
                    }
                }
                messages.push("交易窗口已结束，记录未成交或未退出原因，不补造历史成交".into());
            }
        }
        Ok::<(), String>(())
    };
    let execute = tokio::select! { value = execute => value, _ = cancel.changed() => Err("任务被取消".into()) };
    if let Err(error) = execute {
        result.status = "failed"; result.error = Some(error.clone());
        let entry = if matches!(action, Some(Action::Sell)) { text(&book["position"], "entry_date").unwrap_or_else(|_| date.clone()) } else { date.clone() };
        day_status(&mut book, &entry)["reason"] = json!(error);
        if matches!(action, Some(Action::Prepare)) {
            day_status(&mut book, &date)["status"] = json!("invalid"); day_status(&mut book, &date)["valid"] = json!(false);
        }
        set_error(&mut book, local, error);
    }
    if let Err(error) = reconcile(&mut book, local) { result.status = "failed"; result.error = Some(error); }
    if let Err(error) = save_state(pool, &task.id, &book).await { result.status = "failed"; result.error = Some(error); }
    if result.status == "succeeded" && book["status"] == "completed" {
        let mut stopped = task.clone(); stopped.enabled = false;
        if let Err(error) = sqlx::query("UPDATE scheduled_tasks SET definition=?,updated_at=? WHERE id=?").bind(json!(stopped).to_string()).bind(Utc::now().to_rfc3339()).bind(&task.id).execute(pool).await { result.status = "failed"; result.error = Some(error.to_string()); }
    }
    if result.status == "failed" { result.exit_code = Some(1); }
    result.stdout = json!({"phase":action.map(Action::key),"status":book["status"],"messages":messages,"valid_days":book["valid_days"],"invalid_days":book["invalid_days"],"cash":book["cash"],"realized_pnl":book["realized_pnl"],"final_net_return":book["final_net_return"],"position":book["position"],"closed_trades":book["trades"].as_array().map(Vec::len)}).to_string();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(date: &str, time: &str) -> DateTime<FixedOffset> { format!("{date}T{time}:00+08:00").parse().unwrap() }

    // 只替代网络行情依赖，构造符合腾讯字段契约的原始响应；解析、时窗、记账均走生产实现。
    fn raw_quote(symbol: &str, price: f64, now: DateTime<FixedOffset>) -> Vec<u8> {
        let mut fields = vec!["0".to_string(); 50];
        for (index, value) in [(1,"Example".into()),(2,symbol.into()),(3,price.to_string()),(4,"10".into()),(6,"100000".into()),(30,now.format("%Y%m%d%H%M%S").to_string()),(34,"9.8".into()),(47,"11".into()),(48,"9".into())] { fields[index] = value; }
        format!("v_sh{symbol}=\"{}\";", fields.join("~")).into_bytes()
    }

    struct TestQuotes;
    impl QuoteSource for TestQuotes {
        fn get<'a>(&'a self, symbol: &'a str, side: &'a str, now: DateTime<FixedOffset>) -> Pin<Box<dyn Future<Output=Result<Quote,String>> + Send + 'a>> {
            Box::pin(async move { parse_quote(symbol, &raw_quote(symbol, if side == "buy" {10.0} else {10.1}, now), "https://example.invalid/synthetic-quote".into(), now, side) })
        }
    }

    async fn fixture() -> (tempfile::TempDir, DbPool, Task) {
        let directory = tempfile::tempdir().unwrap();
        let pool = crate::db::connection::open_pool(&directory.path().join("paper.db")).await.unwrap();
        crate::db::connection::run_migrations(&pool).await.unwrap();
        let mut task = super::super::paper_template(std::path::Path::new(".")).unwrap();
        task.start_date = Some("2026-11-04".into()); task.enabled = true;
        sqlx::query("INSERT INTO scheduled_tasks VALUES(?,?,?)").bind(&task.id).bind(json!(task).to_string()).bind(Utc::now().to_rfc3339()).execute(&pool).await.unwrap();
        (directory, pool, task)
    }

    async fn book(pool: &DbPool, task: &Task) -> Value { state(pool, task, at("2026-11-03", "16:00")).await.unwrap() }

    async fn decision(pool: &DbPool, task: &Task, date: &str, cash: bool, generated: &str) {
        // AI 服务不是本用例的验证对象；仅构造已完成、日期正确的决策依赖。
        let mut state = book(pool, task).await;
        let id = format!("synthetic-{date}");
        let picks = if cash { json!([]) } else { json!([{"symbol":"600000","entry":{"low":9.9,"high":10.2}}]) };
        let symbols = ["600000","600009","600016","600028","600030","600036","600048","600050","600104","600519"];
        let report = json!({"generated_at":generated,"dates":[date],"requested_symbols":symbols,"candidates":symbols.map(|symbol| json!({"stock":{"symbol":symbol}})),"discipline":{"version":screening::overnight::VERSION},"selection":{"picks":picks,"summary":"构造的策略判断"}});
        sqlx::query("INSERT INTO ai_prediction_jobs(id,symbol,connection_id,request_json,status,stage,created_at,report_json) VALUES(?,'@screening','synthetic','{}','completed','synthetic',?,?)")
            .bind(&id).bind(at(date,"14:15").to_rfc3339()).bind(report.to_string()).execute(pool).await.unwrap();
        day_status(&mut state, date)["screening_job_id"] = json!(id);
        save_state(pool, &task.id, &state).await.unwrap();
    }

    async fn advance(pool: &DbPool, task: &Task, date: &str, time: &str) -> Outcome {
        let (_sender, cancel) = watch::channel(false);
        tick_with_quotes(pool, task, &Arc::new(AiState::default()), None, at(date,time).with_timezone(&Utc), cancel, &TestQuotes).await
    }

    #[test]
    fn quote_rejects_stale_future_nonfinite_and_out_of_window_data() {
        let now = at("2026-11-04", "14:50");
        assert!(parse_quote("600000", &raw_quote("600000",10.0,now), String::new(), now, "buy").is_ok());
        for stamp in [now-Duration::seconds(61), now+Duration::seconds(1), at("2026-11-03","14:50"), at("2026-11-04","15:00")] {
            assert!(parse_quote("600000", &raw_quote("600000",10.0,stamp), String::new(), now, "buy").is_err());
        }
        for price in [f64::NAN,f64::INFINITY,0.0,-1.0] { assert!(parse_quote("600000", &raw_quote("600000",price,now), String::new(), now, "buy").is_err()); }
        for time in ["09:29","10:00"] {
            let stamp = at("2026-11-05",time);
            assert!(parse_quote("600000", &raw_quote("600000",10.0,stamp), String::new(), stamp, "sell").is_err());
        }
        let early = at("2026-11-05","09:30");
        assert!(parse_quote("600000", &raw_quote("600000",10.0,early), String::new(), early, "sell").is_ok());
        assert!(parse_quote("300001", &raw_quote("300001",10.0,now), String::new(), now, "buy").is_err());
    }

    #[test]
    fn trading_pool_excludes_confirmed_untradable_stocks_but_rejects_missing_quotes() {
        let now = at("2026-11-04","14:15");
        let stocks = (0..12).map(|i|crate::db::models::StockInfo {symbol:format!("600{i:03}"),name:"构造股票".into(),exchange:"sh".into()}).collect::<Vec<_>>();
        let mut rows = stocks.iter().map(|s|String::from_utf8(raw_quote(&s.symbol,10.0,now)).unwrap()).collect::<Vec<_>>();
        rows[0] = rows[0].replace("~100000~","~0~");
        rows[1] = rows[1].replace("Example","ST Example");
        let (active,excluded) = select_trading_stocks(stocks.clone(),&rows.join("\n"),now).unwrap();
        assert_eq!(active.len(),10); assert_eq!(excluded.len(),2);
        assert!(select_trading_stocks(stocks.clone(),&rows[1..].join("\n"),now).is_err());
        let stale = rows.join("\n").replace("20261104141500","20261103141500");
        assert!(select_trading_stocks(stocks,&stale,now).is_err());
    }

    #[tokio::test]
    async fn ten_round_trips_use_real_tick_and_stop_only_after_final_exit() {
        let (_dir, pool, task) = fixture().await;
        let dates: Vec<String> = serde_json::from_value(book(&pool,&task).await["buy_dates"].clone()).unwrap();
        for date in &dates {
            decision(&pool,&task,date,false,&at(date,"14:20").to_rfc3339()).await;
            assert_eq!(advance(&pool,&task,date,"14:50").await.status,"succeeded");
            let before = book(&pool,&task).await;
            assert_eq!(before["position"]["quantity"],4900.0);
            assert_eq!(advance(&pool,&task,date,"14:51").await.status,"succeeded");
            assert_eq!(book(&pool,&task).await["cash"],before["cash"],"重复 tick 不重复买入");
            let next = get_next_trading_day(NaiveDate::parse_from_str(date,"%Y-%m-%d").unwrap()).to_string();
            assert_eq!(advance(&pool,&task,&next,"09:30").await.status,"succeeded");
        }
        let result = book(&pool,&task).await;
        assert_eq!(result["valid_days"],10); assert_eq!(result["invalid_days"],0); assert_eq!(result["status"],"completed");
        assert!(result["position"].is_null()); assert_eq!(result["trades"].as_array().unwrap().len(),10);
        // 独立手算：4900*(10.1-10) - 49000*0.00131 - 49490*0.00181。
        assert!((result["realized_pnl"].as_f64().unwrap()-3362.331).abs()<0.00001);
        assert!((result["cash"].as_f64().unwrap()-53362.331).abs()<0.00001);
        assert!(!super::super::definitions(&pool).await.unwrap()[0].enabled);
        advance(&pool,&task,"2026-11-19","14:50").await;
        assert_eq!(book(&pool,&task).await["trades"],result["trades"]);
    }

    #[tokio::test]
    async fn missed_entry_and_late_exit_are_not_valid_days_and_keep_losses() {
        let (_dir, pool, task) = fixture().await;
        advance(&pool,&task,"2026-11-04","15:00").await;
        let missed = book(&pool,&task).await;
        assert_eq!(missed["valid_days"],0); assert_eq!(missed["invalid_days"],1);
        assert_eq!(missed["buy_dates"].as_array().unwrap().len(),11);
        decision(&pool,&task,"2026-11-05",false,&at("2026-11-05","14:20").to_rfc3339()).await;
        advance(&pool,&task,"2026-11-05","14:50").await;
        let mut pending = book(&pool,&task).await;
        let original = pending["position"].clone();
        let same_day = TestQuotes.get("600000","sell",at("2026-11-05","09:30")).await.unwrap();
        assert!(apply_sell(&mut pending,&same_day,at("2026-11-05","09:30")).is_err());
        assert_eq!(pending["position"],original);
        let mut limit = TestQuotes.get("600000","sell",at("2026-11-06","09:30")).await.unwrap(); limit.price=9.0;
        assert!(apply_sell(&mut pending,&limit,at("2026-11-06","09:30")).is_err());
        assert_eq!(pending["position"],original,"跌停不能伪造成交");
        limit.price=9.5; limit.received_at=at("2026-11-06","09:45").to_rfc3339();
        assert!(apply_sell(&mut pending,&limit,at("2026-11-06","09:45")).is_err());
        assert_eq!(pending["position"],original,"09:45 后不再尝试当日卖出");
        limit.received_at=at("2026-11-09","09:30").to_rfc3339();
        apply_sell(&mut pending,&limit,at("2026-11-09","09:30")).unwrap();
        reconcile(&mut pending,at("2026-11-06","09:45")).unwrap();
        assert_eq!(pending["valid_days"],0); assert_eq!(pending["invalid_days"],2);
        assert_eq!(pending["trades"][0]["on_time_before0945"],false);
        assert!(pending["realized_pnl"].as_f64().unwrap()<0.0);
        assert!(pending["final_net_return"].is_null());
    }

    #[tokio::test]
    async fn valid_cash_counts_but_future_decision_does_not() {
        let (_dir, pool, task) = fixture().await;
        decision(&pool,&task,"2026-11-04",true,&at("2026-11-04","14:20").to_rfc3339()).await;
        assert_eq!(advance(&pool,&task,"2026-11-04","14:50").await.status,"succeeded");
        let cash = book(&pool,&task).await;
        assert_eq!(cash["valid_days"],1); assert_eq!(cash["cash"],CAPITAL); assert!(cash["final_net_return"].is_null());
        decision(&pool,&task,"2026-11-05",true,&at("2026-11-05","15:00").to_rfc3339()).await;
        let failed = advance(&pool,&task,"2026-11-05","14:50").await;
        assert_eq!(failed.status,"failed"); assert_eq!(failed.exit_code,Some(1));
        advance(&pool,&task,"2026-11-05","14:57").await;
        let result = book(&pool,&task).await;
        assert_eq!(result["valid_days"],1); assert_eq!(result["invalid_days"],1);
        decision(&pool,&task,"2026-11-06",true,&at("2026-11-06","14:20").to_rfc3339()).await;
        sqlx::query("UPDATE ai_prediction_jobs SET report_json=json_remove(report_json,'$.candidates[0]') WHERE id='synthetic-2026-11-06'").execute(&pool).await.unwrap();
        let missing = advance(&pool,&task,"2026-11-06","14:50").await;
        assert_eq!(missing.status,"failed"); assert!(missing.error.unwrap().contains("行情未完整覆盖"));
        assert_eq!(book(&pool,&task).await["valid_days"],1,"行情缺口不能算作策略空仓");
    }

    #[tokio::test]
    async fn final_exit_is_the_session_after_the_tenth_entry() {
        let directory = tempfile::tempdir().unwrap();
        let pool = crate::db::connection::open_pool(&directory.path().join("paper.db")).await.unwrap();
        crate::db::connection::run_migrations(&pool).await.unwrap();
        let mut task = super::super::paper_template(std::path::Path::new(".")).unwrap();
        task.start_date = Some("2026-11-04".into());
        task.end_date = Some("2026-11-17".into());
        let book = state(&pool, &task, "2026-11-03T16:00:00+08:00".parse().unwrap()).await.unwrap();
        assert_eq!(book["buy_dates"].as_array().unwrap().len(), 10);
        assert_eq!(book["buy_dates"][9], "2026-11-17");
        assert_eq!(book["final_exit_date"], "2026-11-18", "最后一次买入后还必须调度下一交易日卖出");
    }
}
