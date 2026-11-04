//! 部署验收入口：复用应用的股票入库、行情更新、AI 连接及真实选股服务。
use biga_lib::{ai::{process, screening::{self, types::ScreeningRequest}, service::{self, AiState}}, db::{connection::{open_pool, run_migrations}, repository, models::{HistoricalData, StockInfo}}, scheduler::{self, Scheduler}, services::market_data::{self, QueryBudget, Resource}};
use chrono::{Timelike, Utc};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::Arc};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tauri::async_runtime::set(tokio::runtime::Handle::current());
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 { return Err("用法：paper_admin DB seed ARCHIVE | check | screen | init | status".into()); }
    let pool = open_pool(Path::new(&args[0])).await?;
    run_migrations(&pool).await?;
    match args[1].as_str() {
        "seed" => {
            let archive = Path::new(args.get(2).ok_or("seed 缺少已归档行情目录")?);
            let universe: Vec<StockInfo> = serde_json::from_slice(&std::fs::read(archive.join("universe.json"))?)?;
            for stock in universe {
                if !["600", "601", "603", "605", "000", "001", "002", "003"].iter().any(|p| stock.symbol.starts_with(p)) { continue; }
                repository::batch_insert_stock_info(&pool, vec![stock.clone()]).await?;
                let file = archive.join(format!("history-{}.json", stock.symbol));
                if !file.is_file() { continue; }
                let saved: Value = serde_json::from_slice(&std::fs::read(file)?)?;
                let info: StockInfo = serde_json::from_value(saved["stock"].clone())?;
                let bars: Vec<HistoricalData> = serde_json::from_value(saved["bars"].clone())?;
                for source in saved["sources"].as_array().ok_or("归档行情缺少来源")? {
                    let raw = std::fs::read(archive.join(source["raw_file"].as_str().ok_or("缺少原始行情路径")?))?;
                    let hash = format!("{:x}", Sha256::digest(&raw));
                    if Some(hash.as_str()) != source["sha256"].as_str() { return Err("原始行情哈希不一致".into()); }
                    let fetched = chrono::DateTime::parse_from_rfc3339(source["fetched_at"].as_str().ok_or("缺少抓取时间")?)?.timestamp();
                    sqlx::query("INSERT OR IGNORE INTO market_raw_responses(id,provider,resource,symbol,url,raw_json,fetched_at) VALUES(?,'eastmoney','history',?,?,?,?)")
                        .bind(hash).bind(&stock.symbol).bind(source["url"].as_str().ok_or("缺少行情来源地址")?).bind(String::from_utf8(raw)?).bind(fetched).execute(&pool).await?;
                }
                repository::batch_insert_stock_info(&pool, vec![info]).await?;
                repository::batch_insert_historical_data(&stock.symbol, &pool, bars).await?;
            }
            println!("归档已导入；缓存未伪设为新鲜，后续通过生产行情入口补齐最新日线");
        }
        "check" => {
            let config = service::connections(&pool).await?.into_iter().next().ok_or("缺少 AI 连接")?;
            println!("{}", process::check_connection(&config).await?);
            let (stocks,evidence) = scheduler::trading_pool(&pool).await?;
            println!("当日候选池核验：{}",evidence);
            if stocks.len() < 10 { return Err("有效股票池少于 10 只".into()); }
            let budget = QueryBudget::new(stocks.len() as u32 * 3);
            let mut failures = Vec::new();
            for stock in &stocks {
                let receipt = market_data::ensure_data(&pool, &stock.symbol, Resource::History, &budget).await;
                let bars = repository::get_recent_historical_data(&stock.symbol, 260, &pool).await?;
                let now = Utc::now() + chrono::Duration::hours(8);
                let mut date = now.date_naive();
                if now.hour() < 16 { date -= chrono::Duration::days(1); }
                while !biga_lib::utils::date::is_trading_day(date) { date -= chrono::Duration::days(1); }
                match screening::prepare_history(stock, bars, date) {
                    Ok(bars) => println!("{} 最新 {} 有效日线 {}", stock.symbol, date, bars.len()),
                    Err(error) => { failures.push(stock.symbol.clone()); println!("{} 不可用：{}；行情结果 {:?}", stock.symbol, error, receipt.map(|r| r.warning).map_err(|e| e.to_string())); }
                }
            }
            println!("{}", json!({"pool":stocks.len(),"failed":failures,"requests":budget.counts().0}));
            if !failures.is_empty() { return Err("行情验收有缺口".into()); }
        }
        "screen" => {
            let ai = Arc::new(AiState::default());
            let config = service::connections(&pool).await?.into_iter().next().ok_or("缺少 AI 连接")?;
            let (stocks,evidence) = scheduler::trading_pool(&pool).await?;
            println!("当日候选池核验：{}",evidence);
            let job = screening::start(pool.clone(), ai, None, ScreeningRequest {connection_id:config.id, symbols:stocks.into_iter().map(|s| s.symbol).collect(), regenerate:false}).await?;
            println!("真实选股验收 job={}", job.id);
            let mut stage = String::new();
            loop {
                let current = service::get_job(&pool, &job.id).await?;
                if current.stage != stage { println!("{}", current.stage); stage = current.stage; }
                if current.status == "completed" {
                    let report: Value = serde_json::from_str(current.report_json.as_deref().ok_or("缺少报告")?)?;
                    println!("{}", json!({"id":job.id,"status":"completed","dates":report["dates"],"candidates":report["candidates"].as_array().map(Vec::len),"excluded":report["excluded"],"picks":report["selection"]["picks"],"summary":report["selection"]["summary"]}));
                    break;
                }
                if matches!(current.status.as_str(), "failed" | "cancelled" | "interrupted") { return Err(current.error.unwrap_or(current.status).into()); }
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            }
        }
        "init" => {
            let scheduler = Scheduler::open(&pool, Path::new(&args[0])).await?;
            let mut tasks = scheduler::definitions(&pool).await?.into_iter().filter(|task| task.runner == scheduler::types::TaskRunner::NativePaperTrading).collect::<Vec<_>>();
            if tasks.len() > 1 { return Err("已有多个模拟任务，需明确目标，未修改".into()); }
            let mut task = tasks.pop().unwrap_or(scheduler::paper_template(Path::new("."))?);
            let existing: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM native_paper_state WHERE task_id=?").bind(&task.id).fetch_one(&pool).await?;
            if existing != 0 { return Err("已有模拟账本，拒绝覆盖实验".into()); }
            let local = Utc::now().with_timezone(&scheduler::types::shanghai());
            let mut start = local.date_naive();
            if local.hour() * 60 + local.minute() >= 855 { start = biga_lib::utils::date::get_next_trading_day(start); }
            while !biga_lib::utils::date::is_trading_day(start) { start += chrono::Duration::days(1); }
            task.start_date = Some(start.to_string()); task.end_date = None; task.enabled = true;
            task.name = "10 个有效交易日尾买早卖（09:45前）".into();
            task.schedule = scheduler::types::Schedule::TradingDay;
            let task = scheduler.save(&pool, task).await?;
            scheduler::initialize_paper(&pool, &task).await?;
            println!("{}", json!(task));
        }
        "status" => {
            let states: Vec<(String,String)> = sqlx::query_as("SELECT task_id,state_json FROM native_paper_state").fetch_all(&pool).await?;
            let states = states.into_iter().map(|(id,raw)| Ok(json!({"id":id,"book":serde_json::from_str::<Value>(&raw)?}))).collect::<Result<Vec<_>,serde_json::Error>>()?;
            println!("{}", serde_json::to_string_pretty(&json!({"tasks":scheduler::list(&pool).await?,"states":states}))?);
        }
        _ => return Err("未知操作".into()),
    }
    pool.close().await;
    Ok(())
}
