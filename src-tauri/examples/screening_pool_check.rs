//! 调用桌面与定时选股共用的真实候选池入口；不构造行情、不运行AI或模拟买卖。
use biga_lib::{
    ai::screening,
    db::connection::{open_pool, run_migrations},
};
use serde_json::json;
use std::{fs, path::Path};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("用法：screening_pool_check PROJECT_DATABASE_COPY OUTPUT_JSON".into());
    }
    let pool = open_pool(Path::new(&args[0])).await?;
    run_migrations(&pool).await?;
    let stocks = screening::stock_pool(&pool, "liquid").await?;
    let universe = screening::focus::universe(&pool, chrono::Utc::now()).await?;
    let selected: Vec<_> = stocks.iter().map(|stock| json!({
        "stock": stock, "sources": universe.sources.get(&stock.symbol)
    })).collect();
    let banks: Vec<_> = stocks.iter().filter(|stock| {
        universe.sources.get(&stock.symbol).is_some_and(|sources| sources.iter().any(|s| s["index_code"] == "399431"))
    }).collect();
    let large_caps: Vec<_> = stocks.iter().filter(|stock| {
        universe.sources.get(&stock.symbol).is_some_and(|sources| sources.iter().any(|s| s["index_code"] == "399314"))
    }).collect();
    let growth_count = stocks.iter().filter(|stock| {
        universe.sources.get(&stock.symbol).is_some_and(|sources| sources.iter().any(|source| {
            ["980112", "399363", "980017", "980022"].contains(&source["index_code"].as_str().unwrap_or(""))
        }))
    }).count();
    let defensive_count = stocks.len() - growth_count;
    let report = json!({"checked_at": chrono::Utc::now(), "entry": "ai::screening::stock_pool(liquid)",
        "description": screening::focus::DESCRIPTION, "count": stocks.len(), "banks": banks,
        "large_caps": large_caps, "growth_count": growth_count, "defensive_count": defensive_count,
        "selected": selected, "all_eligible_source_members": universe.sources.len()});
    fs::write(&args[1], serde_json::to_vec_pretty(&report)?)?;
    println!("{}", json!({"count": stocks.len(), "growth_count": growth_count, "defensive_count": defensive_count,
        "defensive_share": defensive_count as f64 / stocks.len() as f64, "output": args[1]}));
    pool.close().await;
    Ok(())
}
