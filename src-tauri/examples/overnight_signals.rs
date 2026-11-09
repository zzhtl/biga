//! 导出与生产选股共用的逐日信号；历史样本只使用当日及此前最多 250 根日线。
use biga_lib::{ai::screening::{overnight, prepare_history}, db::models::{HistoricalData, StockInfo}};
use chrono::NaiveDate;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeSet, path::Path};

#[derive(Deserialize)]
struct Download { stock: StockInfo, bars: Vec<HistoricalData>, sources: Vec<Value> }

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 4 { return Err("用法：overnight_signals DATA_DIR OUTPUT_JSON START END".into()); }
    let start = NaiveDate::parse_from_str(&args[2], "%Y-%m-%d")?;
    let end = NaiveDate::parse_from_str(&args[3], "%Y-%m-%d")?;
    let data = Path::new(&args[0]);
    let universe: Vec<StockInfo> = serde_json::from_str(&std::fs::read_to_string(data.join("universe.json"))?)?;
    let mut downloads = Vec::new();
    let mut calendar = BTreeSet::new();
    for stock in &universe {
        let file = data.join(format!("history-{}.json", stock.symbol));
        if !file.exists() { continue; }
        let download: Download = serde_json::from_str(&std::fs::read_to_string(file)?)?;
        for bar in &download.bars { calendar.insert(bar.date); }
        downloads.push(download);
    }
    let mut sessions = Vec::new();
    for date in calendar.iter().filter(|d| **d >= start && **d <= end) {
        let mut candidates = Vec::new();
        for download in &downloads {
            let known: Vec<_> = download.bars.iter().filter(|b| b.date <= *date).cloned().collect();
            if let Ok(mut bars) = prepare_history(&download.stock, known, *date) {
                if bars.len() > 250 { bars.drain(..bars.len() - 250); }
                candidates.push(json!({"stock":download.stock,"overnight":overnight::assess(&bars)}));
            }
        }
        sessions.push(json!({"as_of":date,"candidates":candidates}));
    }
    let output = json!({"version":overnight::VERSION,"discipline":overnight::discipline(),"calendar":calendar,
        "data_sources":downloads.iter().map(|d| json!({"symbol":d.stock.symbol,"sources":d.sources})).collect::<Vec<_>>(),"sessions":sessions});
    std::fs::write(&args[1], serde_json::to_vec(&output)?)?;
    println!("已导出 {} 个交易日、{} 只股票的逐日信号：{}", sessions.len(), downloads.len(), args[1]);
    Ok(())
}
