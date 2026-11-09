//! 将已归档真实分时按指定历史决策时点送入生产量价计算入口，不构造价格或成交。
use biga_lib::ai::screening::intraday;
use chrono::{DateTime, Utc};
use serde_json::json;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err("用法：volume_price_audit RAW_DIR DECISION_RFC3339 OUTPUT_JSON [BAR_INTERVAL_MINUTES]".into());
    }
    let interval = args.get(3).map(|v| v.parse::<u32>()).transpose()?;
    let now = DateTime::parse_from_rfc3339(&args[1])?.with_timezone(&Utc);
    let mut records = Vec::new();
    for file in std::fs::read_dir(&args[0])? {
        let file = file?.path();
        let Some(code) = file.file_stem().and_then(|v| v.to_str()) else {
            continue;
        };
        if code.len() != 8
            || !(code.starts_with("sh") || code.starts_with("sz"))
            || file.extension().is_none_or(|v| v != "json")
        {
            continue;
        }
        let raw = std::fs::read_to_string(&file)?;
        let evidence = match interval {
            Some(interval) => intraday::analyze_bars(code, &raw, interval, now)?,
            None => intraday::analyze(code, &raw, now)?,
        };
        records.push(json!({"symbol":code,"evidence":evidence}));
    }
    std::fs::write(
        Path::new(&args[2]),
        serde_json::to_vec_pretty(&json!({"decision_time":now,"records":records}))?,
    )?;
    println!(
        "真实归档复核完成：{} 个证券/指数，决策时点 {}",
        records.len(),
        now
    );
    Ok(())
}
