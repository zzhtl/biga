mod account;
mod data;
mod market;
mod paper;
mod pattern;
mod pool;
mod replay;
mod report;
mod strategy;
mod tape;

use anyhow::{bail, ensure, Result};
use data::*;
use serde_json::{json, Value};

fn current(m: &Manifest, day: Option<&str>) -> Result<Value> {
    let mut spec: Value = serde_json::from_str(SPEC)?;
    let today = now().format("%F").to_string();
    let d = day.unwrap_or(&today);
    chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d")?;
    ensure!(
        d >= string(&spec, "effective_from")?,
        "交易日早于正式基准生效日"
    );
    let result = report::result(m, &report::archive(m)?)?;
    let selection = match replay::paper_selection(m, &d[..4]) {
        Ok(v) => v,
        Err(e) => {
            json!({"year":d[..4].parse::<i32>()?,"status":"incomplete","reason":e.to_string()})
        }
    };
    let entry = spec["entry_policy"].clone();
    let proof = report::evidence()?;
    let fields = json!({"rule":ID,"version":ID,"paper_only":true,"real_orders":0,"independent_forward_validated":false,"paper_entry_rule":entry,"paper_exit_rule":EXIT_ID,"selection_sha256":m.benchmark_sha256,"plan_deadline":"14:57","position_budget":25000.,"w_policy":serde_json::from_str::<Value>(W_RULE)?,"entry_policy_details":serde_json::from_str::<Value>(ENTRY)?,"candidate_pool":serde_json::from_str::<Value>(POOL)?,"annual_selection":selection,"summary":result["summary"],"years":result["years"],"capital_mode":"continuous","historical_coverage":m.coverage,"monthly_report":result["workbook"],"backtest_verified_at":proof["backtest_verified_at"],"verified_implementation_sha256":proof["implementation_sha256"]});
    replay::extend(&mut spec, fields);
    spec["frozen_market_manifest"] = json!(".data/baseline-v1/manifest.json");
    Ok(spec)
}
fn command(args: &[String]) -> Result<Value> {
    let args = if args.first().is_some_and(|s| s == "baseline-live") {
        &args[1..]
    } else {
        args
    };
    let stage = args.first().map_or("run", String::as_str);
    let day = match args.get(1..).unwrap_or_default() {
        [] => None,
        [flag, d] if flag == "--date" => {
            chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d")?;
            Some(d.as_str())
        }
        _ => bail!("用法：biga-baseline [baseline-live] 操作 [--date YYYY-MM-DD]"),
    };
    let mut manifest = Manifest::open()?;
    if matches!(
        stage,
        "pool" | "prepare" | "plan" | "run" | "preview" | "review"
    ) {
        manifest.extend_live_calendar()?;
    }
    match stage {
        "current" => current(&manifest, day),
        "backtest" | "monthly" => {
            ensure!(day.is_none(), "按基准登记区间复算");
            report::execute(&manifest, stage == "backtest")
        }
        "pool" | "prepare" | "preview" | "plan" | "run" | "review" | "status" | "replay" => {
            paper::execute(&manifest, stage, day)
        }
        _ => bail!("未知基准操作 {stage}"),
    }
}
fn main() -> Result<()> {
    let result = command(&std::env::args().skip(1).collect::<Vec<_>>())?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests;
