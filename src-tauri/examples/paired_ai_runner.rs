//! 配对回放使用真实模型适配器与生产费用函数，不查询实时市场资料。
use biga_lib::ai::{
    process::{CliRunner, StructuredRunner},
    screening::overnight,
    types::AiConnectionConfig,
};
use biga_lib::db::models::{HistoricalData, StockInfo};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};
use tokio::sync::watch;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct ArchivedStock { stock: StockInfo, bars: Vec<HistoricalData> }

#[derive(Deserialize)]
struct RuleInput { stocks: Vec<ArchivedStock> }

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("audit-setups") if args.len() == 3 => {
            let input: RuleInput = serde_json::from_slice(&fs::read(&args[1])?)?;
            let mut counts = BTreeMap::<String, usize>::new();
            let mut examples = BTreeMap::<String, Value>::new();
            let mut prefixes = 0usize;
            let mut moving_averages = 0usize;
            for item in input.stocks {
                for bar in item.bars.iter().rev().take(60).rev() {
                    if !biga_lib::utils::date::is_trading_day(bar.date) { continue; }
                    let visible:Vec<HistoricalData>=item.bars.iter().filter(|b|b.date<=bar.date&&biga_lib::utils::date::is_trading_day(b.date)).cloned().collect();
                    let full=biga_lib::ai::volume_price_rules::analyze(&item.bars,bar.date)?;
                    let truncated=biga_lib::ai::volume_price_rules::analyze(&visible,bar.date)?;
                    if serde_json::to_value(&full)?!=serde_json::to_value(&truncated)? {
                        return Err(format!("{} {} 截点之后的数据影响了信号",item.stock.symbol,bar.date).into());
                    }
                    prefixes+=1;
                    let used=&visible[visible.len()-full.input_bars..];
                    for signal in &full.signals {
                        let key=format!("{}:{:?}",signal.id,signal.state);
                        *counts.entry(key.clone()).or_default()+=1;
                        examples.entry(key).or_insert_with(||json!({"stock":item.stock,"as_of":bar.date,"signal":signal}));
                        if signal.triggered_at.as_ref().is_some_and(|d|d> &bar.date.to_string()) {
                            return Err("信号确认时间超出可见数据".into());
                        }
                        if signal.id=="ma5_cross_ma10" && used.len()>=11 {
                            let n=used.len();
                            let mean=|end:usize,k:usize| used[end-k..end].iter().map(|b|b.close).sum::<f64>()/k as f64;
                            let ma5=mean(n,5);let ma10=mean(n,10);
                            let previous_ma5=mean(n-1,5);let previous_ma10=mean(n-1,10);
                            if (signal.facts["ma5"].as_f64().ok_or("缺少MA5")?-ma5).abs()>1e-9
                                || (signal.facts["ma10"].as_f64().ok_or("缺少MA10")?-ma10).abs()>1e-9
                                || signal.facts["new_cross_up"]!=json!(previous_ma5<=previous_ma10&&ma5>ma10)
                                || signal.facts["close_below_ma5"]!=json!(used[n-1].close<ma5) {
                                return Err(format!("{} {} 均线事件与真实收盘序列不符",item.stock.symbol,bar.date).into());
                            }
                            moving_averages+=1;
                        }
                        for name in ["first_low","second_low"] {
                            if let Some(confirmed)=signal.facts[name]["confirmed_at"].as_str() {
                                if confirmed>bar.date.to_string().as_str() { return Err("回踩低点使用了未来确认K线".into()); }
                            }
                        }
                    }
                }
            }
            let report=json!({"real_history_prefixes_checked":prefixes,"ma_formula_and_events_checked":moving_averages,
                "future_rows_do_not_change_signals":true,"counts":counts,"examples":examples,
                "version":biga_lib::ai::volume_price_rules::VERSION,"policy_hash":biga_lib::ai::volume_price_rules::policy_hash()});
            fs::write(&args[2],serde_json::to_vec_pretty(&report)?)?;
            println!("真实历史逐日核验完成：{prefixes}个截点，{moving_averages}组均线事件");
        }
        Some("setups") if args.len() == 4 => {
            let input: RuleInput = serde_json::from_slice(&fs::read(&args[1])?)?;
            let as_of = chrono::NaiveDate::parse_from_str(&args[2], "%Y-%m-%d")?;
            let mut records = Vec::new();
            for item in input.stocks {
                let rules = biga_lib::ai::volume_price_rules::analyze(&item.bars, as_of)?;
                records.push(json!({"stock":item.stock,"rules":rules}));
            }
            let result = json!({"as_of":as_of,"version":biga_lib::ai::volume_price_rules::VERSION,
                "policy_hash":biga_lib::ai::volume_price_rules::policy_hash(),"records":records});
            fs::write(&args[3], serde_json::to_vec_pretty(&result)?)?;
            println!("真实日线规则计算完成：{}，{}只", as_of, records.len());
        }
        Some("infer") if args.len() == 5 => {
            let config: AiConnectionConfig = serde_json::from_slice(&fs::read(&args[1])?)?;
            config.validate()?;
            let prompt = fs::read_to_string(&args[2])?;
            let schema: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
            let output = Path::new(&args[4]);
            fs::create_dir_all(output)?;
            let attempt = output.join("attempt.json");
            if attempt.exists() {
                return Err("已有模型调用记录，不覆盖或自动重试".into());
            }
            fs::write(
                &attempt,
                serde_json::to_vec_pretty(&json!({
                    "started_at":chrono::Utc::now(),"config":config,
                    "prompt_bytes":prompt.len(),"prompt_path":args[2],"schema_path":args[3]
                }))?,
            )?;
            let (_sender, cancel) = watch::channel(false);
            let started = Instant::now();
            match CliRunner.run(&config, prompt, schema, cancel).await {
                Ok((reply, usage)) => {
                    let value = json!({"completed_at":chrono::Utc::now(),
                        "elapsed_seconds":started.elapsed().as_secs_f64(),
                        "response":reply,"usage":usage});
                    fs::write(
                        output.join("reply.json"),
                        serde_json::to_vec_pretty(&value)?,
                    )?;
                    println!("真实模型返回：{}", output.display());
                }
                Err(error) => {
                    fs::write(
                        output.join("error.json"),
                        serde_json::to_vec_pretty(&json!({"failed_at":chrono::Utc::now(),
                            "elapsed_seconds":started.elapsed().as_secs_f64(),"error":error}))?,
                    )?;
                    return Err(error.into());
                }
            }
        }
        Some("settle") if args.len() == 4 => {
            let budget: f64 = args[1].parse()?;
            let entry: f64 = args[2].parse()?;
            let exit: f64 = args[3].parse()?;
            if ![budget, entry, exit]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
            {
                return Err("资金与实际价格必须为有限正数".into());
            }
            let mut shares = (budget / entry / 100.0).floor() as u64 * 100;
            while shares > 0
                && shares as f64 * entry + overnight::fee(shares as f64 * entry, false) > budget
            {
                shares -= 100;
            }
            if shares == 0 {
                println!("{}", json!({"shares":0,"reason":"不足一手及费用"}));
                return Ok(());
            }
            let buy_costs = overnight::fee(shares as f64 * entry, false);
            let sell_costs = overnight::fee(shares as f64 * exit, true);
            let outlay = shares as f64 * entry + buy_costs;
            let proceeds = shares as f64 * exit - sell_costs;
            println!(
                "{}",
                json!({"shares":shares,"buy_costs":buy_costs,
                "sell_costs":sell_costs,"outlay":outlay,"proceeds":proceeds,
                "net_pnl":proceeds-outlay,"net_return":proceeds/outlay-1.0})
            );
        }
        _ => return Err(
            "用法：paired_ai_runner infer CONFIG PROMPT SCHEMA OUTPUT | settle BUDGET ENTRY EXIT | setups INPUT AS_OF OUTPUT | audit-setups INPUT OUTPUT"
                .into(),
        ),
    }
    Ok(())
}
