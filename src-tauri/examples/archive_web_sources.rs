//! 归档已完成真实 AI 报告的来源，不再次调用 AI。
use biga_lib::{ai::{screening::{research::{archive_sources,import_results}, types::{ScreeningReport,Selection,selection_schema}}, types::AiConnectionConfig, process::{CliRunner,StructuredRunner}}, db::connection::{open_pool,run_migrations}};
use serde_json::{json,Value};
use std::path::Path;
use tokio::sync::watch;

#[tokio::main]
async fn main()->Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().skip(1).collect();
    if args.is_empty() || args.len()>2 { return Err("用法：archive_web_sources REPORT_DIRECTORY [--recheck]".into()); }
    let directory=Path::new(&args[0]);
    let mut report:ScreeningReport=serde_json::from_str(&std::fs::read_to_string(directory.join("report.json"))?)?;
    let mut research=report.web_research.clone().ok_or("此报告没有联网来源")?;
    let pool=open_pool(&directory.join("snapshot.db")).await?; run_migrations(&pool).await?;
    let before:i64=sqlx::query_scalar("SELECT COUNT(*) FROM ai_web_documents").fetch_one(&pool).await?;
    let (_sender,cancel)=watch::channel(false);
    if args.get(1).is_some_and(|s|s=="--recheck") {
        if directory.join("verified-report.json").exists() { println!("已存在原文复核报告，不再次调用 AI"); return Ok(()); }
        let saved:Value=serde_json::from_str(&std::fs::read_to_string(directory.join("call-2.reply.json"))?)?;
        let attempt:Value=serde_json::from_str(&std::fs::read_to_string(directory.join("attempt.json"))?)?;
        let config:AiConnectionConfig=serde_json::from_value(attempt["config"].clone())?;
        let captured_at=chrono::DateTime::<chrono::Utc>::from(std::fs::metadata(directory.join("call-2.reply.json"))?.modified()?);
        research=import_results(&pool,&config,&report.details,&report.as_of,captured_at,saved["response"].clone(),saved["usage"].clone(),cancel.clone()).await?;
        let mut prompt:Value=serde_json::from_str(&std::fs::read_to_string(directory.join("call-3.prompt.json"))?)?;
        prompt["web_research"]=json!(research);
        prompt["web_rules"]=json!("仅以sources.excerpt中真实原文为联网事实，interpretation、summary、warnings为此前AI解读，可能有误，不得替代原文。舍弃与原文不符或来源缺失的判断。复用同一日线和已有真实搜索记录，不新增搜索。明确这是资料快照复核，不代表当前实时交易条件。");
        std::fs::write(directory.join("verified-prompt.json"),serde_json::to_vec_pretty(&prompt)?)?;
        println!("已归档真实资料，开始一次原文复核生成；本次不再次搜索、不下载已有历史行情");
        let (value,usage)=StructuredRunner::run(&CliRunner,&config,prompt.to_string(),selection_schema(),cancel.clone()).await?;
        std::fs::write(directory.join("verified-reply.json"),json!({"response":value,"usage":usage}).to_string())?;
        let selection:Selection=serde_json::from_value(value)?;
        selection.validate_with_web(&report.details,&research.sources)?;
        report.selection=selection; report.web_research=Some(research.clone()); report.generated_at=chrono::Utc::now().to_rfc3339(); report.usage.push(usage);
        report.provider=biga_lib::ai::process::effective_provider(&config,&report.usage);
        std::fs::write(directory.join("verified-report.json"),serde_json::to_vec_pretty(&report)?)?;
    } else { archive_sources(&pool,&mut research,cancel).await?; }
    std::fs::write(directory.join("sources-archived.json"),serde_json::to_vec_pretty(&research)?)?;
    let after:i64=sqlx::query_scalar("SELECT COUNT(*) FROM ai_web_documents").fetch_one(&pool).await?;
    println!("来源{}条；本次新增原文{}份；已归档{}份；本次AI生成{}次",research.sources.len(),after-before,after,usize::from(args.get(1).is_some_and(|s|s=="--recheck")));
    for warning in research.warnings { println!("{warning}"); }
    Ok(())
}
