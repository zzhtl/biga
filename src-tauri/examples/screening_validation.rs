//! 用真实下载快照运行生产选股流程。历史模式物理截断数据库并匿名化 AI 输入。
//! screening_validation DATA_DIR OUTPUT_DIR AS_OF|live CLI_PATH [--blind] [--web]
use biga_lib::{ai::{process::{CliRunner, StructuredFuture, StructuredRunner}, screening::{self, types::*}, types::*}, db::{connection::{open_pool, run_migrations}, models::{HistoricalData, StockInfo}, repository}, services::market_data::{FetchResult, MarketSource, QueryBudget, Resource}};
use chrono::{Duration, NaiveDate, TimeZone, Utc};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::{Path, PathBuf}, sync::atomic::{AtomicUsize, Ordering}};
use tokio::sync::watch;

#[derive(Deserialize)]
struct Download { stock:StockInfo, bars:Vec<HistoricalData>, sources:Vec<Value> }

struct NoUnverifiedData;
impl MarketSource for NoUnverifiedData {
    fn fetch<'a>(&'a self, _resource:Resource, _symbol:&'a str, _budget:&'a QueryBudget) -> FetchResult<'a> {
        Box::pin(async { Err(biga_lib::error::AppError::InvalidInput("当前验证快照未提供可核实估值或财务，不调用当前数据填充历史".into())) })
    }
}

struct Recorder {
    output:PathBuf,
    sequence:AtomicUsize,
    aliases:BTreeMap<String,String>,
    web:bool,
    feedback:Vec<Value>,
}
fn replace(value:&mut Value, substitutions:&BTreeMap<String,String>, embedded:bool) {
    match value {
        Value::String(s) => {
            if let Some(next)=substitutions.get(s) { *s=next.clone(); }
            else if embedded { for (from,to) in substitutions { *s=s.replace(from,to); } }
        }
        Value::Array(items) => { for item in items { replace(item,substitutions,embedded); } }
        Value::Object(object) => { for item in object.values_mut() { replace(item,substitutions,embedded); } }
        _ => {}
    }
}
impl Recorder {
    async fn call(&self, config:&AiConnectionConfig, prompt:String, schema:Value, cancel:watch::Receiver<bool>, web:bool) -> Result<(Value,Value),String> {
        let sequence=self.sequence.fetch_add(1,Ordering::SeqCst)+1;
        let mut prompt:Value=serde_json::from_str(&prompt).map_err(|e|e.to_string())?;
        if !self.feedback.is_empty() {
            prompt["settled_paper_feedback"] = json!({"records":self.feedback,"instruction":"这些是预测前已结算的前向模拟样本，可核对过往判断误差和风险，不是实盘、不能当作未来概率。开盘代理预测与09:45实测标签必须区分；不得引用未结算结果。只允许据此收紧风险，不放宽生产策略硬门槛。"});
        }
        if !self.aliases.is_empty() {
            replace(&mut prompt,&self.aliases,false);
            prompt["historical_blinding"]=json!("这是匿名历史回放。代码和名称仅为随机标签，日期为相对交易日；不得猜测真实证券、日期或借用记忆中的后续行情。只依据给定资料，禁止联网。报告不写称呼。");
        }
        let prefix=self.output.join(format!("call-{sequence}"));
        std::fs::write(prefix.with_extension("prompt.json"),serde_json::to_vec_pretty(&prompt).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        let reply=if web { CliRunner.research(config,prompt.to_string(),schema,cancel).await }
            else { StructuredRunner::run(&CliRunner,config,prompt.to_string(),schema,cancel).await };
        match reply {
            Ok((mut value,usage)) => {
                std::fs::write(prefix.with_extension("reply.json"),json!({"response":value,"usage":usage}).to_string()).map_err(|e|e.to_string())?;
                if !self.aliases.is_empty() {
                    let reverse=self.aliases.iter().map(|(k,v)|(v.clone(),k.clone())).collect();
                    replace(&mut value,&reverse,true);
                }
                Ok((value,usage))
            }
            Err(error) => {
                let _=std::fs::write(prefix.with_extension("error.txt"),&error);
                Err(error)
            }
        }
    }
}
impl StructuredRunner for Recorder {
    fn run<'a>(&'a self, config:&'a AiConnectionConfig, prompt:String, schema:Value, cancel:watch::Receiver<bool>) -> StructuredFuture<'a> {
        Box::pin(self.call(config,prompt,schema,cancel,false))
    }
    fn supports_research(&self,_config:&AiConnectionConfig)->bool { self.web && self.aliases.is_empty() }
    fn research<'a>(&'a self, config:&'a AiConnectionConfig,prompt:String,schema:Value,cancel:watch::Receiver<bool>)->StructuredFuture<'a> {
        Box::pin(self.call(config,prompt,schema,cancel,true))
    }
}

#[tokio::main]
async fn main()->Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().skip(1).collect();
    if args.len()<4 { return Err("用法：screening_validation DATA_DIR OUTPUT_DIR AS_OF|live CLI_PATH [--blind] [--web]".into()); }
    let data=Path::new(&args[0]); let output=Path::new(&args[1]);
    std::fs::create_dir_all(output)?;
    let report_path=output.join("report.json");
    if report_path.exists() { println!("已有报告，直接使用：{}",report_path.display()); return Ok(()); }
    if output.join("attempt.json").exists() { return Err("此目录已执行过真实 AI，请查看错误记录；修复后使用新的尝试目录，不覆盖旧记录".into()); }
    let live=args[2]=="live";
    let now=if live { Utc::now() } else { Utc.from_utc_datetime(&NaiveDate::parse_from_str(&args[2],"%Y-%m-%d")?.and_hms_opt(8,1,0).ok_or("日期无效")?) };
    let mut as_of=now.date_naive();
    if live {
        let local=now+Duration::hours(8);
        use chrono::Timelike;
        as_of=local.date_naive(); if local.hour()<16 { as_of-=Duration::days(1); }
        while !biga_lib::utils::date::is_trading_day(as_of) { as_of-=Duration::days(1); }
    }
    let universe:Vec<StockInfo>=serde_json::from_str(&std::fs::read_to_string(data.join("universe.json"))?)?;
    let pool=open_pool(&output.join("snapshot.db")).await?; run_migrations(&pool).await?;
    let mut symbols=Vec::new(); let mut aliases=BTreeMap::new(); let mut dates=std::collections::BTreeSet::new();
    let blind=args.iter().any(|a|a=="--blind");
    for (index,stock) in universe.iter().enumerate() {
        let file=data.join(format!("history-{}.json",stock.symbol));
        if !file.exists() { continue; }
        let mut downloaded:Download=serde_json::from_str(&std::fs::read_to_string(file)?)?;
        downloaded.bars.retain(|b|b.date<=as_of);
        if downloaded.bars.is_empty() { continue; }
        if blind {
            aliases.insert(downloaded.stock.symbol.clone(),format!("100{:03}",index+1));
            aliases.insert(downloaded.stock.name.clone(),format!("候选{:03}",index+1));
        }
        for bar in &downloaded.bars { dates.insert(bar.date); }
        repository::batch_insert_stock_info(&pool,vec![downloaded.stock]).await?;
        repository::batch_insert_historical_data(&stock.symbol,&pool,downloaded.bars).await?;
        let retrieved=downloaded.sources.last().and_then(|s|s["fetched_at"].as_str()).and_then(|s|chrono::DateTime::parse_from_rfc3339(s).ok()).map(|t|t.timestamp()).unwrap_or(Utc::now().timestamp());
        sqlx::query("INSERT OR REPLACE INTO market_query_cache(resource,symbol,expires_at,fetched_at) VALUES('history',?,?,?)")
            .bind(&stock.symbol).bind(i64::MAX).bind(retrieved).execute(&pool).await?;
        for source in downloaded.sources.iter().filter(|_| !blind) {
            let raw=std::fs::read_to_string(data.join(source["raw_file"].as_str().ok_or("缺少原始文件")?))?;
            sqlx::query("INSERT OR IGNORE INTO market_raw_responses(id,provider,resource,symbol,url,raw_json,fetched_at) VALUES(?,'eastmoney','history',?,?,?,?)")
                .bind(source["sha256"].as_str().ok_or("缺少数据哈希")?).bind(&stock.symbol).bind(source["url"].as_str().unwrap_or("")).bind(raw).bind(retrieved).execute(&pool).await?;
        }
        symbols.push(stock.symbol.clone());
    }
    if blind {
        let history:Vec<_>=dates.into_iter().collect();
        for (i,date) in history.iter().enumerate() { aliases.insert(date.to_string(),format!("T-{}",history.len()-1-i)); }
        let mut date=as_of;
        for i in 1..=3 { date=biga_lib::utils::date::get_next_trading_day(date); aliases.insert(date.to_string(),format!("T+{i}")); }
    }
    let mut config=AiConnectionConfig {id:"validation".into(),name:"真实 Codex 联调".into(),provider:Provider::Codex,transport:Transport::Local,executable:args[3].clone(),model:None,host:None,user:None,port:None,identity_file:None,profile:None,reasoning_effort:None};
    if args[3] == "api" { config = AiConnectionConfig::default_api(); }
    println!("{}",biga_lib::ai::process::check_connection(&config).await?);
    let request=ScreeningRequest {connection_id:config.id.clone(),symbols,regenerate:false};
    let attempt=json!({"started_at":Utc::now(),"as_of":as_of,"blind":blind,"web":args.iter().any(|a|a=="--web"),"symbols":request.symbols,"config":config,"data_dir":data});
    std::fs::write(output.join("attempt.json"),serde_json::to_vec_pretty(&attempt)?)?;
    let id=uuid::Uuid::new_v4().to_string();
    sqlx::query("INSERT INTO ai_prediction_jobs(id,symbol,connection_id,request_json,status,stage,created_at) VALUES(?,'@screening',?,?,'preparing','准备真实数据',?)")
        .bind(&id).bind(&config.id).bind(json!(request).to_string()).bind(Utc::now().to_rfc3339()).execute(&pool).await?;
    let mut feedback = Vec::new();
    if let Some(index) = args.iter().position(|a| a == "--feedback") {
        if !live || blind { return Err("历史回放不允许注入当前模拟记录".into()); }
        let path = args.get(index+1).ok_or("--feedback 缺少文件路径")?;
        for line in std::fs::read_to_string(path)?.lines().filter(|l| !l.trim().is_empty()) {
            let row:Value = serde_json::from_str(line)?;
            let available = chrono::DateTime::parse_from_rfc3339(row["label_available_at"].as_str().ok_or("反馈缺少标签可用时间")?)?;
            if available < now { feedback.push(row); }
        }
        if feedback.len() > 20 { feedback.drain(..feedback.len()-20); }
    }
    let runner=Recorder {output:output.to_path_buf(),sequence:AtomicUsize::new(0),aliases,web:args.iter().any(|a|a=="--web"),feedback};
    let (sender,cancel)=watch::channel(false);
    let budget=QueryBudget::new(0);
    let progress_pool=pool.clone(); let progress_id=id.clone();
    let progress=tokio::spawn(async move {
        let mut last=String::new();
        loop {
            if let Ok(job)=biga_lib::ai::service::get_job(&progress_pool,&progress_id).await {
                if job.stage!=last { println!("{}",job.stage); last=job.stage; }
            }
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
    });
    let result=screening::run(&pool,&id,&config,&request,&budget,&runner,&NoUnverifiedData,cancel,None,now).await;
    progress.abort(); drop(sender);
    match result {
        Ok(report) => {
            let report_json=serde_json::to_string_pretty(&report)?;
            std::fs::write(&report_path,&report_json)?;
            sqlx::query("UPDATE ai_prediction_jobs SET status='completed',stage='真实报告校验通过',report_json=? WHERE id=?").bind(report_json).bind(id).execute(&pool).await?;
            println!("真实AI完成：候选{}、有效{}、推荐{}，实际AI请求{}，新行情请求{}",request.symbols.len(),report.candidates.len(),report.selection.picks.len(),runner.sequence.load(Ordering::SeqCst),budget.counts().0);
        }
        Err(error) => {
            std::fs::write(output.join("error.txt"),&error)?;
            sqlx::query("UPDATE ai_prediction_jobs SET status='failed',error=? WHERE id=?").bind(&error).bind(id).execute(&pool).await?;
            return Err(error.into());
        }
    }
    Ok(())
}
