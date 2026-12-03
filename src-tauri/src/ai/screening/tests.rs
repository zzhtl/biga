use super::*;
use crate::{ai::{process::StructuredFuture, types::{Evidence, ForecastPoint, Provider, Transport}}, db::{connection::{open_pool, run_migrations}, models::{HistoricalData, StockInfo}}, services::market_data::{DataReceipt, FetchResult}};
use chrono::{Duration, NaiveDate};
use std::sync::{atomic::{AtomicU32, Ordering}, Mutex};

fn now() -> DateTime<Utc> { DateTime::parse_from_rfc3339("2026-10-29T01:00:00Z").unwrap().with_timezone(&Utc) }
fn stock(symbol: &str) -> StockInfo { StockInfo { symbol:symbol.into(), name:format!("模拟股份{}", &symbol[3..]), exchange:"sh".into() } }
struct FixtureMarket;
impl ScreeningMarket for FixtureMarket {
    async fn universe(&self, pool: &DbPool, _at: DateTime<Utc>) -> Result<focus::Universe,String> {
        let stocks: Vec<StockInfo> = sqlx::query_as("SELECT symbol,name,exchange FROM stock_info ORDER BY symbol")
            .fetch_all(pool).await.map_err(|e|e.to_string())?;
        let stocks: Vec<_> = stocks.into_iter().filter(data::eligible_stock).take(100).collect();
        let sources = stocks.iter().map(|s|(s.symbol.clone(),vec![json!({"index_code":"980112","theme":"测试科技"})])).collect();
        Ok(focus::Universe{stocks,sources})
    }
    async fn intraday(&self, _pool:&DbPool, symbols:&[String], _at:DateTime<Utc>, _budget:&QueryBudget)->Result<intraday::Context,String>{
        Ok(intraday::Context{stocks:symbols.iter().map(|s|(s.clone(),json!({"previous":{"complete":true}}))).collect(),market:json!({"benchmarks":[]}),errors:Default::default()})
    }
}
#[allow(clippy::too_many_arguments)]
async fn run(pool:&DbPool,id:&str,config:&AiConnectionConfig,request:&ScreeningRequest,budget:&QueryBudget,runner:&dyn StructuredRunner,source:&dyn MarketSource,cancel:watch::Receiver<bool>,app:Option<&AppHandle>,now:DateTime<Utc>)->Result<ScreeningReport,String>{
    run_with_market(pool,id,config,request,budget,runner,source,cancel,app,now,&FixtureMarket).await
}

fn history(symbol: &str) -> Vec<HistoricalData> {
    let mut date = completed_session(now());
    let mut dates = Vec::new();
    while dates.len() < 150 {
        if crate::utils::date::is_trading_day(date) { dates.push(date); }
        date -= Duration::days(1);
    }
    dates.reverse();
    dates.into_iter().enumerate().map(|(i,date)| {
        let close = 20.0 + i as f64 * 0.02;
        HistoricalData { symbol:symbol.into(), date, open:close-0.05, close, high:close+0.2, low:close-0.2, volume:1_000_000, amount:close*1_000_000.0, amplitude:2.0, turnover_rate:0.0, volume_ratio:0.0, change_percent:0.1, change:0.02 }
    }).collect()
}

fn receipt() -> DataReceipt { DataReceipt { resource:Resource::History, fetched_at:now().timestamp(), stale:false, warning:None } }
fn config() -> AiConnectionConfig { AiConnectionConfig { id:"test".into(), name:"测试AI".into(), provider:Provider::Codex, transport:Transport::Local, executable:"codex".into(), model:None, host:None, user:None, port:None, identity_file:None, profile:None,reasoning_effort:None } }

#[derive(Default)]
struct Source { calls:AtomicU32, stale:bool, pe:AtomicU32 }
impl MarketSource for Source {
    fn fetch<'a>(&'a self, resource:Resource, symbol:&'a str, budget:&'a QueryBudget) -> FetchResult<'a> {
        Box::pin(async move {
            budget.reserve()?;
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(match resource {
                Resource::History => {
                    let mut bars = history(symbol);
                    if self.stale { bars.pop(); }
                    serde_json::to_value(bars).unwrap()
                }
                // 缺失估值/财务是允许的，但 AI 不能引用为依据。
                Resource::Valuation => json!({"pe":self.pe.load(Ordering::SeqCst)}),
                Resource::Fundamentals => json!([]),
            })
        })
    }
}

fn pick(symbol: &str, score: f64) -> Pick {
    Pick { symbol:symbol.into(), score, score_breakdown:None, thesis:"基于量价的模拟推断".into(), comparison:"趋势与风险综合比较".into(),
        factors:(0..3).map(|_| Evidence { text:"收盘价缓慢走高".into(), sources:vec!["history".into()] }).collect(),
        forecast:(1..=3).map(|day| ForecastPoint { day, lower:20.0, expected:23.0+day as f64*0.1, upper:25.0 }).collect(),
        entry:EntryPlan { low:22.0, high:23.0, stop_loss:21.0, take_profit:24.0, condition:"开盘后确认量价".into(), abandon:"高开超过观察区间时放弃".into() },
        risks:vec!["量价不足".into()], invalidation:vec!["支撑失守".into()] }
}

#[derive(Default)]
struct Runner { prompts:Mutex<Vec<Value>>, foreign:bool, cancel_after_shortlist:Option<watch::Sender<bool>> }
impl StructuredRunner for Runner {
    fn run<'a>(&'a self, _config:&'a AiConnectionConfig, prompt:String, _schema:Value, _cancel:watch::Receiver<bool>) -> StructuredFuture<'a> {
        Box::pin(async move {
            let prompt: Value = serde_json::from_str(&prompt).unwrap();
            let result = if prompt["stage"] == "shortlist" {
                let mut symbols: Vec<_> = prompt["candidates"].as_array().unwrap().iter().take(20).map(|c| c["stock"]["symbol"].as_str().unwrap().to_string()).collect();
                if self.foreign { symbols[0] = "999999".into(); }
                if let Some(sender) = &self.cancel_after_shortlist { sender.send(true).unwrap(); }
                json!({"summary":"比较全池后选取重点股票","symbols":symbols})
            } else {
                let picks: Vec<_> = prompt["research"].as_array().unwrap().iter().take(10).enumerate().map(|(i,d)| scored_pick(d["symbol"].as_str().unwrap(),35.0-i as f64,20.0)).collect();
                json!(Selection { summary:"模拟三日选股".into(), market_risks:vec!["无实时盘口及新闻数据".into()], shortage_reason:String::new(), picks })
            };
            self.prompts.lock().unwrap().push(prompt);
            Ok((result,json!({"input_tokens":100})))
        })
    }
}

async fn database(count: usize) -> (tempfile::TempDir, DbPool, ScreeningRequest) {
    let dir = tempfile::tempdir().unwrap();
    let pool = open_pool(&dir.path().join("screening.db")).await.unwrap();
    run_migrations(&pool).await.unwrap();
    let symbols: Vec<_> = (0..count).map(|i| format!("600{i:03}")).collect();
    repository::batch_insert_stock_info(&pool, symbols.iter().map(|s| stock(s)).collect()).await.unwrap();
    let request = ScreeningRequest { connection_id:"test".into(), symbols, regenerate:false };
    (dir,pool,request)
}
async fn job(pool:&DbPool, id:&str) {
    sqlx::query("INSERT INTO ai_prediction_jobs(id,symbol,connection_id,request_json,status,stage,created_at) VALUES(?,'@screening','test','{}','preparing','','2026-10-29')").bind(id).execute(pool).await.unwrap();
}

#[test]
fn pool_limits_and_aliases_are_enforced() {
    let mut request = ScreeningRequest { connection_id:"test".into(), symbols:(0..10).map(|i| format!("600{i:03}")).collect(), regenerate:false };
    request.symbols.push("sh600000".into());
    normalize_request(&mut request).unwrap();
    assert_eq!(request.symbols.len(),10);
    request.symbols.pop();
    assert!(normalize_request(&mut request).is_err());
    request.symbols=vec!["600000".into();101];
    assert!(normalize_request(&mut request).is_err());
}

#[test]
fn morning_calendar_ignores_incomplete_and_future_bars() {
    let cutoff = completed_session(now());
    assert_eq!(cutoff.to_string(),"2026-10-28");
    assert_eq!(completed_session(DateTime::parse_from_rfc3339("2026-10-08T01:00:00Z").unwrap().with_timezone(&Utc)).to_string(),"2026-09-30");
    let mut bars = history("600000");
    let mut today = bars.last().unwrap().clone();
    today.date = cutoff+Duration::days(1); today.close=1000.0;
    bars.push(today);
    let prepared=prepare_history(&stock("600000"),bars,cutoff).unwrap();
    assert_eq!(prepared.len(),150);
    assert_eq!(prepared.last().unwrap().date,cutoff);
    let friday=NaiveDate::from_ymd_opt(2026,10,30).unwrap();
    assert_eq!(get_next_trading_day(friday).to_string(),"2026-11-02");
}

#[test]
fn stale_suspended_risk_and_recent_basis_change_are_excluded() {
    let cutoff=completed_session(now());
    let mut bars=history("600000"); bars.pop();
    assert!(prepare_history(&stock("600000"),bars,cutoff).unwrap_err().contains("仅截至"));
    let mut bars=history("600000"); bars.last_mut().unwrap().volume=0;
    assert!(prepare_history(&stock("600000"),bars,cutoff).is_err());
    let mut risk=stock("600000"); risk.name="*ST测试".into();
    assert!(prepare_history(&risk,history("600000"),cutoff).is_err());
    let mut otc=stock("400001"); otc.exchange="neeq".into();
    assert!(prepare_history(&otc,history("400001"),cutoff).is_err());
    let mut bars=history("600000"); bars.last_mut().unwrap().change=10.0;
    assert!(prepare_history(&stock("600000"),bars,cutoff).unwrap_err().contains("不足 60"));
}

#[tokio::test]
async fn full_pool_reaches_ai_then_tools_then_ten_with_cache_and_history_isolation() {
    let (_dir,pool,request)=database(100).await;
    let source=Source::default(); let runner=Runner::default();
    let (_sender,cancel)=watch::channel(false);
    job(&pool,"first").await;
    let budget=QueryBudget::new(140);
    let report=run(&pool,"first",&config(),&request,&budget,&runner,&source,cancel.clone(),None,now()).await.unwrap();
    assert_eq!(report.candidates.len(),100);
    assert_eq!(report.details.len(),20);
    assert_eq!(report.selection.picks.len(),1);
    assert_eq!(report.ranking.as_ref().unwrap().len(),10);
    assert_eq!(report.dates,vec!["2026-10-29","2026-10-30"]);
    assert_eq!(report.discipline.as_ref().unwrap()["version"],overnight::VERSION);
    assert_eq!(budget.counts().0,140);
    assert_eq!(source.calls.load(Ordering::SeqCst),140);
    {
        let prompts=runner.prompts.lock().unwrap();
        assert_eq!(prompts.len(),2);
        assert_eq!(prompts[0]["candidates"].as_array().unwrap().len(),100);
        assert_eq!(prompts[1]["research"].as_array().unwrap().len(),20);
        assert_eq!(prompts[0]["candidates"][0]["overnight"]["opening"]["recent_20"]["samples"],20);
        assert_eq!(prompts[1]["research"][0]["technical"]["overnight"]["opening"]["recent_60"]["samples"],60);
        assert!(prompts[1]["opening_rules"].as_str().unwrap().contains("09:45"));
    }
    sqlx::query("UPDATE ai_prediction_jobs SET status='completed',report_json=? WHERE id='first'").bind(serde_json::to_string(&report).unwrap()).execute(&pool).await.unwrap();
    job(&pool,"second").await;
    let second_budget=QueryBudget::new(140);
    let reused=run(&pool,"second",&config(),&request,&second_budget,&runner,&source,cancel.clone(),None,now()).await.unwrap();
    assert_eq!(reused.generated_at,report.generated_at);
    assert_eq!(runner.prompts.lock().unwrap().len(),2,"复用报告不能调用 AI");
    assert_eq!(second_budget.counts().0,0);
    assert!(service::list_jobs(&pool,None).await.unwrap().is_empty());
    assert_eq!(list(&pool).await.unwrap().len(),2);
    source.pe.store(12,Ordering::SeqCst);
    job(&pool,"updated").await;
    let updated_budget=QueryBudget::new(140);
    let updated=run(&pool,"updated",&config(),&request,&updated_budget,&runner,&source,cancel,None,now()+Duration::minutes(16)).await.unwrap();
    assert_eq!(runner.prompts.lock().unwrap().len(),3,"仅重做有补充数据变化的最终比较");
    assert_eq!(updated_budget.counts().0,20,"只刷新过期估值，不新增候选请求");
    assert_eq!(updated.usage.len(),1);
    assert_eq!(updated.details[0].valuation.as_ref().unwrap()["pe"],12.0);
    let mut revised=history("600000"); revised[0].amount+=1.0;
    let (_,snapshot)=analyze_candidate(stock("600000"),revised,receipt()).unwrap();
    assert_ne!(snapshot.data_hash,report.candidates[0].data_hash,"早期数据修订应使缓存失效");
}

#[tokio::test]
async fn quota_error_stops_the_provider_and_hands_data_gaps_to_ai_research() {
    struct QuotaSource(AtomicU32);
    impl MarketSource for QuotaSource {
        fn fetch<'a>(&'a self,_resource:Resource,_symbol:&'a str,budget:&'a QueryBudget)->FetchResult<'a> {
            Box::pin(async move { budget.zhitu_request(||async {
                self.0.fetch_add(1,Ordering::SeqCst);
                Err(crate::error::AppError::ZhituQuotaExhausted)
            }).await })
        }
    }
    #[derive(Default)]
    struct RecoveryRunner { base:Runner, research_prompts:Mutex<Vec<Value>> }
    impl StructuredRunner for RecoveryRunner {
        fn run<'a>(&'a self,config:&'a AiConnectionConfig,prompt:String,schema:Value,cancel:watch::Receiver<bool>)->StructuredFuture<'a> {
            self.base.run(config,prompt,schema,cancel)
        }
        fn supports_research(&self,_config:&AiConnectionConfig)->bool { true }
        fn research<'a>(&'a self,_config:&'a AiConnectionConfig,prompt:String,_schema:Value,_cancel:watch::Receiver<bool>)->StructuredFuture<'a> {
            Box::pin(async move {
                self.research_prompts.lock().unwrap().push(serde_json::from_str(&prompt).unwrap());
                Ok((json!({"summary":"构造的 AI 联网结果：未找到可核实资料","warnings":["数据仍有缺口"],"sources":[]}),json!({"web_searches":[{"results":[]}]})))
            })
        }
    }
    let (_dir,pool,request)=database(10).await;
    for symbol in &request.symbols {
        repository::batch_insert_historical_data(symbol,&pool,history(symbol)).await.unwrap();
        sqlx::query("INSERT INTO market_query_cache(resource,symbol,expires_at,fetched_at) VALUES('history',?,?,?)")
            .bind(symbol).bind(now().timestamp()+86400).bind(now().timestamp()).execute(&pool).await.unwrap();
    }
    job(&pool,"quota-recovery").await;
    let source=QuotaSource(AtomicU32::new(0));let runner=RecoveryRunner::default();let budget=QueryBudget::new(1);
    let (_sender,cancel)=watch::channel(false);
    let report=run(&pool,"quota-recovery",&config(),&request,&budget,&runner,&source,cancel,None,now()).await.unwrap();
    assert_eq!(source.0.load(Ordering::SeqCst),1,"额度错误后不能逐只继续请求其他股票和接口");
    let prompts=runner.research_prompts.lock().unwrap();assert_eq!(prompts.len(),1);
    assert!(prompts[0]["data_gaps"].to_string().contains("HTTP 401"));
    assert!(prompts[0]["data_recovery"].as_str().unwrap().contains("不能凭推断补造"));
    assert!(report.selection.picks.len()<=1);
    assert!(report.web_research.unwrap().warnings.iter().any(|w|w.contains("缺口")));
    drop(prompts);

    // 没有完整日线时仍交给 AI 核查缺口，但不能据此生成选股或成交结果。
    let (_missing_dir,missing_pool,missing_request)=database(10).await;
    job(&missing_pool,"quota-no-history").await;
    let missing_source=QuotaSource(AtomicU32::new(0));let missing_runner=RecoveryRunner::default();
    let (_sender,cancel)=watch::channel(false);
    let error=run(&missing_pool,"quota-no-history",&config(),&missing_request,&QueryBudget::new(1),&missing_runner,&missing_source,cancel,None,now()).await.unwrap_err();
    assert!(error.contains("AI 联网补查已归档"));
    assert_eq!(missing_source.0.load(Ordering::SeqCst),1);
    assert_eq!(missing_runner.research_prompts.lock().unwrap().len(),1);
    assert!(missing_runner.base.prompts.lock().unwrap().is_empty());
    let archived:i64=sqlx::query_scalar("SELECT COUNT(*) FROM ai_research_runs").fetch_one(&missing_pool).await.unwrap();
    assert_eq!(archived,1);
}

#[tokio::test]
async fn insufficient_current_data_never_calls_ai() {
    let (_dir,pool,request)=database(10).await; job(&pool,"stale").await;
    let (_sender,cancel)=watch::channel(false); let runner=Runner::default();
    let error=run(&pool,"stale",&config(),&request,&QueryBudget::new(50),&runner,&Source {stale:true,..Source::default()},cancel,None,now()).await.unwrap_err();
    assert!(error.contains("未调用 AI"));
    assert!(runner.prompts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn foreign_shortlist_and_cancellation_stop_before_supplement() {
    let (_dir,pool,request)=database(10).await; job(&pool,"foreign").await;
    let (sender,cancel)=watch::channel(false); let source=Source::default();
    let runner=Runner {foreign:true,..Runner::default()};
    assert!(run(&pool,"foreign",&config(),&request,&QueryBudget::new(50),&runner,&source,cancel.clone(),None,now()).await.is_err());
    assert_eq!(source.calls.load(Ordering::SeqCst),10);
    job(&pool,"cancel").await;
    let runner=Runner {cancel_after_shortlist:Some(sender),..Runner::default()};
    let error=run(&pool,"cancel",&config(),&request,&QueryBudget::new(50),&runner,&source,cancel,None,now()).await.unwrap_err();
    assert!(error.contains("取消"));
    assert_eq!(runner.prompts.lock().unwrap().len(),1);
    assert_eq!(source.calls.load(Ordering::SeqCst),10);
}

#[test]
fn final_report_rejects_invented_sources_duplicates_prices_and_rank() {
    let (_,snapshot)=analyze_candidate(stock("600000"),history("600000"),receipt()).unwrap();
    let details=vec![snapshot];
    let valid=Selection {summary:"观察名单".into(),market_risks:vec!["风险".into()],shortage_reason:"其余证据不足".into(),picks:vec![pick("600000",80.0)]};
    valid.validate(&details).unwrap();
    let mut report=valid.clone(); report.picks[0].factors[0].sources=vec!["valuation".into()];
    assert!(report.validate(&details).is_err());
    let mut report=valid.clone(); report.picks.push(report.picks[0].clone());
    assert!(report.validate(&details).is_err());
    let mut report=valid.clone(); report.picks[0].entry.stop_loss=30.0;
    assert!(report.validate(&details).is_err());
    let mut report=valid.clone(); report.picks[0].forecast[2].day=4;
    assert!(report.validate(&details).is_err());
    let mut report=valid.clone(); report.picks[0].score=101.0;
    assert!(report.validate(&details).is_err());
    let mut report=valid.clone(); report.picks[0].forecast[2].expected=21.0;
    assert!(report.validate(&details).is_err());
    let mut report=valid; report.picks.clear(); report.validate(&details).unwrap();
    report.shortage_reason.clear(); assert!(report.validate(&details).is_err());
}

fn scored_pick(symbol: &str, profitability: f64, risk: f64) -> Pick {
    let component = |points| ScoreComponent { points, reason:"根据提供的回测与量价事实比较，模拟评分".into() };
    let mut result = pick(symbol, 0.0);
    result.forecast.truncate(2);
    result.score_breakdown = Some(ScoreBreakdown { profitability:component(profitability), risk:component(risk), rebound:component(20.0), liquidity:component(15.0) });
    result
}

#[test]
fn ranking_uses_component_sum_and_stable_ties_then_keeps_only_one_pick() {
    let mut selection = Selection { summary:"模拟比较结果".into(), market_risks:vec!["风险".into()], shortage_reason:"只比较四只".into(),
        picks:vec![scored_pick("600003",20.0,20.0),scored_pick("600002",30.0,20.0),scored_pick("600001",25.0,25.0),scored_pick("600000",25.0,25.0)] };
    selection.picks[0].score = 100.0;
    selection.rank().unwrap();
    assert_eq!(selection.picks.iter().map(|p| p.symbol.as_str()).collect::<Vec<_>>(),vec!["600000","600001","600002","600003"]);
    assert_eq!(selection.picks.iter().map(|p| p.score).collect::<Vec<_>>(),vec![85.0,85.0,85.0,75.0]);
    let details: Vec<_> = selection.picks.iter().map(|p| {
        let (_,mut data)=analyze_candidate(stock(&p.symbol),history(&p.symbol),receipt()).unwrap();
        data.technical["overnight"]["eligible"]=json!(true);
        data
    }).collect();
    selection.validate_overnight(&details,&[]).unwrap();
    let ranking=selection.picks.clone();
    selection.keep_top_pick();
    assert_eq!(ranking.len(),4);
    assert_eq!(selection.picks.len(),1);
    assert_eq!(selection.picks[0].symbol,"600000");
    assert!(selection.summary.contains("不改买第二名"));
    selection.validate_overnight(&details,&[]).unwrap();
}

#[test]
fn only_shanghai_and_shenzhen_mainboard_stocks_are_eligible() {
    for (symbol, exchange) in [("688001","sh"),("300001","sz"),("301001","sz"),("920001","bj"),("900001","sh"),("200001","sz")] {
        let mut info = stock(symbol); info.exchange = exchange.into();
        assert!(prepare_history(&info,history(symbol),completed_session(now())).is_err(),"{symbol}");
    }
    for (symbol, exchange) in [("600000","sh"),("605001","sh"),("000001","sz"),("002001","sz"),("003001","sz")] {
        let mut info = stock(symbol); info.exchange = exchange.into();
        assert!(prepare_history(&info,history(symbol),completed_session(now())).is_ok(),"{symbol}");
    }
}

#[test]
fn component_scores_reject_missing_invalid_or_unexplained_values() {
    let mut selection=Selection { summary:"模拟比较".into(), market_risks:vec!["风险".into()], shortage_reason:"其余不足".into(), picks:vec![scored_pick("600000",30.0,20.0)] };
    for points in [-1.0,40.01,f64::NAN,f64::INFINITY] {
        selection.picks[0].score_breakdown.as_mut().unwrap().profitability.points=points;
        assert!(selection.rank().is_err());
    }
    selection.picks[0]=scored_pick("600000",30.005,20.0);
    selection.rank().unwrap();
    assert_eq!(selection.picks[0].score,85.01);
    selection.picks[0].score_breakdown.as_mut().unwrap().risk.reason=" ".into();
    assert!(selection.rank().is_err());
    let legacy: Pick=serde_json::from_value(json!(pick("600000",80.0))).unwrap();
    assert!(legacy.score_breakdown.is_none(),"旧报告保持可读，不能补造分项");
    selection.picks=vec![legacy];
    assert!(selection.rank().is_err(),"新报告必须具备评分分项");
    selection.picks.clear();
    selection.rank().unwrap();
    selection.keep_top_pick();
    assert!(selection.picks.is_empty(),"评分不能为了凑一只取消空仓");
}

#[test]
fn high_score_still_requires_a_valid_overnight_entry() {
    let (_,snapshot)=analyze_candidate(stock("600000"),history("600000"),receipt()).unwrap();
    let mut selection=Selection { summary:"模拟比较".into(), market_risks:vec!["风险".into()], shortage_reason:"其余不足".into(), picks:vec![scored_pick("600000",40.0,25.0)] };
    selection.rank().unwrap();
    assert_eq!(selection.picks[0].score,100.0);
    selection.picks[0].entry.stop_loss = selection.picks[0].entry.low;
    assert!(selection.validate_overnight(&[snapshot],&[]).is_err());
}

#[tokio::test]
async fn active_job_is_deduplicated_and_recovered_without_starting_a_process() {
    let (_dir,pool,request)=database(10).await;
    service::save_connection(&pool,config()).await.unwrap();
    job(&pool,"active").await;
    sqlx::query("UPDATE ai_prediction_jobs SET request_json=? WHERE id='active'")
        .bind(request_key(&request)).execute(&pool).await.unwrap();
    let state=Arc::new(AiState::default());
    let mut alias=request.clone(); alias.symbols[0]="sh600000".into();
    assert_eq!(start(pool.clone(),state.clone(),None,alias).await.unwrap().id,"active");
    let mut other=request; other.symbols[0]="600999".into();
    assert!(start(pool.clone(),state,None,other).await.unwrap_err().contains("已有选股任务"));
    assert_eq!(list(&pool).await.unwrap().len(),1);
    service::recover_jobs(&pool).await.unwrap();
    assert_eq!(service::get_job(&pool,"active").await.unwrap().status,"interrupted");
}

#[test]
fn overnight_validation_treats_historical_rules_as_reference() {
    let (_,mut snapshot)=analyze_candidate(stock("600000"),history("600000"),receipt()).unwrap();
    snapshot.technical["overnight"]["eligible"]=json!(true);
    let mut chosen=pick("600000",80.0);
    chosen.forecast.truncate(2);
    let mut selection=Selection {summary:"隔夜观察".into(),market_risks:vec!["风险".into()],shortage_reason:"不凑数".into(),picks:vec![chosen]};
    selection.validate_overnight(&[snapshot.clone()],&[]).unwrap();
    selection.picks[0].forecast[1].expected=23.01;
    assert!(selection.validate_overnight(&[snapshot.clone()],&[]).is_ok(),"收益判断由AI综合评估，不设机械阈值");
    selection.picks[0].forecast[1].expected=23.2;
    snapshot.technical["overnight"]["eligible"]=json!(false);
    assert!(selection.validate_overnight(&[snapshot],&[]).is_ok());
}

fn rebound_history() -> Vec<HistoricalData> {
    let mut bars=history("600000");
    for i in 0..bars.len() {
        let close=if i<80 { 40.0-i as f64*0.25 } else if i<135 { 20.0 } else { 20.0-(i-134) as f64*0.15 };
        let previous=if i==0 { close } else { bars[i-1].close };
        bars[i].close=close; bars[i].open=close+0.1; bars[i].high=close+0.2; bars[i].low=close-0.1;
        bars[i].change=close-previous; bars[i].change_percent=(close/previous-1.0)*100.0; bars[i].amount=200_000_000.0;
    }
    let last=bars.last_mut().unwrap();
    last.open=last.close-0.1; last.high=last.close+0.02; last.low=last.close-0.2;
    bars
}

#[test]
fn oversold_requires_stabilization_and_positive_evidence() {
    let bars=rebound_history();
    assert!(overnight::signal(&bars).eligible);
    assert!(!overnight::assess(&bars).eligible,"单个技术买点不等于有盈利证据");
    let mut falling=bars.clone();
    let last=falling.last_mut().unwrap(); last.open=last.close+0.1; last.high=last.close+0.2;
    assert!(!overnight::signal(&falling).eligible,"不能只因超跌接下跌中的股票");
}

#[test]
fn drawdown_uses_only_last_120_bars_and_requires_45_percent() {
    let mut bars=rebound_history();
    let original=overnight::signal(&bars);
    assert!(original.eligible);
    bars[29].high=1000.0;
    assert_eq!(overnight::signal(&bars).high_120d,original.high_120d,"窗口外高点不参与");
    let high=original.high_120d.unwrap();
    let last=bars.last_mut().unwrap();
    last.close=high*0.55; last.open=last.close-0.1; last.high=last.close+0.02; last.low=last.close-0.2;
    assert!(overnight::signal(&bars).eligible,"恰好回撤45%应通过幅度门槛");
    let last=bars.last_mut().unwrap();
    last.close=high*0.551; last.open=last.close-0.1; last.high=last.close+0.02; last.low=last.close-0.2;
    assert!(!overnight::signal(&bars).eligible,"回撤44.9%不够");
    let missing=overnight::signal(&bars[bars.len()-119..]);
    assert!(missing.high_120d.is_none() && !missing.eligible);
}

#[test]
fn split_is_not_mistaken_for_half_price_oversold() {
    let mut bars=history("600000");
    for bar in &mut bars[70..] { bar.open*=0.5; bar.close*=0.5; bar.high*=0.5; bar.low*=0.5; bar.change*=0.5; }
    let prepared=prepare_history(&stock("600000"),bars,completed_session(now())).unwrap();
    assert_eq!(prepared.len(),80);
    let signal=overnight::signal(&prepared);
    assert!(!signal.eligible);
    assert!(signal.high_120d.is_none(),"除权后的新基准不能与旧高点直接相除");
}

#[test]
fn stock_backtest_lags_signal_and_sells_at_next_open_after_costs() {
    let mut bars=rebound_history();
    let mut entry=bars.last().unwrap().clone();
    entry.date=get_next_trading_day(entry.date); entry.open=16.1; entry.close=17.8; entry.high=18.0; entry.low=16.01;
    entry.change=entry.close-bars.last().unwrap().close;
    bars.push(entry.clone());
    let mut exit=entry.clone(); exit.date=get_next_trading_day(entry.date); exit.open=18.0; exit.close=18.1; exit.high=19.5; exit.change=0.3;
    bars.push(exit);
    let result=overnight::assess(&bars);
    assert_eq!(result.full.trades,1);
    let quantity=5600.0;
    let outlay=quantity*17.8+overnight::fee(quantity*17.8,false);
    let expected=(quantity*18.0-overnight::fee(quantity*18.0,true))/outlay-1.0;
    assert!((result.full.average_net_return.unwrap()-expected).abs()<1e-10);
    bars.last_mut().unwrap().high=30.0;
    assert_eq!(overnight::assess(&bars).full.average_net_return,result.full.average_net_return,"不能以次日最高价兑现收益");
    bars.last_mut().unwrap().open=16.02; bars.last_mut().unwrap().close=16.02; bars.last_mut().unwrap().change= -1.78;
    let blocked=overnight::assess(&bars);
    assert_eq!(blocked.full.trades,0);
    assert_eq!(blocked.unresolved,1,"跌停未退出必须保留");
}

#[tokio::test]
async fn automatic_and_watchlist_pools_exclude_risk_names_and_enforce_limit() {
    let (_dir,pool,_request)=database(105).await;
    sqlx::query("UPDATE stock_info SET name='*ST测试' WHERE symbol='600000'").execute(&pool).await.unwrap();
    let stocks=data::stock_pool_from(&pool,"liquid",FixtureMarket.universe(&pool,now()).await.unwrap()).await.unwrap();
    assert_eq!(stocks.len(),100);
    assert!(stocks.iter().all(|s| s.symbol!="600000"));
    sqlx::query("INSERT INTO watchlist(symbol,sort_order) VALUES('600000',0),('600002',1),('600001',2)").execute(&pool).await.unwrap();
    let stocks=data::stock_pool_from(&pool,"watchlist",FixtureMarket.universe(&pool,now()).await.unwrap()).await.unwrap();
    assert_eq!(stocks.iter().map(|s| s.symbol.as_str()).collect::<Vec<_>>(),vec!["600002","600001"]);
    assert!(stock_pool(&pool,"unknown").await.is_err());
}

fn nine_day_history() -> Vec<HistoricalData> {
    let mut bars=history("600000");
    for i in 0..bars.len() {
        let close=if i<141 { 20.0 } else { 20.0-(i-140) as f64*0.15 };
        let previous=if i==0 { close } else { bars[i-1].close };
        bars[i].close=close; bars[i].open=close-0.05; bars[i].high=close+0.02; bars[i].low=close-0.2;
        bars[i].change=close-previous; bars[i].change_percent=(close/previous-1.0)*100.0; bars[i].amount=200_000_000.0;
    }
    bars
}

#[test]
fn nine_declines_is_an_independent_signal_but_needs_stabilization() {
    let bars=nine_day_history();
    let signal=overnight::signal(&bars);
    assert_eq!(signal.decline_streak,9);
    assert_eq!(signal.triggers,vec!["nine_declines"]);
    assert!(signal.eligible);
    assert!(signal.drawdown_120d.unwrap()>-10.0,"无需同时满足高位腰斩");
    let mut falling=bars.clone();
    let last=falling.last_mut().unwrap(); last.open=last.close+0.01;
    assert!(!overnight::signal(&falling).eligible,"九连跌不能绕过止跌确认");
    let mut tenth=bars.last().unwrap().clone();
    tenth.date=get_next_trading_day(tenth.date); tenth.change= -0.15; tenth.close-=0.15;
    tenth.open=tenth.close-0.05; tenth.high=tenth.close+0.02; tenth.low=tenth.close-0.2;
    let mut continued=bars.clone(); continued.push(tenth.clone());
    assert_eq!(overnight::signal(&continued).decline_streak,10);
    assert!(!overnight::signal(&continued).eligible,"不能连续下跌时反复以九连跌为由接刀");
    tenth.change=0.1; tenth.close=bars.last().unwrap().close+0.1;
    tenth.open=tenth.close-0.05; tenth.high=tenth.close+0.02; tenth.low=tenth.close-0.2;
    let mut rebound=bars; rebound.push(tenth);
    let signal=overnight::signal(&rebound);
    assert_eq!(signal.prior_decline_streak,9);
    assert!(signal.eligible,"九连跌后的首个止跌日可观察");
}

#[test]
fn recent_intraday_limit_down_and_missing_session_exclude_nine_day_bet() {
    let mut bars=nine_day_history();
    let bar=&mut bars[145];
    bar.low=((bar.close-bar.change)*0.9*100.0).round()/100.0;
    let signal=overnight::signal(&bars);
    assert!(signal.recent_limit_down);
    assert!(!signal.eligible,"盘中触及跌停、即使收盘打开也排除");
    let mut bars=nine_day_history(); bars.remove(145);
    let signal=overnight::signal(&bars);
    assert!(signal.decline_streak<9,"缺失一个交易日不能当连续九天");
    assert!(!signal.eligible);
}

#[test]
fn recent_opening_evidence_ignores_later_intraday_rally() {
    let mut bars=history("600000");
    let before=overnight::opening_stats(&bars,20);
    assert_eq!(before.samples,20);
    assert_eq!(before.unverified_executions,0);
    assert!(before.mean_net_proxy_return.unwrap()<0.0);
    let previous=bars[bars.len()-2].close;
    let last=bars.last_mut().unwrap();
    last.high=100.0; last.close=99.0; last.change=last.close-previous;
    let after=overnight::opening_stats(&bars,20);
    assert_eq!(after.average_gap,before.average_gap);
    assert_eq!(after.mean_net_proxy_return,before.mean_net_proxy_return,"不能以开盘后上涨改变早盘收益证据");
}

#[test]
fn blocked_open_is_kept_in_gap_risk_and_cannot_be_removed_to_boost_net_mean() {
    let mut bars=history("600000");
    let previous=bars[bars.len()-2].close;
    let last=bars.last_mut().unwrap(); last.open=(previous*0.9*100.0).round()/100.0; last.low=last.open;
    let result=overnight::opening_stats(&bars,20);
    assert_eq!(result.samples,20);
    assert!(result.worst_gap.unwrap() < -0.09);
    assert_eq!(result.unverified_executions,1);
    assert!(result.mean_net_proxy_return.is_none());
    assert!(result.net_positive_rate.is_none());
}
