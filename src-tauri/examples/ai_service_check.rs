//! 对隔离的真实数据库副本调用应用生产AI入口，保存实际报告，不执行模拟买卖。
use biga_lib::{ai::{service::{self, AiState}, types::{AiConnectionConfig, AiPredictionRequest}},
    db::connection::{open_pool, run_migrations}};
use serde_json::json;
use std::{fs, path::Path, sync::Arc};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tauri::async_runtime::set(tokio::runtime::Handle::current());
    let args:Vec<String>=std::env::args().skip(1).collect();
    if args.len()!=4 {return Err("用法：ai_service_check DATABASE_COPY SYMBOL CONFIG OUTPUT_DIR".into());}
    let output=Path::new(&args[3]);fs::create_dir_all(output)?;
    if output.join("attempt.json").exists() {return Err("已经调用过真实入口，不自动重复".into());}
    let pool=open_pool(Path::new(&args[0])).await?;run_migrations(&pool).await?;
    let mut config:AiConnectionConfig=serde_json::from_slice(&fs::read(&args[2])?)?;
    config.id="rules-service-check".into();config.name="新量价规则真实入口核验".into();
    let config=service::save_connection(&pool,config).await?;
    fs::write(output.join("attempt.json"),serde_json::to_vec_pretty(&json!({"started_at":chrono::Utc::now(),"symbol":args[1],"config":config,"production_entry":"ai::service::start"}))?)?;
    let state=Arc::new(AiState::default());
    let job=service::start(pool.clone(),state,None,AiPredictionRequest{symbol:args[1].clone(),connection_id:config.id,days:2,regenerate:true}).await?;
    let mut previous=String::new();
    loop {
        let current=service::get_job(&pool,&job.id).await?;
        if current.stage!=previous {println!("{}",current.stage);previous=current.stage.clone();}
        if current.status=="completed" {
            let text=current.report_json.as_deref().ok_or("没有实际报告")?;
            let report:serde_json::Value=serde_json::from_str(text)?;
            fs::write(output.join("report.json"),serde_json::to_vec_pretty(&report)?)?;
            println!("{}",json!({"status":"completed","job_id":job.id,"as_of":report["snapshot"]["as_of"],"rules":report["snapshot"]["technical"]["volume_price_setups"],"summary":report["assessment"]["summary"]}));
            break;
        }
        if matches!(current.status.as_str(),"failed"|"cancelled"|"interrupted") {
            fs::write(output.join("error.json"),serde_json::to_vec_pretty(&json!({"job_id":job.id,"status":current.status,"error":current.error}))?)?;
            return Err(current.error.unwrap_or(current.status).into());
        }
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    }
    pool.close().await;
    Ok(())
}
