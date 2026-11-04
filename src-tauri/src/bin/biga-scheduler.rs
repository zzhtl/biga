//! 无桌面会话的常驻调度入口，复用桌面版的调度、AI 与模拟记账实现。
use biga_lib::{ai::service::{self, AiState}, db::connection::{open_pool, run_migrations}, scheduler::Scheduler};
use std::{path::Path, sync::Arc};

fn escaped(value: &serde_json::Value) -> String {
    if value.is_null() { return "—".into(); }
    let text = value.as_str().map(str::to_owned).unwrap_or_else(|| value.to_string());
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn money(value: &serde_json::Value) -> String { value.as_f64().map(|v|format!("{v:.2}")).unwrap_or_else(||"—".into()) }

fn status(value: &serde_json::Value) -> String {
    match value.as_str() {
        Some("scheduled")=>"已排期".into(), Some("running")=>"观察中".into(), Some("completed")=>"已结束".into(),
        Some("cash")=>"策略空仓".into(), Some("bought")=>"已买入".into(), Some("closed")=>"按时平仓".into(),
        Some("closed_late")=>"超时平仓".into(), Some("invalid")=>"无效日，需补测".into(),
        Some("selecting")=>"AI 与工具选股中".into(), Some("ready")=>"选股完成，等待尾盘".into(),
        Some("exit_overdue")=>"未按时卖出，持仓保留".into(), _=>escaped(value),
    }
}

fn report_html(value: &serde_json::Value) -> String {
    let mut html = String::from("<!doctype html><html lang=zh-CN><meta charset=utf-8><meta http-equiv=refresh content=60><title>BigA 模拟交易</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:32px auto}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{width:100%}</style><h1>10 个有效交易日 · 尾买早卖模拟</h1><p>北京时间 14:50–14:57 买入，次一交易日 09:30 开始卖出，09:45 前完成。只做模拟，不向券商下单。无效日补测，全部实际记录的盈亏保留。</p>");
    html.push_str(&format!("<p>服务检查时间：{}（UTC）</p>",escaped(&value["checked_at"])));
    if let Some(books) = value["books"].as_array() {
        for item in books {
            let book = &item["book"];
            let net_return = book["final_net_return"].as_f64().map(|r|format!("{:.2}%",r*100.0)).unwrap_or_else(||"待完成".into());
            html.push_str(&format!("<p>状态：{}；有效日：{} / 10；无效日：{}；现金：{} 元；累计已实现净盈亏：{} 元。</p><p>末笔预计退出日：{}；最终净收益率：{}。空仓不代表已验证盈利。</p><table><tr><th>交易日 / 结果</th><th>股票 / 股数</th><th>买入价 / 时间</th><th>卖出价 / 时间</th><th>买 / 卖费用</th><th>净盈亏 / 收益率</th><th>说明</th></tr>",status(&book["status"]),escaped(&book["valid_days"]),escaped(&book["invalid_days"]),money(&book["cash"]),money(&book["realized_pnl"]),escaped(&book["final_exit_date"]),net_return));
            if let Some(records) = value["records"].as_array() {
                for record in records.iter().filter(|record| record["task_id"] == item["task_id"]) {
                    let rate = record["net_return"].as_f64().map(|rate| format!("{:.2}%", rate * 100.0)).unwrap_or_else(|| "—".into());
                    html.push_str(&format!("<tr><td>{}<br>{}</td><td>{} {}<br>{}</td><td>{}<br>{}</td><td>{}<br>{}</td><td>{} / {}</td><td>{}<br>{}</td><td>{}</td></tr>",escaped(&record["date"]),status(&record["status"]),escaped(&record["name"]),escaped(&record["symbol"]),escaped(&record["quantity"]),money(&record["entry_price"]),escaped(&record["entry_at"]),money(&record["exit_price"]),escaped(&record["exit_at"]),money(&record["buy_costs"]),money(&record["sell_costs"]),money(&record["net_pnl"]),rate,escaped(&record["reason"])));
                }
            }
            html.push_str("</table>");
            if let Some(error) = book["errors"].as_array().and_then(|errors| errors.last()) { html.push_str(&format!("<p>最近一次异常（历史记录）：{} {}</p>",escaped(&error["at"]),escaped(&error["error"]))); }
        }
    }
    html.push_str("<p><a href=status.json>完整计划、持仓、逐笔费用及报价来源</a></p></html>");
    html
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let database = std::env::args().nth(1).ok_or("用法：biga-scheduler DATABASE_PATH")?;
    let report = std::env::args().nth(2);
    tauri::async_runtime::set(tokio::runtime::Handle::current());
    let pool = open_pool(Path::new(&database)).await?;
    run_migrations(&pool).await?;
    let scheduler = Scheduler::open(&pool, Path::new(&database)).await?;
    service::recover_jobs(&pool).await?;
    let ai = Arc::new(AiState::default());
    scheduler.configure_native(None, ai.clone());
    scheduler.start(pool.clone());
    println!("BigA {} release={} 调度已启动：{}；Asia/Shanghai；仅模拟交易", env!("CARGO_PKG_VERSION"), !cfg!(debug_assertions), database);
    let stop = async {
        #[cfg(unix)]
        {
            let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
            tokio::select! { result = tokio::signal::ctrl_c() => result?, _ = terminate.recv() => {} }
        }
        #[cfg(not(unix))]
        tokio::signal::ctrl_c().await?;
        Ok::<(),std::io::Error>(())
    };
    tokio::pin!(stop);
    let mut heartbeat = tokio::time::interval(std::time::Duration::from_secs(30));
    loop {
        tokio::select! {
            result = &mut stop => { result?; break; }
            _ = heartbeat.tick() => {
                if let Some(path) = &report {
                    let result = async {
                        let rows: Vec<(String,String)> = sqlx::query_as("SELECT task_id,state_json FROM native_paper_state").fetch_all(&pool).await?;
                        let books = rows.into_iter().map(|(id,raw)| Ok(serde_json::json!({"task_id":id,"book":serde_json::from_str::<serde_json::Value>(&raw)?}))).collect::<Result<Vec<_>,serde_json::Error>>()?;
                        let value = serde_json::json!({"checked_at":chrono::Utc::now().to_rfc3339(),"version":env!("CARGO_PKG_VERSION"),"release":!cfg!(debug_assertions),"tasks":biga_lib::scheduler::list(&pool).await?,"books":books,"records":biga_lib::scheduler::paper_history(&pool,None).await?});
                        let temporary = format!("{path}.tmp");
                        std::fs::write(&temporary,serde_json::to_vec_pretty(&value)?)?;
                        std::fs::rename(temporary,path)?;
                        let html = Path::new(path).with_file_name("report.html");
                        let temporary = html.with_extension("html.tmp");
                        std::fs::write(&temporary,report_html(&value))?;
                        std::fs::rename(temporary,html)?;
                        Ok::<(),Box<dyn std::error::Error>>(())
                    }.await;
                    if let Err(error) = result { eprintln!("模拟报告导出失败：{error}"); }
                }
            }
        }
    }
    for sender in ai.running.lock().await.values() { let _ = sender.send(true); }
    scheduler.shutdown().await;
    pool.close().await;
    println!("BigA 调度已停止");
    Ok(())
}
