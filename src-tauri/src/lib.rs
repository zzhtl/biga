//! Biga 股票预测应用
//! 
//! 基于 Tauri 的股票分析和预测工具

// 核心模块
pub mod config;
pub mod error;
pub mod utils;

// 数据层
pub mod db;
pub mod api;

// 业务模块
pub mod discipline;
pub mod prediction;
pub mod services;
pub mod ai;
pub mod scheduler;

// 命令层
mod commands;

// CSV 处理
mod csv;

use db::connection::{find_database_path, open_pool, run_migrations};
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(
            tauri_plugin_log::Builder::new()
                .targets([
                    tauri_plugin_log::Target::new(tauri_plugin_log::TargetKind::Stdout),
                    tauri_plugin_log::Target::new(tauri_plugin_log::TargetKind::LogDir { file_name: None }),
                    tauri_plugin_log::Target::new(tauri_plugin_log::TargetKind::Webview),
                ])
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            commands::scheduler::list_scheduled_tasks,
            commands::scheduler::is_scheduler_read_only,
            commands::scheduler::save_scheduled_task,
            commands::scheduler::set_scheduled_task_enabled,
            commands::scheduler::delete_scheduled_task,
            commands::scheduler::run_scheduled_task,
            commands::scheduler::cancel_scheduled_task,
            commands::scheduler::list_scheduled_task_runs,
            commands::scheduler::list_paper_trade_records,
            commands::scheduler::get_paper_task_template,
            commands::ai::list_ai_connections,
            commands::ai::save_ai_connection,
            commands::ai::delete_ai_connection,
            commands::ai::check_ai_connection,
            commands::ai::start_ai_prediction,
            commands::ai::cancel_ai_prediction,
            commands::ai::get_ai_prediction,
            commands::ai::list_ai_predictions,
            commands::ai::get_ai_screening_pool,
            commands::ai::start_ai_screening,
            commands::ai::list_ai_screenings,
            // 股票列表命令
            commands::stock_list::get_stock_list,
            // 股票信息命令
            commands::stock::get_stock_infos,
            commands::stock::refresh_stock_infos,
            // 实时数据命令
            commands::stock_realtime::get_realtime_data,
            // 历史数据命令
            commands::stock_historical::get_historical_data,
            commands::stock_historical::refresh_historical_data,
            // 预测命令
            commands::stock_prediction::train_stock_prediction_model,
            commands::stock_prediction::predict_stock_price,
            commands::stock_prediction::list_stock_prediction_models,
            commands::stock_prediction::delete_stock_prediction_model,
            commands::stock_prediction::train_candle_model,
            commands::stock_prediction::predict_with_candle,
            commands::stock_prediction::predict_candle_price_simple,
            commands::stock_prediction::retrain_candle_model,
            commands::stock_prediction::evaluate_candle_model,
            commands::stock_prediction::run_model_backtest,
            commands::stock_prediction::get_optimization_suggestions,
            commands::stock_prediction::get_multi_timeframe_signals,
            commands::stock_prediction::get_latest_multi_timeframe_signal,
            commands::stock_prediction::analyze_multi_timeframe_prediction_value,
            commands::stock_prediction::predict_with_professional_strategy,
            commands::stock_prediction::predict_with_technical_only,
            commands::stock_prediction::cross_sectional_ranking,
            commands::stock_prediction::get_valuation_context,
            // 收藏池命令
            commands::watchlist::get_watchlist_overview,
            commands::watchlist::add_to_watchlist,
            commands::watchlist::remove_from_watchlist,
            commands::watchlist::get_watchlist_symbols,
            commands::watchlist::comprehensive_predict,
            // 交易纪律命令
            commands::discipline::get_discipline_account,
            commands::discipline::save_discipline_account,
            commands::discipline::get_discipline_positions,
            commands::discipline::check_buy_discipline,
            commands::discipline::open_discipline_position,
            commands::discipline::record_discipline_trade,
            commands::discipline::resolve_discipline_event,
            commands::discipline::get_discipline_review,
            // 安全设置命令
            commands::settings::get_api_token_status,
            commands::settings::save_api_token,
            commands::settings::clear_api_token,
            commands::settings::test_api_token
        ])
        .setup(|app| {
            tauri::async_runtime::block_on(async {
                // 库文件位置：已有库优先（开发时就在 src-tauri/db 下，不搬家）。
                // 都没有时——debug 构建落在 CWD 的 db/，保持 `bun run tauri dev` 的习惯；
                // release 构建落到系统应用数据目录，因为装机后进程 CWD 是用户双击时
                // 所在的目录，往那儿写会到处撒 db 文件夹，换个地方启动还看不到自己的持仓。
                let db_path = match find_database_path() {
                    Some(path) => path,
                    None if cfg!(debug_assertions) => std::env::current_dir()
                        .expect("应能读取当前工作目录")
                        .join("db/stock_data.db"),
                    None => app
                        .path()
                        .app_data_dir()
                        .expect("应能解析应用数据目录")
                        .join("stock_data.db"),
                };

                let pool = open_pool(&db_path)
                    .await
                    .expect("Failed to create database pool");

                // 迁移脚本已编进二进制（见 db::connection::MIGRATIONS），不再读盘——
                // 装机后 migrations/ 不在 CWD 里，原来的读盘写法会静默跳过、一张表都不建。
                run_migrations(&pool).await.expect("数据库迁移失败");
                // 预测 / 训练等模块拿不到 Tauri State，登记后它们复用同一个池、同一个库文件
                db::connection::register_app_pool(pool.clone());

                let ai_state = std::sync::Arc::new(ai::service::AiState::default());
                let scheduler = scheduler::Scheduler::open_desktop(&pool, &db_path).await.expect("定时任务初始化失败");
                if let Some(owner) = &scheduler.0 {
                    ai::service::recover_jobs(&pool).await.expect("AI 任务恢复失败");
                    owner.configure_native(Some(app.handle().clone()), ai_state.clone());
                    owner.start(pool.clone());
                }
                app.manage(scheduler);
                app.manage(ai_state);

                app.manage(pool);
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app, event| {
            if let tauri::RunEvent::ExitRequested { .. } = event {
                tauri::async_runtime::block_on(async {
                    if let Some(ai_state) = app.try_state::<std::sync::Arc<ai::service::AiState>>() {
                        let ids = {
                            let jobs = ai_state.running.lock().await;
                            for sender in jobs.values() { let _ = sender.send(true); }
                            jobs.keys().cloned().collect::<Vec<_>>()
                        };
                        let _ = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                            while !ai_state.running.lock().await.is_empty() {
                                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                            }
                        }).await;
                        if let Some(pool) = app.try_state::<db::DbPool>() {
                            for id in ids {
                                let _ = sqlx::query("UPDATE ai_prediction_jobs SET status='cancelled',stage='桌面窗口关闭，任务已取消',error='任务随窗口关闭取消' WHERE id=? AND status IN ('preparing','running')")
                                    .bind(id).execute(&*pool).await;
                            }
                        }
                    }
                    if let Some(scheduler) = app.try_state::<scheduler::DesktopScheduler>() {
                        if let Some(owner) = &scheduler.inner().0 { owner.shutdown().await; }
                    }
                });
            }
        });
}
