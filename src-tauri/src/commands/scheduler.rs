use crate::{db::DbPool, scheduler::{self, DesktopScheduler, types::{Run, Task, TaskView}}};
use std::path::Path;
use tauri::State;

#[tauri::command]
pub async fn list_scheduled_tasks(pool: State<'_, DbPool>) -> Result<Vec<TaskView>, String> {
    scheduler::list(&pool).await
}

#[tauri::command]
pub async fn save_scheduled_task(task: Task, pool: State<'_, DbPool>, scheduler: State<'_, DesktopScheduler>) -> Result<Task, String> {
    scheduler.writable()?.save(&pool, task).await
}

#[tauri::command]
pub async fn set_scheduled_task_enabled(id: String, enabled: bool, pool: State<'_, DbPool>, scheduler: State<'_, DesktopScheduler>) -> Result<(), String> {
    scheduler.writable()?.set_enabled(&pool, &id, enabled).await
}

#[tauri::command]
pub async fn delete_scheduled_task(id: String, pool: State<'_, DbPool>, scheduler: State<'_, DesktopScheduler>) -> Result<(), String> {
    scheduler.writable()?.delete(&pool, &id).await
}

#[tauri::command]
pub async fn run_scheduled_task(id: String, pool: State<'_, DbPool>, scheduler: State<'_, DesktopScheduler>) -> Result<Option<String>, String> {
    scheduler.writable()?.launch(&pool, &id, None).await
}

#[tauri::command]
pub async fn cancel_scheduled_task(id: String, scheduler: State<'_, DesktopScheduler>) -> Result<(), String> {
    scheduler.writable()?.cancel(&id).await
}

#[tauri::command]
pub fn is_scheduler_read_only(scheduler: State<'_, DesktopScheduler>) -> bool { scheduler.inner().0.is_none() }

#[tauri::command]
pub async fn list_scheduled_task_runs(task_id: Option<String>, pool: State<'_, DbPool>) -> Result<Vec<Run>, String> {
    scheduler::history(&pool, task_id.as_deref()).await
}

#[tauri::command]
pub async fn list_paper_trade_records(task_id: Option<String>, pool: State<'_, DbPool>) -> Result<Vec<scheduler::types::PaperRecord>, String> {
    scheduler::paper_history(&pool, task_id.as_deref()).await
}

#[tauri::command]
pub async fn get_paper_task_template(project: String, pool: State<'_, DbPool>) -> Result<Task, String> {
    let template = scheduler::paper_template(Path::new(&project))?;
    Ok(scheduler::definitions(&pool).await?.into_iter().find(|t| t.id == template.id).unwrap_or(template))
}
