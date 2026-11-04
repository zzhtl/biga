//! 应用存活期间的脚本调度，配置和每次执行快照持久化到同一数据库。
mod execute;
mod paper;
pub use paper::{trading_pool, initialize as initialize_paper, history as paper_history};
pub mod types;
#[cfg(test)]
mod tests;

use crate::{ai::service::AiState, db::DbPool};
use chrono::{DateTime, Utc};
use std::{collections::HashMap, fs::{File, OpenOptions}, path::Path, sync::{Arc, atomic::{AtomicBool, Ordering}}, time::Duration};
use tokio::sync::{watch, Mutex, Notify};
use tauri::AppHandle;
use types::{Run, Task, TaskView};

#[derive(Clone)]
struct NativeContext { app: Option<AppHandle>, ai_state: Arc<AiState> }

pub struct Scheduler {
    // 同一数据库只允许一个 BigA 进程接管调度，锁随进程退出释放。
    _lock: File,
    active: Mutex<HashMap<String, watch::Sender<bool>>>,
    stopping: AtomicBool,
    finished: Notify,
    native: std::sync::RwLock<Option<NativeContext>>,
}

/// 后台已接管调度时，桌面只查看定时任务，避免第二个进程改写执行状态。
pub struct DesktopScheduler(pub Option<Arc<Scheduler>>);

impl DesktopScheduler {
    pub fn writable(&self) -> Result<&Arc<Scheduler>, String> {
        self.0.as_ref().ok_or_else(|| "后台服务正在管理定时任务，此窗口可查看任务和执行记录".into())
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        // 显式解锁，避免并发启动子进程时尚未 exec 的继承描述符短暂延长锁寿命。
        let _ = self._lock.unlock();
    }
}

impl Scheduler {
    pub async fn open(pool: &DbPool, db_path: &Path) -> Result<Arc<Self>, String> {
        Self::try_open(pool, db_path).await?.ok_or_else(|| "无法接管定时任务，请关闭使用同一数据库的其他 BigA 进程".into())
    }

    pub async fn open_desktop(pool: &DbPool, db_path: &Path) -> Result<DesktopScheduler, String> {
        Ok(DesktopScheduler(Self::try_open(pool, db_path).await?))
    }

    async fn try_open(pool: &DbPool, db_path: &Path) -> Result<Option<Arc<Self>>, String> {
        let lock = OpenOptions::new().read(true).write(true).create(true).truncate(false)
            .open(db_path.with_extension("scheduler.lock")).map_err(|e| e.to_string())?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => return Ok(None),
            Err(error) => return Err(format!("无法打开定时任务锁：{error}")),
        }
        sqlx::query("UPDATE scheduled_task_runs SET status='interrupted',finished_at=?,error='上次 BigA 异常退出，结果未确认，不自动重试' WHERE status='running'")
            .bind(Utc::now().to_rfc3339()).execute(pool).await.map_err(|e| e.to_string())?;
        upgrade_legacy_tasks(pool).await?;
        Ok(Some(Arc::new(Self { _lock: lock, active: Mutex::new(HashMap::new()), stopping: AtomicBool::new(false), finished: Notify::new(), native: std::sync::RwLock::new(None) })))
    }

    pub fn configure_native(&self, app: Option<AppHandle>, ai_state: Arc<AiState>) {
        *self.native.write().expect("定时任务上下文锁未中毒") = Some(NativeContext { app, ai_state });
    }

    pub fn start(self: &Arc<Self>, pool: DbPool) {
        let state = self.clone();
        tauri::async_runtime::spawn(async move {
            let mut timer = tokio::time::interval(Duration::from_secs(5));
            timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                timer.tick().await;
                if state.stopping.load(Ordering::SeqCst) { break; }
                if let Err(error) = state.tick(&pool, Utc::now()).await {
                    eprintln!("定时任务检查失败：{error}");
                }
            }
        });
    }

    pub async fn tick(self: &Arc<Self>, pool: &DbPool, now: DateTime<Utc>) -> Result<(), String> {
        for task in definitions(pool).await? {
            let slot = if task.runner == types::TaskRunner::NativePaperTrading {
                // 仅本地检查账本；即使休眠错过截止分钟，也要取消过期选股并记录未成交。
                if task.enabled && paper::due_action(pool, &task, now).await?.is_some() {
                    Some(now.with_timezone(&types::shanghai()).format("%Y-%m-%dT%H:%M:00+08:00").to_string())
                } else { None }
            } else { task.due_slot(now) };
            if let Some(slot) = slot {
                self.launch(pool, &task.id, Some(slot)).await?;
            }
        }
        Ok(())
    }

    pub async fn save(&self, pool: &DbPool, mut task: Task) -> Result<Task, String> {
        task.name = task.name.trim().to_string();
        if task.runner == types::TaskRunner::NativePaperTrading { task.schedule = types::Schedule::TradingDay; }
        task.validate()?;
        let active = self.active.lock().await;
        if active.contains_key(&task.id) { return Err("请先结束当前执行，再修改任务".into()); }
        if task.id.is_empty() { task.id = uuid::Uuid::new_v4().to_string(); }
        sqlx::query("INSERT INTO scheduled_tasks(id,definition,updated_at) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET definition=excluded.definition,updated_at=excluded.updated_at")
            .bind(&task.id).bind(serde_json::to_string(&task).map_err(|e| e.to_string())?)
            .bind(Utc::now().to_rfc3339()).execute(pool).await.map_err(|e| e.to_string())?;
        Ok(task)
    }

    pub async fn set_enabled(&self, pool: &DbPool, id: &str, enabled: bool) -> Result<(), String> {
        let _active = self.active.lock().await;
        let mut task = definition(pool, id).await?;
        task.enabled = enabled;
        sqlx::query("UPDATE scheduled_tasks SET definition=?,updated_at=? WHERE id=?")
            .bind(serde_json::to_string(&task).map_err(|e| e.to_string())?).bind(Utc::now().to_rfc3339()).bind(id)
            .execute(pool).await.map_err(|e| e.to_string())?;
        Ok(())
    }

    pub async fn delete(&self, pool: &DbPool, id: &str) -> Result<(), String> {
        let active = self.active.lock().await;
        if active.contains_key(id) { return Err("请先结束当前执行，再删除任务".into()); }
        // 执行记录保留，删除任务不删除脚本、账本或报告。
        sqlx::query("DELETE FROM scheduled_tasks WHERE id=?").bind(id).execute(pool).await.map_err(|e| e.to_string())?;
        Ok(())
    }

    pub async fn launch(self: &Arc<Self>, pool: &DbPool, id: &str, slot: Option<String>) -> Result<Option<String>, String> {
        let mut active = self.active.lock().await;
        if self.stopping.load(Ordering::SeqCst) { return Err("BigA 正在退出".into()); }
        if active.contains_key(id) {
            return if slot.is_some() { Ok(None) } else { Err("此任务正在执行，不会重复启动".into()) };
        }
        // 在与编辑/启停共用的锁内重读，避免用过期配置执行刚刚停用的任务。
        let task = definition(pool, id).await?;
        if slot.is_some() && !task.enabled { return Ok(None); }
        if let Some(slot) = &slot {
            let scheduled_at = DateTime::parse_from_rfc3339(slot).map_err(|e| e.to_string())?.with_timezone(&Utc);
            if task.runner == types::TaskRunner::External && task.due_slot(scheduled_at).as_ref() != Some(slot) { return Ok(None); }
        }
        let now = Utc::now();
        let native_action = if task.runner == types::TaskRunner::NativePaperTrading {
            match paper::due_action(pool, &task, now).await? {
                Some(action) => Some(action),
                None => return if slot.is_some() { Ok(None) } else { Err("当前没有待执行的交易阶段；不会重复选股或在交易窗口外成交".into()) },
            }
        } else { None };
        let trigger = if slot.is_some() { "scheduled" } else { "manual" };
        // 内置任务手动与自动执行共用业务时点，重复点击也不能绕过幂等限制。
        let slot = native_action.as_ref().map(|action| action.slot(now)).or(slot)
            .unwrap_or_else(|| format!("manual:{}", uuid::Uuid::new_v4()));
        let run_id = uuid::Uuid::new_v4().to_string();
        let inserted = sqlx::query("INSERT INTO scheduled_task_runs(id,task_id,slot,trigger,started_at,status,definition) VALUES(?,?,?,?,?,'running',?) ON CONFLICT DO NOTHING")
            .bind(&run_id).bind(id).bind(slot).bind(trigger).bind(Utc::now().to_rfc3339())
            .bind(serde_json::to_string(&task).map_err(|e| e.to_string())?)
            .execute(pool).await.map_err(|e| e.to_string())?.rows_affected();
        if inserted == 0 { return Ok(None); }
        let (sender, cancel) = watch::channel(false);
        active.insert(id.to_string(), sender);
        let state = self.clone();
        let pool = pool.clone();
        let result_id = run_id.clone();
        tauri::async_runtime::spawn(async move {
            let result = if task.runner == types::TaskRunner::NativePaperTrading {
                let native = state.native.read().expect("定时任务上下文锁未中毒").clone();
                match native {
                    Some(native) => paper::tick(&pool, &task, &native.ai_state, native.app.as_ref(), Utc::now(), cancel).await,
                    None => execute::Outcome { status: "failed", exit_code: None, stdout: String::new(), stderr: String::new(), error: Some("BigA 内置任务上下文尚未初始化".into()) },
                }
            } else { execute::execute(&task, cancel).await };
            let saved = sqlx::query("UPDATE scheduled_task_runs SET status=?,finished_at=?,exit_code=?,stdout=?,stderr=?,error=? WHERE id=?")
                .bind(result.status).bind(Utc::now().to_rfc3339()).bind(result.exit_code)
                .bind(result.stdout).bind(result.stderr).bind(result.error).bind(run_id).execute(&pool).await;
            if let Err(error) = saved { eprintln!("保存定时任务执行结果失败：{error}"); }
            state.active.lock().await.remove(&task.id);
            state.finished.notify_waiters();
        });
        Ok(Some(result_id))
    }

    pub async fn cancel(&self, id: &str) -> Result<(), String> {
        let active = self.active.lock().await;
        let sender = active.get(id).ok_or("任务当前没有执行")?;
        sender.send(true).map_err(|_| "任务已结束".to_string())
    }

    pub async fn shutdown(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        loop {
            let done = self.finished.notified();
            {
                let active = self.active.lock().await;
                if active.is_empty() { break; }
                for sender in active.values() { let _ = sender.send(true); }
            }
            done.await;
        }
    }
}

pub async fn definitions(pool: &DbPool) -> Result<Vec<Task>, String> {
    let rows: Vec<String> = sqlx::query_scalar("SELECT definition FROM scheduled_tasks ORDER BY updated_at DESC,id")
        .fetch_all(pool).await.map_err(|e| e.to_string())?;
    rows.into_iter().map(|v| serde_json::from_str(&v).map_err(|e| format!("任务配置损坏：{e}"))).collect()
}

async fn definition(pool: &DbPool, id: &str) -> Result<Task, String> {
    let row: String = sqlx::query_scalar("SELECT definition FROM scheduled_tasks WHERE id=?").bind(id)
        .fetch_optional(pool).await.map_err(|e| e.to_string())?.ok_or("任务不存在")?;
    serde_json::from_str(&row).map_err(|e| format!("任务配置损坏：{e}"))
}

pub async fn history(pool: &DbPool, task_id: Option<&str>) -> Result<Vec<Run>, String> {
    sqlx::query_as("SELECT * FROM scheduled_task_runs WHERE (? IS NULL OR task_id=?) ORDER BY started_at DESC,id DESC LIMIT 100")
        .bind(task_id).bind(task_id).fetch_all(pool).await.map_err(|e| e.to_string())
}

pub async fn list(pool: &DbPool) -> Result<Vec<TaskView>, String> {
    let mut views = Vec::new();
    for task in definitions(pool).await? {
        let last_run = sqlx::query_as("SELECT * FROM scheduled_task_runs WHERE task_id=? ORDER BY started_at DESC,id DESC LIMIT 1")
            .bind(&task.id).fetch_optional(pool).await.map_err(|e| e.to_string())?;
        let next_run = if task.runner == types::TaskRunner::NativePaperTrading {
            paper::next_run(pool, &task, Utc::now()).await?
        } else { task.next_run(Utc::now()) };
        views.push(TaskView { next_run, task, last_run });
    }
    Ok(views)
}

/// 导入现有实验只读取计划，不执行脚本，也不改变账本。
pub fn paper_template(project: &Path) -> Result<Task, String> {
    let _ = project;
    let local = chrono::Utc::now().with_timezone(&types::shanghai()).date_naive();
    let mut date = local;
    let mut buy_dates = Vec::new();
    while buy_dates.len() < 10 {
        if crate::utils::date::is_trading_day(date) { buy_dates.push(date); }
        date += chrono::Duration::days(1);
    }
    let task = Task {
        id: "native-paper-trading".into(), name: "10 日尾买早卖模拟（BigA 内置）".into(), enabled: false,
        schedule: types::Schedule::TradingDay,
        // 由账本在十个有效观察日结算后停用，避免日历截止截断末笔退出或补测。
        start_date: Some(buy_dates[0].to_string()), end_date: None,
        executable: String::new(), args: Vec::new(), working_directory: String::new(), input_json: String::new(), timeout_seconds: 3600,
        runner: types::TaskRunner::NativePaperTrading,
    };
    task.validate()?;
    Ok(task)
}

async fn upgrade_legacy_tasks(pool: &DbPool) -> Result<(), String> {
    let rows: Vec<(String, String)> = sqlx::query_as("SELECT id,definition FROM scheduled_tasks")
        .fetch_all(pool).await.map_err(|e| e.to_string())?;
    for (id, raw) in rows {
        let Ok(mut task) = serde_json::from_str::<Task>(&raw) else { continue; };
        if task.runner == types::TaskRunner::External && raw.contains("paper_trading.py") {
            task.runner = types::TaskRunner::NativePaperTrading;
            task.executable.clear(); task.args.clear(); task.working_directory.clear(); task.input_json.clear();
        }
        if task.runner == types::TaskRunner::NativePaperTrading && !matches!(task.schedule, types::Schedule::TradingDay) {
            task.schedule = types::Schedule::TradingDay;
            sqlx::query("UPDATE scheduled_tasks SET definition=?,updated_at=? WHERE id=?")
                .bind(serde_json::to_string(&task).map_err(|e| e.to_string())?).bind(Utc::now().to_rfc3339()).bind(id)
                .execute(pool).await.map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
