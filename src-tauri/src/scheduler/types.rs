use chrono::{DateTime, Datelike, Duration, FixedOffset, NaiveDate, NaiveTime, Timelike, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskRunner {
    External,
    NativePaperTrading,
}

impl Default for TaskRunner {
    fn default() -> Self { Self::External }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Schedule {
    TradingDay,
    Interval { minutes: u32 },
    Weekly { times: Vec<String>, weekdays: Vec<u32> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub schedule: Schedule,
    pub start_date: Option<String>,
    pub end_date: Option<String>,
    pub executable: String,
    pub args: Vec<String>,
    pub working_directory: String,
    /// 非空时通过标准输入传给脚本，不拼接到 shell 命令中。
    pub input_json: String,
    pub timeout_seconds: u32,
    #[serde(default)]
    pub runner: TaskRunner,
}

impl Task {
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() || self.name.chars().count() > 100 {
            return Err("任务名称需为 1–100 字".into());
        }
        if self.id.len() > 100 || self.executable.contains('\0') {
            return Err("任务标识或可执行文件无效".into());
        }
        if self.runner == TaskRunner::External && self.executable.trim().is_empty() {
            return Err("任务可执行文件不能为空".into());
        }
        if self.runner == TaskRunner::External {
            let directory = std::path::Path::new(&self.working_directory);
            if !directory.is_absolute() || !directory.is_dir() {
                return Err("工作目录必须是已存在的绝对路径".into());
            }
        }
        if !(1..=86400).contains(&self.timeout_seconds) {
            return Err("超时需为 1–86400 秒".into());
        }
        if self.args.len() > 100 || self.args.iter().any(|v| v.contains('\0') || v.len() > 8192) {
            return Err("脚本参数过多、过长或包含无效字符".into());
        }
        if self.input_json.len() > 65536 {
            return Err("JSON 配置不能超过 64 KiB".into());
        }
        if !self.input_json.trim().is_empty() {
            serde_json::from_str::<serde_json::Value>(&self.input_json)
                .map_err(|e| format!("JSON 配置无效：{e}"))?;
        }
        match &self.schedule {
            Schedule::TradingDay if self.runner != TaskRunner::NativePaperTrading => {
                return Err("交易日流程仅用于内置模拟交易".into());
            }
            Schedule::Interval { minutes } if !(1..=1440).contains(minutes) => {
                return Err("执行间隔需为 1–1440 分钟".into());
            }
            Schedule::Weekly { times, weekdays } => {
                if times.is_empty() || times.len() > 24 || times.iter().any(|t| {
                    t.len() != 5 || NaiveTime::parse_from_str(t, "%H:%M").is_err()
                }) {
                    return Err("请填写 1–24 个 HH:MM 格式的执行时间".into());
                }
                if weekdays.is_empty() || weekdays.iter().any(|v| !(1..=7).contains(v)) {
                    return Err("请至少选择一个有效的星期".into());
                }
            }
            _ => {}
        }
        for date in [&self.start_date, &self.end_date].into_iter().flatten() {
            if date.len() != 10 || NaiveDate::parse_from_str(date, "%Y-%m-%d").is_err() {
                return Err("有效日期需为 YYYY-MM-DD".into());
            }
        }
        if let (Some(start), Some(end)) = (&self.start_date, &self.end_date) {
            if start > end { return Err("结束日期不能早于开始日期".into()); }
        }
        Ok(())
    }

    /// 只检查当前北京时间分钟，不追补应用退出或休眠期间错过的执行。
    pub fn due_slot(&self, now: DateTime<Utc>) -> Option<String> {
        if !self.enabled { return None; }
        let local = now.with_timezone(&shanghai());
        let date = local.format("%Y-%m-%d").to_string();
        if self.start_date.as_ref().is_some_and(|d| date < *d)
            || self.runner == TaskRunner::External && self.end_date.as_ref().is_some_and(|d| date > *d) {
            return None;
        }
        let due = if self.runner == TaskRunner::NativePaperTrading {
            crate::utils::date::is_trading_day(local.date_naive())
                && ((570..=585).contains(&(local.hour() * 60 + local.minute()))
                    || (855..=897).contains(&(local.hour() * 60 + local.minute())))
        } else { match &self.schedule {
            Schedule::TradingDay => false,
            Schedule::Interval { minutes } => *minutes > 0 &&
                (local.hour() * 60 + local.minute()).is_multiple_of(*minutes),
            Schedule::Weekly { times, weekdays } =>
                weekdays.contains(&local.weekday().number_from_monday())
                    && times.contains(&local.format("%H:%M").to_string()),
        }};
        due.then(|| local.format("%Y-%m-%dT%H:%M:00+08:00").to_string())
    }

    pub fn next_run(&self, now: DateTime<Utc>) -> Option<String> {
        if !self.enabled { return None; }
        let mut next = now.with_second(0)?.with_nanosecond(0)? + Duration::minutes(1);
        if let Some(start) = &self.start_date {
            let midnight = NaiveDate::parse_from_str(start, "%Y-%m-%d").ok()?
                .and_hms_opt(0, 0, 0)?.and_local_timezone(shanghai()).single()?.with_timezone(&Utc);
            next = next.max(midnight);
        }
        for _ in 0..(8 * 1440) {
            if let Some(slot) = self.due_slot(next) { return Some(slot); }
            next += Duration::minutes(1);
        }
        None
    }
}

pub fn shanghai() -> FixedOffset { FixedOffset::east_opt(8 * 3600).expect("北京时间偏移有效") }

#[derive(Debug, Clone, Serialize, Deserialize, sqlx::FromRow)]
pub struct Run {
    pub id: String,
    pub task_id: String,
    pub slot: String,
    pub trigger: String,
    pub started_at: String,
    pub finished_at: Option<String>,
    pub status: String,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub error: Option<String>,
    pub definition: String,
}

#[derive(Serialize)]
pub struct TaskView {
    pub task: Task,
    pub next_run: Option<String>,
    pub last_run: Option<Run>,
}

#[derive(Serialize)]
pub struct PaperRecord {
    pub task_id: String,
    pub task_name: String,
    pub date: String,
    pub status: String,
    pub reason: Option<String>,
    pub screening_job_id: Option<String>,
    pub symbol: Option<String>,
    pub name: Option<String>,
    pub quantity: Option<f64>,
    pub entry_at: Option<String>,
    pub entry_price: Option<f64>,
    pub planned_exit: Option<String>,
    pub exit_at: Option<String>,
    pub exit_price: Option<f64>,
    pub buy_costs: Option<f64>,
    pub sell_costs: Option<f64>,
    pub net_pnl: Option<f64>,
    pub net_return: Option<f64>,
}
