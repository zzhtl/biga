use super::*;
use crate::db::connection::{open_pool, run_migrations};
use types::Schedule;

fn instant(value: &str) -> DateTime<Utc> { value.parse().unwrap() }

fn task(directory: &Path) -> Task {
    Task {
        id: String::new(), name: "构造测试任务".into(), enabled: true,
        schedule: Schedule::Weekly { times: vec!["14:15".into()], weekdays: vec![1, 2, 3, 4, 5] },
        start_date: Some("2026-11-02".into()), end_date: Some("2026-11-13".into()),
        executable: "/bin/sh".into(), args: vec!["-c".into(), "printf completed".into()],
        working_directory: directory.to_string_lossy().into_owned(), input_json: String::new(), timeout_seconds: 5,
        runner: types::TaskRunner::External,
    }
}

async fn fixture() -> (tempfile::TempDir, DbPool, Arc<Scheduler>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tasks.db");
    let pool = open_pool(&path).await.unwrap();
    run_migrations(&pool).await.unwrap();
    let scheduler = Scheduler::open(&pool, &path).await.unwrap();
    (dir, pool, scheduler)
}

async fn finished(pool: &DbPool, scheduler: &Scheduler, id: &str) -> Run {
    tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            if !scheduler.active.lock().await.contains_key(id) {
                let runs = history(pool, Some(id)).await.unwrap();
                if let Some(run) = runs.first() { return run.clone(); }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }).await.expect("测试脚本应结束")
}

#[test]
fn schedule_uses_beijing_time_and_respects_dates_weekdays_and_pause() {
    let mut task = task(Path::new("."));
    let now = instant("2026-11-02T06:15:59Z");
    assert_eq!(task.due_slot(now).as_deref(), Some("2026-11-02T14:15:00+08:00"));
    assert!(task.due_slot(instant("2026-11-02T06:16:00Z")).is_none());
    assert!(task.due_slot(instant("2026-11-07T06:15:00Z")).is_none());
    assert!(task.due_slot(instant("2026-11-16T06:15:00Z")).is_none());
    assert!(task.due_slot(instant("2026-10-30T06:15:00Z")).is_none());
    assert_eq!(task.next_run(instant("2026-11-06T06:16:00Z")).as_deref(), Some("2026-11-09T14:15:00+08:00"));
    assert_eq!(task.next_run(instant("2026-10-01T00:00:00Z")).as_deref(), Some("2026-11-02T14:15:00+08:00"));
    task.enabled = false;
    assert!(task.due_slot(now).is_none());
    assert!(task.next_run(now).is_none());
}

#[test]
fn interval_starts_at_local_midnight_and_does_not_backfill() {
    let mut task = task(Path::new("."));
    task.schedule = Schedule::Interval { minutes: 7 };
    assert!(task.due_slot(instant("2026-11-01T16:07:00Z")).is_some());
    assert!(task.due_slot(instant("2026-11-01T16:08:00Z")).is_none());
    assert_eq!(task.next_run(instant("2026-11-01T16:08:00Z")).as_deref(), Some("2026-11-02T00:14:00+08:00"));
}

#[tokio::test]
async fn invalid_configuration_is_not_saved() {
    let (dir, pool, scheduler) = fixture().await;
    for change in ["interval", "date", "time", "weekdays", "input", "directory", "timeout"] {
        let mut invalid = task(dir.path());
        match change {
            "interval" => invalid.schedule = Schedule::Interval { minutes: 0 },
            "date" => invalid.end_date = Some("2026-11-01".into()),
            "time" => invalid.schedule = Schedule::Weekly { times: vec!["25:00".into()], weekdays: vec![1] },
            "weekdays" => invalid.schedule = Schedule::Weekly { times: vec!["14:15".into()], weekdays: vec![] },
            "input" => invalid.input_json = "{".into(),
            "directory" => invalid.working_directory = "relative".into(),
            _ => invalid.timeout_seconds = 0,
        }
        assert!(scheduler.save(&pool, invalid).await.is_err(), "{change}");
    }
    assert!(definitions(&pool).await.unwrap().is_empty());
    assert!(history(&pool, None).await.unwrap().is_empty());
}

#[tokio::test]
async fn legacy_python_paper_task_is_upgraded_to_the_native_runner() {
    let (dir, pool, scheduler) = fixture().await;
    let legacy = serde_json::json!({
        "id":"legacy-paper","name":"10 日尾买早卖模拟","enabled":true,
        "schedule":{"kind":"interval","minutes":1},"start_date":"2026-11-02","end_date":"2026-11-13",
        "executable":"/usr/bin/python3","args":["scripts/paper_trading.py","tick"],
        "working_directory":"/old/project","input_json":"","timeout_seconds":3600
    });
    sqlx::query("INSERT INTO scheduled_tasks(id,definition,updated_at) VALUES(?,?,?)")
        .bind("legacy-paper").bind(legacy.to_string()).bind("2026-11-01T00:00:00Z").execute(&pool).await.unwrap();
    drop(scheduler);
    let reopened = Scheduler::open(&pool, &dir.path().join("tasks.db")).await.unwrap();
    let task = definitions(&pool).await.unwrap().into_iter().find(|task| task.id == "legacy-paper").unwrap();
    assert_eq!(task.runner, types::TaskRunner::NativePaperTrading);
    assert!(task.executable.is_empty() && task.args.is_empty() && task.working_directory.is_empty());
    assert!(task.enabled);
    reopened.shutdown().await;
}

#[tokio::test]
async fn database_lock_blocks_a_second_scheduler_and_recovers_interrupted_runs() {
    let (dir, pool, scheduler) = fixture().await;
    assert!(Scheduler::open(&pool, &dir.path().join("tasks.db")).await.is_err());
    sqlx::query("INSERT INTO scheduled_task_runs(id,task_id,slot,trigger,started_at,status,definition) VALUES('abandoned','task','slot','scheduled','2026-11-02','running','{}')").execute(&pool).await.unwrap();
    drop(scheduler);
    let reopened = Scheduler::open(&pool, &dir.path().join("tasks.db")).await.unwrap();
    let run = history(&pool, None).await.unwrap().remove(0);
    assert_eq!(run.status, "interrupted");
    assert!(run.error.unwrap().contains("不自动重试"));
    reopened.shutdown().await;
}

#[tokio::test]
async fn desktop_can_view_an_owned_database_without_recovering_or_stopping_background_runs() {
    let (dir, pool, owner) = fixture().await;
    sqlx::query("INSERT INTO scheduled_task_runs(id,task_id,slot,trigger,started_at,status,definition) VALUES('live','task','slot','scheduled','2026-11-03','running','{}')").execute(&pool).await.unwrap();
    let viewer = Scheduler::open_desktop(&pool,&dir.path().join("tasks.db")).await.unwrap();
    assert!(viewer.0.is_none()); assert!(viewer.writable().is_err());
    assert_eq!(history(&pool,None).await.unwrap()[0].status,"running");
    drop(viewer);
    assert!(!owner.stopping.load(Ordering::SeqCst));
    assert!(Scheduler::open(&pool,&dir.path().join("tasks.db")).await.is_err());
    drop(owner);
    let standalone = Scheduler::open_desktop(&pool,&dir.path().join("tasks.db")).await.unwrap();
    assert!(standalone.writable().is_ok());
    assert_eq!(history(&pool,None).await.unwrap()[0].status,"interrupted");
    standalone.writable().unwrap().shutdown().await;
}

#[cfg(unix)]
#[tokio::test]
async fn repeated_ticks_and_restarts_execute_a_slot_once_and_preserve_history() {
    let (dir, pool, scheduler) = fixture().await;
    let saved = scheduler.save(&pool, task(dir.path())).await.unwrap();
    assert!(history(&pool, None).await.unwrap().is_empty(), "保存不执行脚本");
    let now = instant("2026-11-02T06:15:00Z");
    let (first, second) = tokio::join!(scheduler.tick(&pool, now), scheduler.tick(&pool, now));
    first.unwrap(); second.unwrap();
    let result = finished(&pool, &scheduler, &saved.id).await;
    assert_eq!(result.status, "succeeded");
    assert_eq!(result.stdout, "completed");
    assert_eq!(result.exit_code, Some(0));
    drop(scheduler);
    let scheduler = Scheduler::open(&pool, &dir.path().join("tasks.db")).await.unwrap();
    scheduler.tick(&pool, now).await.unwrap();
    assert_eq!(history(&pool, None).await.unwrap().len(), 1);
    scheduler.set_enabled(&pool, &saved.id, false).await.unwrap();
    scheduler.tick(&pool, instant("2026-11-03T06:15:00Z")).await.unwrap();
    assert_eq!(history(&pool, None).await.unwrap().len(), 1);
    scheduler.delete(&pool, &saved.id).await.unwrap();
    assert!(list(&pool).await.unwrap().is_empty());
    assert_eq!(history(&pool, None).await.unwrap().len(), 1);
}

#[cfg(unix)]
#[tokio::test]
async fn manual_execution_passes_json_and_literal_arguments_and_records_nonzero_exit() {
    let (dir, pool, scheduler) = fixture().await;
    let mut definition = task(dir.path());
    definition.enabled = false;
    definition.input_json = "{\"budget\":50000}".into();
    definition.args = vec!["-c".into(), "cat; printf '%s' \"$1\"; printf problem >&2; exit 7".into(), "task".into(), "a space; $(touch NEVER)".into()];
    let saved = scheduler.save(&pool, definition).await.unwrap();
    scheduler.launch(&pool, &saved.id, None).await.unwrap();
    let result = finished(&pool, &scheduler, &saved.id).await;
    assert_eq!(result.status, "failed");
    assert_eq!(result.exit_code, Some(7));
    assert_eq!(result.stdout, "{\"budget\":50000}a space; $(touch NEVER)");
    assert_eq!(result.stderr, "problem");
    assert!(!dir.path().join("NEVER").exists());
    assert_eq!(serde_json::from_str::<Task>(&result.definition).unwrap().input_json, saved.input_json);
}

#[cfg(unix)]
#[tokio::test]
async fn running_task_cannot_overlap_or_change_and_shutdown_cancels_it() {
    let (dir, pool, scheduler) = fixture().await;
    let mut definition = task(dir.path());
    definition.args = vec!["-c".into(), "sleep 30 & wait".into()];
    let saved = scheduler.save(&pool, definition).await.unwrap();
    scheduler.launch(&pool, &saved.id, None).await.unwrap();
    assert!(scheduler.launch(&pool, &saved.id, None).await.is_err());
    assert!(scheduler.save(&pool, saved.clone()).await.is_err());
    assert!(scheduler.delete(&pool, &saved.id).await.is_err());
    scheduler.set_enabled(&pool, &saved.id, false).await.unwrap();
    assert!(scheduler.active.lock().await.contains_key(&saved.id), "停用计划不隐式杀当前任务");
    scheduler.shutdown().await;
    assert_eq!(finished(&pool, &scheduler, &saved.id).await.status, "cancelled");
    assert!(scheduler.launch(&pool, &saved.id, None).await.is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn timeout_failure_and_output_limit_are_visible() {
    let (dir, pool, scheduler) = fixture().await;
    let mut definition = task(dir.path());
    definition.timeout_seconds = 1;
    definition.args = vec!["-c".into(), "printf started; sleep 30".into()];
    let saved = scheduler.save(&pool, definition).await.unwrap();
    scheduler.launch(&pool, &saved.id, None).await.unwrap();
    let result = finished(&pool, &scheduler, &saved.id).await;
    assert_eq!(result.status, "timed_out");
    assert_eq!(result.stdout, "started");
    let mut next = saved;
    next.args = vec!["-c".into(), "head -c 90000 /dev/zero".into()];
    scheduler.save(&pool, next.clone()).await.unwrap();
    scheduler.launch(&pool, &next.id, None).await.unwrap();
    let result = finished(&pool, &scheduler, &next.id).await;
    assert_eq!(result.status, "succeeded");
    assert!(result.stdout.len() < 66000);
    assert!(result.stdout.contains("已截断"));
}

#[cfg(unix)]
#[tokio::test]
async fn application_loop_dispatches_without_frontend_or_manual_tick() {
    let (dir, pool, scheduler) = fixture().await;
    let mut definition = task(dir.path());
    definition.start_date = None;
    definition.end_date = None;
    definition.schedule = Schedule::Interval { minutes: 1 };
    let saved = scheduler.save(&pool, definition).await.unwrap();
    scheduler.start(pool.clone());
    let run = finished(&pool, &scheduler, &saved.id).await;
    assert_eq!(run.trigger, "scheduled");
    assert_eq!(run.status, "succeeded");
    scheduler.shutdown().await;
}
