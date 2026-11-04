CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id TEXT PRIMARY KEY,
    definition TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scheduled_task_runs (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    slot TEXT NOT NULL,
    trigger TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    exit_code INTEGER,
    stdout TEXT NOT NULL DEFAULT '',
    stderr TEXT NOT NULL DEFAULT '',
    error TEXT,
    definition TEXT NOT NULL,
    UNIQUE(task_id, slot)
);

CREATE UNIQUE INDEX IF NOT EXISTS scheduled_task_running
ON scheduled_task_runs(task_id) WHERE status = 'running';

CREATE INDEX IF NOT EXISTS scheduled_task_history
ON scheduled_task_runs(task_id, started_at DESC);

CREATE TABLE IF NOT EXISTS native_paper_state (
    task_id TEXT PRIMARY KEY,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
