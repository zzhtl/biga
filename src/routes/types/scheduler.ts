export type Schedule =
  | { kind: 'trading_day' }
  | { kind: 'interval'; minutes: number }
  | { kind: 'weekly'; times: string[]; weekdays: number[] };

export type TaskRunner = 'external' | 'native_paper_trading';

export interface ScheduledTask {
  id: string;
  name: string;
  enabled: boolean;
  schedule: Schedule;
  start_date: string | null;
  end_date: string | null;
  executable: string;
  args: string[];
  working_directory: string;
  input_json: string;
  timeout_seconds: number;
  runner?: TaskRunner;
}

export interface ScheduledRun {
  id: string;
  task_id: string;
  slot: string;
  trigger: 'scheduled' | 'manual';
  started_at: string;
  finished_at: string | null;
  status: 'running' | 'succeeded' | 'failed' | 'timed_out' | 'cancelled' | 'interrupted';
  exit_code: number | null;
  stdout: string;
  stderr: string;
  error: string | null;
  definition: string;
}

export interface ScheduledTaskView {
  task: ScheduledTask;
  next_run: string | null;
  last_run: ScheduledRun | null;
}

export interface PaperTradeRecord {
  task_id: string;
  task_name: string;
  date: string;
  status: string;
  reason: string | null;
  screening_job_id: string | null;
  symbol: string | null;
  name: string | null;
  quantity: number | null;
  entry_at: string | null;
  entry_price: number | null;
  planned_exit: string | null;
  exit_at: string | null;
  exit_price: number | null;
  buy_costs: number | null;
  sell_costs: number | null;
  net_pnl: number | null;
  net_return: number | null;
}
