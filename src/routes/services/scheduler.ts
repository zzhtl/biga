import { invokeCommand } from './core';
import type { ScheduledTask, ScheduledTaskView, ScheduledRun, PaperTradeRecord } from '../types/scheduler';

export const listScheduledTasks = () => invokeCommand<ScheduledTaskView[]>('list_scheduled_tasks');
export const isSchedulerReadOnly = () => invokeCommand<boolean>('is_scheduler_read_only');
export const saveScheduledTask = (task: ScheduledTask) => invokeCommand<ScheduledTask>('save_scheduled_task', { task });
export const setScheduledTaskEnabled = (id: string, enabled: boolean) => invokeCommand<void>('set_scheduled_task_enabled', { id, enabled });
export const deleteScheduledTask = (id: string) => invokeCommand<void>('delete_scheduled_task', { id });
export const runScheduledTask = (id: string) => invokeCommand<string | null>('run_scheduled_task', { id });
export const cancelScheduledTask = (id: string) => invokeCommand<void>('cancel_scheduled_task', { id });
export const listScheduledTaskRuns = (taskId: string | null = null) => invokeCommand<ScheduledRun[]>('list_scheduled_task_runs', { taskId });
export const listPaperTradeRecords = (taskId: string | null = null) => invokeCommand<PaperTradeRecord[]>('list_paper_trade_records', { taskId });
export const getPaperTaskTemplate = (project: string) => invokeCommand<ScheduledTask>('get_paper_task_template', { project });
