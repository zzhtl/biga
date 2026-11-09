import type { AiReport } from './ai';
import type { StockInfo } from './index';

export interface VolumePriceSession {
  second_retest?: unknown;
  date: string; through: string; complete: boolean; points: number; missing_minutes?: number; basis_warning?: string;
  open: number; last: number; change_pct: number | null; from_open_pct: number | null;
  high: number; high_at: string; low: number; low_at: string; from_high_pct: number | null;
  volume_lots: number; amount: number; same_time_volume_ratio: number | null; same_time_amount_ratio: number | null;
  vwap: number | null; above_vwap_pct: number | null; minutes_above_vwap_fraction: number | null;
  afternoon: { from: string; through: string; change_pct: number | null; same_interval_volume_ratio: number | null } | null;
  last_30_minutes: { from: string; through: string; change_pct: number | null; same_interval_volume_ratio: number | null };
  checkpoints: Array<{ time: string; price: number; same_time_volume_ratio: number | null; vwap: number | null }>;
}

export interface VolumePriceEvidence {
  previous: VolumePriceSession; current: VolumePriceSession | null;
  limitation: string; source?: { url: string; sha256: string; fetched_at: string };
}

export interface VolumePriceBreadth { scope: string; covered: number; advancing: number; declining: number; price_up_volume_up: number; above_vwap: number }

export interface ScreeningCandidate {
  stock: StockInfo;
  as_of: string;
  close: number;
  change_3d: number;
  change_5d: number;
  change_20d: number;
  average_amount_20d: number;
  technical: Record<string, unknown> & { volume_price?: VolumePriceEvidence; focus?: Array<{ theme: string; index_code: string; index_name: string; as_of: string; url: string; sha256: string }> };
  warnings: string[];
  overnight?: {
    reference_only?: boolean;
    signal: { eligible: boolean; score: number; drawdown_20d: number; high_120d?: number | null; drawdown_120d?: number | null; decline_streak?: number; prior_decline_streak?: number; recent_limit_down?: boolean; triggers?: string[]; change_5d: number; rsi14: number; close_location: number; reasons: string[] };
    full: OvernightSample;
    recent: OvernightSample;
    recent_from: string;
    unresolved: number;
    deferred_exits: number;
    eligible: boolean;
    reasons: string[];
    profit?: {
      conservative_net_return: number | null;
      stressed_net_return: number | null;
      mean_without_best: number | null;
      downside_tail_mean: number | null;
      historical_win_interval: [number, number] | null;
      expected_exit_price: number | null;
      max_entry_price: number | null;
      profitability_points: number;
      walk_forward_trades: number;
      walk_forward_net_mean: number | null;
      limitation: string;
    } | null;
    opening?: {
      recent_20: OpeningStats;
      recent_60: OpeningStats;
      limitation: string;
    } | null;
  } | null;
}

export interface OpeningStats {
  sessions: number;
  samples: number;
  average_gap: number | null;
  worst_gap: number | null;
  mean_net_proxy_return: number | null;
  net_positive_rate: number | null;
  unverified_executions: number;
}

export interface OvernightSample {
  trades: number;
  win_rate: number | null;
  average_net_return: number | null;
  worst_net_return: number | null;
}

export interface ScreeningPick {
  symbol: string;
  score: number;
  score_breakdown?: {
    profitability: { points: number; reason: string };
    risk: { points: number; reason: string };
    rebound: { points: number; reason: string };
    liquidity: { points: number; reason: string };
  } | null;
  thesis: string;
  comparison: string;
  factors: AiReport['assessment']['factors'];
  forecast: AiReport['assessment']['forecast'];
  entry: { low: number; high: number; stop_loss: number; take_profit: number; condition: string; abandon: string };
  risks: string[];
  invalidation: string[];
}

export interface ScreeningReport {
  connection_name: string;
  provider: 'openai' | 'claude' | 'codex';
  model: string;
  generated_at: string;
  usage?: unknown[];
  as_of: string;
  dates: string[];
  requested_symbols: string[];
  candidates: ScreeningCandidate[];
  excluded: Array<{ symbol: string; reason: string }>;
  market_context?: { benchmarks: Array<{ symbol: string; name: string; evidence: VolumePriceEvidence }>; previous_breadth: VolumePriceBreadth; current_breadth: VolumePriceBreadth; rules: string } | null;
  shortlist: { summary: string; symbols: string[] };
  details: AiReport['snapshot'][];
  selection: { summary: string; market_risks: string[]; shortage_reason: string; picks: ScreeningPick[] };
  discipline?: { version: string; reference_only?: boolean; focus?: string; volume_price?: string; daily_pick_limit?: number; oversold?: string; prediction_target?: string; entry_window: string; exit_window: string; execution: string; backtest: string; costs: string; position: string; sample: string } | null;
  ranking?: ScreeningPick[] | null;
  web_research?: {
    summary: string;
    fetched_at: number;
    expires_at: number;
    cache_hit: boolean;
    sources: Array<{ symbol: string; title: string; url: string; excerpt: string; interpretation: string; artifact_id: string; content_kind: string }>;
    warnings: string[];
  } | null;
}
