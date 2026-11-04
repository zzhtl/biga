//! 隔夜纪律由北京时间和建仓日期决定，盈亏、目标价及 AI 判断不能延长退出时限。
use chrono::{DateTime, Duration, NaiveDate, Timelike, Utc};
use serde::{Deserialize, Serialize};
use crate::utils::date::{get_next_trading_day, is_trading_day};
use super::types::{item, DisciplineAction, DisciplineCategory, DisciplineItem};
use crate::prediction::types::RiskLevel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OvernightClock {
    pub date: String,
    pub checked_at: String,
    pub entry_window_open: bool,
    pub entry_message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OvernightExit {
    pub exit_date: String,
    pub deadline: String,
    pub status: String,
    pub message: String,
}

pub fn clock(now: DateTime<Utc>) -> OvernightClock {
    let local = now + Duration::hours(8);
    let minute = local.hour() * 60 + local.minute();
    let open = is_trading_day(local.date_naive()) && (890..897).contains(&minute);
    OvernightClock { date:local.date_naive().to_string(), checked_at:now.to_rfc3339(), entry_window_open:open,
        entry_message:if open { "尾盘观察窗口：只执行今日有效计划，价格或账户风险条件未满足则空仓" } else { "非尾盘买入时段：只做研究，不执行新买入" }.into() }
}

pub fn entry_blocks(now: DateTime<Utc>, unexited: bool, has_position: bool) -> Vec<DisciplineItem> {
    let clock = clock(now);
    let mut items = Vec::new();
    if !clock.entry_window_open {
        items.push(item("ENTRY_OVERNIGHT_WINDOW", DisciplineCategory::Entry, RiskLevel::High, DisciplineAction::Blocked,
            "不在尾盘买入窗口", "只允许北京时间交易日 14:50–14:57 执行新买入计划；不能因盘中上涨提前追入。",
            vec![format!("核实时间 {}，北京时间日期 {}", clock.checked_at, clock.date)]));
    }
    if unexited {
        items.push(item("ENTRY_OVERNIGHT_UNEXITED", DisciplineCategory::Portfolio, RiskLevel::High, DisciplineAction::Blocked,
            "先处理未完成早盘退出的旧仓", "旧仓未退出前不新增持仓；不能通过加仓或换股回避退出纪律。", vec![]));
    }
    if has_position && !unexited {
        items.push(item("ENTRY_OVERNIGHT_SINGLE_PICK", DisciplineCategory::Portfolio, RiskLevel::High, DisciplineAction::Blocked,
            "已有持仓，不新增第二只或加仓", "每天只选择一只股票，现有持仓按次日早盘退出计划执行，不临时扩大交易。", vec![]));
    }
    items
}

pub fn exit(open_date: NaiveDate, now: DateTime<Utc>) -> OvernightExit {
    let local = now + Duration::hours(8);
    let exit_date = get_next_trading_day(open_date);
    let minute = local.hour() * 60 + local.minute();
    let (status, message) = if local.date_naive() <= open_date {
        ("t1_locked", "今日买入受 T+1 限制；已固定下一交易日早盘退出，不加仓摊低成本")
    } else if local.date_naive() < exit_date || (local.date_naive() == exit_date && minute < 570) {
        ("scheduled", "等待预定早盘退出时段，不因盈利预期修改截止时间")
    } else if local.date_naive() == exit_date && minute < 585 {
        ("exit_now", "进入优先退出时段：无论盈亏，争取 09:45 前完成退出，不等待后续盘中上涨")
    } else if local.date_naive() == exit_date && minute < 600 {
        ("exit_urgent", "已过优先退出窗口：立即处理未完成卖出，10:00 为硬截止，不因价格或盈利预期继续等待")
    } else {
        ("overdue", "持仓已超过早盘退出时限：优先处理；停牌或跌停无法卖出时如实记录，不把被动滞留改为长期持有")
    };
    OvernightExit { exit_date:exit_date.to_string(), deadline:format!("{exit_date} 10:00 北京时间（优先 09:45 前）"), status:status.into(), message:message.into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn utc(value: &str) -> DateTime<Utc> { DateTime::parse_from_rfc3339(value).unwrap().with_timezone(&Utc) }
    #[test]
    fn entry_uses_shanghai_time_and_excludes_weekends_and_auction() {
        assert!(!clock(utc("2026-10-29T06:49:59Z")).entry_window_open);
        assert!(clock(utc("2026-10-29T06:50:00Z")).entry_window_open);
        assert!(!clock(utc("2026-10-29T06:57:00Z")).entry_window_open);
        assert!(!clock(utc("2026-10-31T06:52:00Z")).entry_window_open);
        assert!(entry_blocks(utc("2026-10-29T06:52:00Z"),false,false).is_empty());
        assert_eq!(entry_blocks(utc("2026-10-29T06:52:00Z"),true,true)[0].code,"ENTRY_OVERNIGHT_UNEXITED");
        assert_eq!(entry_blocks(utc("2026-10-29T06:40:00Z"),false,false)[0].code,"ENTRY_OVERNIGHT_WINDOW");
        assert_eq!(entry_blocks(utc("2026-10-29T06:52:00Z"),false,true)[0].code,"ENTRY_OVERNIGHT_SINGLE_PICK");
    }
    #[test]
    fn next_session_exit_cannot_be_extended_by_profit_or_holiday() {
        let opened=NaiveDate::from_ymd_opt(2026,10,30).unwrap();
        assert_eq!(exit(opened,utc("2026-10-30T07:00:00Z")).status,"t1_locked");
        assert_eq!(exit(opened,utc("2026-11-02T01:29:59Z")).status,"scheduled");
        assert_eq!(exit(opened,utc("2026-11-02T01:30:00Z")).status,"exit_now");
        assert_eq!(exit(opened,utc("2026-11-02T01:45:00Z")).status,"exit_urgent");
        assert_eq!(exit(opened,utc("2026-11-02T01:59:59Z")).status,"exit_urgent");
        assert_eq!(exit(opened,utc("2026-11-02T02:00:00Z")).status,"overdue");
        assert_eq!(exit(opened,utc("2026-11-03T00:00:00Z")).status,"overdue");
        let holiday=NaiveDate::from_ymd_opt(2026,9,30).unwrap();
        assert_eq!(exit(holiday,utc("2026-10-01T02:00:00Z")).exit_date,"2026-10-08");
    }
}
