use crate::{
    data::*,
    strategy::{sum, Rates},
};
use anyhow::{ensure, Context, Result};
use chrono::{Months, NaiveDate};
use num_rational::BigRational;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Serialize, Deserialize)]
pub struct Position {
    pub code: String,
    pub date: String,
    pub entry: f64,
    pub entry_cost: f64,
    pub quantity: i64,
    pub due: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_quantity: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tier_changes: Vec<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dividends: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_signal: Option<Value>,
    #[serde(flatten)]
    pub extra: Map<Value>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Book {
    pub cash: f64,
    pub position: Option<Position>,
    #[serde(default)]
    pub strength_stop_fills: Map<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub receivables: Vec<Value>,
}
impl Default for Book {
    fn default() -> Self {
        Self {
            cash: 50000.,
            position: None,
            strength_stop_fills: Map::new(),
            receivables: vec![],
        }
    }
}
impl Position {
    fn outlay(&self) -> f64 {
        self.entry * self.entry_quantity.unwrap_or(self.quantity) as f64 + self.entry_cost
    }
    pub fn stop(&self) -> Result<f64> {
        Ok(
            (cents(self.entry)? * self.entry_quantity.unwrap_or(self.quantity) * 94
                / (100 * self.quantity)) as f64
                / 100.,
        )
    }
    fn distributions(&self, day: &str) -> Result<(f64, f64)> {
        let gross = sum(self.dividends.iter().filter_map(|e| e["gross"].as_f64()));
        if gross == 0. {
            return Ok((0., 0.));
        }
        let bought = NaiveDate::parse_from_str(&self.date, "%Y-%m-%d")?;
        let sale = NaiveDate::parse_from_str(day, "%Y-%m-%d")?;
        let rate = if sale <= bought + Months::new(1) {
            0.2
        } else if sale <= bought + Months::new(12) {
            0.1
        } else {
            0.
        };
        Ok((gross, round(gross * rate, 2)))
    }
}
pub fn credit_payments(book: &mut Book, day: &str) -> Result<()> {
    for event in &book.receivables {
        if string(event, "pay_date")? <= day {
            book.cash += number(event, "gross")?
        }
    }
    book.receivables
        .retain(|e| e["pay_date"].as_str().is_some_and(|d| d > day));
    Ok(())
}
pub fn distributions(
    book: &mut Book,
    market: &Market,
    day: &str,
    previous: f64,
    reference: f64,
) -> Result<()> {
    credit_payments(book, day)?;
    let Some(pos) = book.position.as_mut() else {
        return Ok(());
    };
    if pos.dividends.iter().any(|d| d["day"] == day) {
        return Ok(());
    }
    let mut matches = vec![];
    for a in market
        .actions
        .iter()
        .filter(|a| a["code"] == pos.code && a["exit_date"] == day)
    {
        let record = string(a, "date")?;
        if pos.date.as_str() > record || record >= day {
            continue;
        }
        let cash = number(a, "cash_per_share")?;
        let ratio = number(a, "reserve_ratio")?;
        let theoretical = (previous - a["reference_cash_per_share"].as_f64().unwrap_or(cash))
            / (1. + a["reference_reserve_ratio"].as_f64().unwrap_or(ratio));
        ensure!(
            string(a, "announced_date")? <= record
                && (theoretical - reference).abs() <= 0.00500001
                && ratio >= 0.
                && cash >= 0.,
            "{day} {} 权益条款与参考前收不符",
            pos.code
        );
        matches.push(a);
    }
    let Some(a) = matches.first() else {
        ensure!(
            (previous - reference).abs() <= 0.005001,
            "{day} {} 持仓权益待核",
            pos.code
        );
        return Ok(());
    };
    ensure!(
        matches.iter().all(|b| [
            "cash_per_share",
            "reserve_ratio",
            "pay_date",
            "shares_available_date"
        ]
        .iter()
        .all(|k| b[*k] == a[*k])),
        "公司行动冲突"
    );
    let cash = number(a, "cash_per_share")?;
    let ratio = number(a, "reserve_ratio")?;
    let old = pos.quantity;
    let exact = old as f64 * (1. + ratio);
    let qty = exact.round() as i64;
    ensure!((exact - qty as f64).abs() < 1e-7, "转增零股待核");
    if ratio > 0. {
        pos.entry_quantity.get_or_insert(old);
        pos.quantity = qty;
        if let Some(o) = pos.exit_signal.as_mut() {
            o["quantity"] = json!(qty);
        }
    }
    let gross = round(cash * old as f64, 2);
    let pay = string(a, "pay_date")?;
    ensure!(pay >= day, "权益付款日错误");
    let event = json!({"day":day,"gross":gross,"per_share":cash,"shares_added":qty-old,"source":a["source"],"sha256":a["source_sha256"]});
    pos.dividends.push(event);
    if pay == day {
        book.cash += gross
    } else if gross > 0. {
        book.receivables
            .push(json!({"code":pos.code,"pay_date":pay,"gross":gross}));
    }
    Ok(())
}
fn average(m: &Market, cal: &[String], k: &str, day: &str, n: usize) -> Result<BigRational> {
    let rat = |a: i64, b: i64| BigRational::new(a.into(), b.into());
    let mut level = rat(cents(m.bar(k, day)?.close)?, 100);
    let mut total = rat(0, 1);
    let mut count = 0;
    for d in cal[..=index(cal, day)?].iter().rev() {
        let b = m.bar(k, d)?;
        if b.paused {
            continue;
        }
        total += &level;
        count += 1;
        if count == n {
            return Ok(total / rat(n as i64, 1));
        }
        level *= rat(cents(b.previous)?, cents(b.close)?);
    }
    anyhow::bail!("{day} {k} 均线窗口不足")
}
fn value(r: &BigRational) -> Result<f64> {
    use num_traits::ToPrimitive;
    r.to_f64().context("均线转换失败")
}
pub fn exit(
    pos: &mut Position,
    m: &Market,
    cal: &[String],
    day: &str,
    rates: Rates,
) -> Result<Value> {
    if let Some(o) = &pos.exit_signal {
        return Ok(o.clone());
    }
    let b = m.bar(&pos.code, day)?;
    let hold = json!({"side":"hold","code":pos.code});
    if b.paused || day <= pos.date.as_str() {
        return Ok(hold);
    }
    let (gross, tax) = pos.distributions(day)?;
    let close = b.close;
    let outlay = pos.outlay();
    let mv = close * pos.quantity as f64;
    let net = round(
        mv - pos.entry * pos.entry_quantity.unwrap_or(pos.quantity) as f64
            - pos.entry_cost
            - rates.fee(mv, true)
            + gross
            - tax,
        2,
    );
    let pc = (net * 100.).round_ties_even() as i64 * 100;
    let cost = (outlay * 100.).round_ties_even() as i64;
    let n = if pc >= 15 * cost {
        10
    } else if pc >= 3 * cost {
        5
    } else {
        0
    };
    let pct = round(100. * net / outlay, 4);
    if pos.tier_changes.last().and_then(|x| x["period"].as_u64()) != Some(n) {
        pos.tier_changes
            .push(json!({"day":day,"period":n,"close":close,"net":net,"return_pct":pct}));
    }
    let mut o = json!({"side":"sell","code":pos.code,"quantity":pos.quantity,"signal_day":day,"signal_time":"15:00","signal_close":close,"signal_net":net,"signal_return_pct":pct,"ma_sessions":n});
    if n == 0 {
        let stop = pos.stop()?;
        if close > stop {
            return Ok(hold);
        }
        o["reason"] = json!("stop");
        o["trigger_price"] = json!(stop);
    } else {
        let avg = average(m, cal, &pos.code, day, n as usize)?;
        let cmp =
            |p: f64| -> Result<BigRational> { Ok(BigRational::new(cents(p)?.into(), 100.into())) };
        if cmp(close)? >= avg {
            return Ok(hold);
        }
        let mut prior = None;
        for d in cal[..index(cal, day)?].iter().rev() {
            let b = m.bar(&pos.code, d)?;
            if !b.paused {
                prior = Some((d, b.close));
                break;
            }
        }
        let (d, prev) = prior.context("前一有效日线缺失")?;
        let prev_avg = average(m, cal, &pos.code, d, n as usize)?;
        if cmp(prev)? < prev_avg {
            return Ok(hold);
        }
        o["reason"] = json!(format!("take_profit_ma{n}"));
        o["average"] = json!(value(&avg)?);
        o["previous_average"] = json!(value(&prev_avg)?);
        o["previous_day"] = json!(d);
        o["previous_close"] = json!(prev);
    }
    o["tier_changes"] = json!(pos.tier_changes);
    pos.exit_signal = Some(o.clone());
    Ok(o)
}
pub fn settle(
    book: &mut Book,
    day: &str,
    o: &Value,
    m: &Market,
    s: &Session,
    rates: Rates,
) -> Result<Value> {
    let side = string(o, "side")?;
    if !matches!(side, "buy" | "sell") {
        return Ok(json!({"status":side}));
    }
    let k = string(o, "code")?;
    let n = o["quantity"].as_i64().context("委托股数缺失")?;
    ensure!(n > 0, "股数必须大于零");
    let b = m.bar(k, day)?;
    let price = b.close;
    let buy = side == "buy";
    if !buy {
        let pos = book.position.as_ref().context("没有待卖持仓")?;
        ensure!(
            pos.code == k && pos.date.as_str() < day,
            "卖出股票或日期与持仓不符"
        );
        if let Some(date) = pos
            .extra
            .get("shares_tradable_on")
            .and_then(Value::as_str)
            .filter(|v| *v > day)
        {
            let out = json!({"status":"exit_blocked","volume":null,"quote":price,"stocks_tradable_on":date});
            book.position
                .as_mut()
                .context("无持仓")?
                .extra
                .insert("sell_reason".into(), o["reason"].clone());
            return Ok(out);
        }
        for e in &pos.dividends {
            if e["shares_added"].as_i64().unwrap_or(0) > 0 {
                if let Some(a) = m.actions.iter().find(|a| {
                    a["code"] == k
                        && a["exit_date"] == e["day"]
                        && a["shares_available_date"].as_str().is_some_and(|v| v > day)
                }) {
                    let out = json!({"status":"exit_blocked","volume":null,"quote":price,"stocks_tradable_on":a["shares_available_date"]});
                    book.position
                        .as_mut()
                        .expect("checked above")
                        .extra
                        .insert("sell_reason".into(), o["reason"].clone());
                    return Ok(out);
                }
            }
        }
    }
    let allowed = !b.st
        && !b.paused
        && price > 0.
        && if buy {
            number(o, "reference")? == b.previous && price < b.upper.min(number(o, "limit")?)
        } else {
            price > b.lower
        };
    let volume = if allowed {
        Some(
            *s.auction
                .get(k)
                .with_context(|| format!("{day} {k} 缺收盘分钟量"))?,
        )
    } else {
        None
    };
    if volume.is_none_or(|v| v < n as f64) {
        if !buy {
            book.position
                .as_mut()
                .context("无持仓")?
                .extra
                .insert("sell_reason".into(), o["reason"].clone());
        }
        return Ok(
            json!({"status":if buy{"unfilled"}else{"exit_blocked"},"quote":price,"volume":volume}),
        );
    }
    let mv = price * n as f64;
    let fee = rates.fee(mv, !buy);
    if buy {
        ensure!(
            book.position.is_none() && mv + fee <= number(o, "budget")?.min(book.cash) + 1e-7,
            "违反单仓或冻结预算"
        );
        book.cash -= mv + fee;
        book.position = Some(Position {
            code: k.into(),
            date: day.into(),
            entry: price,
            quantity: n,
            entry_cost: fee,
            due: o["due"].as_str().map(String::from),
            entry_quantity: None,
            exit_signal: None,
            tier_changes: vec![],
            dividends: vec![],
            extra: Map::new(),
        });
        return Ok(json!({"status":"bought","price":price,"volume":volume,"costs":fee}));
    }
    let p = book.position.take().context("无持仓")?;
    ensure!(p.quantity == n, "委托股数与实际持仓不符");
    let pnl = mv - p.entry * p.entry_quantity.unwrap_or(n) as f64 - fee - p.entry_cost;
    let mut out = json!({"status":"sold","price":price,"volume":volume,"costs":fee,"pnl":pnl,"entry_day":p.date});
    book.cash = book.cash + mv - fee;
    if !p.dividends.is_empty() {
        let (gross, tax) = p.distributions(day)?;
        book.cash -= tax;
        out["pnl"] = json!(pnl + gross - tax);
        out["dividends"] = json!(p.dividends);
        out["dividend_tax"] = json!(tax);
    }
    if o["reason"] == "stop" {
        book.strength_stop_fills.insert(k.into(), day.into());
    }
    Ok(out)
}
