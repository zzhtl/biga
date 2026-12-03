use crate::data::*;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cmp::Ordering;

const EPS: f64 = 1e-9;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Factors {
    pub close: f64,
    pub month: f64,
    pub trend: f64,
    pub strength: f64,
    pub amount: f64,
    pub ma10: f64,
    pub above_ma10: bool,
    pub downside: f64,
}
// Neumaier summation avoids losing small daily returns to cancellation.
pub fn sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0_f64, 0.);
    for x in xs {
        let t = s + x;
        c += if s.abs() >= x.abs() {
            (s - t) + x
        } else {
            (x - t) + s
        };
        s = t;
    }
    s + c
}
pub fn factors(bars: &[Bar]) -> Option<Factors> {
    if bars.len() != 60
        || bars
            .iter()
            .any(|b| b.paused || b.st || b.close <= 0. || b.previous <= 0.)
    {
        return None;
    }
    let r: Vec<_> = bars.iter().map(|b| (b.close / b.previous).ln()).collect();
    let month = sum(r[40..].iter().copied());
    let mean = month / 20.;
    let risk = sum(r[..55].iter().map(|v| v * v)).sqrt();
    if risk <= 0. || r[40..].iter().all(|v| *v == mean) {
        return None;
    }
    let (mut level, mut total) = (1., 1.);
    for x in r[51..].iter().rev() {
        level *= (-x).exp();
        total += level;
    }
    let close = bars[59].close;
    Some(Factors {
        close,
        month,
        trend: sum(r.iter().copied()),
        strength: sum(r[..55].iter().copied()) / risk,
        above_ma10: total < 10. - 1e-12,
        ma10: close * total / 10.,
        amount: sum(bars[40..].iter().map(|b| b.amount)) / 20.,
        downside: (sum(r[40..].iter().map(|v| v.min(0.).powi(2))) / 20.).sqrt(),
    })
}
#[derive(Clone)]
pub struct Point<'a> {
    pub date: &'a str,
    pub low: f64,
    pub high: f64,
    pub close: f64,
}
pub fn adjusted<'a>(dates: &'a [String], bars: &[Bar], mut reference: f64) -> Vec<Point<'a>> {
    let mut scale = 1.;
    let mut pts = vec![];
    for (d, b) in dates.iter().zip(bars).rev() {
        scale *= reference / b.close;
        pts.push(Point {
            date: d,
            low: b.low * scale,
            high: b.high * scale,
            close: b.close * scale,
        });
        reference = b.previous;
    }
    pts.reverse();
    pts
}
fn pivots(p: &[Point]) -> Vec<usize> {
    (2..p.len().saturating_sub(2))
        .filter(|&i| {
            p[i - 2..i].iter().all(|q| q.low >= p[i].low - EPS)
                && p[i + 1..=i + 2].iter().all(|q| q.low > p[i].low + EPS)
        })
        .collect()
}
pub fn confirmation(p: &[Point]) -> Result<Value> {
    ensure!(p.len() == 60, "结构确认需要60个已完成交易日");
    let ma = sum(p[40..].iter().map(|r| r.close)) / 20.;
    let old = sum(p[35..55].iter().map(|r| r.close)) / 20.;
    let last = &p[59];
    let mut v = json!({"as_of":last.date,"close":last.close,"ma20":ma,"ma20_prior5":old,"above_ma20":last.close>ma+EPS,"trend":last.close>ma+EPS&&ma>old+EPS,"structure":false});
    let lows = pivots(p);
    if let [.., l, r] = lows.as_slice() {
        let neck = p[l + 1..*r]
            .iter()
            .map(|x| x.high)
            .reduce(f64::max)
            .unwrap_or(p[*l].high);
        let ok = r - l >= 5
            && 59 - r <= 20
            && p[*r].low > p[*l].low + EPS
            && p[*r..].iter().all(|q| q.low >= p[*r].low - EPS)
            && last.close > neck + EPS;
        v.as_object_mut().expect("object").extend(json!({"left_day":p[*l].date,"left_low":p[*l].low,"right_day":p[*r].date,"right_low":p[*r].low,"neckline":neck,"confirmed_at":p[r+2].date,"structure":ok}).as_object().expect("object").clone());
    }
    Ok(v)
}
#[derive(Clone, Copy)]
pub struct Rates {
    pub stamp: f64,
    pub transfer: f64,
    pub slip: f64,
}
impl Rates {
    pub fn on(day: &str, extra: f64) -> Self {
        Self {
            stamp: if day < "2023-08-28" { 0.001 } else { 0.0005 },
            transfer: if day < "2022-04-29" { 0.00002 } else { 0.00001 },
            slip: 0.001 + extra,
        }
    }
    pub fn fee(self, v: f64, sell: bool) -> f64 {
        (v * 0.0003).max(5.) + v * (self.transfer + self.slip + if sell { self.stamp } else { 0. })
    }
}
pub fn budget_order(k: &str, f: &Factors, cash: f64, rates: Rates) -> Result<Option<Value>> {
    let budget = cash.min(50000.) * 0.5;
    let limit = (cents(f.close)? * 103 / 100) as f64 / 100.;
    let mut n = (budget / (limit * 100.)).floor() as i64 * 100;
    while n > 0 && n as f64 * limit + rates.fee(n as f64 * limit, false) > budget {
        n -= 100
    }
    Ok((n>0).then(||json!({"side":"buy","code":k,"quantity":n,"limit":limit,"budget":budget,"reference":f.close,"due":null})))
}
pub fn breadth(f: &Map<Factors>) -> bool {
    !f.is_empty() && f.values().filter(|v| v.month > 0.).count() * 2 >= f.len()
}
pub fn ranked<'a>(f: &'a Map<Factors>, records: &[String]) -> Vec<&'a String> {
    let mut v: Vec<_> = f
        .keys()
        .filter(|k| !records.contains(k) && f[*k].month > 0. && f[*k].trend > 0.)
        .collect();
    v.sort_by(|a, b| {
        f[*b]
            .strength
            .total_cmp(&f[*a].strength)
            .then(f[*b].amount.total_cmp(&f[*a].amount))
            .then(a.cmp(b))
    });
    v
}
pub fn nominate(
    f: &Map<Factors>,
    s: &Session,
    cash: f64,
    stops: &Map<String>,
    day: &str,
    rates: Rates,
    live: bool,
) -> Result<(Value, String, Value)> {
    let empty = || {
        (
            json!({"side":"cash"}),
            "cash".to_owned(),
            json!({"reason":"cash"}),
        )
    };
    if !breadth(f) {
        return Ok(empty());
    }
    let mut base = None;
    for k in ranked(f, &s.records) {
        if !f[k].above_ma10 {
            continue;
        }
        if let Some(o) = budget_order(k, &f[k], cash, rates)? {
            if !stops
                .get(k)
                .is_some_and(|d| d[..4] == day[..4] && d.as_str() < day)
                && !(live && s.ineligible.contains(k))
            {
                base = Some((k, o));
            }
            break;
        }
    }
    let hits = s.w.as_ref().context("缺14:55 W观测")?;
    let mut keys: Vec<_> = hits.keys().filter(|k| !s.records.contains(k)).collect();
    keys.sort_by(|a, b| {
        let x = &hits[*a];
        let y = &hits[*b];
        y["w"]["score"]
            .as_i64()
            .cmp(&x["w"]["score"].as_i64())
            .then(
                y["w"]["right_holds"]
                    .as_bool()
                    .cmp(&x["w"]["right_holds"].as_bool()),
            )
            .then_with(|| f[*b].amount.total_cmp(&f[*a].amount))
            .then(a.cmp(b))
    });
    let mut w = None;
    for k in keys {
        if let Some(o) = budget_order(k, &f[k], cash, rates)? {
            w = Some((k, o));
            break;
        }
    }
    match (base, w) {
        (None, None) => Ok(empty()),
        (Some((b, v)), None) => Ok((
            v,
            "baseline".into(),
            json!({"baseline":b,"w":null,"reason":"sole_candidate"}),
        )),
        (None, Some((w, v))) => Ok((
            v,
            "w".into(),
            json!({"baseline":null,"w":w,"reason":"sole_candidate"}),
        )),
        (Some((bk, b)), Some((wk, w))) => {
            if bk == wk {
                return Ok((
                    b,
                    "baseline+w".into(),
                    json!({"baseline":bk,"w":wk,"reason":"same_stock"}),
                ));
            }
            if s.ineligible.contains(bk) {
                return Ok((
                    w,
                    "w".into(),
                    json!({"baseline":bk,"w":wk,"reason":"baseline_ineligible"}),
                ));
            }
            let below = |k: &str, o: &Value| -> Result<bool> {
                let p = hits
                    .get(k)
                    .and_then(|r| r["price"].as_f64())
                    .or_else(|| s.quotes.get(k).copied())
                    .with_context(|| format!("{day} {k} 缺14:55裁决价"))?;
                Ok(cents(p)? < cents(number(o, "limit")?)?)
            };
            let order = below(wk, &w)?
                .cmp(&below(bk, &b)?)
                .then(f[bk].downside.total_cmp(&f[wk].downside))
                .then(f[wk].amount.total_cmp(&f[bk].amount))
                .then(bk.cmp(wk));
            let reason = if below(wk, &w)? != below(bk, &b)? {
                "below_limit"
            } else if f[bk].downside != f[wk].downside {
                "downside"
            } else if f[bk].amount != f[wk].amount {
                "turnover"
            } else {
                "code"
            };
            let mut vote = json!({"baseline":bk,"w":wk,"reason":reason,"chosen":if order==Ordering::Greater{wk}else{bk}});
            for (k, o) in [(bk, &b), (wk, &w)] {
                vote["candidates"][k] = json!({"price":hits.get(k).and_then(|r|r["price"].as_f64()).or_else(||s.quotes.get(k).copied()),"limit":o["limit"],"below_limit":below(k,o)?,"downside":f[k].downside,"amount20":f[k].amount});
            }
            if order == Ordering::Greater {
                Ok((w, "w".into(), vote))
            } else {
                Ok((b, "baseline".into(), vote))
            }
        }
    }
}
