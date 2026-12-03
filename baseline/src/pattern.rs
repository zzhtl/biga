use crate::{
    data::*,
    strategy::{sum, Point},
};
use serde_json::{json, Value};
const EPS: f64 = 1e-9;
fn momentum(p: &[Point], i: usize) -> (Option<f64>, Option<f64>) {
    let ema = |n: usize| -> Option<f64> {
        let values = &p[..=i];
        if values.len() < n {
            return None;
        }
        let mut avg = sum(values[..n].iter().map(|q| q.close)) / n as f64;
        for v in &values[n..] {
            avg += (v.close - avg) * 2. / (n + 1) as f64
        }
        Some(avg)
    };
    let dif = ema(12).zip(ema(26)).map(|(a, b)| a - b);
    if i < 14 {
        return (dif, None);
    }
    let changes: Vec<_> = p[..=i]
        .windows(2)
        .map(|w| w[1].close - w[0].close)
        .collect();
    let mut g = sum(changes[..14].iter().map(|v| v.max(0.))) / 14.;
    let mut l = sum(changes[..14].iter().map(|v| (-v).max(0.))) / 14.;
    for v in &changes[14..] {
        g = (13. * g + v.max(0.)) / 14.;
        l = (13. * l + (-v).max(0.)) / 14.;
    }
    (dif, (g + l > 0.).then(|| 100. * g / (g + l)))
}
// Pair choice depends only on the structure through the right low. A later break
// invalidates that pair and must not cause selection of a more favourable old one.
pub fn shape(p: &[Point]) -> Option<Value> {
    let lows: Vec<_> = (2..p.len().checked_sub(2)?)
        .filter(|&i| {
            p[i - 2..i].iter().all(|v| v.low >= p[i].low - EPS)
                && p[i + 1..=i + 2].iter().all(|v| v.low > p[i].low + EPS)
        })
        .collect();
    let (&r, left) = lows.split_last()?;
    let highest = |from: usize, to: usize| {
        (from..to).reduce(|a, b| if p[b].high > p[a].high { b } else { a })
    };
    for &l in left.iter().rev() {
        if l < 20 {
            break;
        }
        if r - l < 5 {
            continue;
        }
        let peak = highest(l - 20, l)?;
        let neck = highest(l + 1, r)?;
        let a = p[l].low;
        let b = p[r].low;
        let floor = a.min(b);
        let n = p[neck].high;
        if 1. - a / p[peak].high + EPS < 0.1
            || (b / a - 1.).abs() > 0.03 + EPS
            || n <= a.max(b) + EPS
            || p[peak..=l].iter().any(|v| v.low < a - EPS)
            || p[neck + 1..=r].iter().any(|v| v.low < b - EPS)
            || p[l..=r].iter().any(|v| v.low < floor - EPS)
        {
            continue;
        }
        if p[l + 1..].iter().any(|v| v.low < floor - EPS)
            || p[r + 2..].iter().any(|v| v.close > n + EPS)
        {
            return None;
        }
        let (d1, r1) = momentum(p, l);
        let (d2, r2) = momentum(p, r);
        let lower = b < a - EPS;
        let macd = lower && d1.zip(d2).is_some_and(|(x, y)| y > x + EPS);
        let rsi = lower && r1.zip(r2).is_some_and(|(x, y)| y > x + EPS);
        return Some(
            json!({"left_day":p[l].date,"right_day":p[r].date,"right_confirmed_at":p[r+2].date,"left_low":a,"right_low":b,"neckline":n,"floor":floor,"right_holds":!lower,"score":u8::from(!lower)+u8::from(macd||rsi),"macd_divergence":macd,"rsi_divergence":rsi}),
        );
    }
    None
}
pub fn key(k: &str, shape: &Value) -> String {
    format!(
        "{k} {} {}",
        shape["left_day"].as_str().unwrap_or(""),
        shape["right_day"].as_str().unwrap_or("")
    )
}
pub fn possible(w: &Value, reference: f64) -> bool {
    let tick = ((w["neckline"]
        .as_f64()
        .unwrap_or(f64::INFINITY)
        .max(reference)
        + EPS)
        * 100.)
        .floor()
        + 1.;
    tick <= (reference * 110. + 0.5 + EPS).floor()
}
pub fn signal(
    w: &Value,
    reference: f64,
    price: f64,
    low: f64,
    volume: f64,
    prior: f64,
) -> anyhow::Result<(bool, bool)> {
    anyhow::ensure!(prior > 0. && volume > 0., "同刻成交量无效");
    let neck = number(w, "neckline")?;
    let fresh = low >= number(w, "floor")? - EPS && reference <= neck + EPS && price > neck + EPS;
    Ok((fresh, fresh && price > reference && volume > prior))
}
