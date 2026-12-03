use crate::{account::*, data::*, strategy::*};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

pub fn selection(m: &Manifest, y: &str, previous: Option<&Map<Value>>) -> Result<Value> {
    let year: i32 = y.parse()?;
    let mut scores = Map::new();
    let mut sources = json!({});
    let mut selected = "baseline";
    let mut latest = None;
    if year != 2018 {
        let prior = (year - 1).to_string();
        let r = &m.reference_manifest["years"][&prior];
        ensure!(
            r["complete"] == true,
            "{prior}年参考账户尚未覆盖完整年度，不能确定{y}年新入场规则"
        );
        let prev = previous.context("缺少前一完整年度参考账户")?;
        for k in ["baseline", "structure"] {
            let a = &prev[k];
            let days = a["days"].as_object().context("参考账户日期缺失")?;
            ensure!(
                days.keys().next().is_some_and(|d| r["start"] == *d)
                    && days.keys().next_back().is_some_and(|d| r["end"] == *d)
                    && r["end"].as_str().is_some_and(|d| d.starts_with(&prior)),
                "参考账户区间不符"
            );
            scores.insert(
                k.to_string(),
                number(&a["stats"], "end_equity")? / number(&a["stats"], "start_equity")? - 1.,
            );
        }
        if scores["structure"] > scores["baseline"] {
            selected = "structure"
        }
        latest = Some(format!("{prior}-12-31"));
        for k in ["baseline", "structure"] {
            sources[k] = json!({"file":format!(".data/baseline-v1/expected/{prior}.json.gz"),"sha256":m.years[&prior].expected_sha256,"account":k,"original":r["accounts"][k]});
        }
    }
    Ok(
        json!({"year":year,"selected":selected,"scores":scores,"lookback_years":1,"latest_information":latest,"sources":sources}),
    )
}
pub fn paper_selection(m: &Manifest, y: &str) -> Result<Value> {
    let prior = (y.parse::<i32>()? - 1).to_string();
    let prev = if m.years.contains_key(&prior) {
        Some(m.expected(&prior)?)
    } else {
        None
    };
    selection(m, y, prev.as_ref())
}
pub fn features(m: &Market, cal: &[String], day: &str, s: &Session) -> Result<Map<Factors>> {
    let dates = history(cal, day, 60)?;
    let mut f = Map::new();
    for k in &s.pool {
        let bars = dates
            .iter()
            .map(|d| m.bar(k, d))
            .collect::<Result<Vec<_>>>()?;
        if let Some(v) = factors(&bars) {
            f.insert(k.clone(), v);
        }
    }
    Ok(f)
}
pub fn filter(
    order: &mut Value,
    mode: &str,
    annual: &Value,
    m: &Market,
    cal: &[String],
    day: &str,
) -> Result<Option<Value>> {
    if order["side"] != "buy" {
        return Ok(None);
    }
    let mut evidence = None;
    let adaptive = matches!(mode, "base" | "stress");
    if mode == "structure" || (adaptive && annual["selected"] == "structure") {
        let k = string(order, "code")?;
        let dates = history(cal, day, 60)?;
        let bars = dates
            .iter()
            .map(|d| m.bar(k, d))
            .collect::<Result<Vec<_>>>()?;
        let e = confirmation(&adjusted(dates, &bars, bars[59].close))?;
        if e["trend"] != true || e["structure"] != true {
            *order = json!({"side":"cash"});
            return Ok(Some(e));
        }
        if adaptive {
            order["confirmation"] = e.clone()
        }
        evidence = Some(e);
    }
    if adaptive {
        order["adaptive_selection"] = json!({"selected":annual["selected"],"scores":annual["scores"],"lookback_years":1,"latest_information":annual["latest_information"]});
    }
    Ok(evidence)
}
pub struct State {
    pub book: Book,
    pub opening: f64,
    pub realized: f64,
}
impl Default for State {
    fn default() -> Self {
        Self {
            book: Book::default(),
            opening: 50000.,
            realized: 0.,
        }
    }
}
pub fn extend(obj: &mut Value, more: Value) {
    obj.as_object_mut()
        .expect("JSON object")
        .extend(more.as_object().expect("JSON object").clone());
}
fn segment(
    state: &mut State,
    mode: &str,
    annual: &Value,
    m: &Market,
    cal: &[String],
    facts: &Map<Map<Factors>>,
    last: &str,
) -> Result<Value> {
    let extra = if mode == "stress" { 0.001 } else { 0. };
    let book = &mut state.book;
    let mut days = Map::new();
    let mut ledger = vec![];
    let mut routes = Map::new();
    let mut pnls = vec![];
    let mut equity = state.opening;
    let mut peak = equity;
    let mut dd = 0.0_f64;
    for (day, s) in &m.sessions {
        let rates = Rates::on(day, extra);
        let mut o = json!({"side":"cash"});
        if let Some(pos) = book.position.as_mut() {
            let prev = &cal[index(cal, day)? - 1];
            let k = pos.code.clone();
            o = exit(pos, m, cal, prev, Rates::on(prev, extra))?;
            distributions(
                book,
                m,
                day,
                m.bar(&k, prev)?.close,
                m.bar(&k, day)?.previous,
            )?;
            if o["side"] == "sell" {
                o["quantity"] = json!(book.position.as_ref().context("持仓缺失")?.quantity);
            }
        } else if day.as_str() <= last {
            let f = &facts[day];
            let route;
            (o, route, _) = nominate(
                f,
                s,
                book.cash,
                &book.strength_stop_fills,
                day,
                rates,
                false,
            )?;
            filter(&mut o, mode, annual, m, cal, day)?;
            if o["side"] == "buy" {
                if route.contains('w') {
                    let hit = &s.w.as_ref().context("W行情缺失")?[string(&o, "code")?];
                    o["w_evidence"] = hit["w"].clone();
                    o["cutoff_price"] = hit["price"].clone();
                }
                routes.insert(day.clone(), route);
            }
        }
        let outcome = settle(book, day, &o, m, s, rates)?;
        if outcome["status"] == "sold" {
            pnls.push(number(&outcome, "pnl")?)
        }
        if matches!(o["side"].as_str(), Some("buy" | "sell")) {
            o["day"] = json!(day);
            extend(&mut o, outcome.clone());
            ledger.push(o);
        }
        equity = book.cash
            + if let Some(p) = &book.position {
                p.quantity as f64 * m.bar(&p.code, day)?.close
            } else {
                0.
            };
        peak = peak.max(equity);
        dd = dd.max(100. * (1. - equity / peak));
        days.insert(
            day.clone(),
            json!({"status":outcome["status"],"equity":equity}),
        );
    }
    let realized = sum(pnls.iter().copied());
    state.realized += realized;
    let stats = json!({"start_equity":state.opening,"end_equity":equity,"pnl":round(equity-state.opening,2),"ret":100.*(equity/state.opening-1.),"drawdown":dd,
        "realized":round(realized,2),"wins":pnls.iter().filter(|p|**p>0.).count(),"closed":pnls.len(),"gains":sum(pnls.iter().copied().filter(|p|*p>0.)),
        "losses":-sum(pnls.iter().copied().filter(|p|*p<0.)),"pending":book.position.as_ref().map(|p|&p.code)});
    state.opening = equity;
    Ok(
        json!({"days":days,"ledger":ledger,"routes":routes,"book":book,"stats":stats,"cumulative_realized":state.realized}),
    )
}
// Legacy Python JSON distinguishes 100 and 100.0. Compare their numeric values;
// every field, date, transaction, and array length must otherwise agree.
pub fn compare(a: &Value, b: &Value, path: &str) -> Result<()> {
    match (a, b) {
        (Value::Object(l), Value::Object(r)) => {
            ensure!(
                l.keys().eq(r.keys()),
                "{path} 字段不同 {:?} / {:?}",
                l.keys(),
                r.keys()
            );
            for (k, v) in l {
                compare(v, &r[k], &format!("{path}/{k}"))?;
            }
        }
        (Value::Array(l), Value::Array(r)) => {
            ensure!(
                l.len() == r.len(),
                "{path} 笔数不同 {} / {}",
                l.len(),
                r.len()
            );
            for (i, (x, y)) in l.iter().zip(r).enumerate() {
                compare(x, y, &format!("{path}/{i}"))?;
            }
        }
        (Value::Number(l), Value::Number(r)) => {
            ensure!(l.as_f64() == r.as_f64(), "{path} 数值不符 {l} / {r}");
        }
        _ => ensure!(a == b, "{path} 值不符 {a} / {b}"),
    }
    Ok(())
}
// The historical feed retains confirmed intraday crossings. Rebuild the
// double bottom and its ranking inputs from the preceding 60 daily bars.
fn verify_crossings(m: &Market, cal: &[String], day: &str, session: &Session) -> Result<()> {
    let Some(hits) = &session.w else {
        return Ok(());
    };
    for (k, hit) in hits {
        let dates = history(cal, day, 60)?;
        let bars = dates
            .iter()
            .map(|d| m.bar(k, d))
            .collect::<Result<Vec<_>>>()?;
        let reference = bars[59].close;
        let shape = crate::pattern::shape(&adjusted(dates, &bars, reference))
            .with_context(|| format!("{day} {k} 冻结首破缺少W结构"))?;
        let price = number(hit, "price")?;
        ensure!(
            price > reference
                && price > number(&shape, "neckline")? + 1e-9
                && price < m.bar(k, day)?.upper
                && !session.ineligible.contains(k),
            "{day} {k} 截点突破未通过"
        );
        for field in [
            "left_day",
            "right_day",
            "right_confirmed_at",
            "neckline",
            "right_holds",
            "score",
        ] {
            compare(
                &shape[field],
                &hit["w"][field],
                &format!("{day}/{k}/W/{field}"),
            )?;
        }
        if let Some(v) = hit["w"]["volume_ratio"].as_f64() {
            ensure!(v > 1., "{day} {k} 首破未放量");
        }
    }
    Ok(())
}

pub fn run(manifest: &Manifest) -> Result<Map<Map<Value>>> {
    let spec: Value = serde_json::from_str(SPEC)?;
    let mut states = Map::new();
    let mut all = Map::new();
    let mut previous = None;
    for (y, year) in &manifest.years {
        let m: Market = checked(&bundle().join(format!("{y}.json.gz")), &year.market_sha256)?;
        ensure!(
            m.sessions.keys().next() == Some(&year.window[0])
                && m.sessions.keys().last() == Some(&year.window[1]),
            "{y} 行情区间不符"
        );
        let mut facts = Map::new();
        for (d, s) in &m.sessions {
            verify_crossings(&m, &manifest.calendar, d, s)?;
            facts.insert(d.clone(), features(&m, &manifest.calendar, d, s)?);
        }
        let annual = selection(manifest, y, previous.as_ref())?;
        let oracle = manifest.expected(y)?;
        let mut accounts = Map::new();
        for mode in ["baseline", "structure", "base", "stress"] {
            let a = segment(
                states.entry(mode.to_string()).or_default(),
                mode,
                &annual,
                &m,
                &manifest.calendar,
                &facts,
                string(&spec, "backtest_last_entry")?,
            )?;
            compare(&a, &oracle[mode], &format!("{y}/{mode}"))?;
            accounts.insert(mode.to_string(), a);
        }
        previous = Some(accounts.clone());
        all.insert(y.clone(), accounts);
    }
    Ok(all)
}
