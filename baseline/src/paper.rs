use crate::{
    account::*,
    data::*,
    market::{self, Feed},
    pattern, pool, replay,
    strategy::*,
    tape,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{collections::BTreeSet, fs, path::PathBuf};
pub fn forward() -> PathBuf {
    root().join(OUT).join("forward")
}
fn previous<'a>(cal: &'a [String], day: &str) -> Result<&'a str> {
    Ok(&history(cal, day, 1)?[0])
}
fn keys(d: &str, cal: &[String], expected: &str) -> Result<BTreeSet<String>> {
    let mut found = BTreeSet::new();
    let archive = bundle().join("prior-crossings.json.gz");
    {
        let v: Map<Vec<String>> = checked(&archive, expected)?;
        for (_, ks) in v.range(..d.to_owned()) {
            found.extend(ks.iter().cloned());
        }
    }
    for date in history(cal, d, 60)? {
        let path = forward().join("observations").join(format!("{date}.json"));
        if path.exists() {
            let v: Value = read(&path)?;
            ensure!(
                v["as_of"] == format!("{date} 14:55:00"),
                "历史W观测时间不符"
            );
            for k in v["crossings"].as_array().context("观测记录损坏")? {
                found.insert(k.as_str().context("W键无效")?.into());
            }
        }
    }
    Ok(found)
}
fn load_bars(m: &mut Market, feed: &mut Feed, k: &str, dates: &[String]) -> Result<()> {
    let sym = market::exchange(k)?;
    let map = m.bars.entry(k.into()).or_default();
    for d in dates {
        if !map.contains_key(d) {
            let all = feed.daily(d)?;
            map.insert(
                d.clone(),
                all.get(&sym)
                    .with_context(|| format!("{d} {k} 日线缺失"))?
                    .bar,
            );
        }
    }
    Ok(())
}
fn data_points<'a>(m: &Market, cal: &'a [String], k: &str, d: &str) -> Result<Vec<Point<'a>>> {
    let dates = history(cal, d, 60)?;
    let b = dates
        .iter()
        .map(|t| m.bar(k, t))
        .collect::<Result<Vec<_>>>()?;
    Ok(adjusted(dates, &b, b[59].close))
}
fn crossed_before(
    feed: &mut Feed,
    m: &mut Market,
    cal: &[String],
    k: &str,
    w: &Value,
    points: &[Point],
) -> Result<bool> {
    let neck = number(w, "neckline")?;
    let confirmed = string(w, "right_confirmed_at")?;
    for q in points
        .iter()
        .filter(|p| p.date > confirmed && p.date >= "2026-11-24" && p.high > neck + 1e-9)
    {
        let d = q.date;
        let p = forward().join("observations").join(format!("{d}.json"));
        if p.is_file() {
            let v: Value = read(&p)?;
            if v["covered"]
                .as_array()
                .is_some_and(|a| a.iter().any(|s| s == k))
            {
                continue;
            }
        }
        let mut roster = pool::roster_path(d, true);
        if !roster.is_file() {
            roster = pool::roster_path(d, false);
        }
        if roster.exists() {
            let r: Value = read(&roster)?;
            let sym = market::exchange(k)?;
            if !r["pool"]
                .as_array()
                .context("历史池损坏")?
                .iter()
                .any(|r| r["symbol"] == sym)
            {
                continue;
            }
        }
        let b = m.bar(k, d)?;
        if b.paused || b.st {
            continue;
        }
        load_bars(m, feed, k, history(cal, d, 60)?)?;
        let ps = data_points(m, cal, k, d)?;
        if b.previous != m.bar(k, previous(cal, d)?)?.close {
            continue;
        }
        if pattern::shape(&ps).is_some_and(|past| pattern::key(k, &past) == pattern::key(k, w))
            && tape::observe(feed, k, d, previous(cal, d)?, b.previous, w)?.fresh
        {
            ensure!(roster.is_file(), "{d} {k} 首破时的股票池缺失");
            return Ok(true);
        }
    }
    Ok(false)
}
fn guidance(o: &Value, price: f64, why: &str) -> Result<Value> {
    let stop = (cents(price)? * 94 / 100) as f64 / 100.;
    Ok(
        json!({"price_basis":if o["limit"]==price{"买入限价试算"}else{"模拟成交价"},"entry_price":price,"selection_reason":why,"stop_loss_trigger":stop,"take_profit_reference":null,"estimated_net_at_target":null,"max_holding_sessions":null,"planned_exit_date":null,"stop_loss_reason":format!("低档收盘止损线 {stop:.2} 元"),"take_profit_reason":"每日按净浮盈分档，3%至不足15%看MA5，15%起看MA10。","holding_reason":"触发后下一交易日收盘竞价退出，受阻继续占仓。"}),
    )
}
fn balance(v: &Value) -> Result<Book> {
    let mut b: Book = serde_json::from_value(v.clone())?;
    for (d, r) in v["days"].as_object().context("纸面账本缺交易日记录")? {
        if r["outcome"]["status"] == "sold" && r["order"]["reason"] == "stop" {
            b.strength_stop_fills
                .insert(string(&r["order"], "code")?.into(), d.clone());
        }
    }
    Ok(b)
}
fn store_balance(v: &mut Value, b: &Book) {
    v["cash"] = json!(b.cash);
    v["position"] = json!(b.position);
    v["strength_stop_fills"] = json!(b.strength_stop_fills);
    if !b.receivables.is_empty() || v.get("receivables").is_some() {
        v["receivables"] = json!(b.receivables);
    }
}
fn advance(
    book: &mut Book,
    market: &mut Market,
    feed: &mut Feed,
    cal: &[String],
    end: &str,
    entry: &Value,
) -> Result<()> {
    let Some(p) = &book.position else {
        return Ok(());
    };
    let k = p.code.clone();
    let start = p
        .extra
        .get("checked_through")
        .and_then(Value::as_str)
        .unwrap_or(&p.date)
        .to_string();
    if start.as_str() >= end {
        return Ok(());
    }
    let a = index(cal, &start)?;
    let b = index(cal, end)?;
    let warm = a.saturating_sub(20);
    load_bars(market, feed, &k, &cal[warm..=b])?;
    market.actions = feed.actions(&k, &cal[a + 1], end)?;
    for i in a + 1..=b {
        let day = &cal[i];
        let bar = market.bar(&k, day)?;
        distributions(
            book,
            market,
            day,
            market.bar(&k, &cal[i - 1])?.close,
            bar.previous,
        )?;
        let pos = book.position.as_mut().context("持仓缺失")?;
        if let Some(available) = market
            .actions
            .iter()
            .filter(|a| {
                a["code"] == k
                    && a["exit_date"] == *day
                    && a["date"].as_str().is_some_and(|d| d >= pos.date.as_str())
                    && a["reserve_ratio"].as_f64().unwrap_or(0.) > 0.
            })
            .filter_map(|a| a["shares_available_date"].as_str())
            .max()
            .filter(|d| *d > day.as_str())
        {
            pos.extra
                .insert("shares_tradable_on".into(), json!(available));
        }
        if pos.extra.get("exit_policy").is_some_and(|x| x == EXIT_ID) {
            exit(pos, market, cal, day, Rates::on(day, 0.))?;
        } else if pos.exit_signal.is_none() && !bar.paused {
            let guide = entry["outcome"]
                .get("exit_plan")
                .unwrap_or(&entry["exit_plan"]);
            let threshold = guide["stop_loss_trigger"].as_f64().unwrap_or(pos.stop()?);
            if bar.close <= threshold {
                pos.exit_signal = Some(
                    json!({"side":"sell","code":k,"quantity":pos.quantity,"reason":"stop","signal_day":day}),
                );
            }
        }
        pos.extra.insert("checked_through".into(), json!(day));
    }
    Ok(())
}
fn held(
    book: &mut Book,
    feed: &mut Feed,
    cal: &[String],
    day: &str,
    records: &Value,
) -> Result<Value> {
    let entry_day = book.position.as_ref().context("空仓")?.date.clone();
    let entry = &records[&entry_day];
    let mut m = Market::default();
    advance(book, &mut m, feed, cal, previous(cal, day)?, entry)?;
    let p = book.position.as_ref().context("持仓缺失")?;
    let mut order = p
        .exit_signal
        .clone()
        .unwrap_or_else(|| json!({"side":"hold","code":p.code}));
    if order["side"] == "hold" && p.extra.get("exit_policy").is_none_or(|v| v != EXIT_ID) {
        let reason = if let Some(reason) = p.extra.get("sell_reason").and_then(Value::as_str) {
            Some(reason)
        } else if p.due.as_deref().is_some_and(|d| day >= d) {
            Some("expiry")
        } else if feed.records(day, day)?.contains(&p.code) {
            Some("equity_record")
        } else {
            None
        };
        if let Some(reason) = reason {
            order = json!({"side":"sell","code":p.code,"reason":reason,"quantity":p.quantity});
        } else {
            ensure!(
                p.due.is_some() || entry["exit_plan"]["stop_loss_trigger"].is_number(),
                "旧仓缺少冻结的退出条件"
            );
        }
    }
    if order["side"] == "sell" {
        let actions = feed.actions(&p.code, day, day)?;
        let mut quantity = p.quantity;
        for a in actions
            .iter()
            .filter(|a| {
                a["date"].as_str().is_some_and(|d| d >= p.date.as_str())
                    && a["reserve_ratio"].as_f64().unwrap_or(0.) > 0.
            })
            .take(1)
        {
            quantity = (quantity as f64 * (1. + number(a, "reserve_ratio")?)).round() as i64;
        }
        order["quantity"] = json!(quantity);
    }
    Ok(
        json!({"date":day,"status":"recorded","market_as_of":previous(cal,day)?,"benchmark":ID,"entry_policy":"leader-swing-adaptive-entry-v1","exit_policy":p.extra.get("exit_policy"),"order":order,"name":entry["name"],"ma_sessions":p.tier_changes.last().map(|v|&v["period"]),"decision_reason":order["reason"].as_str().unwrap_or("持仓未触发退出")}),
    )
}
fn watch(
    meta: &Value,
    f: &Map<Factors>,
    s: &Session,
    market: &Market,
    day: &str,
    cal: &[String],
    states: &Map<(f64, bool, f64)>,
) -> Result<Value> {
    let mut picks = vec![];
    for row in meta["pool"].as_array().context("缺股票池")? {
        let text = format!("{} {}", row["industry"], row["themes"]);
        if !["半导体", "芯片", "人工智能", "算力"]
            .iter()
            .any(|x| text.contains(x))
        {
            continue;
        }
        let k = market::code(string(row, "symbol")?)?;
        let Some(f) = f.get(&k) else { continue };
        let b = market.bar(&k, previous(cal, day)?)?;
        let sealed = if let Some((reference, bad, price)) = states.get(&k) {
            *bad || *reference != f.close || cents(*price)? >= (cents(*reference)? * 110 + 50) / 100
        } else {
            b.close >= b.upper
        };
        if sealed {
            continue;
        }
        let ok = f.month > 0. && f.trend > 0. && f.above_ma10 && !s.records.contains(&k);
        picks.push((ok, f.strength, f.amount, k, row));
    }
    picks.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.1.total_cmp(&a.1))
            .then(b.2.total_cmp(&a.2))
            .then(a.3.cmp(&b.3))
    });
    Ok(picks.first().map_or_else(||json!({"reason":"方向内没有状态可核、未封板的可评分股票"}),|(ok,_,_,k,row)|json!({"code":k,"name":row["name"],"industry":row["industry"],"themes":row["themes"],"qualified":ok,"paper_only":true,"reason":if *ok{"行业及强势条件通过，仅观察"}else{"仅观察，趋势、均线或权益登记条件未通过"}})))
}
fn entry(
    book: &Book,
    feed: &mut Feed,
    manifest: &Manifest,
    day: &str,
    preview: bool,
) -> Result<Value> {
    let cal = &manifest.paper_calendar;
    let formal = !preview && now().format("%H:%M").to_string().as_str() >= "14:55";
    let mut roster = pool::build(feed, cal, day, formal)?;
    let m = &mut roster.market;
    let mut s = m.sessions.remove(day).context("缺交易日")?;
    let f = replay::features(m, cal, day, &s)?;
    let prior = previous(cal, day)?;
    s.records = feed.records(if preview { prior } else { day }, day)?;
    let path = pool::roster_path(day, formal);
    let annual = replay::paper_selection(manifest, &day[..4])?;
    let mut r = json!({"date":day,"benchmark":ID,"market_as_of":prior,"pool_sha256":sha(&fs::read(&path)?),"pool_file":market::relative(&path),"pool_size":s.pool.len(),"scoreable":f.len(),"positive_breadth":f.values().filter(|v|v.month>0.).count(),"status":"recorded","entry_policy":"leader-swing-adaptive-entry-v1","exit_policy":EXIT_ID,"annual_selection":annual});
    r["entry_policy_sha256"] = json!(sha(ENTRY.as_bytes()));
    r["exit_rule_sha256"] = json!(sha(include_bytes!(
        "../../resources/strategies/leader_swing_daily_profit_tiers.v1.json"
    )));
    r["nomination_policy"] = json!("leader-swing-w-union-v1");
    let mut states = Map::new();
    if !preview && !formal {
        r["status"] = json!("awaiting_w_cutoff");
        r["order"] = json!({"side":"pending"});
        r["strength_watch"] = watch(&roster.metadata, &f, &s, m, day, cal, &states)?;
        r["decision_reason"] = json!("等待当日14:55截点。");
        return Ok(r);
    }
    if !preview {
        states = tape::statuses(
            feed,
            &f.keys().cloned().collect::<Vec<_>>(),
            day,
            &forward().join("observations").join(day),
        )?;
        s.ineligible = states
            .iter()
            .filter(|(k, (p, b, _))| *b || *p != f[*k].close)
            .map(|(k, _)| k.clone())
            .collect();
    }
    r["strength_watch"] = watch(&roster.metadata, &f, &s, m, day, cal, &states)?;
    let mut hits = Map::new();
    let mut fresh = vec![];
    let mut covered = vec![];
    if breadth(&f) {
        let seen = keys(day, cal, &manifest.prior_crossings_sha256)?;
        for (k, v) in &f {
            if s.ineligible.contains(k)
                || s.records.contains(k)
                || budget_order(k, v, book.cash, Rates::on(day, 0.))?.is_none()
            {
                continue;
            }
            let pts = data_points(m, cal, k, day)?;
            let Some(w) = pattern::shape(&pts) else {
                continue;
            };
            let key = pattern::key(k, &w);
            if seen.contains(&key) || !pattern::possible(&w, v.close) {
                continue;
            }
            if preview {
                r["status"] = json!("awaiting_w_cutoff");
                r["order"] = json!({"side":"pending"});
                r["decision_reason"] = json!("W候选等待下一交易日14:55量价确认。");
                return Ok(r);
            }
            if crossed_before(feed, m, cal, k, &w, &pts)? {
                continue;
            }
            covered.push(k.clone());
            let obs = tape::observe(feed, k, day, prior, v.close, &w)?;
            if obs.fresh {
                fresh.push(key)
            }
            s.quotes.insert(k.clone(), obs.price);
            if obs.matched && cents(obs.price)? < (cents(v.close)? * 110 + 50) / 100 {
                let mut proof = w;
                proof["volume_ratio"] = json!(obs.ratio);
                hits.insert(
                    k.clone(),
                    json!({"code":k,"amount":v.amount,"w":proof,"price":obs.price}),
                );
            }
        }
        if !preview {
            let capture = now();
            ensure!(
                capture.format("%F").to_string() == day
                    && capture.format("%H:%M").to_string().as_str() < "14:57",
                "报价完成时已过冻结时限"
            );
            save(
                &forward().join("observations").join(format!("{day}.json")),
                &json!({"as_of":format!("{day} 14:55:00"),"captured_at":capture,"pool_sha256":r["pool_sha256"],"rule_sha256":sha(W_RULE.as_bytes()),"covered":covered,"crossings":fresh,"hits":hits}),
            )?;
        }
        if !hits.is_empty() {
            for k in ranked(&f, &s.records) {
                if !f[k].above_ma10
                    || budget_order(k, &f[k], book.cash, Rates::on(day, 0.))?.is_none()
                {
                    continue;
                }
                if !s.ineligible.contains(k) && !hits.contains_key(k) && !s.quotes.contains_key(k) {
                    s.quotes.insert(k.clone(), tape::quote(feed, k, day)?);
                }
                break;
            }
        }
    }
    s.w = Some(hits);
    let (mut order, route, vote) = nominate(
        &f,
        &s,
        book.cash,
        &book.strength_stop_fills,
        day,
        Rates::on(day, 0.),
        true,
    )?;
    r["vote"] = vote;
    let nominee = order["code"].clone();
    let e = replay::filter(&mut order, "base", &annual, m, cal, day)?;
    if !preview && breadth(&f) {
        let receipt = forward().join("observations").join(format!("{day}.json"));
        r["observation_sha256"] = json!(sha(&fs::read(receipt)?));
        r["as_of"] = json!(format!("{day} 14:55:00"));
    }
    if let Some(v) = e {
        r["structure_confirmation"] = v;
    }
    r["entry_route"] = json!(route);
    let why = if order["side"] == "buy" {
        let k = string(&order, "code")?;
        let row = roster.metadata["pool"]
            .as_array()
            .context("缺名单")?
            .iter()
            .find(|r| {
                market::code(r["symbol"].as_str().unwrap_or(""))
                    .ok()
                    .as_deref()
                    == Some(k)
            })
            .context("提名不在名单")?;
        if route.contains("baseline") {
            r["selection_rank"] = json!(ranked(&f, &s.records)
                .iter()
                .position(|s| s.as_str() == k)
                .map(|n| n + 1));
        }
        r["name"] = row["name"].clone();
        r["features"] = json!(f[k]);
        if route.contains('w') {
            r["w_evidence"] = s.w.as_ref().context("缺W记录")?[k].clone();
        }
        let why = format!(
            "年度入口 {}，{route} 提名 {k}，20日收益 {:+.2}%，60日收益 {:+.2}%。",
            annual["selected"],
            f[k].month.exp_m1() * 100.,
            f[k].trend.exp_m1() * 100.
        );
        r["exit_plan"] = guidance(&order, number(&order, "limit")?, &why)?;
        why
    } else if !nominee.is_null() {
        r["rejected_candidate"] = nominee;
        "年度结构确认未通过，当日空仓。".into()
    } else if !breadth(&f) {
        "市场广度不足，当日空仓。".into()
    } else {
        "两路均无可执行提名。".into()
    };
    r["decision_reason"] = json!(why);
    r["order"] = order;
    Ok(r)
}
fn settle_day(
    book: &mut Book,
    feed: &mut Feed,
    cal: &[String],
    d: &str,
    rec: &Value,
    records: &Value,
) -> Result<Value> {
    let at = chrono::DateTime::parse_from_rfc3339(string(rec, "recorded_at")?)?
        .with_timezone(now().offset());
    ensure!(
        at.format("%F").to_string() == d && at.format("%H:%M").to_string().as_str() < "14:57",
        "缺当日竞价前冻结记录"
    );
    let mut m = Market::default();
    if let Some(p) = &book.position {
        let old = &records[&p.date];
        advance(book, &mut m, feed, cal, d, old)?;
    }
    let o = &rec["order"];
    let mut s = Session::default();
    if matches!(o["side"].as_str(), Some("buy" | "sell")) {
        let k = string(o, "code")?;
        let sym = market::exchange(k)?;
        let all = feed.daily(d)?;
        let v = all.get(&sym).context("结算日线缺证券")?;
        let b = v.bar;
        m.bars.entry(k.into()).or_default().insert(d.into(), b);
        if !b.paused
            && !b.st
            && b.close > 0.
            && if o["side"] == "buy" {
                b.previous == number(o, "reference")? && b.close < b.upper.min(number(o, "limit")?)
            } else {
                b.close > b.lower
            }
        {
            s.auction.insert(
                k.into(),
                tape::auction(
                    k,
                    d,
                    &tape::DailyBar {
                        close: b.close,
                        volume: v.volume,
                    },
                )?,
            );
        }
    }
    credit_payments(book, d)?;
    let mut outcome = settle(book, d, o, &m, &s, Rates::on(d, 0.))?;
    if outcome["status"] == "bought" {
        let pos = book.position.as_mut().context("缺已成交持仓")?;
        if rec["exit_policy"] == EXIT_ID {
            pos.extra.insert("exit_policy".into(), json!(EXIT_ID));
        }
        if rec["exit_policy"] == EXIT_ID {
            outcome["exit_plan"] = guidance(
                o,
                pos.entry,
                rec["decision_reason"].as_str().unwrap_or("按冻结意向成交"),
            )?
        } else if rec["exit_plan"].is_object() {
            outcome["exit_plan"] = rec["exit_plan"].clone()
        }
    }
    Ok(outcome)
}
fn check_identity(v: &Value, spec: &Value) -> Result<()> {
    ensure!(
        v["selection_sha256"] == spec["account_selection_sha256"]
            || v["selection_sha256"]
                == "98e67f2127c853ffd297b4492f64a8ebf8b651d180a85f487edd7c691c7388d0",
        "未知模型的纸面账户"
    );
    Ok(())
}
pub fn execute(m: &Manifest, stage: &str, requested: Option<&str>) -> Result<Value> {
    let time = now();
    let today = time.format("%F").to_string();
    let clock = time.format("%H:%M").to_string();
    let cal = &m.paper_calendar;
    let spec: Value = serde_json::from_str(SPEC)?;
    let mut target = if stage == "preview"
        || matches!(stage, "pool" | "prepare")
            && (clock.as_str() >= "15:00" || index(cal, &today).is_err())
    {
        cal.iter().find(|d| *d > &today).map(String::as_str)
    } else {
        Some(today.as_str())
    };
    if let Some(d) = requested.filter(|_| stage != "replay") {
        if matches!(stage, "pool" | "prepare") && d == today && index(cal, d).is_ok() {
            target = Some(d);
        }
        ensure!(
            Some(d) == target && stage != "preview" && index(cal, d).is_ok(),
            "历史决定请使用 replay --date"
        );
    }
    let mut feed = Feed::new()?;
    if matches!(stage, "pool" | "prepare") {
        let d = target.context("日历缺下一交易日")?;
        ensure!(d >= "2026-11-25", "目标日期早于龙头池生效日");
        let r = pool::build(&mut feed, cal, d, false)?;
        let mut meta = r.metadata;
        meta.as_object_mut()
            .context("名单格式错误")?
            .remove("sources");
        meta.as_object_mut().expect("object").remove("pool");
        let dest = pool::roster_path(d, false);
        meta["csv"] = json!(dest.with_file_name("行业龙头名单.csv"));
        meta["record"] = json!(dest);
        return Ok(meta);
    }
    let dir = forward();
    let _guard = lock(&dir)?;
    let path = dir.join("book.json");
    let mut v: Value = if path.is_file() {
        read(&path)?
    } else {
        json!({"cash":50000.,"position":null,"days":{},"selection_sha256":spec["account_selection_sha256"]})
    };
    check_identity(&v, &spec)?;
    if stage == "replay" {
        let d = requested.unwrap_or(&today);
        let rec = v["days"].get(d).context("缺事前冻结的计划")?;
        return Ok(
            json!({"paper_only":true,"rule":rec["benchmark"].as_str().or(rec["entry_policy"].as_str()).unwrap_or("leader-swing-risk-v1"),"record":rec}),
        );
    }
    let mut book = balance(&v)?;
    if stage != "status" {
        let dates: Vec<_> = v["days"]
            .as_object()
            .context("缺日记")?
            .iter()
            .filter(|(d, r)| {
                r["status"] == "recorded"
                    && (*d < &today || (*d == &today && clock.as_str() >= "15:01"))
            })
            .map(|(d, _)| d.clone())
            .collect();
        for d in dates {
            let out = settle_day(&mut book, &mut feed, cal, &d, &v["days"][&d], &v["days"])?;
            let rec = &mut v["days"][&d];
            rec["outcome"] = out;
            rec["status"] = json!("settled");
            rec["reviewed_at"] = json!(now());
            store_balance(&mut v, &book);
            save(&path, &v)?;
        }
    }
    let preview_file = dir.join("w-previews").join(format!("{today}.json"));
    let mut today_rec = v["days"][&today].clone();
    if stage == "preview" || (matches!(stage, "plan" | "run") && today_rec.is_null()) {
        let d = target.context("交易日历尚未覆盖目标交易日")?;
        credit_payments(&mut book, d)?;
        let preview = stage == "preview";
        ensure!(d >= string(&spec, "effective_from")?, "目标日早于生效日");
        if preview {
            ensure!(
                index(cal, &today).is_err() || clock.as_str() >= "15:01",
                "下一交易日预览需本交易日收盘数据"
            )
        } else {
            ensure!(
                index(cal, &today).is_ok() && clock.as_str() < "14:57",
                "当前不在当天冻结窗口"
            )
        }
        let mut rec = if book.position.is_some() {
            held(&mut book, &mut feed, cal, d, &v["days"])?
        } else {
            entry(&book, &mut feed, m, d, preview)?
        };
        let at = now();
        if preview {
            rec["status"] = json!("preview");
            return Ok(
                json!({"rule":ID,"benchmark":ID,"paper_only":true,"real_orders":0,"date":d,"generated_at":at,"status":"preview","record":rec,"cash":round(book.cash,2),"position":book.position,"executable_quantity":0}),
            );
        }
        ensure!(
            at.format("%F").to_string() == today
                && at.format("%H:%M").to_string().as_str() < "14:57",
            "取数完成时已过冻结时限"
        );
        if rec["status"] == "awaiting_w_cutoff" {
            rec["prepared_at"] = json!(at);
            save(&preview_file, &rec)?
        } else {
            rec["recorded_at"] = json!(at);
            v["days"][&today] = rec.clone();
            store_balance(&mut v, &book);
            save(&path, &v)?
        }
        today_rec = rec;
    } else if today_rec.is_null() && preview_file.exists() {
        today_rec = read(&preview_file)?;
        if clock.as_str() >= "14:57" {
            today_rec["status"] = json!("missed_cutoff");
            today_rec["order"] = json!({"side":"missed"});
            today_rec["decision_reason"] = json!("已错过冻结时点");
        }
    }
    let mut position = json!(book.position);
    if let Some(p) = &book.position {
        let r = &v["days"][&p.date];
        if let Some(g) = r["outcome"].get("exit_plan").or_else(|| r.get("exit_plan")) {
            position["exit_plan"] = g.clone();
            if p.entry_quantity.is_some() {
                position["exit_plan"]["stop_loss_trigger"] = json!(p.stop()?);
            }
        }
    }
    let days = v["days"].as_object().context("缺日记")?;
    let mut result = json!({"rule":ID,"benchmark":ID,"paper_only":true,"real_orders":0,"cash":round(book.cash,2),"position":position,"today":today_rec,"recorded_days":days.len(),"realized_net":round(sum(days.values().filter_map(|r|r["outcome"]["pnl"].as_f64())),2),"paper_entry_rule":spec["entry_policy"],"paper_exit_rule":EXIT_ID,"book":path,"recorded_entry_rule":today_rec["entry_policy"],"recorded_benchmark":today_rec["benchmark"],"model":["strength",null],"switches":["confirm"],"historical_gate_passed":false});
    if matches!(stage, "run" | "plan") && !today_rec.is_null() {
        let o = &today_rec["order"];
        result["date"] = today_rec["date"].clone();
        result["model_signal"] = o["side"].clone();
        result["quantity"] = o.get("quantity").cloned().unwrap_or(json!(0));
        result["budget"] = o.get("budget").cloned().unwrap_or(json!(0));
        result["selected_code"] = if o["side"] == "buy" {
            o["code"].clone()
        } else {
            Value::Null
        };
        result["selected"] = if o["side"] == "buy" {
            json!({"code":o["code"],"name":today_rec["name"],"exit_plan":today_rec["exit_plan"]})
        } else {
            Value::Null
        };
    }
    Ok(result)
}
