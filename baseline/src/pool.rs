use crate::{data::*, market::*, strategy::sum};
use anyhow::{ensure, Context, Result};
use chrono::{Datelike, NaiveDate};
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

const GROUPS: [(&str, usize); 8] = [
    ("核心科技", 60),
    ("银行", 10),
    ("矿业与有色", 10),
    ("煤炭油气", 8),
    ("电力公用", 5),
    ("先进制造", 3),
    ("医药健康", 2),
    ("食品农业", 2),
];
const THEMES: [(&str, &str); 4] = [
    ("半导体芯片", "980017"),
    ("人工智能", "980112"),
    ("算力", "399363"),
    ("机器人", "980022"),
];
fn category(s: &str, tagged: bool) -> Option<&'static str> {
    let mut it = s.splitn(3, '-');
    let (a, b, c) = (it.next()?, it.next()?, it.next()?);
    if matches!(a, "电子设备" | "信息技术")
        || matches!(b, "机器人" | "互联网技术")
        || (tagged && matches!(a, "机械设备" | "电气设备" | "国防与装备" | "交运设备"))
    {
        return Some("核心科技");
    }
    if b == "银行" {
        return Some("银行");
    }
    if matches!(b, "贵金属" | "基本金属" | "稀有金属" | "铁矿石") {
        return Some("矿业与有色");
    }
    if a == "化石能源" && matches!(c, "煤炭开采洗选" | "石油天然气开采" | "石油加工")
    {
        return Some("煤炭油气");
    }
    if a == "公用事业" && b == "电力" {
        return Some("电力公用");
    }
    match a {
        "机械设备" | "电气设备" | "交运设备" | "国防与装备" => Some("先进制造"),
        "医药生物" => Some("医药健康"),
        "食品饮料" | "农林牧渔" => Some("食品农业"),
        _ => None,
    }
}
fn periods(day: &str) -> Result<[String; 3]> {
    let d = NaiveDate::parse_from_str(day, "%Y-%m-%d")?;
    let (y, s) = match d.month() {
        11..=12 => (d.year(), "09-30"),
        9..=10 => (d.year(), "06-30"),
        5..=8 => (d.year(), "03-31"),
        _ => (d.year() - 1, "09-30"),
    };
    Ok([
        format!("{y}-{s}"),
        format!("{}-12-31", y - 1),
        format!("{}-{s}", y - 1),
    ])
}
fn themes(feed: &Feed, day: &str) -> Result<(Map<Vec<String>>, Map<Value>)> {
    let mut tags = Map::<Vec<String>>::new();
    let mut sources = Map::new();
    let today = now().format("%F").to_string();
    for (name, idx) in THEMES {
        let folder = data().join("sector-200/themes").join(idx);
        let mut options = vec![];
        if folder.exists() {
            for entry in fs::read_dir(&folder)? {
                let p = entry?.path();
                if p.extension().is_some_and(|e| e == "json") {
                    options.push((p.clone(), read::<Value>(&p)?));
                }
            }
        }
        let validate = |v: &Value| -> Result<String> {
            let raw = &v["response"];
            let rows = raw["data"]["rows"].as_array().context("缺指数成分")?;
            let d = string(rows.first().context("指数成分为空")?, "dateStr")?;
            let ids: BTreeSet<_> = rows
                .iter()
                .filter(|r| r["dateStr"] == d)
                .filter_map(|r| r["seccode"].as_str())
                .collect();
            ensure!(
                raw["code"] == 200
                    && ids.len() == rows.len()
                    && raw["data"]["total"].as_u64() == Some(rows.len() as u64),
                "主题快照不完整"
            );
            Ok(d.into())
        };
        if !options.iter().any(|(_, v)| {
            v["received_at"]
                .as_str()
                .is_some_and(|r| r.starts_with(&today))
        }) && now().format("%F %T").to_string() < format!("{day} 14:55:00")
        {
            let fetched = (|| -> Result<()> {
                let raw: Value = serde_json::from_slice(&read_body(
                    feed.client
                        .get("https://www.cnindex.com.cn/sample-detail/detail")
                        .header("Referer", "https://www.cnindex.com.cn/")
                        .query(&[
                            ("indexcode", idx),
                            ("date", ""),
                            ("pageNum", "1"),
                            ("rows", "1000"),
                        ])
                        .send()?,
                )?)?;
                let new = json!({"received_at":now(),"response":raw});
                let date = validate(&new)?;
                let p = folder.join(format!("{date}.json"));
                if !p.exists() {
                    save(&p, &new)?;
                    options.push((p, new));
                }
                Ok(())
            })();
            if options.is_empty() {
                fetched?;
            }
        }
        let mut best = None;
        for (p, v) in options {
            let received = chrono::DateTime::parse_from_rfc3339(string(&v, "received_at")?)?;
            let stamp = validate(&v)?;
            if stamp.as_str() < day
                && received <= now()
                && received
                    .with_timezone(now().offset())
                    .format("%F %T")
                    .to_string()
                    < format!("{day} 14:55:00")
                && best
                    .as_ref()
                    .is_none_or(|(s, _, _): &(String, PathBuf, Value)| stamp > *s)
            {
                best = Some((stamp, p, v));
            }
        }
        let (stamp, p, v) = best.with_context(|| format!("缺决策前 {idx} 主题成分"))?;
        ensure!(
            (NaiveDate::parse_from_str(day, "%F")? - NaiveDate::parse_from_str(&stamp, "%F")?)
                .num_days()
                <= 35,
            "主题快照过期 {idx}"
        );
        for r in v["response"]["data"]["rows"]
            .as_array()
            .context("缺主题成分")?
        {
            tags.entry(string(r, "seccode")?.into())
                .or_default()
                .push(name.into());
        }
        sources.insert(
            name.into(),
            json!({"index":idx,"date":stamp,"path":relative(&p),"sha256":sha(&fs::read(p)?)}),
        );
    }
    Ok((tags, sources))
}
pub struct Roster {
    pub metadata: Value,
    pub market: Market,
}
fn dictionary(rows: Vec<Value>) -> Result<Map<Value>> {
    let mut out = Map::new();
    for r in rows {
        ensure!(
            out.insert(string(&r, "SECUCODE")?.into(), r).is_none(),
            "财报或市值代码重复"
        );
    }
    Ok(out)
}
fn csv_file(path: &Path, rows: &[Value], day: &str, prior: &str) -> Result<()> {
    let mut w = csv::Writer::from_writer(Vec::new());
    w.write_record([
        "适用交易日",
        "行情截止",
        "证券代码",
        "简称",
        "配额组",
        "细分行业",
        "TTM营收（亿元）",
        "TTM归母净利润（亿元）",
        "平均成交额（亿元）",
        "总市值（亿元）",
    ])?;
    for r in rows {
        let nums = [
            "ttm_revenue",
            "ttm_profit",
            "average_amount",
            "market_cap_cny",
        ]
        .map(|k| format!("{:.4}", r[k].as_f64().unwrap_or_default() / 1e8));
        let mut fields = vec![
            day,
            prior,
            string(r, "symbol")?,
            string(r, "name")?,
            string(r, "sector")?,
            string(r, "industry")?,
        ];
        fields.extend(nums.iter().map(String::as_str));
        w.write_record(fields)?;
    }
    let mut bytes = vec![0xef, 0xbb, 0xbf];
    bytes.extend(w.into_inner()?);
    atomic(path, &bytes)
}
pub fn roster_path(day: &str, formal: bool) -> PathBuf {
    data()
        .join("leader-pool")
        .join(if formal { "frozen" } else { "preview" })
        .join(day)
        .join("industry-leaders-midcap-v7/pool.json")
}
pub fn build(feed: &mut Feed, cal: &[String], day: &str, formal: bool) -> Result<Roster> {
    let dest = roster_path(day, formal);
    let _guard = lock(dest.parent().context("股票池路径错误")?)?;
    let dates = history(cal, day, 60)?;
    let prior = &dates[59];
    let mut inputs = Map::new();
    let mut histories = Map::<Vec<Daily>>::new();
    let mut market_symbols = BTreeSet::new();
    for d in dates {
        let rows = feed.daily(d)?;
        if d == prior {
            market_symbols.extend(rows.keys().cloned());
        }
        let p = daily_path(d);
        inputs.insert(relative(&p), sha(&fs::read(p)?));
        for (s, r) in rows {
            if (s.starts_with("60") && s.ends_with(".SH"))
                || (s.starts_with("00") && s.ends_with(".SZ"))
            {
                histories.entry(s).or_default().push(r);
            }
        }
    }
    let existing = if formal && dest.exists() {
        Some(read::<Value>(&dest)?)
    } else {
        None
    };
    let meta = if let Some(v) = existing {
        ensure!(
            v["date"] == day
                && v["market_as_of"] == *prior
                && v["rule_sha256"] == sha(POOL.as_bytes())
                && v["mode"] == "frozen"
                && v["sources"]["daily_history"] == json!(inputs),
            "冻结股票池输入指纹不符"
        );
        v
    } else {
        let stamp = now().format("%F").to_string();
        let src = data().join("leader-pool/sources").join(&stamp);
        let mut proofs = Map::new();
        let (industry, receipt) = feed.metadata(
            day,
            "RPT_F10_BASIC_ORGINFO",
            "SECUCODE,SECURITY_NAME_ABBR,EM2016,SECURITY_TYPE",
            "",
            &src.join("industry.json.gz"),
        )?;
        proofs.insert("industry.json.gz".into(), receipt);
        let industry: Map<String> = industry
            .iter()
            .filter_map(|v| Some((v["SECUCODE"].as_str()?.into(), v["EM2016"].as_str()?.into())))
            .collect();
        let ps = periods(day)?;
        let mut financial = vec![];
        for period in &ps {
            let name = format!("{period}.json.gz");
            let(rows,r)=feed.metadata(day,"RPT_LICO_FN_CPD","SECUCODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE,UPDATE_DATE,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT",&format!("(REPORTDATE='{period}')(SECURITY_TYPE=\"A股\")"),&src.join(&name))?;
            ensure!(
                rows.iter().all(|r| r["REPORTDATE"]
                    .as_str()
                    .is_some_and(|d| d.starts_with(period))),
                "财报期次不符"
            );
            financial.push(dictionary(rows)?);
            proofs.insert(name, r);
        }
        let (tags, themes) = themes(feed, day)?;
        let cap_path = data()
            .join("leader-pool/market-cap")
            .join(format!("{prior}.json.gz"));
        let cv = if cap_path.exists() {
            read(&cap_path)?
        } else {
            let rows = feed.pages(
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                "RPT_VALUEANALYSIS_DET",
                "SECUCODE,TRADE_DATE,CLOSE_PRICE,TOTAL_SHARES,TOTAL_MARKET_CAP",
                &format!("(TRADE_DATE='{prior}')"),
                "SECUCODE",
                6500,
            )?;
            ensure!(
                !rows.is_empty()
                    && rows.iter().all(|r| r["TRADE_DATE"]
                        .as_str()
                        .is_some_and(|d| d.starts_with(prior))),
                "市值数据日期或覆盖不足"
            );
            let v = json!({"received_at":now(),"response":rows});
            save(&cap_path, &v)?;
            v
        };
        let cap = dictionary(cv["response"].as_array().context("缺全市场估值")?.clone())?;
        ensure!(!cap.is_empty(), "无可用估值");
        proofs.insert(
            "market_cap".into(),
            json!({"date":prior,"path":relative(&cap_path),"sha256":sha(&fs::read(cap_path)?)}),
        );
        let mut peers = Map::<Vec<String>>::new();
        let mut ttm = Map::new();
        for sym in &market_symbols {
            let Some(ind) = industry.get(sym) else {
                continue;
            };
            if ind.split('-').count() < 3 {
                continue;
            }
            peers.entry(ind.clone()).or_default().push(sym.clone());
            if ind.starts_with("金融-银行-") {
                peers
                    .entry("全部银行".into())
                    .or_default()
                    .push(sym.clone())
            }
            let rs: Vec<_> = financial.iter().filter_map(|f| f.get(sym)).collect();
            if rs.len() != 3
                || rs.iter().any(|r| {
                    ["NOTICE_DATE", "UPDATE_DATE"].iter().any(|k| {
                        !r[*k]
                            .as_str()
                            .and_then(|s| s.get(..10))
                            .is_some_and(|d| d < day)
                    }) || ["TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT"]
                        .iter()
                        .any(|k| !r[*k].is_number())
                })
            {
                continue;
            }
            let value = |k: &str| {
                number(rs[0], k).and_then(|a| Ok(a + number(rs[1], k)? - number(rs[2], k)?))
            };
            ttm.insert(
                sym.clone(),
                (value("TOTAL_OPERATE_INCOME")?, value("PARENT_NETPROFIT")?),
            );
        }
        let mut ranks = Map::<Map<Value>>::new();
        for (g, stocks) in &peers {
            let ready: Vec<_> = stocks.iter().filter(|s| ttm.contains_key(*s)).collect();
            let missing = stocks.len() - ready.len();
            for &sym in &ready {
                let (rev, prof) = ttm[sym];
                let a = 1 + ready.iter().filter(|k| ttm[**k].0 > rev).count();
                let b = 1 + ready.iter().filter(|k| ttm[**k].1 > prof).count();
                let n = stocks.len();
                let ok = if g == "全部银行" {
                    a.max(b) + missing <= 10
                } else if n < 5 {
                    n >= 3 && a.max(b) + missing == 1
                } else {
                    a.min(b) + missing <= 3.max(n.div_ceil(10))
                        && a.max(b) + missing <= 3.max(n.div_ceil(4))
                };
                ranks.entry(sym.clone()).or_default().insert(if g=="全部银行"{"bank"}else{"industry"}.into(),json!({"peer_group":g,"peer_count":n,"missing_peers":missing,"revenue_rank":a,"profit_rank":b,"qualified":ok}));
            }
        }
        let rule: Value = serde_json::from_str(POOL)?;
        let excluded = rule["excluded_symbols"].as_array().context("缺排除名单")?;
        let mut groups = Map::<Vec<Value>>::new();
        let mut missing = vec![];
        let mut outside = 0;
        for (sym, h) in &histories {
            let Some(rank) = ranks.get(sym) else { continue };
            if excluded.iter().any(|k| k == sym)
                || h.len() != 60
                || !rank.values().any(|r| r["qualified"] == true)
            {
                continue;
            }
            let (rev, profit) = ttm[sym];
            let r = &financial[0][sym];
            if profit <= 0.
                || number(r, "PARENT_NETPROFIT")? <= 0.
                || rev <= 0.
                || (rev < 5e9 && profit < 5e8)
            {
                continue;
            }
            let ind = &industry[sym];
            let tags = tags.get(&sym[..6]).cloned().unwrap_or_default();
            let Some(group) = category(ind, !tags.is_empty()) else {
                continue;
            };
            if h.iter()
                .any(|b| b.bar.close <= 0. || b.bar.low <= 0. || b.factor <= 0.)
                || h[40..]
                    .iter()
                    .any(|b| b.bar.st || b.bar.paused || b.volume <= 0.)
            {
                continue;
            }
            let amt = sum(h[40..].iter().map(|r| r.bar.amount)) / 20.;
            if h[59].bar.close < 2.
                || amt < 1e8
                || h[39..]
                    .windows(2)
                    .any(|p| (p[0].bar.close - p[1].bar.previous).abs() > 0.011)
            {
                continue;
            }
            let cap = cap
                .get(sym)
                .filter(|c| {
                    c["TRADE_DATE"]
                        .as_str()
                        .is_some_and(|d| d.starts_with(prior))
                        && c["CLOSE_PRICE"].as_f64() == Some(h[59].bar.close)
                })
                .and_then(|c| c["TOTAL_MARKET_CAP"].as_f64());
            let Some(cap) = cap.filter(|c| *c > 0.) else {
                missing.push(sym);
                continue;
            };
            if !(5e9..=70e9).contains(&cap) {
                outside += 1;
                continue;
            }
            let mut peak = 0.0_f64;
            let mut dd = 0.0_f64;
            for b in h {
                let p = b.bar.close * b.factor;
                peak = peak.max(p);
                dd = dd.max(1. - p / peak);
            }
            let basis = rank
                .values()
                .find(|r| r["qualified"] == true && r["peer_group"] == *ind)
                .or_else(|| rank.get("bank"));
            groups.entry(group.into()).or_default().push(json!({"symbol":sym,"name":r["SECURITY_NAME_ABBR"],"sector":group,"industry":ind,"themes":tags,"average_amount":amt,"drawdown60":dd,"ttm_revenue":rev,"ttm_profit":profit,"market_cap_cny":cap,"market_cap_date":prior,"industry_ranks":rank,"leadership_basis":basis,"financial":{"period":ps[0],"notice":day_field(r,"NOTICE_DATE")?,"profit":r["PARENT_NETPROFIT"]}}));
        }
        let sizes: Vec<_> = GROUPS
            .iter()
            .map(|(g, _)| groups.get(*g).map_or(0, Vec::len))
            .collect();
        let blocks = 20
            .min(sizes[0] / 3)
            .min(sizes[1..].iter().sum::<usize>() / 2);
        let mut seats = [0usize; 8];
        seats[0] = blocks * 3;
        for _ in 0..blocks * 2 {
            let i = (1..8)
                .filter(|i| seats[*i] < sizes[*i])
                .max_by_key(|&i| {
                    (
                        (2 * blocks * GROUPS[i].1) as i64 - 40 * seats[i] as i64,
                        -(i as i64),
                    )
                })
                .context("配额不足")?;
            seats[i] += 1;
        }
        let mut pool = vec![];
        let mut counts = Map::new();
        for (i, (g, _)) in GROUPS.iter().enumerate() {
            if let Some(rows) = groups.get_mut(*g) {
                rows.sort_by(|a, b| {
                    for k in ["ttm_profit", "ttm_revenue", "average_amount"] {
                        let o = b[k]
                            .as_f64()
                            .expect("numeric")
                            .total_cmp(&a[k].as_f64().expect("numeric"));
                        if !o.is_eq() {
                            return o;
                        }
                    }
                    a["symbol"].as_str().cmp(&b["symbol"].as_str())
                });
                pool.extend(rows.iter().take(seats[i]).cloned());
                if seats[i] > 0 {
                    counts.insert((*g).into(), seats[i]);
                }
            }
        }
        proofs.insert("daily_history".into(), json!(inputs));
        let v = json!({"date":day,"market_as_of":prior,"mode":if formal{"frozen"}else{"pool_preview"},"generated_at":now(),"pool_version":rule["id"],"rule_sha256":sha(POOL.as_bytes()),"size":pool.len(),"pool":pool,"targets":rule["target_seats"],"counts":counts,"themes":themes,"sources":proofs,"report_periods":ps,"coverage":{"financially_ranked":ttm.len(),"market_symbols":market_symbols.len(),"missing_or_conflicting_caps":missing,"outside_cap_band":outside}});
        csv_file(&dest.with_file_name("行业龙头名单.csv"), &pool, day, prior)?;
        save(&dest, &v)?;
        v
    };
    let mut m = Market::default();
    let mut pool = vec![];
    for r in meta["pool"].as_array().context("缺冻结名单")? {
        let sym = string(r, "symbol")?;
        let k = code(sym)?;
        let h = histories.get(sym).context("名单缺日线")?;
        ensure!(h.len() == 60, "股票60日行情不足");
        m.bars.insert(
            k.clone(),
            dates.iter().cloned().zip(h.iter().map(|b| b.bar)).collect(),
        );
        pool.push(k);
    }
    m.sessions.insert(
        day.into(),
        Session {
            pool,
            ..Default::default()
        },
    );
    Ok(Roster {
        metadata: meta,
        market: m,
    })
}
