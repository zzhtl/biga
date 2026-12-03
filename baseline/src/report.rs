use crate::{data::*, replay, strategy::sum};
use anyhow::{ensure, Context, Result};
use chrono::NaiveDate;
use serde_json::{json, Value};
use std::{
    fs,
    io::{Cursor, Write},
    path::Path,
};
use zip::{write::SimpleFileOptions, ZipWriter};

pub type Accounts = Map<Map<Value>>;
pub fn archive(m: &Manifest) -> Result<Accounts> {
    m.years
        .keys()
        .map(|y| Ok((y.clone(), m.expected(y)?)))
        .collect()
}
pub fn folder() -> std::path::PathBuf {
    root().join(OUT).join("adaptive-annual-v1/rust")
}
fn merge_stats(accounts: &Accounts, mode: &str) -> Result<Value> {
    let opening = 50000.;
    let mut peak = opening;
    let mut dd = 0.0_f64;
    let mut ending = opening;
    let mut counts = Map::<usize>::new();
    let mut first = None;
    let mut last = "";
    let mut fees = vec![];
    let mut buys = Map::new();
    let mut pnls = vec![];
    let mut returns = vec![];
    let mut stops = 0;
    let mut pending = Value::Null;
    for year in accounts.values() {
        let a = &year[mode];
        for (d, r) in a["days"].as_object().context("缺逐日净值")? {
            first.get_or_insert(d.as_str());
            last = d;
            ending = number(r, "equity")?;
            peak = f64::max(peak, ending);
            dd = dd.max(100. * (1. - ending / peak));
            *counts.entry(string(r, "status")?.into()).or_default() += 1;
        }
        for t in a["ledger"].as_array().context("缺逐笔成交")? {
            if let Some(x) = t["costs"].as_f64() {
                fees.push(x)
            }
            if t["status"] == "bought" {
                buys.insert(
                    format!("{} {}", t["code"], t["day"]),
                    number(t, "price")? * number(t, "quantity")? + number(t, "costs")?,
                );
            }
            if t["status"] == "sold" {
                let pnl = number(t, "pnl")?;
                pnls.push(pnl);
                returns.push(100. * pnl / buys[&format!("{} {}", t["code"], t["entry_day"])]);
                stops += usize::from(t["reason"] == "stop");
            }
        }
        pending = a["book"]["position"].clone();
    }
    pnls.sort_by(|a, b| b.total_cmp(a));
    let start = first.context("空账本")?;
    let elapsed = (NaiveDate::parse_from_str(last, "%Y-%m-%d")?
        - NaiveDate::parse_from_str(start, "%Y-%m-%d")?)
    .num_days() as f64;
    Ok(
        json!({"start":start,"end":last,"opening":opening,"ending":round(ending,2),"net":round(ending-opening,2),"ret":round(100.*(ending/opening-1.),4),"cagr":round(100.*((ending/opening).powf(365.25/elapsed)-1.),4),"drawdown":round(dd,4),"closed":pnls.len(),"wins":pnls.iter().filter(|p|**p>0.).count(),"stops":stops,"worst":round(pnls.last().copied().unwrap_or(0.),2),"worst_pct":round(returns.into_iter().reduce(f64::min).unwrap_or(0.),4),"realized":round(sum(pnls.iter().copied()),2),"without_best":round(sum(pnls.iter().skip(1).copied()),2),"without_best3":round(sum(pnls.iter().skip(3).copied()),2),"fees":round(sum(fees),2),"status_counts":counts,"pending":pending}),
    )
}
pub fn result(m: &Manifest, a: &Accounts) -> Result<Value> {
    let mut years = Map::new();
    let mut previous = None;
    for (y, v) in a {
        let w = &m.years[y].window;
        let selection = replay::selection(m, y, previous)?;
        years.insert(y.clone(),json!({"start":w[0],"end":w[1],"selection":selection,"base":v["base"]["stats"],"stress":v["stress"]["stats"]}));
        previous = Some(v);
    }
    let summary = json!({"base":merge_stats(a,"base")?,"stress":merge_stats(a,"stress")?});
    replay::compare(&summary, &m.historical_summary, "summary")?;
    Ok(
        json!({"rule":ID,"capital_mode":"continuous","summary":summary,"years":years,"coverage":m.coverage,"independent_forward_validated":false,"workbook":folder().join("优化基准逐年逐月明细.xlsx")}),
    )
}
type Sheet = (&'static str, &'static str, Vec<Vec<Value>>);
fn xml(v: &str) -> String {
    v.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
fn workbook(path: &Path, sheets: Vec<Sheet>) -> Result<()> {
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    let mut file = |name: &str, body: &str| -> Result<()> {
        zip.start_file(name, opts)?;
        zip.write_all(body.as_bytes())?;
        Ok(())
    };
    let ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    let rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    let relationships = "http://schemas.openxmlformats.org/package/2006/relationships";
    let mut types = String::from(
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>"#,
    );
    let mut book = format!(r#"<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>"#);
    let mut links = format!(r#"<Relationships xmlns="{relationships}">"#);
    file(
        "_rels/.rels",
        &format!(
            r#"<Relationships xmlns="{relationships}"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>"#
        ),
    )?;
    for (i, (title, head, data)) in sheets.into_iter().enumerate() {
        let n = i + 1;
        types += &format!(
            r#"<Override PartName="/xl/worksheets/sheet{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>"#
        );
        book += &format!(
            r#"<sheet name="{}" sheetId="{n}" r:id="rId{n}"/>"#,
            xml(title)
        );
        links += &format!(
            r#"<Relationship Id="rId{n}" Type="{rel}/worksheet" Target="worksheets/sheet{n}.xml"/>"#
        );
        let mut sheet = format!(
            r#"<worksheet xmlns="{ns}"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" state="frozen"/></sheetView></sheetViews><cols><col min="1" max="26" width="22" customWidth="1"/></cols><sheetData>"#
        );
        for (i, row) in std::iter::once(head.split_whitespace().map(|s| json!(s)).collect())
            .chain(data)
            .enumerate()
        {
            let n = i + 1;
            sheet += &format!(r#"<row r="{n}">"#);
            for (j, v) in row.iter().enumerate() {
                let col = (b'A' + j as u8) as char;
                if v.is_null() {
                    continue;
                }
                sheet += &if v.is_number() {
                    format!(r#"<c r="{col}{n}"><v>{v}</v></c>"#)
                } else {
                    format!(
                        r#"<c r="{col}{n}" t="inlineStr"><is><t>{}</t></is></c>"#,
                        xml(v.as_str().unwrap_or(""))
                    )
                };
            }
            sheet += "</row>";
        }
        sheet += "</sheetData></worksheet>";
        file(&format!("xl/worksheets/sheet{n}.xml"), &sheet)?;
    }
    file("xl/workbook.xml", &(book + "</sheets></workbook>"))?;
    file("xl/_rels/workbook.xml.rels", &(links + "</Relationships>"))?;
    file("[Content_Types].xml", &(types + "</Types>"))?;
    atomic(path, &zip.finish()?.into_inner())
}
pub fn monthly(r: &Value, a: &Accounts) -> Result<()> {
    let (mut totals, mut years, mut months, mut trades, mut curve, mut choices) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for (y, v) in r["years"].as_object().context("缺年度统计")? {
        let s = &v["selection"];
        choices.push(vec![
            json!(y),
            s["selected"].clone(),
            s["latest_information"].clone(),
            s["scores"]["baseline"].clone(),
            s["scores"]["structure"].clone(),
        ]);
    }
    for mode in ["base", "stress"] {
        let mut total = vec![json!(mode)];
        for k in [
            "ending",
            "net",
            "ret",
            "cagr",
            "drawdown",
            "closed",
            "wins",
            "fees",
            "worst_pct",
            "without_best",
            "without_best3",
        ] {
            total.push(r["summary"][mode][k].clone())
        }
        totals.push(total);
        let mut holding = Value::Null;
        let mut grouped = Map::<Vec<(String, Value, Value)>>::new();
        let mut realized = Map::<Vec<f64>>::new();
        let mut fills = Map::<usize>::new();
        for (y, v) in a {
            let account = &v[mode];
            let s = &account["stats"];
            let mut row = vec![json!(y), json!(mode)];
            for k in [
                "start_equity",
                "end_equity",
                "pnl",
                "ret",
                "drawdown",
                "closed",
                "wins",
                "pending",
            ] {
                row.push(s[k].clone())
            }
            years.push(row);
            let mut orders = Map::new();
            for t in account["ledger"].as_array().context("缺逐笔")? {
                let d = string(t, "day")?;
                let month = d[..7].to_owned();
                orders.insert(d.to_owned(), t);
                if t["status"] == "sold" {
                    realized
                        .entry(month.clone())
                        .or_default()
                        .push(number(t, "pnl")?);
                }
                if matches!(t["status"].as_str(), Some("bought" | "sold")) {
                    *fills.entry(month).or_default() += 1;
                }
                let mut row = vec![json!(mode)];
                for k in [
                    "day", "code", "side", "status", "quantity", "limit", "price", "costs", "pnl",
                    "reason",
                ] {
                    row.push(t[k].clone())
                }
                row.extend([
                    t["adaptive_selection"]["selected"].clone(),
                    t["adaptive_selection"]["latest_information"].clone(),
                ]);
                trades.push(row);
            }
            for (d, row) in account["days"].as_object().context("缺逐日")? {
                if let Some(t) = orders.get(d) {
                    if t["status"] == "bought" {
                        holding = t["code"].clone()
                    } else if t["status"] == "sold" {
                        holding = Value::Null
                    }
                }
                grouped.entry(d[..7].into()).or_default().push((
                    d.clone(),
                    row.clone(),
                    holding.clone(),
                ));
                curve.push(vec![
                    json!(mode),
                    json!(d),
                    row["equity"].clone(),
                    row["status"].clone(),
                ]);
            }
        }
        let mut opening = 50000.;
        for (month, rows) in grouped {
            let mut peak = opening;
            let mut dd = 0.0_f64;
            for (_, r, _) in &rows {
                let nav = number(r, "equity")?;
                peak = f64::max(peak, nav);
                dd = dd.max(100. * (1. - nav / peak));
            }
            let (_, r, holding) = rows.last().context("空月")?;
            let end = number(r, "equity")?;
            let sales = realized.remove(&month).unwrap_or_default();
            months.push(vec![
                json!(month),
                json!(mode),
                json!(opening),
                json!(end),
                json!(end - opening),
                json!(sales.len()),
                json!(sum(sales)),
                json!(dd),
                holding.clone(),
                json!(fills.get(&month).copied().unwrap_or(0)),
            ]);
            opening = end;
        }
    }
    workbook(&folder().join("优化基准逐年逐月明细.xlsx"),vec![("总览","成本 期末净值 净盈亏 收益率% 年化% 全程最大回撤% 平仓笔数 盈利笔数 费用 最差单笔% 去最佳1笔盈亏 去最佳3笔盈亏",totals),
        ("逐年","年份 成本 年初净值 年末净值 年内盈亏 收益率% 年内最大回撤% 平仓笔数 盈利笔数 年末持仓",years),
        ("逐月","月份 成本 月初净值 月末净值 月度盈亏 平仓笔数 已实现盈亏 月内最大回撤% 月末持仓 成交笔数",months),
        ("逐笔","成本 日期 证券 方向 状态 数量 限价 成交价 费用 净盈亏 原因 年度入口 信息截止日",trades),
        ("逐日净值","成本 日期 净值 状态",curve),("年度裁决","年份 入口 信息截止日 基础参考收益率 结构参考收益率",choices),
        ("统计口径","项目 说明",vec![vec![json!("资金"),json!("同一笔5万元连续账户，跨年结转。年度及月度净值包含未平仓市值。")],vec![json!("范围"),json!("2018至2026-11-26，2026行业快照偏差及2018早期沪市成交代理沿用冻结口径。")]])])
}
pub fn evidence() -> Result<Value> {
    let file = folder().join("verification.json");
    if file.is_file() {
        let v: Value = read(&file)?;
        ensure!(
            v["benchmark_sha256"] == sha(SPEC.as_bytes()),
            "复算登记与基准不符"
        );
        Ok(v)
    } else {
        Ok(Value::Null)
    }
}
pub fn execute(m: &Manifest, backtest: bool) -> Result<Value> {
    let a = if backtest {
        replay::run(m)?
    } else {
        archive(m)?
    };
    let mut r = result(m, &a)?;
    let dir = folder();
    let _guard = lock(&dir)?;
    monthly(&r, &a)?;
    let v = if backtest {
        let mut accounts = Map::new();
        for (y, series) in &a {
            for (k, v) in series {
                accounts.insert(format!("{y}/{k}"), sha(&serde_json::to_vec(v)?));
            }
        }
        let proof = json!({"rule":ID,"benchmark_sha256":m.benchmark_sha256,"backtest_verified_at":now().to_rfc3339(),"implementation_sha256":sha(&fs::read(std::env::current_exe()?)?),"reference_accounts_verified":18,"accounts":accounts});
        save(&dir.join("verification.json"), &proof)?;
        proof
    } else {
        evidence()?
    };
    r["backtest_verified_at"] = v["backtest_verified_at"].clone();
    r["verified_implementation_sha256"] = v["implementation_sha256"].clone();
    r["reference_accounts_verified"] = v["reference_accounts_verified"].clone();
    r["workbook_sha256"] = json!(sha(&fs::read(dir.join("优化基准逐年逐月明细.xlsx"))?));
    Ok(r)
}
