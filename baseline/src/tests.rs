use super::*;
use crate::{account::*, market::Feed, strategy::Rates};
use std::{fs, path::Path};
use tempfile::TempDir;

struct Sandbox {
    _dir: TempDir,
}
impl Sandbox {
    fn new() -> Result<Self> {
        let original = data::root();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(".data");
        fs::create_dir_all(path.join("baseline-v1/expected"))?;
        for entry in fs::read_dir(original.join("baseline-v1"))? {
            let e = entry?;
            if e.file_type()?.is_file() {
                fs::copy(e.path(), path.join("baseline-v1").join(e.file_name()))?;
            }
        }
        for entry in fs::read_dir(original.join("baseline-v1/expected"))? {
            let e = entry?;
            fs::copy(
                e.path(),
                path.join("baseline-v1/expected").join(e.file_name()),
            )?;
        }
        TEST_DIRECTORY.with_borrow_mut(|d| *d = Some(path));
        Ok(Self { _dir: dir })
    }
    fn time(t: &str) {
        TEST_TIME.with_borrow_mut(|v| *v = Some(chrono::DateTime::parse_from_rfc3339(t).unwrap()));
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        TEST_DIRECTORY.with_borrow_mut(|d| *d = None);
        TEST_TIME.with_borrow_mut(|t| *t = None);
    }
}
#[test]
fn all_four_accounts_match_every_field_across_nine_years() -> Result<()> {
    let m = Manifest::open()?;
    let results = replay::run(&m)?;
    let summary = report::result(&m, &results)?;
    assert_eq!(summary["summary"]["base"]["ending"], 101634.34);
    assert_eq!(summary["summary"]["stress"]["ending"], 97700.52);
    assert_eq!(results.values().map(|v| v.len()).sum::<usize>(), 36);
    Ok(())
}
#[test]
fn missing_workbook_can_be_regenerated_without_attesting_new_code() -> Result<()> {
    let _s = Sandbox::new()?;
    let m = Manifest::open()?;
    let folder = report::folder();
    fs::create_dir_all(&folder)?;
    let old = json!({"benchmark_sha256":m.benchmark_sha256,"implementation_sha256":"previous-binary","backtest_verified_at":"previous-run","reference_accounts_verified":18});
    let proof = folder.join("verification.json");
    save(&proof, &old)?;
    let bytes = fs::read(&proof)?;
    let monthly = report::execute(&m, false)?;
    assert!(Path::new(string(&monthly, "workbook")?).exists());
    assert_eq!(fs::read(proof)?, bytes);
    fs::remove_file(string(&monthly, "workbook")?)?;
    for stage in ["status", "review"] {
        assert_eq!(paper::execute(&m, stage, None)?["cash"], 50000.);
    }
    Ok(())
}
fn position() -> Position {
    serde_json::from_value(json!({"code":"sh.600588","date":"2019-04-30","entry":18.,"entry_cost":5.,"quantity":1000,"due":"2019-05-08"})).unwrap()
}
#[test]
fn delayed_share_listing_blocks_sale_then_releases_the_same_quantity() -> Result<()> {
    let mut book = Book {
        position: Some(position()),
        ..Book::default()
    };
    let k = "sh.600588";
    let ex = "2019-05-07";
    let next = "2019-05-08";
    let a = json!({"code":k,"date":"2019-05-06","announced_date":"2019-04-26","exit_date":ex,"pay_date":ex,"shares_available_date":next,"cash_per_share":0.25,"reserve_ratio":0.3,"source":"公告","source_sha256":"proof"});
    let mut market = Market {
        actions: vec![a],
        ..Default::default()
    };
    let bar = Bar {
        open: 13.65,
        high: 14.,
        low: 13.,
        close: 13.65,
        previous: 13.65,
        upper: 15.,
        lower: 12.,
        amount: 2e8,
        paused: false,
        st: false,
    };
    market
        .bars
        .insert(k.into(), Map::from([(ex.into(), bar), (next.into(), bar)]));
    distributions(&mut book, &market, ex, 18., 13.65)?;
    distributions(&mut book, &market, ex, 18., 13.65)?;
    assert_eq!(book.position.as_ref().unwrap().quantity, 1300);
    assert_eq!(book.cash, 50250.);
    let order = json!({"side":"sell","code":k,"reason":"stop","quantity":1300});
    let s = Session {
        auction: Map::from([(k.into(), 2000.)]),
        ..Default::default()
    };
    assert_eq!(
        settle(&mut book, ex, &order, &market, &s, Rates::on(ex, 0.))?["status"],
        "exit_blocked"
    );
    assert_eq!(
        settle(&mut book, next, &order, &market, &s, Rates::on(next, 0.))?["status"],
        "sold"
    );
    Ok(())
}
#[test]
fn legacy_maturity_sells_without_requiring_a_new_annual_decision() -> Result<()> {
    let _s = Sandbox::new()?;
    Sandbox::time("2026-12-02T10:01:00+08:00");
    let manifest = Manifest::open()?;
    let day = "2026-12-02";
    let k = "sh.600588";
    let bought = "2026-11-24";
    // This pre-upgrade position has no exit_policy, and yesterday's review is complete.
    let state = json!({"cash":32000.,"position":{"code":k,"date":bought,"due":day,"entry":18.,"entry_cost":5.,"quantity":1000,"checked_through":"2026-12-01"},"selection_sha256":serde_json::from_str::<Value>(SPEC)?["account_selection_sha256"],"days":{bought:{"name":"旧持仓","status":"settled","order":{"side":"buy","code":k},"outcome":{"status":"bought","exit_plan":{"stop_loss_trigger":16.92}}}}});
    let book = paper::forward().join("book.json");
    save(&book, &state)?;
    let actions = root()
        .join(OUT)
        .join(format!("dividends/forward/{k}/{day}_{day}.json.gz"));
    save(
        &actions,
        &json!({"response":{"body":{"success":true,"result":{"count":0,"data":[]}}}}),
    )?;
    let v = paper::execute(&manifest, "plan", None)?;
    assert_eq!(v["today"]["order"]["reason"], "expiry");
    assert_eq!(v["today"]["order"]["quantity"], 1000);
    let once = fs::read(&book)?;
    paper::execute(&manifest, "plan", None)?;
    assert_eq!(fs::read(book)?, once);
    assert_eq!(
        paper::execute(&manifest, "replay", Some(day))?["record"],
        v["today"]
    );
    Ok(())
}
#[test]
fn incomplete_year_blocks_new_entries_only() -> Result<()> {
    let m = Manifest::open()?;
    assert!(replay::paper_selection(&m, "2027")
        .unwrap_err()
        .to_string()
        .contains("完整年度"));
    assert_eq!(replay::paper_selection(&m, "2026")?["selected"], "baseline");
    Ok(())
}
#[test]
#[ignore = "迁移验收使用本机保留的实际财报、行业与日线快照"]
fn archived_real_roster_matches_and_formal_snapshot_survives_a_preview() -> Result<()> {
    let original_root = data::root();
    let day = "2026-12-03";
    let reference: Value = read(&pool::roster_path(day, false))?;
    let _s = Sandbox::new()?;
    let src = original_root.join("volume-price-core/data");
    let dst = market::data();
    fn copy(src: &Path, dst: &Path) -> Result<()> {
        if src.is_dir() {
            fs::create_dir_all(dst)?;
            for r in fs::read_dir(src)? {
                let r = r?;
                copy(&r.path(), &dst.join(r.file_name()))?
            }
        } else {
            fs::create_dir_all(dst.parent().unwrap())?;
            fs::copy(src, dst)?;
        }
        Ok(())
    }
    for sub in [
        "sector-200/daily",
        "sector-200/themes",
        "leader-pool/sources/2026-12-02",
        "leader-pool/market-cap/2026-12-02.json.gz",
    ] {
        copy(&src.join(sub), &dst.join(sub))?;
    }
    Sandbox::time("2026-12-02T16:30:00+08:00");
    let m = Manifest::open()?;
    let mut feed = Feed::new()?;
    let got = pool::build(&mut feed, &m.paper_calendar, day, true)?;
    let frozen = fs::read(pool::roster_path(day, true))?;
    let list = |v: &Value| {
        v["pool"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["symbol"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(list(&got.metadata), list(&reference));
    assert_eq!(got.metadata["counts"], reference["counts"]);
    Sandbox::time("2026-12-02T16:31:30+08:00");
    pool::build(&mut feed, &m.paper_calendar, day, false)?;
    assert_eq!(fs::read(pool::roster_path(day, true))?, frozen);
    Ok(())
}

#[test]
fn frozen_purchase_settles_once_using_verified_last_minute() -> Result<()> {
    let _s = Sandbox::new()?;
    Sandbox::time("2026-12-02T15:06:00+08:00");
    let d = "2026-12-02";
    let k = "sh.600000";
    let state = json!({"cash":50000.,"position":null,"selection_sha256":serde_json::from_str::<Value>(SPEC)?["account_selection_sha256"],
        "days":{d:{"date":d,"recorded_at":"2026-12-02T14:55:45+08:00","status":"recorded","exit_policy":EXIT_ID,"decision_reason":"测试冻结意向","order":{"side":"buy","code":k,"quantity":100,"reference":10.,"limit":10.30,"budget":25000.,"due":null}}}});
    let path = paper::forward().join("book.json");
    save(&path, &state)?;
    let b = json!({"ts_code":"600000.SH","trade_date":"20261202","open":10.,"close":10.,"high":10.1,"low":9.9,"prev_close":10.,"high_limit":11.,"low_limit":9.,"volume":100000,"turnover":1e6,"is_paused":0,"is_st":0,"factor":1});
    save(
        &market::daily_path(d),
        &json!({"response":{"count":1,"list":[b]}}),
    )?;
    save(
        &root()
            .join(OUT)
            .join("auction")
            .join(d)
            .join(format!("{k}.json.gz")),
        &json!({"response":{"code":k,"date":d,"rows":vec![json!({"price":10.,"vol":20});240]}}),
    )?;
    let m = Manifest::open()?;
    let v = paper::execute(&m, "review", None)?;
    assert_eq!(v["position"]["quantity"], 100);
    assert_eq!(v["today"]["outcome"]["status"], "bought");
    assert_eq!(v["cash"], 48993.99);
    let once = fs::read(&path)?;
    paper::execute(&m, "review", None)?;
    assert_eq!(once, fs::read(path)?);
    Ok(())
}

#[test]
fn next_year_calendar_can_extend_exits_while_entry_reference_is_incomplete() -> Result<()> {
    let _dir = Sandbox::new()?;
    let mut m = Manifest::open()?;
    let final_day = m.paper_calendar.last().unwrap().clone();
    let extension = root().join("volume-price-core/data/calendar.json");
    save(&extension, &json!({"dates":[final_day,"2027-01-04"]}))?;
    m.extend_live_calendar()?;
    assert_eq!(m.paper_calendar.last().unwrap(), "2027-01-04");
    assert!(replay::paper_selection(&m, "2027").is_err());
    let mut m = Manifest::open()?;
    save(&extension, &json!({"dates":["2026-12-28","2027-01-04"]}))?;
    assert!(m.extend_live_calendar().is_err());
    Ok(())
}
