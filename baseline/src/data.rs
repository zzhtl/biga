use anyhow::{bail, ensure, Context, Result};
use chrono::{DateTime, FixedOffset, Utc};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub type Map<T> = BTreeMap<String, T>;
pub const SPEC: &str = include_str!("../../resources/strategies/model_benchmark.v10.json");
pub const POOL: &str = include_str!("../../resources/strategies/industry_leaders.v7.json");
pub const W_RULE: &str = include_str!("../../resources/strategies/w_breakout.v1.json");
pub const ENTRY: &str = include_str!("../../resources/strategies/adaptive_entry.v1.json");
pub const EXIT_ID: &str = "leader-swing-daily-profit-tiers-v1";
pub const ID: &str = "leader-swing-adaptive-annual-v1";
pub const OUT: &str = "volume-price-core/data/leader-pool/leader-swing-v1";

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_DIRECTORY: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
    pub(crate) static TEST_TIME: std::cell::RefCell<Option<DateTime<FixedOffset>>> = const { std::cell::RefCell::new(None) };
}
pub fn root() -> PathBuf {
    #[cfg(test)]
    if let Some(p) = TEST_DIRECTORY.with_borrow(Clone::clone) {
        return p;
    }
    std::env::var_os("BIGA_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let cwd = std::env::current_dir().unwrap_or_default();
            cwd.ancestors()
                .find(|p| p.join(".data/baseline-v1/manifest.json").is_file())
                .unwrap_or(&cwd)
                .join(".data")
        })
}
pub fn bundle() -> PathBuf {
    root().join("baseline-v1")
}
pub fn now() -> DateTime<FixedOffset> {
    #[cfg(test)]
    if let Some(t) = TEST_TIME.with_borrow(|t| *t) {
        return t;
    }
    Utc::now().with_timezone(&FixedOffset::east_opt(8 * 3600).expect("Shanghai offset"))
}
pub fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub fn read<T: DeserializeOwned>(p: &Path) -> Result<T> {
    let file = File::open(p).with_context(|| format!("读取 {}", p.display()))?;
    if p.extension().is_some_and(|s| s == "gz") {
        Ok(serde_json::from_reader(GzDecoder::new(file))?)
    } else {
        Ok(serde_json::from_reader(file)?)
    }
}
pub fn save(p: &Path, value: &impl Serialize) -> Result<()> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    if p.extension().is_some_and(|s| s == "gz") {
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&bytes)?;
        bytes = gz.finish()?;
    }
    atomic(p, &bytes)
}
pub fn atomic(p: &Path, bytes: &[u8]) -> Result<()> {
    let parent = p.parent().context("文件缺少目录")?;
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(p)?;
    Ok(())
}
pub fn lock(dir: &Path) -> Result<File> {
    fs::create_dir_all(dir)?;
    let f = File::options()
        .create(true)
        .append(true)
        .open(dir.join("run.lock"))?;
    fs2::FileExt::lock_exclusive(&f)?;
    Ok(f)
}
pub fn checked<T: DeserializeOwned>(p: &Path, expected: &str) -> Result<T> {
    let bytes = fs::read(p).with_context(|| format!("读取 {}", p.display()))?;
    ensure!(sha(&bytes) == expected, "{} 指纹不符", p.display());
    Ok(serde_json::from_reader(GzDecoder::new(&bytes[..]))?)
}
#[derive(Deserialize)]
pub struct Year {
    pub market_sha256: String,
    pub expected_sha256: String,
    pub window: [String; 2],
}
#[derive(Deserialize)]
pub struct Manifest {
    pub years: Map<Year>,
    pub calendar: Vec<String>,
    pub paper_calendar: Vec<String>,
    pub coverage: Value,
    pub historical_summary: Value,
    pub reference_manifest: Value,
    pub benchmark_sha256: String,
    pub prior_crossings_sha256: String,
}
impl Manifest {
    pub fn open() -> Result<Self> {
        let raw = fs::read(bundle().join("manifest.json"))
            .context("缺少正式基准行情包 .data/baseline-v1")?;
        ensure!(
            sha(&raw) == "9be5f7cbbf963904bf23c5aa487106116ed7389f61dcf85351a3155946cc5045",
            "行情包清单指纹不符"
        );
        let m: Self = serde_json::from_slice(&raw)?;
        ensure!(
            m.benchmark_sha256 == sha(SPEC.as_bytes()),
            "基准规则指纹不符"
        );
        let spec: Value = serde_json::from_str(SPEC)?;
        let entry: Value = serde_json::from_str(ENTRY)?;
        for (bytes, expected) in [
            (ENTRY, &spec["entry_rule_sha256"]),
            (POOL, &spec["pool_rule_sha256"]),
            (W_RULE, &spec["w_rule_sha256"]),
            (
                include_str!("../../resources/strategies/leader_swing_daily_profit_tiers.v1.json"),
                &spec["exit_rule_sha256"],
            ),
            (
                include_str!("../../resources/strategies/leader_swing_w_union.v1.json"),
                &entry["nomination_sha256"],
            ),
            (
                include_str!("../../resources/strategies/structure_confirmation.v1.json"),
                &entry["structure_sha256"],
            ),
        ] {
            ensure!(
                expected.as_str() == Some(&sha(bytes.as_bytes())),
                "策略登记指纹不符"
            );
        }
        Ok(m)
    }
    pub fn extend_live_calendar(&mut self) -> Result<()> {
        let file = root().join("volume-price-core/data/calendar.json");
        if !file.is_file() {
            return Ok(());
        }
        #[derive(Deserialize)]
        struct Calendar {
            dates: Vec<String>,
        }
        let update: Calendar = read(&file)?;
        let end = self.paper_calendar.last().context("交易日历为空")?;
        if update.dates.last().is_none_or(|d| d <= end) {
            return Ok(());
        }
        ensure!(
            update.dates.windows(2).all(|ds| ds[0] < ds[1])
                && update
                    .dates
                    .iter()
                    .all(|d| chrono::NaiveDate::parse_from_str(d, "%F").is_ok()),
            "交易日历扩展格式错误"
        );
        let start = update
            .dates
            .first()
            .context("日历无起点")?
            .max(&self.paper_calendar[0]);
        let old = self.paper_calendar.iter().filter(|d| *d >= start);
        let new = update.dates.iter().filter(|d| *d >= start && *d <= end);
        ensure!(start <= end && old.eq(new), "交易日历扩展与冻结日期不符");
        let split = update.dates.partition_point(|d| d <= end);
        self.paper_calendar
            .extend_from_slice(&update.dates[split..]);
        Ok(())
    }
    pub fn expected(&self, y: &str) -> Result<Map<Value>> {
        checked(
            &bundle().join("expected").join(format!("{y}.json.gz")),
            &self.years[y].expected_sha256,
        )
    }
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(from = "WireBar", into = "WireBar")]
pub struct Bar {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub previous: f64,
    pub upper: f64,
    pub lower: f64,
    pub amount: f64,
    pub paused: bool,
    pub st: bool,
}
type WireBar = (f64, f64, f64, f64, f64, f64, f64, f64, bool, bool);
impl From<WireBar> for Bar {
    fn from((open, high, low, close, previous, upper, lower, amount, paused, st): WireBar) -> Self {
        Self {
            open,
            high,
            low,
            close,
            previous,
            upper,
            lower,
            amount,
            paused,
            st,
        }
    }
}
impl From<Bar> for WireBar {
    fn from(b: Bar) -> Self {
        (
            b.open, b.high, b.low, b.close, b.previous, b.upper, b.lower, b.amount, b.paused, b.st,
        )
    }
}
#[derive(Default, Deserialize, Serialize, Clone)]
pub struct Session {
    pub pool: Vec<String>,
    pub records: Vec<String>,
    pub ineligible: Vec<String>,
    pub w: Option<Map<Value>>,
    #[serde(default)]
    pub quotes: Map<f64>,
    #[serde(default)]
    pub auction: Map<f64>,
}
#[derive(Default, Deserialize, Serialize)]
pub struct Market {
    pub sessions: Map<Session>,
    pub bars: Map<Map<Bar>>,
    pub actions: Vec<Value>,
}
impl Market {
    pub fn bar(&self, k: &str, d: &str) -> Result<Bar> {
        self.bars
            .get(k)
            .and_then(|b| b.get(d))
            .copied()
            .with_context(|| format!("{d} {k} 缺日线"))
    }
}
pub fn number(v: &Value, key: &str) -> Result<f64> {
    v[key].as_f64().with_context(|| format!("缺少数值 {key}"))
}
pub fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key].as_str().with_context(|| format!("缺少字段 {key}"))
}
pub fn cents(n: f64) -> Result<i64> {
    ensure!(
        n.is_finite() && n > 0. && (n * 100. - (n * 100.).round()).abs() < 1e-6,
        "报价不合法 {n}"
    );
    Ok((n * 100.).round() as i64)
}
pub fn index(cal: &[String], day: &str) -> Result<usize> {
    cal.binary_search_by(|v| v.as_str().cmp(day))
        .map_err(|_| anyhow::anyhow!("{day} 不在交易日历"))
}
pub fn history<'a>(cal: &'a [String], day: &str, n: usize) -> Result<&'a [String]> {
    let i = index(cal, day)?;
    if i < n {
        bail!("{day} 缺少 {n} 日历史")
    }
    Ok(&cal[i - n..i])
}
pub fn round(n: f64, p: usize) -> f64 {
    format!("{n:.p$}")
        .parse()
        .expect("formatted finite decimal")
}
pub fn read_body(response: reqwest::blocking::Response) -> Result<Vec<u8>> {
    let mut b = vec![];
    response
        .error_for_status()?
        .take(64 * 1024 * 1024 + 1)
        .read_to_end(&mut b)?;
    ensure!(b.len() <= 64 * 1024 * 1024, "行情响应过大");
    Ok(b)
}
