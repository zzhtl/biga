//! 按公开主题指数动态建池，避免把本地已有股票或固定代码清单当作行业范围。
use crate::db::{models::StockInfo, repository, DbPool};
use chrono::{DateTime, NaiveDate, Utc};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};

pub const DESCRIPTION: &str = "科技为主：人工智能/AI应用、算力、半导体芯片、机器人候选至少占实际股票池80%；银行及非科技大盘股仅作为防御备选，合计不超过实际池20%。同时属于科技指数的大盘股按科技归类，不重复计数。按国证相关指数最新已公布成分建池，仅保留沪深主板普通A股，最多100只。优先比较科技机会；只有当指数环境、相对强弱、回撤与成交承接支持防御时才考虑防御备选，没有合适机会则空仓。银行或大市值标签不自动代表低风险，须核对实际业务、财务及隔夜风险；指数归属不是买入信号，也不是公司质量或未来收益保证。";

const INDICES: [(&str, &str, &str); 6] = [
    ("980112", "国证AI应用", "人工智能 / AI应用"),
    ("399363", "国证算力", "算力基础设施"),
    ("980017", "国证芯片", "半导体 / 芯片"),
    ("980022", "机器人产业", "机器人"),
    ("399431", "国证银行", "银行 / 防御候选"),
    ("399314", "巨潮大盘", "大盘蓝筹候选"),
];

pub struct Universe {
    pub stocks: Vec<StockInfo>,
    pub sources: BTreeMap<String, Vec<Value>>,
}

pub(super) fn defensive_only(sources: &[Value]) -> bool {
    let technology = sources.iter().any(|source| {
        INDICES[..4].iter().any(|(code, _, _)| source["index_code"].as_str() == Some(*code))
    });
    !technology && sources.iter().any(|source| {
        INDICES[4..].iter().any(|(code, _, _)| source["index_code"].as_str() == Some(*code))
    })
}

pub(super) fn limit_defensive_pool(stocks: Vec<StockInfo>, sources: &BTreeMap<String, Vec<Value>>) -> Vec<StockInfo> {
    let is_defensive = |stock: &StockInfo| sources.get(&stock.symbol).is_some_and(|items| defensive_only(items));
    let growth_count = stocks.iter().filter(|stock| !is_defensive(stock)).count();
    let defensive_count = stocks.iter().filter(|stock| is_defensive(stock)).count();
    // D / (G + D) <= 20% 等价于 D <= G / 4，不能把不足100只的池仍按20只补足。
    let defensive_limit = defensive_count.min(growth_count / 4).min(20);
    let growth_limit = 100 - defensive_limit;
    let (mut growth, mut defensive) = (0, 0);
    stocks.into_iter().filter(|stock| {
        if is_defensive(stock) {
            if defensive >= defensive_limit { return false; }
            defensive += 1;
        } else {
            if growth >= growth_limit { return false; }
            growth += 1;
        }
        true
    }).collect()
}

#[derive(Deserialize)]
struct Response {
    code: i64,
    data: Members,
}

#[derive(Deserialize)]
struct Members {
    total: usize,
    rows: Vec<Member>,
}

#[derive(Deserialize)]
struct Member {
    #[serde(rename = "dateStr")]
    date: String,
    seccode: String,
    secname: String,
}

fn parse(raw: &str, required: NaiveDate, today: NaiveDate) -> Result<Vec<Member>, String> {
    let response: Response =
        serde_json::from_str(raw).map_err(|e| format!("主题成分格式无效：{e}"))?;
    if response.code != 200
        || response.data.total == 0
        || response.data.total > 1000
        || response.data.rows.len() != response.data.total
    {
        return Err("主题成分未完整返回，不能以残缺股票池继续选股".into());
    }
    let mut symbols = HashSet::new();
    for row in &response.data.rows {
        let date =
            NaiveDate::parse_from_str(&row.date, "%Y-%m-%d").map_err(|_| "主题成分日期无效")?;
        if date < required
            || date > today
            || row.secname.trim().is_empty()
            || row.seccode.len() != 6
            || !row.seccode.bytes().all(|b| b.is_ascii_digit())
            || !symbols.insert(&row.seccode)
        {
            return Err(format!(
                "主题成分日期或证券信息无效：{} {}，至少需要 {required}",
                row.seccode, row.date
            ));
        }
    }
    Ok(response.data.rows)
}

async fn members(
    pool: &DbPool,
    client: &reqwest::Client,
    code: &str,
    now: DateTime<Utc>,
) -> Result<(Vec<Member>, String, String), String> {
    let local = now + chrono::Duration::hours(8);
    let required = super::data::completed_session(now);
    let url = format!("https://www.cnindex.com.cn/sample-detail/detail?indexcode={code}&date=&pageNum=1&rows=1000");
    let cached: Option<(String, String, i64)> = sqlx::query_as("SELECT raw_json,id,fetched_at FROM market_raw_responses WHERE provider='cnindex' AND resource='theme_members' AND symbol=? ORDER BY fetched_at DESC LIMIT 1")
        .bind(code).fetch_optional(pool).await.map_err(|e| e.to_string())?;
    if let Some((raw, hash, fetched)) = cached {
        let fetched_today = DateTime::from_timestamp(fetched, 0).is_some_and(|date| {
            (date + chrono::Duration::hours(8)).date_naive() == local.date_naive() && date <= now
        });
        if fetched_today {
            if let Ok(rows) = parse(&raw, required, local.date_naive()) {
                return Ok((rows, url, hash));
            }
        }
    }
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("主题 {code} 获取失败：{e}"))?;
    if !response.status().is_success() {
        return Err(format!("主题 {code} 返回 HTTP {}", response.status()));
    }
    let raw = response.text().await.map_err(|e| e.to_string())?;
    if raw.len() > 1024 * 1024 {
        return Err("主题成分响应过大".into());
    }
    let rows =
        parse(&raw, required, local.date_naive()).map_err(|e| format!("主题 {code}：{e}"))?;
    let hash = format!("{:x}", Sha256::digest(raw.as_bytes()));
    // 同一原文可在另一个交易日再次核实，更新查询时间但保留原文指纹。
    sqlx::query("INSERT INTO market_raw_responses(id,provider,resource,symbol,url,raw_json,fetched_at) VALUES(?,'cnindex','theme_members',?,?,?,?) ON CONFLICT(id) DO UPDATE SET fetched_at=excluded.fetched_at")
        .bind(&hash).bind(code).bind(&url).bind(raw).bind(now.timestamp()).execute(pool).await.map_err(|e| e.to_string())?;
    Ok((rows, url, hash))
}

pub async fn universe(pool: &DbPool, now: DateTime<Utc>) -> Result<Universe, String> {
    let client = reqwest::Client::builder()
        .user_agent("Mozilla/5.0")
        .referer(false)
        .default_headers({
            let mut headers = reqwest::header::HeaderMap::new();
            headers.insert(
                reqwest::header::REFERER,
                reqwest::header::HeaderValue::from_static("https://www.cnindex.com.cn/"),
            );
            headers
        })
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let (a, b, c, d) = tokio::join!(
        members(pool, &client, INDICES[0].0, now),
        members(pool, &client, INDICES[1].0, now),
        members(pool, &client, INDICES[2].0, now),
        members(pool, &client, INDICES[3].0, now)
    );
    let (e, f) = tokio::join!(
        members(pool, &client, INDICES[4].0, now),
        members(pool, &client, INDICES[5].0, now)
    );
    let mut sources: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut groups = Vec::new();
    for ((code, name, theme), result) in INDICES.into_iter().zip([a, b, c, d, e, f]) {
        let (rows, url, hash) = result?;
        let mut group = Vec::new();
        for row in rows {
            let stock = StockInfo {
                exchange: if row.seccode.starts_with('6') {
                    "sh"
                } else {
                    "sz"
                }
                .into(),
                symbol: row.seccode,
                name: row.secname,
            };
            if !super::data::eligible_stock(&stock) {
                continue;
            }
            sources.entry(stock.symbol.clone()).or_default().push(json!({"theme":theme,"index_code":code,"index_name":name,"as_of":row.date,"url":url,"sha256":hash}));
            group.push(stock);
        }
        if group.is_empty() {
            return Err(format!("{name} 没有可核实的沪深主板候选"));
        }
        groups.push(group);
    }
    // 各来源先轮流取股并去重，再按实际科技数量限制防御比例及总数。
    let mut stocks = Vec::new();
    let mut selected = HashSet::new();
    for index in 0..groups.iter().map(Vec::len).max().unwrap_or(0) {
        for group in &groups {
            if let Some(stock) = group.get(index) {
                if selected.insert(stock.symbol.clone()) {
                    stocks.push(stock.clone());
                }
            }
        }
    }
    let stocks = limit_defensive_pool(stocks, &sources);
    if stocks.len() < 10 {
        return Err("成长与防御方向的沪深主板候选不足10只".into());
    }
    repository::batch_insert_stock_info(pool, stocks.clone())
        .await
        .map_err(|e| e.to_string())?;
    Ok(Universe { stocks, sources })
}
