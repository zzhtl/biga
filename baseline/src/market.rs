use crate::data::*;
use anyhow::{ensure, Context, Result};
use chrono::DateTime;
use reqwest::blocking::Client;
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub fn data() -> PathBuf {
    root().join("volume-price-core/data")
}
pub fn exchange(k: &str) -> Result<String> {
    let (ex, code) = k.split_once('.').context("证券代码格式错误")?;
    ensure!(
        matches!(ex, "sh" | "sz") && code.len() == 6 && code.bytes().all(|b| b.is_ascii_digit()),
        "证券代码无效"
    );
    Ok(format!("{code}.{}", ex.to_uppercase()))
}
pub fn code(s: &str) -> Result<String> {
    let (n, ex) = s.split_once('.').context("证券代码缺少交易所")?;
    let k = format!("{}.{}", ex.to_lowercase(), n);
    exchange(&k)?;
    Ok(k)
}
pub fn flag(v: &Value) -> Result<bool> {
    match v {
        Value::Bool(b) => Ok(*b),
        _ => match v.as_u64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => anyhow::bail!("交易状态无效"),
        },
    }
}
#[derive(Clone)]
pub struct Daily {
    pub bar: Bar,
    pub volume: f64,
    pub factor: f64,
}
pub struct Feed {
    pub client: Client,
    last: Option<Instant>,
}
impl Feed {
    pub fn new() -> Result<Self> {
        Ok(Self {
            client: Client::builder()
                .timeout(Duration::from_secs(15))
                .user_agent("Mozilla/5.0")
                .build()?,
            last: None,
        })
    }
    pub fn zz(&mut self, endpoint: &str, query: &[(&str, &str)]) -> Result<Value> {
        if let Some(last) = self.last {
            std::thread::sleep(Duration::from_millis(2050).saturating_sub(last.elapsed()));
        }
        self.last = Some(Instant::now());
        let response: Value = serde_json::from_slice(&read_body(
            self.client
                .get(format!(
                    "https://api.zizizaizai.com/v3/market/kline/{endpoint}"
                ))
                .header("sdk-key", "anonymous")
                .query(query)
                .send()?,
        )?)?;
        ensure!(response["code"] == 200, "ZZShare 业务响应失败");
        Ok(response["data"].clone())
    }
    pub fn pages(
        &self,
        root: &str,
        report: &str,
        cols: &str,
        filter: &str,
        sort: &str,
        size: u64,
    ) -> Result<Vec<Value>> {
        let mut rows = vec![];
        let mut total = None;
        for page in 1..=1000 {
            let r: Value = serde_json::from_slice(&read_body(
                self.client
                    .get(root)
                    .query(&[
                        ("reportName", report),
                        ("columns", cols),
                        ("filter", filter),
                        ("pageSize", &size.to_string()),
                        ("pageNumber", &page.to_string()),
                        ("sortColumns", sort),
                        ("sortTypes", &vec!["1"; sort.split(',').count()].join(",")),
                        ("source", "HSF10"),
                        ("client", "PC"),
                    ])
                    .send()?,
            )?)?;
            if r["code"] == 9201
                && r["message"]
                    .as_str()
                    .is_some_and(|s| s == "返回数据为空" || s.contains("暂无"))
            {
                ensure!(page == 1, "分页中途消失");
                return Ok(vec![]);
            }
            ensure!(r["success"] == true, "{report} 查询失败 {}", r["message"]);
            let b = &r["result"];
            let count = b["count"].as_u64().context("缺分页总数")?;
            ensure!(total.get_or_insert(count) == &count, "分页期间数量变化");
            rows.extend(
                b["data"]
                    .as_array()
                    .context("分页数据无效")?
                    .iter()
                    .cloned(),
            );
            if page >= b["pages"].as_u64().context("缺总页数")? {
                ensure!(rows.len() as u64 == count, "分页未取全");
                return Ok(rows);
            }
        }
        anyhow::bail!("分页范围异常")
    }
    pub fn daily(&mut self, day: &str) -> Result<Map<Daily>> {
        let stamp = day.replace('-', "");
        let path = daily_path(day);
        let cached = path.is_file();
        let block: Value = if cached {
            read(&path)?
        } else {
            json!({"received_at":now(),"response":self.zz("day",&[("trade_date",&stamp),("candle_mode","0"),("limit","6500")])?})
        };
        let b = &block["response"];
        let rows = b["list"].as_array().context("缺全市场日线")?;
        ensure!(
            !rows.is_empty() && b["count"].as_u64() == Some(rows.len() as u64),
            "{day} 全市场日线不完整"
        );
        let mut map = Map::new();
        for r in rows {
            ensure!(r["trade_date"] == stamp, "日线日期不符");
            let sym = string(r, "ts_code")?;
            let b = Bar {
                open: number(r, "open")?,
                high: number(r, "high")?,
                low: number(r, "low")?,
                close: number(r, "close")?,
                previous: number(r, "prev_close")?,
                upper: number(r, "high_limit")?,
                lower: number(r, "low_limit")?,
                amount: number(r, "turnover")?,
                paused: flag(&r["is_paused"])?,
                st: flag(&r["is_st"])?,
            };
            ensure!(
                map.insert(
                    sym.into(),
                    Daily {
                        bar: b,
                        volume: number(r, "volume")?,
                        factor: r["factor"].as_f64().unwrap_or(0.)
                    }
                )
                .is_none(),
                "日线代码重复"
            );
        }
        if !cached {
            save(&path, &block)?
        }
        Ok(map)
    }
    pub fn metadata(
        &self,
        day: &str,
        report: &str,
        cols: &str,
        filter: &str,
        path: &Path,
    ) -> Result<(Vec<Value>, Value)> {
        let cached = path.exists();
        let value = if cached {
            read(path)?
        } else {
            ensure!(
                now().format("%F %T").to_string() < format!("{day} 14:55:00"),
                "缺14:55前采集的 {report}"
            );
            json!({"received_at":now(),"response":self.pages("https://datacenter-web.eastmoney.com/api/data/v1/get",report,cols,filter,"SECUCODE",500)?})
        };
        let received = DateTime::parse_from_rfc3339(string(&value, "received_at")?)?;
        ensure!(
            received <= now()
                && received
                    .with_timezone(now().offset())
                    .format("%F %T")
                    .to_string()
                    < format!("{day} 14:55:00"),
            "财务或行业快照超出截点"
        );
        let rows = value["response"]
            .as_array()
            .context("财报数据无效")?
            .clone();
        ensure!(!rows.is_empty(), "{report} 表为空");
        if !cached {
            save(path, &value)?
        }
        Ok((
            rows,
            json!({"report":report,"filter":filter,"received_at":received,"path":relative(path),"sha256":sha(&std::fs::read(path)?)}),
        ))
    }
    pub fn records(&self, start: &str, end: &str) -> Result<Vec<String>> {
        let path = root()
            .join(OUT)
            .join("dividends/rust")
            .join(format!("{start}_{end}.json.gz"));
        let legacy = root().join(OUT).join("dividends");
        let r = if path.is_file() {
            read(&path)?
        } else if legacy.join(format!("{start}_{end}_1.json.gz")).is_file() {
            let mut rows = vec![];
            let mut expected = None;
            for page in 1..=1000 {
                let obj: Value = read(&legacy.join(format!("{start}_{end}_{page}.json.gz")))?;
                let rec = &obj["response"];
                let total = rec["count"].as_u64().context("缺登记记录数")?;
                ensure!(
                    expected.get_or_insert(total) == &total && rec["params"]["pageNumber"] == page,
                    "登记日分页或总数不符"
                );
                rows.extend(
                    rec["rows"]
                        .as_array()
                        .context("缺登记记录")?
                        .iter()
                        .cloned(),
                );
                if page >= rec["pages"].as_u64().context("缺总页数")? {
                    break;
                }
            }
            ensure!(expected == Some(rows.len() as u64), "登记日分页不全");
            json!({"rows":rows})
        } else {
            let filter = format!("(EQUITY_RECORD_DATE>='{start}')(EQUITY_RECORD_DATE<='{end}')");
            let rows = self.pages(
                "https://datacenter.eastmoney.com/securities/api/data/v1/get",
                "RPT_F10_DIVIDEND_MAIN",
                "SECUCODE,NOTICE_DATE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,INFO_CODE",
                &filter,
                "EQUITY_RECORD_DATE,SECUCODE,INFO_CODE",
                500,
            )?;
            let v = json!({"rows":rows,"received_at":now()});
            save(&path, &v)?;
            v
        };
        let mut codes = BTreeSet::new();
        for row in r["rows"].as_array().context("登记日数据不完整")? {
            let d = day_field(row, "EQUITY_RECORD_DATE")?;
            ensure!(start <= d && d <= end, "登记日越界");
            if d == end && day_field(row, "NOTICE_DATE")? < d {
                let sym = string(row, "SECUCODE")?;
                if sym.ends_with(".SH") || sym.ends_with(".SZ") {
                    codes.insert(code(sym)?);
                }
            }
        }
        Ok(codes.into_iter().collect())
    }
    pub fn actions(&self, k: &str, start: &str, end: &str) -> Result<Vec<Value>> {
        let sym = exchange(k)?;
        let path = root()
            .join(OUT)
            .join("dividends/forward")
            .join(k)
            .join(format!("{start}_{end}.json.gz"));
        let v: Value = if path.is_file() {
            read(&path)?
        } else {
            let filter = format!(
                "(SECUCODE=\"{sym}\")(EX_DIVIDEND_DATE>='{start}')(EX_DIVIDEND_DATE<='{end}')"
            );
            let rows=self.pages("https://datacenter.eastmoney.com/securities/api/data/v1/get","RPT_F10_DIVIDEND_MAIN","SECUCODE,NOTICE_DATE,IMPL_PLAN_PROFILE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,PAY_CASH_DATE,INFO_CODE",&filter,"EX_DIVIDEND_DATE,INFO_CODE",500)?;
            let v = json!({"received_at":now(),"response":{"body":{"success":true,"result":{"count":rows.len(),"data":rows}}}});
            save(&path, &v)?;
            v
        };
        let body = &v["response"]["body"];
        let result = &body["result"];
        if result.is_null() {
            ensure!(body["code"] == 9201, "权益查询缺失");
            return Ok(vec![]);
        }
        let rows = result["data"].as_array().context("权益记录无效")?;
        ensure!(
            result["count"].as_u64() == Some(rows.len() as u64),
            "权益记录不全"
        );
        let mut out = vec![];
        for r in rows {
            let day = day_field(r, "EX_DIVIDEND_DATE")?;
            ensure!(
                r["SECUCODE"] == sym && day >= start && day <= end,
                "权益股票或日期不符"
            );
            let notice = day_field(r, "NOTICE_DATE")?;
            let record = day_field(r, "EQUITY_RECORD_DATE")?;
            let pay = day_field(r, "PAY_CASH_DATE")?;
            let plan = string(r, "IMPL_PLAN_PROFILE")?
                .trim_end_matches("(含税)")
                .trim_end_matches("（含税）");
            if let Some(s) = plan
                .strip_prefix("10派")
                .and_then(|s| s.strip_suffix('元'))
                .and_then(|s| s.parse::<f64>().ok())
            {
                out.push(json!({"code":k,"date":record,"announced_date":notice,"exit_date":day,"pay_date":pay,"cash_per_share":s/10.,"reserve_ratio":0.,"source":relative(&path),"source_sha256":sha(&std::fs::read(&path)?)}))
            } else {
                let known = root().join("volume-price-core/data/corporate-actions.json");
                let verified: Value =
                    read(&known).context("复合分派需保存带上市日期的公告核验记录")?;
                let a = verified["actions"]
                    .as_array()
                    .context("缺公司行动列表")?
                    .iter()
                    .find(|a| {
                        a["code"] == k
                            && a["date"] == record
                            && a["exit_date"] == day
                            && a["announced_date"] == notice
                    })
                    .context("转增数量和上市日待核")?;
                let file = root().join(
                    string(a, "source")?
                        .strip_prefix(".data/")
                        .context("权益来源路径错误")?,
                );
                ensure!(
                    sha(&std::fs::read(file)?) == a["source_sha256"],
                    "权益公告指纹不符"
                );
                out.push(a.clone());
            }
        }
        Ok(out)
    }
}
pub fn relative(path: &Path) -> String {
    format!(
        ".data/{}",
        path.strip_prefix(root()).unwrap_or(path).display()
    )
}
pub fn daily_path(d: &str) -> PathBuf {
    data()
        .join("sector-200/daily")
        .join(format!("{}.json.gz", d.replace('-', "")))
}
pub fn day_field<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    string(v, k)?.get(..10).context("缺少日期")
}
