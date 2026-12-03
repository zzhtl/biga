use crate::{
    data::*,
    market::{data, exchange, Feed},
    pattern,
};
use anyhow::{ensure, Context, Result};
use flate2::read::ZlibDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    time::Duration,
};
#[derive(Serialize, Deserialize, Clone)]
struct Minute {
    day: String,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
    amount: f64,
}
fn request(sock: &mut TcpStream, packet: &[u8]) -> Result<Vec<u8>> {
    sock.write_all(packet)?;
    let mut h = [0u8; 16];
    sock.read_exact(&mut h)?;
    let size = u16::from_le_bytes([h[12], h[13]]) as usize;
    let decoded = u16::from_le_bytes([h[14], h[15]]) as usize;
    let mut bytes = vec![0; size];
    sock.read_exact(&mut bytes)?;
    if size == decoded {
        return Ok(bytes);
    }
    let mut out = vec![];
    ZlibDecoder::new(&bytes[..])
        .take(decoded as u64 + 1)
        .read_to_end(&mut out)?;
    ensure!(out.len() == decoded, "TDX 响应长度错误");
    Ok(out)
}
fn socket() -> Result<TcpStream> {
    let server: SocketAddr = "101.35.121.35:7709".parse()?;
    let timeout = Duration::from_secs(5);
    let mut sock = TcpStream::connect_timeout(&server, timeout)?;
    sock.set_read_timeout(Some(timeout))?;
    sock.set_write_timeout(Some(timeout))?;
    // Public stock quotation session negotiation, matching the archived TDX client.
    request(&mut sock, &[12, 2, 24, 148, 0, 1, 3, 0, 3, 0, 13, 0, 1])?;
    let mut hello = vec![12, 3, 24, 153, 0, 1, 32, 0, 32, 0, 219, 15];
    hello.extend(b"tdxlevel");
    hello.extend([0, 0, 0, 41, 92, 247, 64, 17]);
    hello.resize(41, 0);
    hello.push(5);
    request(&mut sock, &hello)?;
    Ok(sock)
}
fn take<const N: usize>(b: &mut &[u8]) -> Result<[u8; N]> {
    let (h, t) = b.split_at_checked(N).context("TDX 帧不完整")?;
    *b = t;
    Ok(h.try_into()?)
}
fn varint(b: &mut &[u8]) -> Result<i64> {
    let mut v = take::<1>(b)?[0];
    let neg = v & 64 != 0;
    let mut n = i64::from(v & 63);
    let mut shift = 6;
    while v & 128 != 0 {
        ensure!(shift < 56, "TDX 数值越界");
        v = take::<1>(b)?[0];
        n |= i64::from(v & 127) << shift;
        shift += 7;
    }
    Ok(if neg { -n } else { n })
}
fn tdx(k: &str, d: &str) -> Result<Vec<Minute>> {
    let symbol = exchange(k)?;
    let mut sock = socket()?;
    let mut selected = vec![];
    for offset in (0u16..32000).step_by(800) {
        let mut packet = vec![12, 1, 24, 123, 0, 1, 28, 0, 28, 0, 45, 5];
        packet.extend(u16::from(k.starts_with("sh")).to_le_bytes());
        packet.extend(&symbol.as_bytes()[..6]);
        packet.extend([0, 0, 1, 0]);
        packet.extend(offset.to_le_bytes());
        packet.extend(800u16.to_le_bytes());
        packet.extend([0; 10]);
        let body = request(&mut sock, &packet)?;
        let mut data = &body[..];
        let count = u16::from_le_bytes(take(&mut data)?);
        let mut prev = 0;
        let mut earliest = None;
        for _ in 0..count {
            let packed = u16::from_le_bytes(take(&mut data)?);
            let t = u16::from_le_bytes(take(&mut data)?);
            let date = format!(
                "{:04}-{:02}-{:02}",
                2004 + (packed >> 11),
                (packed % 2048) / 100,
                (packed % 2048) % 100
            );
            earliest.get_or_insert_with(|| date.clone());
            let open = prev + varint(&mut data)?;
            let close = open + varint(&mut data)?;
            let high = open + varint(&mut data)?;
            let low = open + varint(&mut data)?;
            prev = close;
            let volume = f32::from_le_bytes(take(&mut data)?) as f64;
            let amount = f32::from_le_bytes(take(&mut data)?) as f64;
            if date == d {
                selected.push(Minute {
                    day: format!("{date} {:02}:{:02}:00", t / 60, t % 60),
                    open: open as f64 / 1000.,
                    close: close as f64 / 1000.,
                    high: high as f64 / 1000.,
                    low: low as f64 / 1000.,
                    volume,
                    amount,
                });
            }
        }
        if count < 800 || earliest.as_deref().is_some_and(|s| s < d) {
            break;
        }
    }
    selected.sort_by(|a, b| a.day.cmp(&b.day));
    Ok(selected)
}
fn grid(day: &str) -> Vec<String> {
    (575..=690)
        .step_by(5)
        .chain((785..=895).step_by(5))
        .map(|t| format!("{day} {:02}:{:02}:00", t / 60, t % 60))
        .collect()
}
fn check(rows: &[Minute], expected: &[String]) -> Result<()> {
    ensure!(
        rows.len() == expected.len()
            && rows.iter().zip(expected).all(|(b, d)| b.day == *d
                && b.low > 0.
                && b.low <= b.open.min(b.close)
                && b.high >= b.open.max(b.close)
                && b.amount >= 0.
                && b.volume >= 0.),
        "截点时序或 OHLC 不完整"
    );
    Ok(())
}
fn public_witness(feed: &mut Feed, k: &str, d: &str) -> Result<Vec<Minute>> {
    let witness = feed.zz(
        &format!("minute/{}", exchange(k)?),
        &[("freq", "5min"), ("trade_time", &d.replace('-', ""))],
    )?;
    let mut b = vec![];
    for v in witness["list"].as_array().context("缺ZZShare分钟数据")? {
        let stamp = string(v, "trade_time")?;
        ensure!(
            v["code"] == exchange(k)?
                && stamp.len() == 12
                && stamp.bytes().all(|b| b.is_ascii_digit())
                && stamp[..8] == d.replace('-', ""),
            "分钟日期或证券不符"
        );
        if &stamp[8..] > "1455" {
            continue;
        }
        b.push(Minute {
            day: format!("{d} {}:{}:00", &stamp[8..10], &stamp[10..]),
            open: number(v, "open")?,
            high: number(v, "high")?,
            low: number(v, "low")?,
            close: number(v, "close")?,
            volume: number(v, "vol")?,
            amount: number(v, "amount")?,
        });
    }
    check(&b, &grid(d))?;
    Ok(b)
}
fn tapes(feed: &mut Feed, k: &str, d: &str) -> Result<(Vec<Minute>, Vec<Minute>, bool)> {
    let folder = data().join("leader-pool/minutes").join(d);
    let file = folder.join(format!("{k}.json.gz"));
    let expected = grid(d);
    if file.exists() {
        let v: Value = read(&file)?;
        ensure!(v["code"] == k && v["date"] == d, "分钟来源证券或日期不符");
        let (a, b): (Vec<Minute>, Vec<Minute>) = serde_json::from_value(v["bars"].clone())?;
        check(&a, &expected)?;
        check(&b, &expected)?;
        return Ok((a, b, v["providers"][1] == "Zhitu"));
    }
    if now().format("%F").to_string() == d {
        let completed = chrono::DateTime::parse_from_rfc3339(&format!("{d}T14:55:30+08:00"))?;
        let wait = completed - now();
        if wait.num_milliseconds() > 0 {
            ensure!(wait.num_seconds() <= 30, "当日14:55分钟尚未完成");
            std::thread::sleep(wait.to_std()?);
        }
    }
    let (b, provider) = match public_witness(feed, k, d) {
        Ok(b) => (b, "ZZShare"),
        Err(error) => (
            zhitu(feed, k, d)
                .with_context(|| format!("公开第二来源不可用 ({error})，辅助来源也未确认"))?,
            "Zhitu",
        ),
    };
    check(&b, &expected)?;
    let mut a = tdx(k, d)?;
    a.retain(|v| expected.contains(&v.day) || v.day.ends_with("13:00:00"));
    if a.len() == 47 && a[23].day.ends_with("13:00:00") {
        if !a[..24]
            .iter()
            .zip(&b)
            .all(|(x, y)| (x.open, x.high, x.low, x.close) == (y.open, y.high, y.low, y.close))
        {
            ensure!(provider == "ZZShare", "午间两份独立行情不符");
            confirm(feed, k, d, &b)?;
            a.clone_from(&b);
        }
        a[..24].clone_from_slice(&b[..24]);
    }
    check(&a, &expected)?;
    save(
        &file,
        &json!({"code":k,"date":d,"providers":["TDX2026",provider],"received_at":now(),"bars":[a,b]}),
    )?;
    Ok((a, b, provider == "Zhitu"))
}
pub struct Observation {
    pub fresh: bool,
    pub matched: bool,
    pub price: f64,
    pub ratio: f64,
}
pub fn observe(
    feed: &mut Feed,
    k: &str,
    d: &str,
    prev: &str,
    reference: f64,
    w: &Value,
) -> Result<Observation> {
    let (a, b, third) = tapes(feed, k, d)?;
    let (c, e, third_prior) = tapes(feed, k, prev)?;
    let eval = |r: &[Minute], p: &[Minute]| -> Result<Observation> {
        let last = r.last().context("缺截点报价")?;
        let vol = crate::strategy::sum(r.iter().map(|v| v.volume));
        let prior = crate::strategy::sum(p.iter().map(|v| v.volume));
        let low = r.iter().map(|v| v.low).fold(f64::INFINITY, f64::min);
        let (fresh, matched) = pattern::signal(w, reference, last.close, low, vol, prior)?;
        Ok(Observation {
            fresh,
            matched: matched && last.volume > 0. && last.amount > 0.,
            price: last.close,
            ratio: vol / prior,
        })
    };
    let x = eval(&a, &c)?;
    let y = eval(&b, &e)?;
    if (x.price, x.fresh, x.matched) != (y.price, y.fresh, y.matched) {
        ensure!(!third && !third_prior, "两份独立行情的信号不一致");
        confirm(feed, k, d, &b)?;
        confirm(feed, k, prev, &e)?;
        return Ok(y);
    }
    Ok(x)
}
pub fn quote(feed: &mut Feed, k: &str, d: &str) -> Result<f64> {
    let (a, b, third) = tapes(feed, k, d)?;
    let p = a.last().context("缺14:55价")?.close;
    if b.last().is_none_or(|r| r.close != p) {
        ensure!(!third, "两份独立行情截点报价不一致");
        confirm(feed, k, d, &b)?;
        return Ok(b.last().context("缺复核价格")?.close);
    }
    Ok(p)
}
pub fn auction(k: &str, d: &str, b: &DailyBar) -> Result<f64> {
    let folder = root().join(OUT).join("auction").join(d);
    let old = folder.join(format!("{k}.json.gz"));
    let make = || -> Result<Value> {
        let sym = exchange(k)?;
        let mut packet = vec![12, 1, 48, 0, 1, 1, 13, 0, 13, 0, 180, 15];
        packet.extend(d.replace('-', "").parse::<u32>()?.to_le_bytes());
        packet.push(u8::from(k.starts_with("sh")));
        packet.extend(&sym.as_bytes()[..6]);
        let body = request(&mut socket()?, &packet)?;
        let mut bytes = &body[..];
        ensure!(
            u16::from_le_bytes(take(&mut bytes)?) == 240,
            "TDX 缺完整240时点"
        );
        take::<4>(&mut bytes)?;
        let mut price = 0;
        let mut rows = vec![];
        for _ in 0..240 {
            price += varint(&mut bytes)?;
            varint(&mut bytes)?;
            let volume = varint(&mut bytes)?;
            rows.push(json!({"price":price as f64/100.,"vol":volume}));
        }
        Ok(
            json!({"received_at":now(),"response":{"code":k,"date":d,"provider":"TDX历史分时","rows":rows}}),
        )
    };
    let cached = old.exists();
    let block = if cached { read(&old)? } else { make()? };
    let v = &block["response"];
    let rows = v["rows"].as_array().context("缺收盘分时")?;
    ensure!(
        v["date"] == d && v["code"] == k && rows.len() == 240,
        "收盘时间或证券不符"
    );
    let last = &rows[239];
    let shares = number(last, "vol")? * 100.;
    ensure!(
        (number(last, "price")? - b.close).abs() < 1e-5
            && shares >= 0.
            && shares <= b.volume + 100.,
        "收盘量价与日线不符"
    );
    if !cached {
        save(&old, &block)?
    }
    Ok(shares)
}
pub struct DailyBar {
    pub close: f64,
    pub volume: f64,
}
pub fn statuses(
    feed: &Feed,
    codes: &[String],
    day: &str,
    folder: &std::path::Path,
) -> Result<Map<(f64, bool, f64)>> {
    let mut out = Map::new();
    let mut raw = vec![];
    for chunk in codes.chunks(60) {
        let names = chunk
            .iter()
            .map(|k| k.replace('.', ""))
            .collect::<Vec<_>>()
            .join(",");
        let bytes = read_body(
            feed.client
                .get(format!("https://qt.gtimg.cn/q={names}"))
                .send()?,
        )?;
        let (body, _, bad) = encoding_rs::GB18030.decode(&bytes);
        ensure!(!bad, "腾讯报价编码错误");
        let at = now();
        raw.push(json!({"received_at":at,"body":body,"codes":chunk}));
        for line in body.lines() {
            let Some((sym, v)) = line
                .strip_prefix("v_")
                .and_then(|s| s.trim_end_matches("\";").split_once("=\""))
            else {
                continue;
            };
            if sym.len() != 8 || !sym.is_ascii() {
                continue;
            }
            let k = format!("{}.{}", &sym[..2], &sym[2..]);
            let q: Vec<_> = v.split('~').collect();
            if q.len() <= 30 || q[2] != &sym[2..] || q[30].len() < 14 || !q[30].is_ascii() {
                continue;
            }
            let t = &q[30][..14];
            if t[..8] != day.replace('-', "") || t > at.format("%Y%m%d%H%M%S").to_string().as_str()
            {
                continue;
            }
            let reference = q[4].parse::<f64>()?;
            let vol = q[6].parse::<f64>()?;
            let price = q[3].parse::<f64>()?;
            ensure!(
                reference > 0. && vol >= 0. && price.is_finite(),
                "无效交易状态"
            );
            out.insert(
                k,
                (
                    reference,
                    vol == 0. || q[1].to_uppercase().contains("ST") || q[1].contains('退'),
                    price,
                ),
            );
        }
    }
    ensure!(
        codes.iter().all(|k| out.contains_key(k)),
        "{day} 缺当日交易状态"
    );
    fs::create_dir_all(folder)?;
    save(&folder.join("submission-status.json.gz"), &raw)?;
    Ok(out)
}

// If the two public quotations affect the decision differently, only accept
// the secondary tape when a third source independently confirms all 47 bars.
fn zhitu(feed: &Feed, k: &str, d: &str) -> Result<Vec<Minute>> {
    let sym = exchange(k)?;
    let stamp = d.replace('-', "");
    let endpoint = format!("https://api.zhituapi.com/hs/history/{sym}/5/n");
    let start = format!("{stamp}093500");
    let end = format!("{stamp}145500");
    let identity =
        sha(format!("[\"{endpoint}\", {{\"et\": \"{end}\", \"st\": \"{start}\"}}]").as_bytes());
    let file = data().join("zhitu").join(format!("{identity}.json"));
    let core = root().join("volume-price-core");
    let policy = core.join("source-policy.json");
    if policy.exists() {
        let v: Value = read(&policy)?;
        let status = v["apis"]["zhitu.history.5m"]["status"]
            .as_str()
            .unwrap_or("");
        ensure!(
            !status.starts_with("disabled") && !status.starts_with("suspended"),
            "智兔分钟源已停用"
        )
    }
    fs::create_dir_all(&core)?;
    let f = fs::File::options()
        .create(true)
        .append(true)
        .open(core.join(".zhitu.lock"))?;
    fs2::FileExt::lock_exclusive(&f)?;
    let cached: Value = if file.is_file() {
        read(&file)?
    } else {
        Value::Null
    };
    let today = now().format("%F").to_string();
    let record = if cached["status"] == "success"
        && (d < today.as_str() || string(&cached, "received_at")?.starts_with(&today))
    {
        cached
    } else {
        let token = keyring::Entry::new("com.biga.app", "stock_api_token")
            .ok()
            .and_then(|e| e.get_password().ok())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("STOCK_API_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .context("缺少可用的智兔辅助来源凭据")?;
        let usage = data().join("zhitu-usage.json");
        let mut ledger = if usage.is_file() {
            read(&usage)?
        } else {
            json!({})
        };
        let day = &mut ledger[&today];
        if day.is_null() {
            *day = json!({"attempts":0,"hard_limit":200,"calls":[]});
        }
        ensure!(
            day["blocked"].is_null()
                && day["attempts"].as_u64().context("额度记录异常")?
                    < day["hard_limit"].as_u64().unwrap_or(200).min(200),
            "智兔当天请求已停止"
        );
        day["attempts"] = json!(day["attempts"].as_u64().context("额度记录异常")? + 1);
        let calls = day["calls"].as_array_mut().context("额度流水无效")?;
        let i = calls.len();
        calls.push(json!({"id":identity,"endpoint":endpoint,"query":{"st":start,"et":end},"started_at":now(),"status":"requested"}));
        save(&usage, &ledger)?;
        let result = (|| -> Result<Value> {
            let resp = feed
                .client
                .get(&endpoint)
                .query(&[("st", &start), ("et", &end), ("token", &token)])
                .send()
                .map_err(|e| e.without_url())?;
            let status = resp.status();
            ensure!(status.is_success(), "第三来源 HTTP {}", status.as_u16());
            let raw = String::from_utf8(read_body(resp)?)?.replace(&token, "[REDACTED]");
            let records: Value = serde_json::from_str(&raw)?;
            ensure!(records.is_array(), "第三来源缺行情");
            Ok(
                json!({"received_at":now(),"status":"success","endpoint":endpoint,"query":{"st":start,"et":end},"raw_body":raw,"data":records}),
            )
        })();
        match result {
            Ok(v) => {
                save(&file, &v)?;
                ledger[&today]["calls"][i]["status"] = json!("success");
                save(&usage, &ledger)?;
                v
            }
            Err(e) => {
                ledger[&today]["blocked"] = json!("第三来源未确认");
                ledger[&today]["calls"][i]["status"] = json!("failed");
                save(&usage, &ledger)?;
                return Err(e);
            }
        }
    };
    let parsed: Value = if record["data"].is_array() {
        record["data"].clone()
    } else {
        serde_json::from_str(string(&record, "raw_body")?)?
    };
    let proof = parsed.as_array().context("缺辅助分钟线")?;
    let bars = proof
        .iter()
        .map(|v| {
            Ok(Minute {
                day: string(v, "t")?.into(),
                open: number(v, "o")?,
                high: number(v, "h")?,
                low: number(v, "l")?,
                close: number(v, "c")?,
                volume: 100. * number(v, "v")?,
                amount: number(v, "a")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    check(&bars, &grid(d))?;
    Ok(bars)
}
fn confirm(feed: &Feed, k: &str, d: &str, rows: &[Minute]) -> Result<()> {
    let proof = zhitu(feed, k, d)?;
    ensure!(rows.len() == proof.len(), "复核分钟数量不符");
    for (r, v) in rows.iter().zip(proof) {
        ensure!(
            v.day == r.day
                && (v.open, v.high, v.low, v.close) == (r.open, r.high, r.low, r.close)
                && (v.volume - r.volume).abs() <= 100.
                && (v.amount - r.amount).abs() <= 1.,
            "{d} {k} 第三来源未能确认量价"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "需要公开行情服务"]
    fn real_cutoff_and_closing_minute() -> Result<()> {
        let mut feed = Feed::new()?;
        let k = "sz.002156";
        let d = "2026-12-02";
        let daily = feed.daily(d)?;
        let b = &daily["002156.SZ"];
        let close = auction(
            k,
            d,
            &DailyBar {
                close: b.bar.close,
                volume: b.volume,
            },
        )?;
        ensure!(close > 0., "缺实际末分钟量");
        let price = quote(&mut feed, k, d)?;
        ensure!(price > 0., "缺实际14:55报价");
        println!("TDX末分钟 {close} 股，双源14:55报价 {price} 元");
        Ok(())
    }
}
