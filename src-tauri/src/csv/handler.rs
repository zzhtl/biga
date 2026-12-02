use crate::db::models::Stock;
use std::error::Error;

/// 随程序分发的 A 股基础信息表。
///
/// 编进二进制而不是运行时按相对路径读：装机后进程的 CWD 是用户双击时所在目录，
/// `data/stock_basic.csv` 根本不在那里，原来的读盘写法会读失败并被吞掉，股票表永远为空。
const BUNDLED_STOCK_BASIC: &str = include_str!("../../data/stock_basic.csv");

/// 解析内置的 `stock_basic.csv`。
pub fn read_bundled_stock_basic() -> Result<Vec<Stock>, Box<dyn Error>> {
    parse_stocks(csv::Reader::from_reader(BUNDLED_STOCK_BASIC.as_bytes()))
}

fn parse_stocks<R: std::io::Read>(mut rdr: csv::Reader<R>) -> Result<Vec<Stock>, Box<dyn Error>> {
    let mut stocks = Vec::new();

    for result in rdr.deserialize() {
        let stock: Stock = result?;
        stocks.push(stock);
    }

    Ok(stocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bundled_stock_basic_parses_without_touching_the_filesystem() {
        let stocks = read_bundled_stock_basic().expect("内置 stock_basic.csv 应能解析");
        assert!(stocks.len() > 1000, "内置股票表只有 {} 行", stocks.len());
    }
}
