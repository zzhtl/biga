use crate::{ai::types::{Evidence, ForecastPoint, Provider, Snapshot}, db::models::StockInfo};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;

pub fn available_sources(data: &Snapshot, web: &[super::research::WebSource]) -> Vec<&'static str> {
    let mut available = vec!["history", "technical"];
    if data.valuation.is_some() { available.push("valuation"); }
    if !data.fundamentals.is_empty() { available.push("fundamentals"); }
    if web.iter().any(|s|s.symbol==data.symbol || s.symbol=="market") { available.push("web"); }
    available
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreeningRequest {
    pub connection_id: String,
    pub symbols: Vec<String>,
    #[serde(default)]
    pub regenerate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub stock: StockInfo,
    pub as_of: String,
    pub close: f64,
    pub change_3d: f64,
    pub change_5d: f64,
    pub change_20d: f64,
    pub average_amount_20d: f64,
    pub technical: Value,
    pub warnings: Vec<String>,
    pub data_hash: String,
    #[serde(default)]
    pub overnight: Option<super::overnight::OvernightAssessment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Exclusion { pub symbol: String, pub reason: String }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shortlist {
    pub summary: String,
    pub symbols: Vec<String>,
}

impl Shortlist {
    pub fn validate(&self, candidates: &[Candidate]) -> Result<(), String> {
        let allowed: HashSet<_> = candidates.iter().map(|c| &c.stock.symbol).collect();
        let unique: HashSet<_> = self.symbols.iter().collect();
        if self.summary.trim().is_empty() || self.symbols.len() != candidates.len().min(20)
            || unique.len() != self.symbols.len() || unique.iter().any(|s| !allowed.contains(*s)) {
            return Err("AI 初筛必须从有效候选池中选择不重复的 20 只股票（不足 20 只时全部比较）".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntryPlan {
    pub low: f64,
    pub high: f64,
    pub stop_loss: f64,
    pub take_profit: f64,
    pub condition: String,
    pub abandon: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreComponent {
    pub points: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreBreakdown {
    pub profitability: ScoreComponent,
    pub risk: ScoreComponent,
    pub rebound: ScoreComponent,
    pub liquidity: ScoreComponent,
}

impl ScoreBreakdown {
    fn validate(&self) -> Result<(), String> {
        for (component, maximum) in [(&self.profitability,40.0),(&self.risk,25.0),(&self.rebound,20.0),(&self.liquidity,15.0)] {
            if !component.points.is_finite() || !(0.0..=maximum).contains(&component.points) || component.reason.trim().is_empty() {
                return Err("评分分项必须在各自上限内，并说明对应的评分依据".into());
            }
        }
        Ok(())
    }

    fn total(&self) -> f64 {
        [&self.profitability,&self.risk,&self.rebound,&self.liquidity].iter()
            .map(|c| (c.points * 100.0).round()).sum::<f64>() / 100.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pick {
    pub symbol: String,
    pub score: f64,
    /// 旧报告没有分项时保留原分数，不补造评分依据。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_breakdown: Option<ScoreBreakdown>,
    pub thesis: String,
    pub comparison: String,
    pub factors: Vec<Evidence>,
    pub forecast: Vec<ForecastPoint>,
    pub entry: EntryPlan,
    pub risks: Vec<String>,
    pub invalidation: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    pub summary: String,
    pub market_risks: Vec<String>,
    pub shortage_reason: String,
    pub picks: Vec<Pick>,
}

impl Selection {
    /// 新报告由后端汇总分项并排序，不能依赖模型自报的总分或数组顺序。
    pub fn rank(&mut self) -> Result<(), String> {
        for pick in &mut self.picks {
            let breakdown = pick.score_breakdown.as_mut().ok_or("新推荐缺少评分分项，请重新分析")?;
            breakdown.validate()?;
            for component in [&mut breakdown.profitability,&mut breakdown.risk,&mut breakdown.rebound,&mut breakdown.liquidity] {
                component.points = (component.points * 100.0).round() / 100.0;
            }
            pick.score = breakdown.total();
        }
        // 同分先比较风险控制得分，仍相同按代码排序，确保重复读取名次稳定。
        self.picks.sort_by(|a,b| b.score.total_cmp(&a.score)
            .then_with(|| b.score_breakdown.as_ref().map_or(0.0,|s| s.risk.points).total_cmp(&a.score_breakdown.as_ref().map_or(0.0,|s| s.risk.points)))
            .then_with(|| a.symbol.cmp(&b.symbol)));
        Ok(())
    }

    pub fn keep_top_pick(&mut self) {
        if self.picks.len() > 1 {
            self.picks.truncate(1);
            self.shortage_reason = "每天最多选择一只，仅保留综合排名第一；其余只作比较，不自动递补。".into();
        }
        if let Some(pick) = self.picks.first() {
            self.summary = format!("今日唯一候选 {}，综合评分 {:.2} 分；仅在尾盘价格和纪律检查均通过时执行，否则空仓，不改买第二名。", pick.symbol, pick.score);
        }
    }

    pub fn validate(&self, details: &[Snapshot]) -> Result<(), String> {
        self.validate_with_web(details, &[])
    }

    pub fn validate_with_web(&self, details: &[Snapshot], web: &[super::research::WebSource]) -> Result<(), String> {
        self.validate_plan(details, web, false)
    }

    pub fn validate_overnight(&self, details: &[Snapshot], web: &[super::research::WebSource]) -> Result<(), String> {
        self.validate_plan(details, web, true)
    }

    fn validate_plan(&self, details: &[Snapshot], web: &[super::research::WebSource], overnight: bool) -> Result<(), String> {
        if self.summary.trim().is_empty() || self.market_risks.is_empty()
            || self.market_risks.iter().any(|s| s.trim().is_empty()) || self.picks.len() > 10
            || (self.picks.len() < 10 && self.shortage_reason.trim().is_empty()) {
            return Err("AI 选股报告缺少摘要、风险或不足 10 只的说明".into());
        }
        let mut seen = HashSet::new();
        let mut previous_score = 100.0;
        for pick in &self.picks {
            let data = details.iter().find(|d| d.symbol == pick.symbol).ok_or("AI 推荐了未经工具核实的股票")?;
            if !seen.insert(&pick.symbol) || !pick.score.is_finite() || !(0.0..=previous_score).contains(&pick.score) {
                return Err("AI 推荐存在重复股票或无效排序分数".into());
            }
            previous_score = pick.score;
            if let Some(breakdown) = &pick.score_breakdown {
                breakdown.validate()?;
                if (breakdown.total() - pick.score).abs() > 0.000001 { return Err("推荐总分与评分分项之和不一致".into()); }
            }
            let nonempty = [&pick.thesis, &pick.comparison, &pick.entry.condition, &pick.entry.abandon];
            if nonempty.iter().any(|s| s.trim().is_empty()) || pick.factors.len() < 3
                || pick.risks.is_empty() || pick.invalidation.is_empty()
                || pick.risks.iter().chain(&pick.invalidation).any(|s| s.trim().is_empty()) {
                return Err("每只推荐必须包含比较理由、至少三条依据、早盘条件和风险".into());
            }
            let available = available_sources(data,web);
            for (index,factor) in pick.factors.iter().enumerate() {
                if factor.text.trim().is_empty() || factor.sources.is_empty() {
                    return Err(format!("{} 第{}条依据的内容或来源为空",pick.symbol,index+1));
                }
                if let Some(source) = factor.sources.iter().find(|s|!available.contains(&s.as_str())) {
                    return Err(format!("{} 第{}条依据引用未提供的数据来源 {}；实际可用：{}",pick.symbol,index+1,source,available.join(",")));
                }
            }
            if pick.forecast.len() != if overnight { 2 } else { 3 } { return Err("推荐情景与交易计划天数不一致".into()); }
            for (i, point) in pick.forecast.iter().enumerate() {
                if point.day != i + 1 || ![point.lower, point.expected, point.upper].iter().all(|v| v.is_finite() && *v > 0.0)
                    || point.lower > point.expected || point.expected > point.upper {
                    return Err("推荐的价格情景无效".into());
                }
            }
            if !overnight && data.bars.last().is_none_or(|bar| pick.forecast[2].expected <= bar.close) {
                return Err("推荐股票的第三日基准情景应高于参考收盘价，否则应从推荐中剔除".into());
            }
            let entry = &pick.entry;
            if overnight && super::profit::net_at(entry.high, pick.forecast[1].expected).is_none() {
                return Err("买入区间上限无法按5万元资金、100股整手及费用形成有效计划".into());
            }
            if ![entry.low, entry.high, entry.stop_loss, entry.take_profit].iter().all(|v| v.is_finite() && *v > 0.0)
                || entry.stop_loss >= entry.low || entry.low > entry.high || entry.high >= entry.take_profit {
                return Err("早盘计划必须满足止损价 < 观察区间 ≤ 目标价".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreeningReport {
    pub connection_name: String,
    pub provider: Provider,
    pub model: String,
    pub generated_at: String,
    pub as_of: String,
    pub dates: Vec<String>,
    pub requested_symbols: Vec<String>,
    pub candidates: Vec<Candidate>,
    pub excluded: Vec<Exclusion>,
    #[serde(default)]
    pub market_context: Option<Value>,
    pub shortlist: Shortlist,
    pub details: Vec<Snapshot>,
    pub research_hash: String,
    #[serde(default)]
    pub web_research: Option<super::research::WebResearch>,
    pub selection: Selection,
    pub usage: Vec<Value>,
    #[serde(default)]
    pub discipline: Option<Value>,
    /// 新报告保留 AI 综合比较的完整榜单；selection.picks 仅保留唯一执行候选。
    #[serde(default)]
    pub ranking: Option<Vec<Pick>>,
}

fn object(properties: Value) -> Value {
    let required: Vec<_> = properties.as_object().expect("schema properties").keys().cloned().collect();
    json!({"type":"object","properties":properties,"required":required,"additionalProperties":false})
}

pub fn shortlist_schema() -> Value {
    object(json!({"summary":{"type":"string"},"symbols":{"type":"array","items":{"type":"string"}}}))
}

pub fn selection_schema() -> Value {
    let text = json!({"type":"string"});
    let number = json!({"type":"number"});
    let strings = json!({"type":"array","items":text});
    let factor = object(json!({"text":text,"sources":{"type":"array","items":{"type":"string","enum":["history","technical","valuation","fundamentals","web"]}}}));
    let point = object(json!({"day":{"type":"integer"},"lower":number,"expected":number,"upper":number}));
    let entry = object(json!({"low":number,"high":number,"stop_loss":number,"take_profit":number,"condition":text,"abandon":text}));
    let component = |maximum| object(json!({"points":{"type":"number","minimum":0,"maximum":maximum},"reason":text}));
    let breakdown = object(json!({"profitability":component(40),"risk":component(25),"rebound":component(20),"liquidity":component(15)}));
    let pick = object(json!({"symbol":text,"score":number,"score_breakdown":breakdown,"thesis":text,"comparison":text,"factors":{"type":"array","items":factor},"forecast":{"type":"array","items":point},"entry":entry,"risks":strings,"invalidation":strings}));
    object(json!({"summary":text,"market_risks":strings,"shortage_reason":text,"picks":{"type":"array","items":pick}}))
}

/// 输出约束与后端按股核验共用来源清单，避免把网页财报误标为未提供的结构化财务。
pub fn selection_schema_for(details: &[Snapshot], web: &[super::research::WebSource]) -> Value {
    let mut schema = selection_schema();
    let template = schema["properties"]["picks"]["items"].clone();
    let mut groups: std::collections::BTreeMap<Vec<&'static str>, Vec<String>> = std::collections::BTreeMap::new();
    for data in details { groups.entry(available_sources(data,web)).or_default().push(data.symbol.clone()); }
    let variants = groups.into_iter().map(|(available,symbols)| {
        let mut pick = template.clone();
        pick["properties"]["symbol"] = json!({"type":"string","enum":symbols});
        let factor = &mut pick["properties"]["factors"]["items"];
        factor["properties"]["text"]["minLength"] = json!(1);
        factor["properties"]["sources"]["minItems"] = json!(1);
        factor["properties"]["sources"]["items"]["enum"] = json!(available);
        pick
    }).collect::<Vec<_>>();
    if !variants.is_empty() { schema["properties"]["picks"]["items"] = json!({"anyOf":variants}); }
    schema
}
