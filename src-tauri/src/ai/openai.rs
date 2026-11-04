//! OpenAI Responses API。密钥只在请求时读取，不进入配置、报告、日志或数据库。
use super::types::AiConnectionConfig;
use reqwest::StatusCode;
use serde_json::{json, Value};
use std::time::Duration;
use tokio::sync::watch;

pub const DEFAULT_MODEL: &str = "gpt-6-astra";
pub const DEFAULT_EFFORT: &str = "xhigh";

#[derive(Debug)]
pub struct ApiFailure {
    pub message: String,
    pub quota_exhausted: bool,
    pub code: String,
}

impl From<String> for ApiFailure {
    fn from(message:String)->Self { Self {message,quota_exhausted:false,code:String::new()} }
}
impl From<&str> for ApiFailure {
    fn from(message:&str)->Self { message.to_string().into() }
}
impl std::fmt::Display for ApiFailure {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result { f.write_str(&self.message) }
}
impl std::error::Error for ApiFailure {}

fn quota_code(code:&str)->bool {
    ["insufficient_quota","credit_balance_exhausted","billing_hard_limit_reached","organization_spend_limit_exceeded","project_spend_limit_exceeded","organization_usage_limit_exceeded","usage_limit_exceeded"].contains(&code)
}

fn literal_key(contents: &str) -> Option<String> {
    contents.lines().filter_map(|line| {
        let line = line.trim().strip_prefix("export ").unwrap_or(line.trim());
        let (name, value) = line.split_once('=')?;
        if name.trim() != "OPENAI_API_KEY" { return None; }
        let value = value.trim();
        let value = if value.starts_with(['\'', '"']) {
            let quote = value.chars().next()?;
            value.get(1..)?.split_once(quote)?.0
        } else { value.split_whitespace().next()? };
        // 不执行 bashrc，不展开变量和命令，只读取用户明确配置的字面量。
        (value.starts_with("sk-") && value.len() > 20 && value.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))).then(|| value.to_string())
    }).last()
}

pub fn api_key() -> Result<String, String> {
    if let Ok(value) = std::env::var("OPENAI_API_KEY") {
        if !value.trim().is_empty() { return Ok(value.trim().into()); }
    }
    if let Some(path) = dirs::home_dir().map(|p| p.join(".bashrc")) {
        if let Ok(contents) = std::fs::read_to_string(path) {
            if let Some(key) = literal_key(&contents) { return Ok(key); }
        }
    }
    Err("未找到 OPENAI_API_KEY。请配置环境变量后重启应用；也支持 ~/.bashrc 中的字面量 export 配置。".into())
}

fn client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder().connect_timeout(Duration::from_secs(20)).timeout(Duration::from_secs(600)).redirect(reqwest::redirect::Policy::none()).build().map_err(|_| "无法创建 OpenAI API 客户端".into())
}

async fn read_response(response: reqwest::Response) -> Result<Value, ApiFailure> {
    let status = response.status();
    let request_id = response.headers().get("x-request-id").and_then(|s| s.to_str().ok()).unwrap_or("").to_string();
    let body: Value = response.json().await.map_err(|_| "OpenAI API 未返回有效 JSON")?;
    if !status.is_success() {
        let message = match status {
            StatusCode::UNAUTHORIZED => "OpenAI API 密钥无效或已失效",
            StatusCode::FORBIDDEN => "OpenAI API 无访问权限",
            StatusCode::TOO_MANY_REQUESTS => "OpenAI API 额度不足或限流，未自动重试",
            _ => "OpenAI API 请求失败，未自动重试",
        };
        let code = body["error"]["code"].as_str().or_else(||body["error"]["type"].as_str()).filter(|s| s.len() < 80 && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')).unwrap_or("unknown");
        return Err(ApiFailure {message:format!("{message}（HTTP {}，{code}，request_id={request_id}）",status.as_u16()),quota_exhausted:matches!(status.as_u16(),402|429) && quota_code(code),code:code.into()});
    }
    Ok(body)
}

pub async fn check(config: &AiConnectionConfig) -> Result<String, String> {
    let response = client()?.get("https://api.openai.com/v1/models").bearer_auth(api_key()?).send().await.map_err(|_| "OpenAI API 连接失败，请检查网络")?;
    let body = read_response(response).await.map_err(|e|e.message)?;
    let model = config.model.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or(DEFAULT_MODEL);
    if !body["data"].as_array().is_some_and(|models| models.iter().any(|m| m["id"] == model)) {
        return Err(format!("密钥连接成功，但账户模型列表中没有 {model}，请更换模型"));
    }
    Ok(format!("OpenAI API 连接与模型 {model} 检查通过；未生成报告，未消耗生成额度"))
}

pub fn request_body(config: &AiConnectionConfig, prompt: String, schema: Value, web: bool) -> Value {
    let model = config.model.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or(DEFAULT_MODEL);
    let mut body = json!({"model":model,"store":false,"input":prompt,"max_output_tokens":32000,
        "text":{"format":{"type":"json_schema","name":"biga_report","strict":true,"schema":schema}}});
    if model.starts_with("gpt-5") || model.starts_with("gpt-6") { body["reasoning"] = json!({"effort":config.reasoning_effort.as_deref().unwrap_or(DEFAULT_EFFORT)}); }
    if web {
        body["tools"] = json!([{"type":"web_search","search_context_size":"medium"}]);
        body["tool_choice"] = json!("required");
        body["include"] = json!(["web_search_call.action.sources"]);
    }
    body
}

pub fn parse_response(body: Value) -> Result<(Value, Value), String> {
    if body["status"] != "completed" { return Err("OpenAI API 未完整完成报告（可能达到输出上限或请求中断），未自动重试".into()); }
    let output = body["output"].as_array().ok_or("OpenAI API 缺少输出")?;
    let mut text = String::new();
    let mut searches = Vec::new();
    for item in output {
        if item["type"] == "web_search_call" {
            searches.push(json!({"action":item["action"],"results":item["action"]["sources"],"raw":item}));
        }
        if item["type"] == "message" {
            if let Some(content) = item["content"].as_array() {
                for part in content {
                    if part["type"] == "refusal" { return Err("OpenAI 拒绝生成本次报告，未自动重试".into()); }
                    if part["type"] == "output_text" { text.push_str(part["text"].as_str().ok_or("OpenAI 输出文本无效")?); }
                }
            }
        }
    }
    let report = serde_json::from_str(&text).map_err(|_| "OpenAI 输出不符合结构化报告协议")?;
    let visible_output:Vec<_>=output.iter().filter(|item|item["type"]!="reasoning").collect();
    Ok((report,json!({"provider":"openai","model":body["model"],"reasoning":body["reasoning"],"response_id":body["id"],"usage":body["usage"],"web_searches":searches,"api_output":visible_output})))
}

pub async fn run(config: &AiConnectionConfig, prompt: String, schema: Value, mut cancel: watch::Receiver<bool>, web: bool) -> Result<(Value, Value), ApiFailure> {
    if *cancel.borrow() { return Err("任务已取消".into()); }
    let request = client()?.post("https://api.openai.com/v1/responses").bearer_auth(api_key()?).json(&request_body(config,prompt,schema,web));
    tokio::select! {
        result = async {
            let response = request.send().await.map_err(|e| if e.is_timeout() { "OpenAI API 执行超时，未自动重试" } else { "OpenAI API 连接中断，未自动重试" })?;
            parse_response(read_response(response).await?).map_err(ApiFailure::from)
        } => result,
        _ = cancel.changed() => Err("任务已取消；服务端已接收的请求仍可能计费".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shell_key_reader_never_evaluates_code_or_other_variables() {
        assert_eq!(literal_key("export OPENAI_API_KEY='sk-local-test-only-key-123456'"),Some("sk-local-test-only-key-123456".into()));
        assert!(literal_key("export OPENAI_API_KEY=$(cat /secret)").is_none());
        assert!(literal_key("# export OPENAI_API_KEY=sk-local-test-only-key-123456").is_none());
        assert!(literal_key("export ANOTHER_KEY=sk-local-test-only-key-123456").is_none());
    }
    #[test]
    fn response_requires_completed_structured_output_and_retains_actual_sources() {
        let body=json!({"status":"completed","model":"test-model","output":[{"type":"web_search_call","action":{"type":"search","sources":[{"url":"https://www.sse.com.cn/test"}]}},{"type":"message","content":[{"type":"output_text","text":"{\"ok\":true}"}]}],"usage":{"input_tokens":10}});
        let (report,usage)=parse_response(body.clone()).unwrap();
        assert_eq!(report["ok"],true); assert_eq!(usage["web_searches"][0]["results"][0]["url"],"https://www.sse.com.cn/test");
        let mut incomplete=body; incomplete["status"]=json!("incomplete"); assert!(parse_response(incomplete).is_err());
    }
    #[test]
    fn defaults_keep_the_requested_model_effort_and_disable_tools_for_history() {
        let config=AiConnectionConfig::default_api();
        let body=request_body(&config,"test".into(),json!({"type":"object"}),false);
        assert_eq!(body["model"],"gpt-6-astra");
        assert_eq!(body["reasoning"]["effort"],"xhigh");
        assert_eq!(body["store"],false);
        assert!(body.get("tools").is_none());
        assert!(body.get("api_key").is_none());
        let web=request_body(&config,"test".into(),json!({"type":"object"}),true);
        assert_eq!(web["tools"][0]["type"],"web_search");
        assert_eq!(web["include"][0],"web_search_call.action.sources");
    }
    #[test]
    fn quota_limits_are_distinct_from_transient_rate_limits_and_authentication() {
        for code in ["insufficient_quota","credit_balance_exhausted","project_spend_limit_exceeded","organization_spend_limit_exceeded","organization_usage_limit_exceeded"] { assert!(quota_code(code)); }
        for code in ["rate_limit_exceeded","slow_down","invalid_api_key","server_is_overloaded",""] { assert!(!quota_code(code)); }
    }
}
