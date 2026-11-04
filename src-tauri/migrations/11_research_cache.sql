CREATE TABLE IF NOT EXISTS ai_web_artifacts (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    content_kind TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    UNIQUE(url, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_web_artifacts_url ON ai_web_artifacts(url);
CREATE TABLE IF NOT EXISTS ai_research_cache (
    cache_key TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    usage_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS market_raw_responses (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    resource TEXT NOT NULL,
    symbol TEXT NOT NULL,
    url TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    fetched_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ai_research_runs (
    id TEXT PRIMARY KEY,
    cache_key TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    usage_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ai_web_documents (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    content_type TEXT NOT NULL,
    body BLOB NOT NULL,
    text_excerpt TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    UNIQUE(url, id)
);
CREATE INDEX IF NOT EXISTS idx_web_documents_url ON ai_web_documents(url, fetched_at);
