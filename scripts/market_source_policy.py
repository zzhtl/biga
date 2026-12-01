"""模型数据源禁用状态；在请求之前拦截已确认不适用的接口。"""
import json
from pathlib import Path


def require_market_source(api):
    path = Path(__file__).resolve().parents[1] / ".data/volume-price-core/source-policy.json"
    if not path.exists():
        if api in {"baostock.query_history_k_data_plus.5m", "sina.CN_MarketDataService.getKLineData.5m"}:
            raise ValueError("该分钟API已在真实核验中发现错误；缺少核验策略时不能恢复使用")
        return
    state = json.loads(path.read_text()).get("apis", {}).get(api, {})
    if state.get("status", "").startswith(("disabled", "suspended")):
        raise ValueError(f"数据源已停用，未发送请求：{api}；{state.get('reason', '')}")
