"""按已核实的正式收盘价格重放冻结超跌订单；不重新选股。"""
import importlib.util
from pathlib import Path

from paired_backtest import load, save, digest
from oversold_overnight_research import ROOT


def main():
    revision = load(ROOT / "closing-price-addendum.json")
    frozen = load(ROOT / "orders-freeze.json")
    path = ROOT / "settlement-engine-close.py"
    if digest(path) != revision["engine_sha256"] or digest(ROOT / "orders.json") != revision["orders_sha256"]:
        raise ValueError("冻结结算或订单改变")
    if digest(ROOT / "selector.py") != frozen["selector_sha256"]:
        raise ValueError("已归档选股程序改变")
    spec = importlib.util.spec_from_file_location("oversold_close_settlement", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    inputs = list((ROOT / "minutes").glob("*.json")) + list((ROOT / "corporate-actions").glob("*.json")) + [ROOT / "minute-supplement.json"]
    save(ROOT / "settlement-input-hashes.json", {"inputs": {str(p.relative_to(ROOT)): digest(p) for p in inputs},
                                               "closing_price_addendum_sha256": digest(ROOT / "closing-price-addendum.json")})
    module.run()


if __name__ == "__main__":
    main()
