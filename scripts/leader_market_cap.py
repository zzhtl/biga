"""东方财富逐日总市值。缓存按估值日期隔离，金额单位为人民币元。"""
from math import isfinite

import sector_pool_data as data


def path(day):
    return data.ROOT.parent/'leader-pool/market-cap'/f'{day}.json.gz'


def valuations(day):
    def fetch():
        rows = data.pages('RPT_VALUEANALYSIS_DET',
            'SECUCODE,TRADE_DATE,CLOSE_PRICE,TOTAL_SHARES,TOTAL_MARKET_CAP',
            f"(TRADE_DATE='{day}')", 'SECUCODE', page_size=6500)
        if not rows or len({r['SECUCODE'] for r in rows}) != len(rows) or any(
                r['TRADE_DATE'][:10] != day for r in rows):
            raise ValueError('该日全市场估值尚未就绪或数据重复 '+day)
        return rows
    rows = data.cached(path(day), fetch)
    if not rows or any(r['TRADE_DATE'][:10] != day for r in rows):
        raise ValueError('缓存估值日期不符 '+day)
    return {r['SECUCODE']:r for r in rows}


def value(row, close):
    if not row or row['CLOSE_PRICE'] != close:
        return None
    amount = row['TOTAL_MARKET_CAP']
    return amount if isinstance(amount,(int,float)) and isfinite(amount) and amount>0 else None
