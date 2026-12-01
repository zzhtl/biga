"""由前收数据预筛可能影响当日裁决的W结构。"""
from math import floor
import pattern_entries as patterns

def screen(stock, history, dates, day, seen):
    symbol = stock['symbol']
    code = symbol[-2:].lower() + '.' + symbol[:6]
    item = dict(symbol=symbol, name=stock['name'])
    rows = {r['trade_date']: r for r in history}
    latest = rows.get(dates[-1].replace('-', ''))
    if not latest or latest['is_paused'] or latest['is_st']:
        return dict(item, reason='status_or_history_unavailable')
    ref = latest['close']
    _, _, points = patterns._visible_history(history, dates, day, ref, ref, ref, ref)
    bottom = patterns.confirmed_bottom(points, day, ref, ref, structural=True)
    if bottom['state'] not in ('below_neckline', 'confirmed'):
        return dict(item, reason=bottom['state'])
    neck = bottom['neckline']
    crossed = next((t for t, _, _, close in points if t >= bottom['right_confirmed_at']
                    and close > neck + patterns.EPS), None)
    trigger = (floor((max(neck, ref) + patterns.EPS) * 100) + 1) / 100
    # 池内为普通沪深主板股。盘前为无除权的估算，14:55正式信号重新读取交易状态和价格限制。
    upper = floor(ref * 110 + .5 + patterns.EPS) / 100
    if crossed or patterns.shape_key(code, bottom) in seen:
        reason = 'previously_crossed'
    elif trigger >= upper:
        reason = 'price_limit_precludes_entry'
    else:
        reason = 'watch_at_1455'
    return dict(item, reason=reason, previous_close=ref, neckline=neck, minimum_signal_price=trigger,
                estimated_upper_limit=upper, stop=bottom['stop'], left_day=bottom['left_day'],
                right_day=bottom['right_day'], right_holds=bottom['right_holds'],
                divergence=bottom['macd_divergence'] or bottom['rsi_divergence'], prior_close_cross=crossed)
