"""权益参考价核验，供迁移前账本的参考测试使用。"""
import datetime as dt


def resolve(action, entry, reference, exit_day):
    if not action or action['exit_date'] != exit_day:
        return None
    ratio = 1 + action['reserve_ratio']
    cash = action['cash_per_share']
    reference_cash = action.get('reference_cash_per_share', cash)
    reference_ratio = 1 + action.get('reference_reserve_ratio', action['reserve_ratio'])
    theoretical = (entry - reference_cash) / reference_ratio
    if abs(theoretical - reference) > .00500001:
        return None
    if action['reserve_ratio'] and action['shares_available_date'] > exit_day:
        return None
    if not action['pay_date'] or not action['announced_date'] or action['announced_date'] >= exit_day:
        return None
    available = (dt.date.fromisoformat(action['pay_date']) + dt.timedelta(days=1)).isoformat()
    return {'cash_dividend_per_share': cash, 'share_multiplier': ratio,
            'dividend_tax_rate': action['dividend_tax_rate'],
            'dividend_pay_date': action['pay_date'], 'cash_available_date': available,
            'corporate_action_source': action['source'],
            'corporate_action_sha256': action['source_sha256']}
