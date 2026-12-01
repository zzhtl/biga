"""行业龙头的时间边界、同业名次与配额回归。"""
from collections import defaultdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.data/volume-price-core'))
import industry_leaders as leaders


class LeaderPoolTest(unittest.TestCase):
    def test_mining_leaders_use_the_same_cap_band_as_tech(self):
        self.assertEqual(leaders.CURRENT['market_cap_cny'],{'min':5e9,'max':70e9})
        tech=['60000'+str(i)+'.SH' for i in range(1,8)]
        miners=['601899.SH','603993.SH','600362.SH','600497.SH','600961.SH','600295.SH']
        amounts=[10e9,50e9,12e9,18e9,20e9,40e9,80e9,600e9,220e9,60e9,50e9,10e9,9e9]
        caps={k:dict(TRADE_DATE='2026-11-23',CLOSE_PRICE=10,TOTAL_MARKET_CAP=v)
              for k,v in zip(tech+miners,amounts,strict=True)}
        industries={k:'信息技术-计算机软件-基础软件' for k in tech}
        industries.update(dict.fromkeys(miners,'有色金属-基本金属-铜'))
        statement=dict(SECURITY_NAME_ABBR='样本',PARENT_NETPROFIT=1e9,TOTAL_OPERATE_INCOME=9e9,
                       REPORTDATE='2026-09-30',NOTICE_DATE='2026-10-20',UPDATE_DATE='2026-10-20')
        base=dict(trade_date='20261123',close=10,low=9,prev_close=10,factor=1,is_paused=0,is_st=0,volume=100)
        bars={k:[dict(base,turnover=5e8-i*1e6)]*60 for i,k in enumerate(tech+miners)}
        selected,_=leaders.build('2026-11-24',bars,list(caps),industries,[dict.fromkeys(caps,statement)]*3,{},
                                 valuations=caps)
        self.assertEqual({x['symbol'] for x in selected},set(tech[:6]+miners[2:]))

    def test_midcap_uses_previous_close_and_keeps_exclusions(self):
        band=leaders.CURRENT['market_cap_cny']
        amounts=[band['min'],band['max'],11e9,12e9,15e9,band['min']-1,band['max']+1,10e9,10e9]
        codes=['600001.SH','600002.SH','600003.SH','600004.SH','600005.SH',
               '600006.SH','600007.SH','600008.SH','600009.SH']+leaders.CURRENT['excluded_symbols']
        industries={k:('金融-银行-国有银行' if i in (3,4) else '信息技术-通信设备-通信传输设备') for i,k in enumerate(codes)}
        statement=dict(SECURITY_NAME_ABBR='样本',PARENT_NETPROFIT=1e9,TOTAL_OPERATE_INCOME=9e9,
                       REPORTDATE='2026-09-30',NOTICE_DATE='2026-10-20',UPDATE_DATE='2026-10-20')
        bars=[dict(trade_date='20261123',close=10,low=9,prev_close=10,factor=1,is_paused=0,is_st=0,volume=100,turnover=2e8)]*60
        vals={k:dict(TRADE_DATE='2026-11-23',CLOSE_PRICE=10,TOTAL_MARKET_CAP=v)
              for k,v in zip(codes,amounts+[9e9]*len(leaders.CURRENT['excluded_symbols']),strict=True)}
        vals.pop(codes[7])
        vals[codes[8]]['CLOSE_PRICE']=9
        def run():
            return leaders.build('2026-11-24',dict.fromkeys(codes,bars),codes,industries,
                                 [dict.fromkeys(codes,statement)]*3,{},valuations=vals)
        picked,coverage=run()
        self.assertEqual({r['symbol'] for r in picked},set(codes[:5]))
        self.assertEqual(coverage['outside_cap_band'],2)
        self.assertEqual(coverage['missing_or_conflicting_caps'],codes[7:9])
        vals[codes[0]]['TRADE_DATE']='2026-11-24'
        with self.assertRaisesRegex(ValueError,'日期不符'):run()
        self.assertEqual(leaders.pool_rule('2026-11-23'),leaders.CURRENT)
        self.assertEqual(leaders.pool_rule('2026-11-24'),leaders.CURRENT)

    def test_excluded_leader_cannot_reenter_when_ranked_first(self):
        symbol='600498.SH'
        bars=[dict(close=10,low=9,prev_close=10,factor=1,is_paused=0,is_st=0,volume=100,turnover=2e8)]*60
        statement=dict(SECURITY_NAME_ABBR='烽火通信',PARENT_NETPROFIT=1e9,TOTAL_OPERATE_INCOME=9e9,
                       REPORTDATE='2026-09-30',NOTICE_DATE='2026-10-20',UPDATE_DATE='2026-10-20')
        codes=[symbol,'600001.SH','600002.SH','600003.SH','600004.SH','600005.SH']
        industries={k:('信息技术-通信设备-通信传输设备' if i<4 else '金融-银行-国有银行') for i,k in enumerate(codes)}
        statements=[dict.fromkeys(codes,statement)]*3
        # 同业财务并列时，烽火通信以更高成交额排在配额内。
        bars_by_code=dict.fromkeys(codes,bars)
        bars_by_code[symbol]=[{**r,'turnover':3e8} for r in bars]
        caps=dict.fromkeys(codes,dict(TRADE_DATE='2026-11-19',CLOSE_PRICE=10,TOTAL_MARKET_CAP=15e9))
        for rows in bars_by_code.values():
            for row in rows: row['trade_date']='20261119'
        with patch.dict(leaders.CURRENT,excluded_symbols=[]):
            rows,_=leaders.build('2026-11-20',bars_by_code,codes,industries,statements,{},valuations=caps)
            self.assertIn(symbol,{r['symbol'] for r in rows})
        rows,_=leaders.build('2026-11-20',bars_by_code,codes,industries,statements,{},valuations=caps)
        self.assertEqual({r['symbol'] for r in rows},set(codes)-{symbol})

    def test_reporting_dates(self):
        self.assertEqual(leaders.periods('2026-04-30'),['2025-09-30','2024-12-31','2024-09-30'])
        self.assertEqual(leaders.periods('2026-05-01'),['2026-03-31','2025-12-31','2025-03-31'])
        self.assertEqual(leaders.periods('2026-09-01')[0],'2026-06-30')
        self.assertEqual(leaders.periods('2026-11-20'),['2026-09-30','2025-12-31','2025-09-30'])

    def test_ttm_ties_and_missing_competitors(self):
        peers={str(i):'金融-银行-国有银行' for i in range(12)}
        def statement(income):
            return dict(TOTAL_OPERATE_INCOME=income,PARENT_NETPROFIT=income/2,NOTICE_DATE='2026-10-20',UPDATE_DATE='2026-10-21')
        periods=[{k:statement(v) for k,v in zip(peers,amounts)} for amounts in (
            [20,20,19,18,17,16,15,14,13,12,11,10], [25]*12,[15]*12)]
        periods[0]['11']['UPDATE_DATE']='2026-11-20'
        values,ranks=leaders.ttm_ranks(peers,peers,periods,'2026-11-20')
        self.assertNotIn('11',values)
        self.assertEqual(values['0'],(30,15))
        self.assertEqual(ranks['1']['industry']['revenue_rank'],1)
        self.assertEqual(ranks['2']['industry']['profit_rank'],3)
        self.assertEqual(ranks['2']['industry']['missing_peers'],1)
        self.assertFalse(ranks['2']['industry']['qualified'])
        self.assertTrue(ranks['2']['bank']['qualified'])
        self.assertFalse(ranks['9']['bank']['qualified'])

    def test_shortage_keeps_actual_tech_fraction(self):
        groups=defaultdict(list,{g:[dict(sector=g,symbol=f'{g}{i}') for i in range(q+5)] for g,q in leaders.TARGET.items()})
        self.assertEqual(len(leaders.allocate(groups)),100)
        groups['银行']=[]
        groups['核心科技']=groups['核心科技'][:58]
        picked=leaders.allocate(groups)
        self.assertEqual(len(picked),95)
        self.assertEqual(sum(s['sector']=='核心科技' for s in picked),57)
        self.assertEqual(len({r['symbol'] for r in picked}),95)
        self.assertFalse(any(r['sector']=='银行' for r in picked))

    def test_themes_do_not_turn_traders_or_banks_into_tech(self):
        self.assertEqual(leaders.category('金融-银行-国有银行',['人工智能']),'银行')
        self.assertIsNone(leaders.category('化石能源-石油天然气-石油天然气贸易',[]))
        self.assertEqual(leaders.category('信息技术-计算机软件-基础软件',[]),'核心科技')
