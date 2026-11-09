"""构造报价和AI响应验证记账及调度；不是现场行情或盈利回测。"""
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import paper_trading as paper


def at(date, clock):
    return dt.datetime.fromisoformat(f"{date}T{clock}:00+08:00")


def quote(symbol, now, price=10.0):
    return dict(symbol=symbol, name="模拟主板股票", price=price, previous_close=10.0, volume_lots=1000,
                limit_up=11.0, limit_down=9.0, quoted_at=now.isoformat(), source_url="https://example.invalid/synthetic",
                fetched_at=now.isoformat(), raw_file="synthetic", sha256="synthetic")


def report(date):
    return {"generated_at": at(date, "14:30").isoformat(), "as_of": (dt.date.fromisoformat(date)-dt.timedelta(days=1)).isoformat(),
            "dates": [date, paper.next_session(date)], "discipline": {"version": "synthetic-test"},
            "selection": {"summary": "构造测试数据", "picks": [{"symbol": "600000", "entry": {"low": 9.8, "high": 10.1},
                "forecast": [{"day": 1, "expected": 10}, {"day": 2, "expected": 10.15}]}]}}


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=paper.ROOT / ".tools/tmp")
        self.run = Path(self.directory.name)
        self.plan, self.book = paper.initialize(self.run)

    def tearDown(self):
        self.directory.cleanup()

    def test_quote_time_universe_and_limits_are_hard_constraints(self):
        now = at("2026-11-03", "09:45")
        valid = quote("600000", now)
        paper.validate_quote(valid, "600000", now, "sell")
        for fields in [{"quoted_at": at("2026-11-03", "09:44").isoformat()},
                       {"quoted_at": at("2026-11-02", "09:45").isoformat()},
                       {"price": 9.0}, {"price": float("nan")}, {"volume_lots": 0},
                       {"symbol": "300001"}, {"name": "ST模拟股"}]:
            with self.assertRaises(ValueError):
                paper.validate_quote(dict(valid, **fields), "600000", now, "sell")
        with self.assertRaises(ValueError):
            paper.validate_quote(quote("600000", at("2026-11-03", "10:00")), "600000", at("2026-11-03", "10:00"), "sell")
        for symbol in ["688001", "300001", "301001", "920001", "900001", "200001"]:
            self.assertFalse(paper.mainboard(symbol))
        for symbol in ["600000", "601000", "603000", "605000", "000001", "001001", "002001", "003001"]:
            self.assertTrue(paper.mainboard(symbol))

    def test_ten_sessions_are_idempotent_costed_and_export_only_observed_labels(self):
        def prepare(run, plan, date):
            target = run / "decisions" / date
            paper.save(target / "attempt.json", {"synthetic": True})
            paper.save(target / "report.json", report(date))
        def fetch(run, symbol, now):
            return quote(symbol, now, 10.0 if now.hour == 15 else 10.2)
        with patch.object(paper, "prepare", side_effect=prepare), patch.object(paper, "archive_quote", side_effect=fetch), patch.object(paper, "ai_quote_review"):
            for date in self.plan["buy_dates"]:
                paper.tick(self.run, at(date, "09:45").astimezone(dt.timezone.utc))
                paper.tick(self.run, at(date, "14:15"))
                paper.tick(self.run, at(date, "15:00"))
                first = (self.run / "book.json").read_text()
                paper.tick(self.run, at(date, "15:00"))
                self.assertEqual(first, (self.run / "book.json").read_text(), "重复tick不能重复记账")
                book = json.loads(first)
                self.assertLessEqual(book["position"]["outlay"], 50000)
                self.assertEqual(book["position"]["quantity"] % 100, 0)
                labels = (self.run / "learning.jsonl").read_text().splitlines()
                self.assertEqual(len(labels), len(book["trades"]), "未退出持仓不能先生成盈利标签")
            paper.tick(self.run, at(self.plan["final_exit_date"], "09:45"))
            paper.tick(self.run, at(self.plan["final_exit_date"], "10:00"))
        final = json.loads((self.run / "book.json").read_text())
        self.assertEqual(final["status"], "completed")
        self.assertEqual(len(final["trades"]), 10)
        self.assertIsNone(final["position"])
        self.assertTrue(all(t["on_time_0945"] for t in final["trades"]))
        self.assertAlmostEqual(final["cash"]-50000, sum(t["net_pnl"] for t in final["trades"]))
        first = final["trades"][0]
        self.assertAlmostEqual(first["net_pnl"], first["quantity"]*.2-first["buy_costs"]-first["sell_costs"])

    def test_missed_or_late_decision_does_not_become_a_fake_zero_return(self):
        date = self.plan["buy_dates"][0]
        late = report(date)
        late["generated_at"] = at(date, "15:01").isoformat()
        paper.save(self.run / "decisions" / date / "report.json", late)
        with patch.object(paper, "archive_quote") as fetch:
            paper.tick(self.run, at(date, "15:01"))
            paper.tick(self.run, at(date, "15:03"))
            fetch.assert_not_called()
        paper.tick(self.run, at(self.plan["final_exit_date"], "10:00"))
        summary = json.loads((self.run / "summary.json").read_text())
        self.assertEqual(summary["status"], "incomplete")
        self.assertIsNone(summary["final_net_return"])
        self.assertEqual(summary["closed_trades"], 0)

    def test_limit_down_does_not_erase_position_or_fabricate_profit(self):
        date = self.plan["buy_dates"][0]
        paper.buy(self.plan, self.book, report(date), quote("600000", at(date, "15:00")), at(date, "15:00"), "synthetic.json")
        before = self.book["cash"]
        when = at(paper.next_session(date), "09:45")
        with self.assertRaises(ValueError):
            paper.sell(self.plan, self.book, quote("600000", when, 9.0), when)
        self.assertIsNotNone(self.book["position"])
        self.assertEqual(self.book["cash"], before)
        self.assertEqual(self.book["trades"], [])

    def test_minute_boundary_rechecks_stale_quote_without_waiting_another_minute(self):
        now = at("2026-11-03", "09:45")
        stale = quote("600000", now)
        stale["quoted_at"] = (now-dt.timedelta(seconds=2)).isoformat()
        fresh = quote("600000", now+dt.timedelta(seconds=7))
        with patch.object(paper, "archive_quote", side_effect=[stale, fresh]) as fetch, patch.object(paper.time, "sleep"):
            result = paper.capture_quote(self.run, "600000", now, "sell")
            self.assertEqual(result, fresh)
            self.assertEqual(fetch.call_count, 2)

    def test_scheduler_reports_business_errors_as_failed_exit_without_replaying_them(self):
        def fail(run):
            _, book = paper.initialize(run)
            book["errors"].append({"at": "synthetic", "error": "构造的行情错误"})
            paper.save(run / "book.json", book)
        with patch.object(paper, "tick", side_effect=fail), patch("builtins.print"):
            self.assertEqual(paper.scheduled_tick(self.run), 1)
        status = json.loads((self.run / "scheduler-status.json").read_text())
        self.assertEqual(status["errors"][0]["error"], "构造的行情错误")
        with patch.object(paper, "tick"), patch("builtins.print"):
            self.assertEqual(paper.scheduled_tick(self.run), 0)
        self.assertEqual(json.loads((self.run / "scheduler-status.json").read_text())["errors"], [])


if __name__ == "__main__":
    unittest.main()
