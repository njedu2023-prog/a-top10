import unittest
from unittest.mock import patch
from a_top10.config import DataRepo, is_a_share_trading_day, next_a_share_trading_day, prev_a_share_trading_day


class NewYearCalendarTests(unittest.TestCase):
    def test_new_year_fallback_matches_committed_sse_sessions(self):
        with patch("a_top10.config._xshg_calendar", return_value=None):
            for day in ("20270101", "20270102", "20270103"):
                self.assertFalse(is_a_share_trading_day(day))
            self.assertEqual(next_a_share_trading_day("20261231"), "20270104")
            self.assertEqual(next_a_share_trading_day("20270104"), "20270105")
            self.assertEqual(prev_a_share_trading_day("20270104"), "20261231")
            repo = DataRepo("_warehouse", "a-share-top3-data", "data/raw")
            self.assertEqual(repo.next_trade_date("20261231"), "20270104")
            self.assertEqual(next_a_share_trading_day("20260430"), "20260506")


if __name__ == "__main__":
    unittest.main()
