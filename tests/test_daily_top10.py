import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from tools import check_daily_top10 as guard

DAY = "20261221"
RUN = dict(id=77, run_attempt=1, path=".github/workflows/run_top10.yml", head_branch="main",
           status="completed", conclusion="success", created_at="2026-12-21T11:13:37Z")


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "outputs"
        self.rel = "data/raw/2026/20261221"
        self.warehouse = self.root / "_warehouse/a-share-top3-data" / self.rel

    def sample(self):
        self.warehouse.mkdir(parents=True)
        (self.out / "learning").mkdir(parents=True)
        (self.out / "decisio").mkdir()
        self.raw = json.dumps(dict(resolved_trade_date=DAY, generated_at_bj="2026-12-21 19:11:37",
                                   minute=dict(ok=True, symbols_requested=12, symbols_success=12))).encode()
        (self.warehouse / "_meta.json").write_bytes(self.raw)
        (self.out / "learning/_last_run.txt").write_text(
            f"trade_date={DAY} run_id=77 commit_sha={'c'*40} utc=2026-12-21T11:16:07Z")
        (self.out / "warehouse_sync_meta.json").write_text(json.dumps(dict(
            trade_date=DAY, source_repo=guard.SOURCE, source_branch="main", source_sha="a"*40,
            synced_dir=self.rel, synced_at_utc="2026-12-21T11:14:42Z")))
        for key in ("latest", DAY):
            (self.out / f"decisio/pred_decisio_{key}.csv").write_text(
                "\ufefftrade_date,rank,ts_code,run_id,run_attempt,commit_sha,generated_at_utc\n"
                f"{DAY},1,600000.SH,77,1,{'c'*40},2026-12-21T11:15:25Z\n")

    def test_no_prior_day_fallback(self):
        slot = "35 11 * * 1"
        self.assertEqual(guard.closing_day(datetime(2026, 12, 21, 19, 35), slot, lambda _: True), DAY)
        self.assertIsNone(guard.closing_day(datetime(2026, 12, 22, 2, 19), slot, lambda _: True))
        self.assertIsNone(guard.closing_day(datetime(2026, 12, 21, 19, 35), slot, lambda _: False))
        with self.assertRaises(ValueError):
            guard.closing_day(datetime(2026, 12, 22, 19, 35), slot, lambda _: True)

    def test_only_missing_day_can_run(self):
        self.assertFalse(guard.same_day_published(self.root, DAY))
        self.sample()
        (self.out / f"decisio/pred_decisio_{DAY}.csv").unlink()
        with self.assertRaises(ValueError):
            guard.same_day_published(self.root, DAY)

    def test_qualified_original_session_reused(self):
        self.sample()
        with patch.object(guard, "successful_run", return_value=RUN), \
             patch.object(guard, "frozen_source", return_value=self.raw) as source:
            self.assertTrue(guard.same_day_published(self.root, DAY))
            source.assert_called_once_with("a"*40, self.rel)

    def test_mismatched_source_aborts(self):
        self.sample()
        with patch.object(guard, "successful_run", return_value=RUN), \
             patch.object(guard, "frozen_source", return_value=b"wrong"), self.assertRaises(ValueError):
            guard.same_day_published(self.root, DAY)

    def test_failed_original_run_is_not_a_success(self):
        self.sample()
        with patch.object(guard, "successful_run", return_value=dict(RUN, conclusion="failure")), \
             self.assertRaises(ValueError):
            guard.same_day_published(self.root, DAY)

    def test_mixed_candidates_aborts(self):
        self.sample()
        for key in ("latest", DAY):
            with (self.out / f"decisio/pred_decisio_{key}.csv").open("a") as out:
                out.write(f"{DAY},2,600001.SH,55,1,{'c'*40},2026-12-21T11:15:25Z\n")
        with self.assertRaises(ValueError):
            guard.same_day_published(self.root, DAY)

    def test_production_steps_cannot_run_after_noop_or_failure(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/run_top10.yml").read_text()
        self.assertNotIn("always()", workflow)
        self.assertIn("group: top10-daily", workflow)
        for step in workflow.split("id: resolve_date", 1)[1].split("      - name: ")[1:]:
            if "upload-artifact" not in step:
                self.assertIn("if: steps.resolve_date.outputs.trade_date != ''", step)
