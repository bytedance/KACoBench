# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.agent import kaco_run_agent_batch as batch


class BatchReportTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo = self.root / "repo"
        self.case = self.repo / "cases/l1/family/problem/example"
        self.case.mkdir(parents=True)
        meta = dict(
            level="l1", family="family", problem_id="problem", case_id="example"
        )
        (self.case / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        self.out = self.root / "batch"
        self.report = self.out / "cases__l1__family__problem__example" / "report.json"
        self.report.parent.mkdir(parents=True)
        self.prior = {"grade": {"status": "passed", "speedup_score": 4.0}}
        self.report.write_text(json.dumps(self.prior), encoding="utf-8")

    def run_driver(self, source):
        driver = self.root / "driver.py"
        driver.write_text(source, encoding="utf-8")
        with patch.object(batch, "DRIVER", driver):
            row = batch.run_one(self.case, self.repo, self.out, "cpu", None, 30)
        _, summary = batch._solve_score_summary([row], self.repo)
        return row, summary

    def test_startup_failure_does_not_score_previous_report(self):
        row, summary = self.run_driver("raise SystemExit(1)")
        self.assertEqual(row["driver_rc"], 1)
        self.assertEqual(row["status"], "driver_failed")
        self.assertFalse(self.report.exists())
        self.assertEqual(summary["quality_pass_rate"], 0.0)
        self.assertEqual(summary["final_score"], 1.0)

    def test_successful_rerun_uses_its_new_report(self):
        row, summary = self.run_driver(
            "import json, sys\n"
            "from pathlib import Path\n"
            "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
            "report = {'grade': {'status': 'passed', 'speedup_score': 2.0}}\n"
            "(out / 'report.json').write_text(json.dumps(report), encoding='utf-8')\n"
        )
        self.assertEqual(row["driver_rc"], 0)
        self.assertEqual(row["speedup_score"], 2.0)
        self.assertEqual(summary["quality_pass_rate"], 1.0)
        self.assertEqual(summary["final_score"], 2.0)
