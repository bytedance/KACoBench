# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kacobench.evaluation.grading import run_suite


class SuiteJsonTests(unittest.TestCase):
    def run_identity(self, case):
        out, err = io.StringIO(), io.StringIO()
        argv = ["run_suite", "--identity", "--json", "--case", str(case)]
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            rc = run_suite.main()
        return rc, json.loads(out.getvalue()), err.getvalue()

    def test_identity_report_is_one_json_document(self):
        case = (
            run_suite.repository_root()
            / "cases/l1/matrix_multiplication/dense_gemm/q_projection__batch1_decode"
        )
        rc, report, diagnostic = self.run_identity(case)
        self.assertEqual(rc, 0)
        self.assertEqual(report["final_score"], 1.0)
        self.assertEqual(report["broken"], [])
        self.assertIn("WIRE CHECK OK", diagnostic)

    def test_broken_row_keeps_json_and_failure_status(self):
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            # A non-formal case with no task-accuracy binding cannot be evaluated.
            meta = dict(level="l3", family="text", problem_id="p", case_id="c")
            (case / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            rc, report, diagnostic = self.run_identity(case)
        self.assertEqual(rc, 1)
        self.assertEqual(len(report["broken"]), 1)
        self.assertEqual(report["broken"][0]["status"], "error")
        self.assertIn(report["broken"][0]["error"], diagnostic)
        self.assertIn("SUITE FAILED", diagnostic)
