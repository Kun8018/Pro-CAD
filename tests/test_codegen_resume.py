"""
Offline tests for --resume-codegen-from row loading/dedup.

Does NOT load any model: only exercises _load_text_stage_rows against fixture
batch files shaped like a --skip-codegen run.
Run: python tests/test_codegen_resume.py
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import _load_text_stage_rows  # noqa: E402


def _row(uid, k, config, standardized="a plate 60 x 40 x 10 mm", skipped=False):
    return {
        "uid": uid, "k": k, "config_name": config,
        "original_prompt": "a plate 60 x 40 x 10 mm",
        "misleading_prompt": "a plate",
        "_standardized_prompt": standardized,
        "original_cd_from_json": 0.001,
        "misleading_cd_from_json": 0.01,
        "skipped": skipped,
        "evaluation": {"success": False, "chamfer_distance": None,
                       "error": "code generation skipped (--skip-codegen)"},
    }


class TestResumeLoader(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _write_batch(self, name, rows):
        with open(os.path.join(self.tmp, name), "w") as f:
            json.dump({"results": rows}, f)

    def test_loads_and_dedups_batch_and_aggregate(self):
        self._write_batch("clarification_batch_0001.json",
                          [_row("a", 1, "conflict_k1"), _row("b", 2, "underspec_k2")])
        # aggregate file repeats 'a' and adds a new row 'c'
        with open(os.path.join(self.tmp, "all_results_parallel_0_10.json"), "w") as f:
            json.dump({"results": [_row("a", 1, "conflict_k1"),
                                    _row("c", 1, "conflict_k1")]}, f)

        rows = _load_text_stage_rows(self.tmp)
        keys = sorted((r["uid"], r["k"]) for r in rows)
        self.assertEqual(keys, [("a", 1), ("b", 2), ("c", 1)])

    def test_same_uid_different_config_both_kept(self):
        self._write_batch("clarification_batch_0001.json", [
            _row("a", 1, "conflict_k1"),
            _row("a", 1, "underspec_k1"),
        ])
        rows = _load_text_stage_rows(self.tmp)
        self.assertEqual(len(rows), 2)

    def test_empty_dir_returns_empty(self):
        self.assertEqual(_load_text_stage_rows(self.tmp), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
