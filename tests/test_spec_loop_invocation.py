"""
Offline tests for closed-loop Step 6 re-invocation (verifier-routed
regenerate / re-clarify) in pipeline.py.

No models are loaded: ParallelClarificationPipeline is built with __new__,
the local Coder is a fake, evaluate_code is monkeypatched, and _verify_one is
stubbed to script the verifier's verdicts across attempts.
Run: python tests/test_spec_loop_invocation.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline  # noqa: E402
from src.spec_manager import _entry, ANSWER_CONFIRMED, USER_STATED  # noqa: E402


def _spec():
    return {
        "unit": "mm",
        "features": [{
            "id": "hole_1", "type": "hole", "operation": "subtract",
            "parameters": {
                "radius": _entry(5, ANSWER_CONFIRMED, "mm"),
                "depth": _entry("through", USER_STATED),
            },
            "placement": [],
        }],
        "constraints": [], "resolutions": [],
    }


class FakeCoder:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or iter([])

    def inference(self, messages, **kwargs):
        self.calls.append(messages)
        try:
            return next(self.responses)
        except StopIteration:
            return "```python\nresult = cq.Workplane('XY').hole(10)\n```"


def _make_pipeline(loop_max_rounds=1, answer_llm=None):
    p = pipeline.ParallelClarificationPipeline.__new__(
        pipeline.ParallelClarificationPipeline)
    p.loop_max_rounds = loop_max_rounds
    p.code_gen_llm = FakeCoder()
    p.answer_llm = answer_llm
    p._spec_manager = None
    p.spec_no_provenance = False
    return p


def _row(verification):
    return {
        "uid": "00000001",
        "_standardized_prompt": "a plate with a 5 mm radius hole",
        "step3_spec": _spec(),
        "step4_code_extracted": "cq.Workplane('XY').box(60,40,10)",
        "step5_verification": verification,
    }


def _verdict(route, passed=False):
    return {
        "route": route,
        "passed": passed,
        "issues": [] if passed else [{"code": "CONFIRMED_VALUE_MISSING",
                                      "severity": "blocking"}],
        "assumed_to_reclarify": [{"feature_id": "hole_1", "param": "radius",
                                  "value": 5.0}] if route == "reclarify" else [],
        "reclarify_request": "Please confirm hole_1.radius." if route == "reclarify" else "",
        "regeneration_diagnostic": "Restore hole_1.radius = 5 mm.",
    }


class TestClosedLoop(unittest.TestCase):

    def setUp(self):
        self._orig_eval = pipeline.evaluate_code
        pipeline.evaluate_code = lambda code, uid, **kw: {
            "success": True, "chamfer_distance": 1e-4, "quality": "good"}
        self._orig_verify = pipeline.ParallelClarificationPipeline._verify_one

    def tearDown(self):
        pipeline.evaluate_code = self._orig_eval
        pipeline.ParallelClarificationPipeline._verify_one = self._orig_verify

    def test_regenerate_then_accept(self):
        p = _make_pipeline(loop_max_rounds=1)
        # first (stored) verdict says regenerate; post-attempt verdict accepts
        pipeline.ParallelClarificationPipeline._verify_one = \
            lambda self, spec, code: _verdict("accept", passed=True)

        row = _row(_verdict("regenerate"))
        p._run_closed_loop([row], [{"uid": "00000001", "original_prompt": "x"}],
                           [0], verbose=False)

        self.assertEqual(len(row["step6_loop_attempts"]), 1)
        self.assertEqual(row["loop_actions"], ["regenerate"])
        # diagnostic fed to the coder, not the user
        coder_msgs = p.code_gen_llm.calls[0]
        self.assertEqual(coder_msgs[-1]["content"], "Restore hole_1.radius = 5 mm.")
        self.assertTrue(row["verification_final"]["passed"])
        self.assertEqual(row["evaluation_final"]["chamfer_distance"], 1e-4)

    def test_budget_caps_at_one_attempt(self):
        p = _make_pipeline(loop_max_rounds=1)
        # still failing after the attempt -> must stop after 1 intervention
        pipeline.ParallelClarificationPipeline._verify_one = \
            lambda self, spec, code: _verdict("regenerate", passed=False)

        row = _row(_verdict("regenerate"))
        p._run_closed_loop([row], [{"uid": "00000001"}], [0], verbose=False)
        self.assertEqual(len(row["step6_loop_attempts"]), 1)
        self.assertFalse(row["verification_final"]["passed"])

    def test_reclarify_without_answer_model_is_pending(self):
        # GPU-only codegen resume: no answer LLM -> marker, no regeneration
        p = _make_pipeline(loop_max_rounds=1, answer_llm=None)
        row = _row(_verdict("reclarify"))
        p._run_closed_loop([row], [{"uid": "00000001",
                                    "original_prompt": "x"}], [0], verbose=False)
        self.assertTrue(row["pending_reclarify"])
        self.assertNotIn("step6_loop_attempts", row)
        self.assertEqual(p.code_gen_llm.calls, [])

    def test_accept_route_does_nothing(self):
        p = _make_pipeline(loop_max_rounds=1)
        row = _row(_verdict("accept", passed=True))
        p._run_closed_loop([row], [{"uid": "00000001"}], [0], verbose=False)
        self.assertNotIn("step6_loop_attempts", row)
        self.assertEqual(p.code_gen_llm.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
