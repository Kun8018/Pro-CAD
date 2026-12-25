"""Unit tests for SIGGRAPH/TOG rebuttal upgrades:
1. L1 AST constant folding, data-flow propagation, helper inlining, and Uncertain telemetry.
2. L2 B-rep bipartite semantic feature correspondence (3D spatial anchor + Boolean polarity).
3. Engineering / Physical Sanity Guard separating provenance authority from physical validity.
"""

import unittest

from src.spec_manager import check_engineering_sanity, ANSWER_CONFIRMED, USER_STATED
from src.spec_verifier import extract_code_literals, verify_code_against_spec
from src.spec_verifier_l2 import measure_b_rep, verify_b_rep_against_spec


class TestL1DataflowAndTelemetry(unittest.TestCase):
    def test_expression_constant_folding(self):
        code = (
            "import cadquery as cq\n"
            "plate_width = 80\n"
            "hole_diameter = plate_width / 8\n"
            "result = cq.Workplane('XY').box(100, plate_width, 10).faces('>Z').workplane().hole(hole_diameter)\n"
        )
        spec = {
            "unit": "mm",
            "features": [
                {"id": "f1", "type": "plate", "parameters": {
                    "length": {"value": 100, "source": USER_STATED},
                    "width": {"value": 80, "source": USER_STATED},
                    "thickness": {"value": 10, "source": USER_STATED},
                }},
                {"id": "f2", "type": "hole", "parameters": {
                    "diameter": {"value": 10, "source": ANSWER_CONFIRMED},
                }},
            ],
        }
        res = verify_code_against_spec(spec, code)
        self.assertTrue(res["passed"], msg=res["issues"])
        tel = res["ast_telemetry"]
        self.assertGreaterEqual(tel["resolved_dataflow"], 2)
        self.assertEqual(tel["unresolved_uncertain"], 0)
        self.assertAlmostEqual(tel["coverage_rate"], 1.0)

    def test_pure_helper_function_inlining(self):
        code = (
            "import cadquery as cq\n"
            "def hole_r(w): return w / 16\n"
            "result = cq.Workplane('XY').box(80, 80, 10).faces('>Z').workplane().circle(hole_r(80)).cutThruAll()\n"
        )
        parsed = extract_code_literals(code)
        vals = [v for v, c, _ in parsed["literals"] if c == "circle"]
        self.assertIn(5.0, vals)

    def test_loop_var_triggers_uncertain_telemetry(self):
        code = (
            "import cadquery as cq\n"
            "result = cq.Workplane('XY').box(100, 40, 10)\n"
            "for x in range(-30, 31, 30):\n"
            "    result = result.faces('>Z').workplane().center(x, 0).hole(6)\n"
        )
        parsed = extract_code_literals(code)
        tel = parsed["telemetry"]
        self.assertTrue(tel["has_loops"])
        self.assertGreaterEqual(tel["unresolved_uncertain"], 1)
        self.assertGreaterEqual(tel["unresolved_by_cause"]["loop_var"], 1)


class TestL2BipartiteCorrespondence(unittest.TestCase):
    def _reviewer_problem_a_spec(self):
        return {
            "unit": "mm",
            "features": [
                {"id": "base", "type": "plate", "parameters": {
                    "length": {"value": 100, "source": USER_STATED},
                    "width": {"value": 40, "source": USER_STATED},
                    "thickness": {"value": 10, "source": USER_STATED},
                }},
                {"id": "hole_A", "type": "hole", "parameters": {
                    "diameter": {"value": 10, "source": ANSWER_CONFIRMED},
                    "centered": {"value": True, "source": ANSWER_CONFIRMED},
                }},
                {"id": "hole_B", "type": "hole", "parameters": {
                    "diameter": {"value": 5, "source": ANSWER_CONFIRMED},
                    "distance_from_left": {"value": 15, "source": ANSWER_CONFIRMED},
                }},
            ],
        }

    def test_problem_a_correct_passes_and_swapped_caught(self):
        spec = self._reviewer_problem_a_spec()
        # Correct: plate centered at (0,0), xmin=-50 -> 15mm from left edge is x=-35
        good_code = (
            "import cadquery as cq\n"
            "result = (cq.Workplane('XY').box(100, 40, 10)\n"
            "          .faces('>Z').workplane().hole(10)\n"
            "          .faces('>Z').workplane().center(-35, 0).hole(5))\n"
        )
        m_good = measure_b_rep(good_code)
        if not m_good["available"]:
            self.skipTest("cadquery unavailable")
        v_good = verify_b_rep_against_spec(spec, m_good)
        self.assertTrue(v_good["passed"], msg=v_good["issues"])

        # Swapped positions: hole_A (d=10) at x=-35, hole_B (d=5) at center (0,0)
        swapped_code = (
            "import cadquery as cq\n"
            "result = (cq.Workplane('XY').box(100, 40, 10)\n"
            "          .faces('>Z').workplane().center(-35, 0).hole(10)\n"
            "          .faces('>Z').workplane().hole(5))\n"
        )
        m_swap = measure_b_rep(swapped_code)
        v_swap = verify_b_rep_against_spec(spec, m_swap)
        self.assertFalse(v_swap["passed"])
        codes = {i["code"] for i in v_swap["issues"]}
        self.assertIn("B_REP_POSITION_MISMATCH", codes)

    def test_boolean_polarity_inversion_caught(self):
        spec = {
            "unit": "mm",
            "features": [
                {"id": "base", "type": "plate", "parameters": {
                    "length": {"value": 60, "source": USER_STATED},
                    "width": {"value": 60, "source": USER_STATED},
                    "thickness": {"value": 10, "source": USER_STATED},
                }},
                {"id": "h1", "type": "hole", "parameters": {
                    "diameter": {"value": 12, "source": ANSWER_CONFIRMED},
                }},
            ],
        }
        # Coder extruded a boss (+1) instead of cutting a hole (-1)!
        boss_code = (
            "import cadquery as cq\n"
            "result = cq.Workplane('XY').box(60, 60, 10).faces('>Z').workplane().circle(6).extrude(10)\n"
        )
        m = measure_b_rep(boss_code)
        if not m["available"]:
            self.skipTest("cadquery unavailable")
        v = verify_b_rep_against_spec(spec, m)
        self.assertFalse(v["passed"])
        codes = {i["code"] for i in v["issues"]}
        self.assertIn("B_REP_POLARITY_MISMATCH", codes)


class TestEngineeringSanityGuard(unittest.TestCase):
    def test_catches_impossible_answer_confirmed_hole(self):
        spec = {
            "unit": "mm",
            "features": [
                {"id": "base", "type": "plate", "parameters": {
                    "length": {"value": 100, "source": USER_STATED},
                    "width": {"value": 40, "source": USER_STATED},
                    "thickness": {"value": 10, "source": USER_STATED},
                }},
                {"id": "h1", "type": "hole", "parameters": {
                    "diameter": {"value": 50, "source": ANSWER_CONFIRMED},
                }},
            ],
        }
        res = check_engineering_sanity(spec)
        self.assertFalse(res["sane"])
        self.assertEqual(res["violations"][0]["code"], "SANITY_HOLE_EXCEEDS_HOST")


if __name__ == "__main__":
    unittest.main()
