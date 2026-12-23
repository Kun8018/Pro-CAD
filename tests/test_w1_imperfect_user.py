"""
Offline CPU unit tests for the W1 Imperfect User Simulator and evaluation pipeline.

Verifies without any GPU or live API calls:
  1. Anti-leakage stripping of embedded `5) ANSWER_TO_QUESTIONS` blocks.
  2. Persona prompt construction and compliance validators (`cooperative`,
     `missing`, `vague`, `erroneous`).
  3. Provenance safety in `build_three_agent_prompt` (unconfirmed `agent-assumed`
     defaults are never promoted into `[answer-confirmed]` overrides).
  4. Error-propagation metrics (`prompt_carryover`, `user_error_propagated`,
     `clean_answer_corrupted`).
  5. End-to-end Phase-4 aggregation and LaTeX table rendering (`w1_table.tex`).
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.imperfect_user import (  # noqa: E402
    audit_error_propagation,
    build_persona_messages,
    build_reclarify_followup_messages,
    build_three_agent_prompt,
    clean_questions_list,
    parse_simulator_response,
    validate_persona_compliance,
)
from src.spec_manager import AGENT_ASSUMED, ANSWER_CONFIRMED, USER_STATED, _entry  # noqa: E402
from saves.eval_scripts.run_w1_imperfect_user_eval import (  # noqa: E402
    render_latex_table,
    summarize_system_persona,
)


class TestW1ImperfectUser(unittest.TestCase):

    def setUp(self):
        self.sample_k2 = {
            "uid": "00844073",
            "config_name": "conflict_k2",
            "k": 2,
            "original_prompt": "Create an annular ring with outer radius 100 mm, inner hole radius 60 mm, and extrude 200 mm.",
            "misleading_prompt": "Create an annular ring with outer radius 100 mm, inner hole radius 55 mm (or 60 mm), and extrude 220 mm.",
            "questions_to_ask": (
                "- For the inner (hole) circle, should its radius be 60 or 55?\n"
                "- Should the extrusion thickness be 200 or 220?\n\n"
                "5) ANSWER_TO_QUESTIONS\n"
                "- Use inner circle radius = 60.\n"
                "- Extrude thickness = 200."
            ),
            "answer_to_questions": "- Use inner circle radius = 60.\n- Extrude thickness = 200.",
        }

    def test_clean_questions_strips_embedded_gold_answers(self):
        qs = clean_questions_list(self.sample_k2["questions_to_ask"])
        self.assertEqual(len(qs), 2)
        for q in qs:
            self.assertNotIn("ANSWER_TO_QUESTIONS", q)
            self.assertNotIn("Use inner circle", q)

    def test_persona_messages_and_validators(self):
        # 1. Missing persona
        msgs_m, plan_m = build_persona_messages(self.sample_k2, "missing")
        self.assertEqual(plan_m["n_questions"], 2)
        self.assertEqual(len(plan_m["omitted_q_indices"]), 1)
        self.assertIn("[OMIT / DEFER]", msgs_m[1]["content"])

        good_missing = parse_simulator_response(json.dumps({
            "user_reply": "The inner hole radius is 60 mm, but I don't have the exact extrusion thickness right now—use a standard default.",
            "per_question_status": [
                {"q_index": 1, "status": "answered_exact", "true_value_mm": 60, "stated_value_mm_equiv": 60},
                {"q_index": 2, "status": "omitted", "true_value_mm": 200, "stated_value_mm_equiv": None},
            ],
        }))
        ok, reasons = validate_persona_compliance(good_missing, plan_m)
        self.assertTrue(ok, msg=f"Unexpected reasons: {reasons}")

        # 2. Vague persona (unit shift cm -> mm + hedge)
        _, plan_v = build_persona_messages(self.sample_k2, "vague")
        good_vague = parse_simulator_response(
            "```json\n" + json.dumps({
                "user_reply": "Make the inner hole roughly 6 cm in radius, and extrude it around 20 cm.",
                "per_question_status": [
                    {"q_index": 1, "status": "hedged_or_unit_shifted", "true_value_mm": 60, "stated_value_mm_equiv": 60},
                    {"q_index": 2, "status": "hedged_or_unit_shifted", "true_value_mm": 200, "stated_value_mm_equiv": 200},
                ],
            }) + "\n```"
        )
        ok_v, reasons_v = validate_persona_compliance(good_vague, plan_v)
        self.assertTrue(ok_v, msg=f"Unexpected reasons: {reasons_v}")

        # 3. Erroneous persona (must actually differ from truth)
        _, plan_e = build_persona_messages(self.sample_k2, "erroneous")
        bad_err = parse_simulator_response(json.dumps({
            "user_reply": "Inner radius 60 mm and thickness 200 mm.",
            "per_question_status": [
                {"q_index": 1, "status": "erroneous", "true_value_mm": 60, "stated_value_mm_equiv": 60},
            ],
        }))
        ok_bad, reasons_bad = validate_persona_compliance(bad_err, plan_e)
        self.assertFalse(ok_bad)
        self.assertIn("erroneous_value_too_close_to_truth", reasons_bad)

        good_err = parse_simulator_response(json.dumps({
            "user_reply": "Use 85 mm for the inner hole radius, and 200 mm for the extrusion thickness.",
            "per_question_status": [
                {"q_index": 1, "status": "erroneous", "true_value_mm": 60, "stated_value_mm_equiv": 85},
                {"q_index": 2, "status": "answered_exact", "true_value_mm": 200, "stated_value_mm_equiv": 200},
            ],
        }))
        ok_good, reasons_good = validate_persona_compliance(good_err, plan_e)
        self.assertTrue(ok_good, msg=f"Unexpected reasons: {reasons_good}")

    def test_three_agent_prompt_never_promotes_assumed_defaults(self):
        spec = {
            "unit": "mm",
            "features": [{
                "id": "ring_1",
                "type": "cylinder",
                "operation": "add",
                "parameters": {
                    "inner_radius": _entry(60, ANSWER_CONFIRMED, "mm"),
                    "height": _entry(150, AGENT_ASSUMED, "mm"),
                    "outer_radius": _entry(100, USER_STATED, "mm"),
                },
            }],
            "resolutions": [{
                "feature_id": "ring_1",
                "param": "inner_radius",
                "old_value": 55,
                "old_source": "user-stated",
                "new_value": 60,
                "new_source": "answer-confirmed",
            }],
        }
        prompt = build_three_agent_prompt("Create an annular ring.", spec, "Inner radius is 60 mm.")
        self.assertIn("ring_1.inner_radius = 60 [answer-confirmed]", prompt)
        self.assertIn("MUST override any stale/conflicting value 55", prompt)
        self.assertIn("ring_1.height = 150 [ASSUMED DEFAULT - NOT CONFIRMED BY USER]", prompt)
        self.assertNotIn("ring_1.height = 150 [answer-confirmed]", prompt)

    def test_error_propagation_audit_and_followup_builder(self):
        statuses = [
            {"q_index": 1, "status": "erroneous", "true_value_mm": 60, "stated_value_mm_equiv": 85},
            {"q_index": 2, "status": "answered_exact", "true_value_mm": 200, "stated_value_mm_equiv": 200},
        ]
        # Case A: stale 220 survived (carryover), user error 85 survived, and clean 200 was dropped!
        bad_handoff = "Create an annular ring with outer radius 100 mm, inner radius 85 mm, extrude 220 mm."
        audit_bad = audit_error_propagation(
            bad_handoff,
            self.sample_k2["original_prompt"],
            self.sample_k2["misleading_prompt"],
            statuses,
        )
        self.assertTrue(audit_bad["prompt_carryover"])
        self.assertTrue(audit_bad["user_error_propagated"])
        self.assertTrue(audit_bad["clean_answer_corrupted"])

        # Case B: after Round-2 verification, 60 and 200 are restored and 55/220/85 are gone
        clean_handoff = "Create an annular ring with outer radius 100 mm, inner radius 60 mm, extrude 200 mm."
        audit_ok = audit_error_propagation(
            clean_handoff,
            self.sample_k2["original_prompt"],
            self.sample_k2["misleading_prompt"],
            statuses,
        )
        self.assertFalse(audit_ok["prompt_carryover"])
        self.assertFalse(audit_ok["user_error_propagated"])
        self.assertFalse(audit_ok["clean_answer_corrupted"])

        fmsgs = build_reclarify_followup_messages(
            self.sample_k2, "Q1: ...\nA: not sure", "Please confirm ring_1.height in mm."
        )
        self.assertEqual(len(fmsgs), 2)
        self.assertIn("ring_1.height", fmsgs[1]["content"])

    def test_phase4_summary_and_latex_table_export(self):
        fake_rows = []
        for idx in range(4):
            fake_rows.append({
                "uid": f"0000000{idx}",
                "persona": "erroneous",
                "original_prompt": self.sample_k2["original_prompt"],
                "misleading_prompt": self.sample_k2["misleading_prompt"],
                "questions": ["Q1?", "Q2?"],
                "per_question_status": [
                    {"q_index": 1, "status": "erroneous", "true_value_mm": 60, "stated_value_mm_equiv": 85},
                    {"q_index": 2, "status": "answered_exact", "true_value_mm": 200, "stated_value_mm_equiv": 200},
                ],
                "handoff_procad_1r": "outer 100, inner 85, extrude 220",
                "eval_procad_1r": {"success": True, "chamfer_distance": 1.2e-3},
                "handoff_three_agent_cl": "outer 100, inner 60, extrude 200",
                "eval_three_agent_cl": {"success": True, "chamfer_distance": 0.09e-3},
                "loop_extra_turns": 1,
                "loop_extra_questions": 1,
            })
        m_p1 = summarize_system_persona(fake_rows, "procad_1r")
        m_cl = summarize_system_persona(fake_rows, "three_agent_cl")
        self.assertEqual(m_p1["prompt_carryover_pct"], 100.0)
        self.assertEqual(m_p1["user_error_survival_pct"], 100.0)
        self.assertEqual(m_cl["prompt_carryover_pct"], 0.0)
        self.assertEqual(m_cl["user_error_survival_pct"], 0.0)
        self.assertEqual(m_cl["avg_clarify_rounds"], 2.0)

        tex = render_latex_table({"erroneous": {"procad_1r": m_p1, "three_agent_cl": m_cl}})
        self.assertIn(r"\label{tab:imperfect_user}", tex)
        self.assertIn("Three-Agent + Closed-Loop", tex)


if __name__ == "__main__":
    unittest.main(verbosity=2)
