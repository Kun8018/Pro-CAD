"""Offline unit tests for deterministic provenance back-projection."""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.spec_manager import (  # noqa: E402
    AGENT_ASSUMED,
    ANSWER_CONFIRMED,
    INFERRED,
    USER_STATED,
)
from src.spec_provenance import (  # noqa: E402
    annotate_sample,
    classify_number,
    iter_spec_numbers,
    number_in_text,
)

SPEC = {
    "workplanes": {"planes": ["XY"], "origins": [[-26, -44, 100]]},
    "steps": [{
        "instruction": "extrude 200",
        "sketch": {
            "local_points_in_mention_order": [[0, 0], [53, 86], [26, 90]],
            "radius_values": [12.5],
        },
        "extrusions": [{"distance": 200, "directions_mentioned": ["positive"]}],
    }],
}


class TestNumberMatching(unittest.TestCase):

    def test_integer_and_decimal_match(self):
        self.assertTrue(number_in_text(200, "extrude that sketch 200 units"))
        self.assertTrue(number_in_text(12.5, "a fillet of 12.5 mm"))

    def test_sentence_period_is_a_boundary(self):
        # regression: '68.' at sentence end must still match 68
        self.assertTrue(number_in_text(68, "the bore radius is 68."))
        self.assertTrue(number_in_text(68, "is 68. The next"))

    def test_boundary_rejects_substrings_and_decimals(self):
        # 26 must not match inside -26, 126 or 26.5
        self.assertFalse(number_in_text(26, "point (-26, -44)"))
        self.assertFalse(number_in_text(26, "length 126 units"))
        self.assertFalse(number_in_text(26, "radius 26.5"))
        self.assertFalse(number_in_text(14, "pi is 3.14 here"))
        self.assertTrue(number_in_text(-26, "point (-26, -44, 100)"))

    def test_non_numbers_never_match(self):
        self.assertFalse(number_in_text(True, "value True 1"))
        self.assertFalse(number_in_text(None, "no number"))


class TestClassificationRules(unittest.TestCase):

    def test_rule1_recovered_value_is_answer_confirmed(self):
        # in the answer but absent from the manipulated description
        src, reason = classify_number(
            "steps[0].sketch.radius_values[0]", 68,
            answer_text="the bore radius is 68.",
            visible_text="an inner concentric circle for the bore")
        self.assertEqual(src, ANSWER_CONFIRMED)
        self.assertEqual(reason, "recovered-via-clarification")

    def test_restated_context_stays_user_stated(self):
        # answer restates a coordinate the visible description already had
        src, reason = classify_number(
            "steps[0].sketch.local_points_in_mention_order[1][0]", 53,
            answer_text="the arc from (53, 86) should pass through (26, 90)",
            visible_text="draw an arc from (53, 86) to (0, 91)")
        self.assertEqual(src, USER_STATED)
        self.assertEqual(reason, "restated-in-answer-context")

    def test_conflict_arbitration_promotes_manipulated_value(self):
        src, reason = classify_number(
            "overview_geometry.rectangle_dimension_pairs[0][0]", 200,
            answer_text="use opposite corner at (200, 127)",
            visible_text='200 by 127 vs opposite corner at (180, 127)',
            config_name="conflict_k1", manipulated_tokens={"200", "180", "127"})
        self.assertEqual(src, ANSWER_CONFIRMED)
        self.assertEqual(reason, "arbitrated-in-clarification")
        # same evidence without a conflict config stays user-stated
        src2, _ = classify_number(
            "overview_geometry.rectangle_dimension_pairs[0][0]", 200,
            answer_text="use opposite corner at (200, 127)",
            visible_text='200 by 127 vs opposite corner at (180, 127)',
            config_name="underspec_k1", manipulated_tokens={"200"})
        self.assertEqual(src2, USER_STATED)

    def test_rule2_user_stated_from_visible_description(self):
        src, _ = classify_number(
            "steps[0].extrusions[0].distance", 200,
            answer_text="", visible_text="extrude 200 units")
        self.assertEqual(src, USER_STATED)

    def test_rule3_agent_assumed_for_unsupported_functional_value(self):
        src, reason = classify_number(
            "steps[0].sketch.radius_values[0]", 12.5,
            answer_text="", visible_text="a circle with no radius given")
        self.assertEqual(src, AGENT_ASSUMED)
        self.assertEqual(reason, "functional-value-without-text-support")

    def test_rule4_inferred_for_unsupported_derived_coordinate(self):
        src, _ = classify_number(
            "steps[0].sketch.local_points_in_mention_order[1][0]", 53,
            answer_text="", visible_text="no coordinates in prose")
        self.assertEqual(src, INFERRED)


class TestAnnotateSample(unittest.TestCase):

    def _sample(self, **overrides):
        row = {
            "uid": "t1",
            "config_name": "underspec_k1",
            "k": 1,
            "original_prompt": "extrude 200, circle radius 12.5, point (53, 86)",
            "misleading_description": "extrude 200, a circle, point (53, 86)",
            "answer_to_questions": "the radius is 12.5",
            "spec": copy.deepcopy(SPEC),
        }
        row.update(overrides)
        return row

    def test_end_to_end_misleading_sample(self):
        out = annotate_sample(self._sample())
        labels = {a["path"]: a["source"] for a in out["annotations"]}
        # radius restored through the clarification round
        self.assertEqual(
            labels["steps[0].sketch.radius_values[0]"], ANSWER_CONFIRMED)
        # extrusion distance visible in the manipulated description
        self.assertEqual(
            labels["steps[0].extrusions[0].distance"], USER_STATED)
        # workplane origin coordinate never stated in prose -> inferred
        self.assertIn(INFERRED, labels.values())
        self.assertEqual(out["summary"][ANSWER_CONFIRMED], 1)
        self.assertEqual(out["config_name"], "underspec_k1")

    def test_clean_sample_has_no_answer_or_assumed_functional_values(self):
        clean = self._sample(
            config_name=None,
            misleading_description="",
            answer_to_questions="",
            original_prompt="extrude 200, radius 12.5, origins (-26,-44,100) "
                            "and points (53,86),(26,90)")
        clean.pop("config_name")
        out = annotate_sample(clean)
        self.assertEqual(out["config_name"], "clean")
        self.assertEqual(out["summary"][ANSWER_CONFIRMED], 0)
        # every supported value is user-stated; only unsupported derived
        # coordinates may be inferred
        self.assertNotIn(AGENT_ASSUMED,
                         {a["source"] for a in out["annotations"]})

    def test_input_is_not_mutated(self):
        row = self._sample()
        before = copy.deepcopy(row)
        annotate_sample(row)
        self.assertEqual(row, before)

    def test_every_numeric_leaf_is_covered(self):
        out = annotate_sample(self._sample())
        leaves = list(iter_spec_numbers(SPEC))
        self.assertEqual(len(out["annotations"]), len(leaves))
        for ann, (path, value) in zip(out["annotations"], leaves):
            self.assertEqual(ann["path"], path)
            self.assertEqual(ann["value"], value)

    def test_improved_row_uses_final_modified_prompt_channel(self):
        # improved.json schema: no original_prompt / interaction fields
        row = {
            "uid": "imp1",
            "final_modified_prompt": "extrude 200 with a radius 12.5 circle",
            "spec": copy.deepcopy(SPEC),
        }
        out = annotate_sample(row)
        labels = {a["path"]: a["source"] for a in out["annotations"]}
        self.assertEqual(labels["steps[0].extrusions[0].distance"],
                         USER_STATED)
        self.assertEqual(
            labels["steps[0].sketch.radius_values[0]"], USER_STATED)
        self.assertEqual(out["summary"][ANSWER_CONFIRMED], 0)
        self.assertEqual(out["config_name"], "clean")


if __name__ == "__main__":
    unittest.main()
