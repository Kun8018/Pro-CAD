"""
VerdictCAD — deterministic provenance back-projection for construction specs.

The released dataset (ProCAD_original_plus_spec) attaches a construction-level
`spec` (workplanes / sketch points / extrusions) extracted from a single
flattened prompt. A flattened text carries no interaction history, so the
extractor cannot emit provenance. This module reconstructs the four-class
provenance tag (user-stated / answer-confirmed / agent-assumed / inferred)
deterministically from the interaction fields that misleading samples retain:

    original_prompt          complete reference description
    misleading_description   the manipulated description the agent actually saw
    answer_to_questions      values restored/confirmed in the clarification round

Classification rules, in order, for every numeric leaf in the spec:

  1. answer-confirmed : the value appears in the answer but NOT in the
                        agent-visible description — information genuinely
                        recovered by the clarification round. A value restated
                        in both channels stays user-stated, except that under a
                        `conflict_*` config a value named in `what_changed` is
                        an answer-arbitrated contradiction and is confirmed.
  2. user-stated      : the value is present in the agent-visible description
                        (misleading_description; original_prompt for clean rows)
  3. agent-assumed    : absent from both texts on a FUNCTIONAL parameter path
                        (extrusion distance, radius, diameter, dimensions)
  4. inferred         : absent from both texts on a derived-geometry path
                        (coordinates, origins, centers, arc endpoints)

Every rule is a pure function over the sample dict; there is no LLM and no
network access, so the projection is reproducible and unit-testable offline.
Clean samples (no interaction fields) collapse to user-stated/inferred.

Known limitation: a negative coordinate whose magnitude is restated without its
sign in the answer (e.g. spec -100 vs answer text "100") is conservatively
labelled user-stated rather than answer-confirmed; the strict sign-aware
matching never promotes a value to a stronger class on a weak match.
"""

import re
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from src.spec_manager import (
    AGENT_ASSUMED,
    ANSWER_CONFIRMED,
    INFERRED,
    USER_STATED,
)

# Numeric leaf paths whose value is a functional design parameter (the kind a
# human must specify). Everything else numeric is derived geometry.
FUNCTIONAL_MARKERS: Tuple[str, ...] = (
    "distance",
    "radius",
    "diameter",
    "dimension",
    "u_size",
    "v_size",
    "bounds",
)


def _number_token(value: Any) -> str:
    """Render a number the way it appears in prose: 200.0 -> '200', 12.5 -> '12.5'."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"not a number: {value!r}")
    return str(int(value)) if float(value) == int(value) else str(value)


def number_in_text(value: Any, text: str) -> bool:
    """True iff `value` occurs in `text` as a standalone numeric token.

    Lookarounds reject digit/dash neighbours so that 26 does not match inside
    -26 or 126. A decimal point is a boundary only when it acts as a decimal
    separator: '26' is blocked in '26.5' but accepted in the sentence 'is 68.'
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    token = re.escape(_number_token(value))
    # no word/dash immediately before; not the tail of a decimal (e.g. 14 in 3.14)
    pre = r"(?<![\w-])(?<!\d\.)"
    # no word char immediately after; not the head of a decimal (e.g. 26 in 26.5)
    post = r"(?!\w)(?!\.\d)"
    return re.search(pre + token + post, text or "") is not None


def iter_spec_numbers(spec: Dict[str, Any],
                      path: str = "") -> Iterator[Tuple[str, Any]]:
    """Yield (jsonpath, numeric leaf) for every number in the spec."""
    if isinstance(spec, dict):
        for key, val in spec.items():
            child = key if not path else f"{path}.{key}"
            yield from iter_spec_numbers(val, child)
    elif isinstance(spec, list):
        for idx, val in enumerate(spec):
            yield from iter_spec_numbers(val, f"{path}[{idx}]")
    elif isinstance(spec, (int, float)) and not isinstance(spec, bool):
        yield path, spec


def _is_functional_path(path: str) -> bool:
    return any(marker in path for marker in FUNCTIONAL_MARKERS)


def classify_number(path: str, value: Any, answer_text: str,
                    visible_text: str, config_name: Optional[str] = None,
                    manipulated_tokens: Optional[Set[str]] = None
                    ) -> Tuple[str, str]:
    """Return (provenance source, machine-readable reason) for one number."""
    in_answer = number_in_text(value, answer_text)
    in_visible = number_in_text(value, visible_text)
    token = _number_token(value)
    manipulated_tokens = manipulated_tokens or set()

    if in_answer and not in_visible:
        return ANSWER_CONFIRMED, "recovered-via-clarification"
    if in_answer and in_visible:
        is_conflict = bool(config_name and config_name.startswith("conflict"))
        if is_conflict and token in manipulated_tokens:
            return ANSWER_CONFIRMED, "arbitrated-in-clarification"
        return USER_STATED, "restated-in-answer-context"
    if in_visible:
        return USER_STATED, "matched-visible-description"
    if _is_functional_path(path):
        return AGENT_ASSUMED, "functional-value-without-text-support"
    return INFERRED, "derived-geometry-without-text-support"


def annotate_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Project provenance onto every numeric leaf of one dataset row.

    Returns a serializable record; the input sample is never mutated. Clean
    rows (no misleading_description / answer fields) are handled by treating
    the original prompt as the only visible channel.
    """
    spec = sample.get("spec") or {}
    answer_text = sample.get("answer_to_questions", "") or ""
    # improved.json rows carry neither interaction field; their spec is derived
    # from final_modified_prompt, which is then their only visible channel.
    visible_text = (sample.get("misleading_description")
                    or sample.get("final_modified_prompt")
                    or sample.get("original_prompt") or "")
    config_name = sample.get("config_name")
    manipulated_tokens = set(re.findall(
        r"-?\d+(?:\.\d+)?", sample.get("what_changed", "") or ""))

    annotations: List[Dict[str, Any]] = []
    for path, value in iter_spec_numbers(spec):
        source, reason = classify_number(
            path, value, answer_text, visible_text,
            config_name, manipulated_tokens)
        annotations.append({
            "path": path,
            "value": value,
            "source": source,
            "reason": reason,
        })

    summary = {USER_STATED: 0, ANSWER_CONFIRMED: 0,
               AGENT_ASSUMED: 0, INFERRED: 0}
    for ann in annotations:
        summary[ann["source"]] += 1

    config = sample.get("config_name") or "clean"
    return {
        "uid": sample.get("uid"),
        "config_name": config,
        "k": sample.get("k", 0),
        "annotations": annotations,
        "summary": summary,
    }


def annotate_dataset(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Annotate every row; output rows align 1:1 with the input order."""
    return [annotate_sample(row) for row in samples]
