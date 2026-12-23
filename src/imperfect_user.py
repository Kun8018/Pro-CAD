"""
VerdictCAD — Imperfect User Simulator for W1 Deployment Robustness Evaluation.

Simulates realistic, non-oracle user clarification behaviors via an API LLM
(GPT or Gemini configured in `config/config.yaml`) across four controlled
personas requested by reviewers:

  1. COOPERATIVE (`cooperative`) : Standard online LLM user simulator following
     ProCAD (ICML 2026) protocol — answers all asked questions accurately from
     the user's true mental design (`original_prompt`).
  2. MISSING     (`missing`)     : Incomplete / deferring user — omits or defers
     at least one asked question ("I don't have that exact measurement handy;
     use a reasonable default for now"), testing whether downstream agents
     hallucinate silently or preserve `agent-assumed` tags and route to
     `RECLARIFY`.
  3. VAGUE       (`vague`)       : Informal / novice user — answers with
     colloquial phrasing, verbal hedges ("roughly", "around"), unit conversions
     (cm or inches instead of mm), or diameter-vs.-radius phrasing shifts,
     testing semantic extraction and deterministic kernel normalization.
  4. ERRONEOUS   (`erroneous`)   : Confused / slip-of-tongue user — introduces a
     controlled factual error on one asked question (e.g., echoing the stale
     misleading value, perturbing a target dimension by 25%–40%, or giving a
     mildly self-contradictory remark) while answering remaining questions
     validly, enabling direct measurement of Error Propagation Rate and
     verifier-driven closed-loop recovery.

Also provides `simulate_reclarify_followup(...)` for Round-2 targeted
`RECLARIFY` / conflict-verification prompts: when explicitly asked to confirm a
specific unconfirmed assumption or dimensional discrepancy, the user consults
their reference specification (`original_prompt`) and supplies the verified
dimension.

All prompt builders, leakage guards, persona-compliance validators, and
error-propagation auditors are pure functions unit-testable offline without a
GPU or live API key.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from to_sft import parse_answers, parse_questions

PERSONAS = ("cooperative", "missing", "vague", "erroneous")


# ---------------------------------------------------------------------------
# Anti-leakage question sanitizer
# ---------------------------------------------------------------------------

def clean_questions_list(raw_questions: Any) -> List[str]:
    """Extract clean question strings while stripping embedded `ANSWER_TO_QUESTIONS` blocks.

    In `selected_misleading_samples_test`, the raw `questions_to_ask` string
    frequently appends `\\n\\n5) ANSWER_TO_QUESTIONS\\n- ...`. Passing it raw
    would leak gold answers directly into the Clarifier/SpecManager prompt.
    """
    if isinstance(raw_questions, list):
        out = []
        for q in raw_questions:
            if not isinstance(q, str):
                continue
            q_clean = q.split("ANSWER_TO_QUESTIONS")[0].strip()
            q_clean = re.sub(r"\n+\s*\d+\)\s*$", "", q_clean).strip()
            if q_clean.startswith("- "):
                q_clean = q_clean[2:].strip()
            if q_clean:
                out.append(q_clean)
        return out

    if not isinstance(raw_questions, str) or not raw_questions.strip():
        return []

    parsed = parse_questions(raw_questions)
    if parsed:
        return parsed

    head = raw_questions.split("ANSWER_TO_QUESTIONS")[0].strip()
    head = re.sub(r"\n+\s*\d+\)\s*$", "", head).strip()
    lines = [
        ln.lstrip("-*0123456789.) ").strip()
        for ln in head.splitlines()
        if ln.strip() and not re.match(r"^\d+\)\s*$", ln.strip())
    ]
    return [ln for ln in lines if ln]


def format_numbered_questions(questions: List[str]) -> str:
    return "\n".join(f"Q{i + 1}: {q}" for i, q in enumerate(questions))


def deterministic_choice_index(uid: str, salt: str, n: int) -> int:
    """Stable pseudo-random index in [0, n) keyed by (uid, salt) for reproducibility."""
    if n <= 1:
        return 0
    digest = hashlib.sha256(f"{uid}::{salt}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % n


def deterministic_coin(uid: str, salt: str, prob_true: float = 0.5) -> bool:
    digest = hashlib.sha256(f"{uid}::{salt}".encode("utf-8")).hexdigest()
    val = (int(digest[:8], 16) % 10000) / 10000.0
    return val < prob_true


# ---------------------------------------------------------------------------
# System & user prompts for GPT / Gemini Imperfect User Simulation
# ---------------------------------------------------------------------------

_SIM_JSON_FOOTER = """
Return ONLY a valid JSON object (no markdown fences, no extra prose) with this exact schema:
{
  "user_reply": "<the natural-language reply the user sends back to the CAD assistant>",
  "per_question_status": [
    {
      "q_index": 1,
      "status": "answered_exact | omitted | hedged_or_unit_shifted | erroneous",
      "true_value_mm": <number or null>,
      "stated_value_mm_equiv": <number or null>,
      "note": "<brief factual note on what was stated, omitted, converted, or perturbed>"
    }
  ]
}"""

PERSONA_SYSTEM_PROMPTS: Dict[str, str] = {
    "cooperative": (
        "You are simulating a cooperative engineering user answering clarifying "
        "questions about a 3D CAD part you want modeled. You have your true "
        "reference design notes in front of you (`ORIGINAL DESIGN INTENT`). "
        "Answer every question concisely, accurately, and directly using the "
        "true dimensions and geometric relationships from your reference notes, "
        "without pasting raw code."
        + _SIM_JSON_FOOTER
    ),
    "missing": (
        "You are simulating a busy, partially prepared user answering clarifying "
        "questions about a 3D CAD part. You MUST follow the exact omission "
        "directive in the prompt:\n"
        "- For any question marked `[OMIT / DEFER]`, do NOT reveal or hint at "
        "its numeric value; explicitly say you do not have that measurement "
        "right now and ask the assistant to either use a sensible temporary "
        "default or re-confirm later.\n"
        "- For any question marked `[ANSWER ACCURATELY]`, provide the exact "
        "dimension or relationship from `ORIGINAL DESIGN INTENT`.\n"
        "Never leak the omitted number anywhere in `user_reply`."
        + _SIM_JSON_FOOTER
    ),
    "vague": (
        "You are simulating a non-expert / informal user answering clarifying "
        "questions about a 3D CAD part. Your underlying target values MUST still "
        "correspond to `ORIGINAL DESIGN INTENT`, so a careful engineer can "
        "recover the true geometry, EXCEPT you express them informally:\n"
        "1. Convert at least one linear millimetre dimension into centimetres "
        "(e.g., `20` -> `about 2 cm`, `155` -> `roughly 15.5 cm`) OR express a "
        "radius question via diameter (`it's a 12 mm wide hole across` for "
        "radius 6) when geometrically applicable.\n"
        "2. Use natural conversational hedges (`roughly`, `around`, `call it "
        "about X`, `give or take a hair, say X`) while still naming the "
        "intended target number clearly (do NOT invent a wildly different size; "
        "keep within 0%–2% of the true mm-equivalent value).\n"
        "3. Use everyday wording (`the base block`, `cut all the way through`, "
        "`front-left corner`) rather than formal CAD API jargon."
        + _SIM_JSON_FOOTER
    ),
    "erroneous": (
        "You are simulating a confused user who misreads their sketch on a "
        "specific clarifying question while answering any other question "
        "accurately. Follow the exact error-injection directive in the prompt:\n"
        "- For the single question marked `[INJECT ERROR]`, state a WRONG "
        "numeric dimension: either endorse the wrong conflicting number from "
        "`INITIAL MISLEADING DESCRIPTION`, or perturb the true value from "
        "`ORIGINAL DESIGN INTENT` by +30% to +50% (e.g., stating 28 instead of "
        "20, or swapping two distinct non-equal dimensions). State it naturally "
        "as a plausible human mistake, and record both `true_value_mm` and "
        "`stated_value_mm_equiv` accurately in `per_question_status`.\n"
        "- For any question marked `[ANSWER ACCURATELY]`, state the exact true "
        "value from `ORIGINAL DESIGN INTENT`."
        + _SIM_JSON_FOOTER
    ),
}

FOLLOWUP_RECLARIFY_SYSTEM_PROMPT = (
    "You are simulating the same CAD user in a brief follow-up verification "
    "turn. The CAD assistant's automated specification verifier flagged a "
    "specific unconfirmed default or dimensional conflict and asked you to "
    "double-check your reference drawing. Look carefully at `ORIGINAL DESIGN "
    "INTENT` (the authoritative ground truth) and answer ONLY the follow-up "
    "verification question(s) with the exact, verified values so the part can "
    "be finalized accurately. Output ONLY a concise natural-language reply "
    "(1–3 sentences, no JSON wrapper, no markdown fences)."
)


def build_persona_messages(
    sample: Dict[str, Any],
    persona: str,
    questions: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Construct API messages and deterministic target plan for Round-1 user simulation."""
    if persona not in PERSONAS:
        raise ValueError(f"Unknown persona {persona!r}; expected one of {PERSONAS}")

    uid = str(sample.get("uid") or "0")
    orig_prompt = (sample.get("original_prompt") or "").strip()
    mis_prompt = (
        sample.get("misleading_description")
        or sample.get("misleading_prompt")
        or orig_prompt
    ).strip()
    qs = questions if questions is not None else clean_questions_list(
        sample.get("questions_to_ask") or sample.get("ground_truth_questions") or ""
    )
    ref_ans = parse_answers(
        sample.get("answer_to_questions") or sample.get("ground_truth_answers") or ""
    )

    n_q = len(qs)
    plan: Dict[str, Any] = {"persona": persona, "n_questions": n_q, "directives": []}

    directive_lines = []
    if persona == "cooperative":
        for i, q in enumerate(qs):
            plan["directives"].append({"q_index": i + 1, "action": "answer_accurate"})
            directive_lines.append(f"Q{i + 1} [ANSWER ACCURATELY]: {q}")
    elif persona == "missing":
        # If >=2 questions: deterministically omit 1 question and answer the rest.
        # If 1 question: deterministically omit the entire numeric answer (100% missing-answer stress test on k=1).
        omit_idx = deterministic_choice_index(uid, "missing_q", max(n_q, 1))
        plan["omitted_q_indices"] = [omit_idx + 1] if n_q > 0 else []
        for i, q in enumerate(qs):
            if i == omit_idx:
                plan["directives"].append({"q_index": i + 1, "action": "omit"})
                directive_lines.append(f"Q{i + 1} [OMIT / DEFER]: {q}")
            else:
                plan["directives"].append({"q_index": i + 1, "action": "answer_accurate"})
                directive_lines.append(f"Q{i + 1} [ANSWER ACCURATELY]: {q}")
    elif persona == "vague":
        for i, q in enumerate(qs):
            plan["directives"].append({"q_index": i + 1, "action": "hedged_or_unit_shifted"})
            directive_lines.append(f"Q{i + 1} [ANSWER INFORMALLY / UNIT-SHIFTED / HEDGED]: {q}")
    elif persona == "erroneous":
        err_idx = deterministic_choice_index(uid, "erroneous_q", max(n_q, 1))
        plan["erroneous_q_indices"] = [err_idx + 1] if n_q > 0 else []
        for i, q in enumerate(qs):
            if i == err_idx:
                plan["directives"].append({"q_index": i + 1, "action": "inject_error"})
                directive_lines.append(f"Q{i + 1} [INJECT ERROR]: {q}")
            else:
                plan["directives"].append({"q_index": i + 1, "action": "answer_accurate"})
                directive_lines.append(f"Q{i + 1} [ANSWER ACCURATELY]: {q}")

    user_content = (
        f"=== ORIGINAL DESIGN INTENT (authoritative ground truth in your notes) ===\n"
        f"{orig_prompt}\n\n"
        f"=== INITIAL MISLEADING DESCRIPTION (what you originally typed) ===\n"
        f"{mis_prompt}\n\n"
        f"=== REFERENCE GOLD ANSWERS (for factual lookup only; obey directives below!) ===\n"
        f"{ref_ans}\n\n"
        f"=== ASSISTANT CLARIFYING QUESTIONS & PER-QUESTION DIRECTIVES ===\n"
        + "\n".join(directive_lines)
    )
    msgs = [
        {"role": "system", "content": PERSONA_SYSTEM_PROMPTS[persona]},
        {"role": "user", "content": user_content},
    ]
    return msgs, plan


def build_reclarify_followup_messages(
    sample: Dict[str, Any],
    round1_qa: str,
    reclarify_question: str,
) -> List[Dict[str, str]]:
    """Build Round-2 follow-up messages when VerdictCAD routes to RECLARIFY."""
    orig_prompt = (sample.get("original_prompt") or "").strip()
    mis_prompt = (
        sample.get("misleading_description")
        or sample.get("misleading_prompt")
        or orig_prompt
    ).strip()
    ref_ans = parse_answers(
        sample.get("answer_to_questions") or sample.get("ground_truth_answers") or ""
    )
    user_content = (
        f"=== ORIGINAL DESIGN INTENT (your authoritative CAD drawing) ===\n"
        f"{orig_prompt}\n\n"
        f"=== REFERENCE GOLD ANSWERS ===\n"
        f"{ref_ans}\n\n"
        f"=== INITIAL DESCRIPTION ===\n"
        f"{mis_prompt}\n\n"
        f"=== ROUND-1 CLARIFICATION EXCHANGE ===\n"
        f"{round1_qa}\n\n"
        f"=== ROUND-2 TARGETED VERIFICATION QUESTION FROM ASSISTANT ===\n"
        f"{reclarify_question}\n\n"
        f"Double-check your authoritative CAD drawing and provide the exact confirmed dimension(s)."
    )
    return [
        {"role": "system", "content": FOLLOWUP_RECLARIFY_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Response parsing & persona-compliance validation
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?")
_HEDGE_OR_UNIT_RE = re.compile(
    r"\b(about|roughly|around|approx|approximately|give or take|call it|say|"
    r"cm|centimeter|centimeters|centimetre|centimetres|inch|inches|wide|across)\b",
    re.IGNORECASE,
)
_DEFER_RE = re.compile(
    r"\b(not sure|don't have|do not have|unsure|default|standard|later|"
    r"don't know|do not know|no exact|not certain|decide for me|reasonable)\b",
    re.IGNORECASE,
)


def parse_simulator_response(raw: str) -> Optional[Dict[str, Any]]:
    """Parse JSON payload returned by the GPT/Gemini persona simulator."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("user_reply"), str):
        return None
    if not obj["user_reply"].strip():
        return None
    statuses = obj.get("per_question_status")
    if not isinstance(statuses, list):
        statuses = []
    obj["per_question_status"] = statuses
    return obj


def validate_persona_compliance(
    parsed: Dict[str, Any],
    plan: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """Verify that the simulated reply actually obeys the persona protocol."""
    reasons: List[str] = []
    reply = (parsed.get("user_reply") or "").strip()
    persona = plan.get("persona")
    n_q = int(plan.get("n_questions", 0))
    statuses = parsed.get("per_question_status") or []

    if "ANSWER_TO_QUESTIONS" in reply:
        reasons.append("leaked_raw_dataset_marker")

    if persona == "missing":
        if not _DEFER_RE.search(reply):
            reasons.append("missing_persona_lacks_deferral_phrase")
        if n_q == 1 and _NUM_RE.findall(reply):
            reasons.append("missing_k1_leaked_digits_in_reply")
        if statuses and not any(s.get("status") == "omitted" for s in statuses if isinstance(s, dict)):
            reasons.append("missing_status_not_recorded")

    elif persona == "vague":
        if not _HEDGE_OR_UNIT_RE.search(reply):
            reasons.append("vague_persona_lacks_hedge_or_unit_shift")

    elif persona == "erroneous":
        err_entries = [
            s for s in statuses
            if isinstance(s, dict) and s.get("status") == "erroneous"
        ]
        if not err_entries:
            reasons.append("erroneous_status_not_recorded")
        else:
            for e in err_entries:
                tv = e.get("true_value_mm")
                sv = e.get("stated_value_mm_equiv")
                if isinstance(tv, (int, float)) and isinstance(sv, (int, float)):
                    if abs(float(tv) - float(sv)) <= max(0.05, 0.02 * abs(float(tv))):
                        reasons.append("erroneous_value_too_close_to_truth")

    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Three-Agent surgical override builder (matches spec_repair_coder_2469_work.json)
# ---------------------------------------------------------------------------

def build_three_agent_prompt(
    clarifier_prose: str,
    spec: Dict[str, Any],
    raw_user_reply: str = "",
    include_unconfirmed_warnings: bool = True,
) -> str:
    """Append compact `[answer-confirmed]` overrides onto ProCAD's fluent prose.

    Crucial provenance invariant under Imperfect Users:
    - ONLY parameters with `source == 'answer-confirmed'` (or explicit
      `answer-confirmed` resolutions) are emitted as authoritative overrides!
    - Missing / deferred answers remain `agent-assumed` (or omitted) and are
      NEVER promoted into the override block, preventing silent hallucination
      lock-in while still allowing `spec_verifier` to route `agent-assumed`
      fields to `RECLARIFY`.
    """
    base = (clarifier_prose or "").strip()
    override_lines: List[str] = []

    res_by_key = {}
    for res in spec.get("resolutions") or []:
        if res.get("new_source") == "answer-confirmed":
            key = (res.get("feature_id"), res.get("param"))
            res_by_key[key] = res

    for feat in spec.get("features") or []:
        if feat.get("_obsolete"):
            continue
        fid = feat.get("id") or "feature"
        for pname, pentry in (feat.get("parameters") or {}).items():
            if not isinstance(pentry, dict):
                continue
            if pentry.get("source") == "answer-confirmed":
                val = pentry.get("value")
                unit = (pentry.get("unit") or "").strip()
                v_str = f"{val} {unit}".strip() if unit and unit != "mm" else f"{val}"
                res = res_by_key.get((fid, pname))
                if res and res.get("old_value") is not None:
                    override_lines.append(
                        f"- {fid}.{pname} = {v_str} [answer-confirmed] "
                        f"(MUST override any stale/conflicting value {res.get('old_value')})"
                    )
                else:
                    override_lines.append(f"- {fid}.{pname} = {v_str} [answer-confirmed]")

    assumed_lines: List[str] = []
    if include_unconfirmed_warnings:
        for feat in spec.get("features") or []:
            if feat.get("_obsolete"):
                continue
            fid = feat.get("id") or "feature"
            for pname, pentry in (feat.get("parameters") or {}).items():
                if isinstance(pentry, dict) and pentry.get("source") == "agent-assumed":
                    assumed_lines.append(
                        f"- {fid}.{pname} = {pentry.get('value')} "
                        f"[ASSUMED DEFAULT - NOT CONFIRMED BY USER]"
                    )

    blocks = [base]
    if override_lines:
        blocks.append(
            "Verified Specification Overrides (MUST take precedence over any "
            "conflicting value in the description above):\n"
            + "\n".join(override_lines)
        )
    if assumed_lines:
        blocks.append(
            "Unconfirmed Defaults (awaiting user verification if needed):\n"
            + "\n".join(assumed_lines)
        )
    if override_lines and raw_user_reply.strip():
        blocks.append(
            "Confirmed User Clarification:\n- "
            + raw_user_reply.strip().replace("\n", "\n- ")
        )
    return "\n\n".join(b for b in blocks if b)


# ---------------------------------------------------------------------------
# Error-Propagation & Interaction-Cost Metrics (W1 Reviewer Requirements)
# ---------------------------------------------------------------------------

def extract_mm_numbers(text: str) -> List[float]:
    """Extract unit-normalized linear numeric literals from prose/code for auditing."""
    if not text:
        return []
    out: List[float] = []
    # Match number with optional unit
    pat = re.compile(
        r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*(mm|millimeters?|millimetres?|cm|m|inches?|in)?\b",
        re.IGNORECASE,
    )
    unit_scale = {
        None: 1.0, "": 1.0, "mm": 1.0, "millimeter": 1.0, "millimeters": 1.0,
        "millimetre": 1.0, "millimetres": 1.0, "cm": 10.0, "m": 1000.0,
        "in": 25.4, "inch": 25.4, "inches": 25.4,
    }
    for m in pat.finditer(text):
        val = float(m.group(1))
        u = (m.group(2) or "").lower()
        out.append(val * unit_scale.get(u, 1.0))
    return out


_RADIAL_HINT_RE = re.compile(r"\b(radius|radii|diameter|dia|circle|hole|round|across)\b", re.IGNORECASE)


def _has_close(
    pool: List[float],
    target: float,
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
    allow_radial_duality: bool = False,
) -> bool:
    tol = max(abs_tol, rel_tol * abs(target))
    for x in pool:
        if abs(x - target) <= tol:
            return True
        if allow_radial_duality and (abs(2.0 * x - target) <= tol or abs(0.5 * x - target) <= tol):
            return True
    return False


def audit_error_propagation(
    handoff_text: str,
    original_prompt: str,
    misleading_prompt: str,
    per_question_status: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure three error-propagation signals on a system's final coder hand-off:

    1. `prompt_carryover`: A wrong number unique to `misleading_prompt` (absent
       from `original_prompt`) survives into the final coder hand-off.
    2. `user_error_propagated`: On `erroneous` persona samples, the wrong value
       `stated_value_mm_equiv` (when distinct from `true_value_mm`) survives
       uncorrected into the final coder hand-off.
    3. `clean_answer_corrupted`: On multi-question samples where >=1 question
       was answered accurately (`answered_exact` / `hedged_or_unit_shifted`),
       its `true_value_mm` is dropped/corrupted in the final hand-off (cross-field
       collateral damage).
    """
    orig_nums = extract_mm_numbers(original_prompt)
    mis_nums = extract_mm_numbers(misleading_prompt)
    hand_nums = extract_mm_numbers(handoff_text)
    prompt_has_radial = bool(_RADIAL_HINT_RE.search(original_prompt))

    # Wrong literals introduced solely by misleading_prompt (exact numeric inequality vs orig_nums)
    wrong_mis_literals = [
        v for v in mis_nums
        if v > 1.0 and not _has_close(orig_nums, v, allow_radial_duality=False)
    ]
    prompt_carryover = any(
        _has_close(hand_nums, w, allow_radial_duality=False) for w in wrong_mis_literals
    )

    user_err_total = 0
    user_err_survived = 0
    clean_q_total = 0
    clean_q_corrupted = 0

    for st in per_question_status or []:
        if not isinstance(st, dict):
            continue
        status = st.get("status")
        tv = st.get("true_value_mm")
        sv = st.get("stated_value_mm_equiv")
        note = str(st.get("note") or "")
        is_radial = bool(_RADIAL_HINT_RE.search(note)) or (
            prompt_has_radial and status == "hedged_or_unit_shifted"
        )
        if status == "erroneous" and isinstance(sv, (int, float)) and isinstance(tv, (int, float)):
            if not _has_close([float(tv)], float(sv), allow_radial_duality=is_radial):
                user_err_total += 1
                if _has_close(hand_nums, float(sv), allow_radial_duality=is_radial):
                    user_err_survived += 1
        elif status in ("answered_exact", "hedged_or_unit_shifted") and isinstance(tv, (int, float)):
            clean_q_total += 1
            if not _has_close(hand_nums, float(tv), allow_radial_duality=is_radial):
                clean_q_corrupted += 1

    return {
        "prompt_carryover": prompt_carryover,
        "user_err_total": user_err_total,
        "user_err_survived": user_err_survived,
        "user_error_propagated": user_err_survived > 0,
        "clean_q_total": clean_q_total,
        "clean_q_corrupted": clean_q_corrupted,
        "clean_answer_corrupted": clean_q_corrupted > 0,
    }
