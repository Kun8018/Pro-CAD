#!/usr/bin/env python3
"""
Build Zero-Leakage Spec-Aware + AST/B-rep Diagnostic-Repair SFT Dataset
for Stage-2 QLoRA adaptation of BBexist/ProCAD-coder (10 GB RTX 3080).

Strictly excludes ALL 1,000 test UIDs from dataset/selected_misleading_samples_test.
Must be run with /home/amdin/miniconda3/envs/cad-agent/bin/python so L2 B-rep
OCCT measurements (CadQuery) run natively in 6-core parallel.
"""

import json
import multiprocessing as mp
import os
import queue
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/amdin/Pro-CAD")

from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE
from src.spec_manager import render_for_coder

TEST_PATH = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
IMPROVED_PATH = "/home/amdin/Pro-CAD/dataset/improved.json"
SM_TRAIN_PATH = "/home/amdin/Pro-CAD/training/data/spec_manager_sft_train.jsonl"

OUT_TRAIN = "/home/amdin/Pro-CAD/training/data/spec_repair_coder_sft_train.jsonl"
OUT_VAL = "/home/amdin/Pro-CAD/training/data/spec_repair_coder_sft_val.jsonl"

RNG = random.Random(42)


def _fmt_code_target(code: str) -> str:
    c = code.strip()
    if c.startswith("```"):
        return c
    return f"```python\n{c}\n```"


def _make_record(uid: str, subset: str, description: str, code: str) -> dict:
    return {
        "uid": uid,
        "subset": subset,
        "messages": [
            {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=description)},
            {"role": "assistant", "content": _fmt_code_target(code)},
        ],
    }


def _extract_section(text: str, header: str) -> str:
    if header not in text:
        return ""
    part = text.split(header, 1)[1]
    for next_hdr in ["=== ", "\nOutput ONLY", "\nReturn ONLY"]:
        if next_hdr in part:
            part = part.split(next_hdr, 1)[0]
    return part.strip()


def _build_surgical_override_prompt(prose: str, spec: dict, qa_txt: str = "") -> str:
    override_lines = []
    seen = set()
    for res in spec.get("resolutions") or []:
        fid = res.get("feature_id") or "feature"
        param = res.get("param") or "param"
        old_v = res.get("old_value")
        new_v = res.get("new_value")
        if new_v is None:
            continue
        seen.add((fid, param))
        if old_v is not None and old_v != new_v:
            override_lines.append(
                f"- {fid}.{param} = {new_v} [answer-confirmed] (MUST override any stale/conflicting value {old_v})"
            )
        else:
            override_lines.append(f"- {fid}.{param} = {new_v} [answer-confirmed]")
    for feat in spec.get("features") or []:
        if feat.get("_obsolete"):
            continue
        fid = feat.get("id") or "feature"
        for param, pinfo in (feat.get("parameters") or {}).items():
            if not isinstance(pinfo, dict):
                continue
            if pinfo.get("source") == "answer-confirmed" and pinfo.get("value") is not None:
                if (fid, param) in seen:
                    continue
                seen.add((fid, param))
                unit = f" {pinfo['unit']}" if pinfo.get("unit") else ""
                override_lines.append(f"- {fid}.{param} = {pinfo['value']}{unit} [answer-confirmed]")

    blocks = [prose.strip()]
    if override_lines:
        blocks.append(
            "Verified Specification Overrides (MUST take precedence over any conflicting value in the description above):\n"
            + "\n".join(override_lines)
        )
    if qa_txt.strip():
        blocks.append(f"Confirmed User Clarification:\n{qa_txt.strip()}")
    return "\n\n".join(blocks)


def _build_hybrid_prompt(misleading_prose: str, spec: dict, qa_txt: str = "") -> str:
    structured = render_for_coder(spec, with_provenance=True)
    res_lines = []
    for res in spec.get("resolutions") or []:
        res_lines.append(
            f"- {res.get('feature_id')}.{res.get('param')}: replace {res.get('old_value')} ({res.get('old_source')}) "
            f"with confirmed {res.get('new_value')} ({res.get('new_source')})"
        )
    res_block = ("\nConfirmed Conflict/Ambiguity Resolutions:\n" + "\n".join(res_lines)) if res_lines else ""
    qa_block = f"\nClarification Answers Confirmed by User:\n{qa_txt.strip()}\n" if qa_txt.strip() else ""
    return (
        f"{misleading_prose.strip()}\n\n"
        f"IMPORTANT — Apply the following verified specification (all [answer-confirmed] values, user answers, and "
        f"resolutions MUST override any conflicting or missing details in the text above):\n"
        f"{structured}{res_block}{qa_block}"
    )


def _inject_carryover_into_prose(clean_prose: str, spec: dict):
    """Replace one confirmed scalar in clean_prose with its stale old_value to simulate Clarifier carryover."""
    for res in spec.get("resolutions") or []:
        old_v = res.get("old_value")
        new_v = res.get("new_value")
        if isinstance(old_v, (int, float)) and isinstance(new_v, (int, float)) and old_v != new_v:
            new_s = str(int(new_v)) if float(new_v).is_integer() else str(new_v)
            old_s = str(int(old_v)) if float(old_v).is_integer() else str(old_v)
            pat = rf"(?<!\d){re.escape(new_s)}(?!\d)"
            if re.search(pat, clean_prose):
                return re.sub(pat, old_s, clean_prose, count=1)
    return None


def _perturb_code_candidates(code: str, spec: dict) -> list:
    """Generate 1-2 realistic buggy CadQuery variants (carryover value, scaled dim, op/sign flip, exec error)."""
    bugs = []

    # 1. Stale resolution value carryover in code
    for res in spec.get("resolutions") or []:
        old_v = res.get("old_value")
        new_v = res.get("new_value")
        if isinstance(old_v, (int, float)) and isinstance(new_v, (int, float)) and old_v != new_v and old_v > 0:
            new_s = str(int(new_v)) if float(new_v).is_integer() else str(new_v)
            old_s = str(int(old_v)) if float(old_v).is_integer() else str(old_v)
            pat = rf"(?<!\d){re.escape(new_s)}(?!\d)"
            if re.search(pat, code):
                bugs.append(("carryover_val", re.sub(pat, old_s, code, count=1)))
                break

    # 2. Mutate a confirmed numeric parameter in code (e.g. * 1.4 or * 0.65)
    if not bugs:
        for feat in spec.get("features") or []:
            for param, pinfo in (feat.get("parameters") or {}).items():
                if not isinstance(pinfo, dict):
                    continue
                val = pinfo.get("value")
                if isinstance(val, (int, float)) and val >= 2:
                    v_s = str(int(val)) if float(val).is_integer() else str(val)
                    pat = rf"(?<!\d){re.escape(v_s)}(?!\d)"
                    if re.search(pat, code):
                        wrong = round(float(val) * RNG.choice([0.65, 1.4]), 2)
                        wrong_s = str(int(wrong)) if float(wrong).is_integer() else str(wrong)
                        if wrong_s != v_s:
                            bugs.append(("wrong_dim", re.sub(pat, wrong_s, code, count=1)))
                            break
            if bugs:
                break

    # 3. Operation or extrude sign flip (if present)
    if ".cut(" in code:
        bugs.append(("op_flip", code.replace(".cut(", ".union(", 1)))
    elif ".union(" in code:
        bugs.append(("op_flip", code.replace(".union(", ".cut(", 1)))
    else:
        m = re.search(r"\.extrude\(\s*(-?\d+(?:\.\d+)?)\s*\)", code)
        if m:
            v = float(m.group(1))
            if v != 0:
                wrong_v = round(v * 0.5, 2) if abs(v) > 2 else round(v * 2.0, 2)
                bugs.append(("extrude_scale", code[: m.start(1)] + str(wrong_v) + code[m.end(1) :]))

    # 4. Realistic execution failure (zero-extrude or invalid face selector)
    if RNG.random() < 0.25:
        m = re.search(r"\.extrude\(\s*(-?\d+(?:\.\d+)?)\s*\)", code)
        if m:
            bugs.append(("exec_err", code[: m.start(1)] + "0" + code[m.end(1) :]))

    return bugs[:2]


def _verify_one_bug(item):
    idx, uid, base_prompt, gt_code, bug_code, spec, bug_kind = item
    from src.spec_verifier import verify_code_against_spec
    from src.spec_verifier_l2 import measure_b_rep, verify_b_rep_against_spec
    from src.spec_loop import build_regeneration_diagnostic

    l1 = verify_code_against_spec(spec, bug_code)
    try:
        l2_m = measure_b_rep(bug_code)
        if l2_m.get("available"):
            l2 = verify_b_rep_against_spec(spec, l2_m)
        else:
            l2 = {
                "passed": False,
                "issues": [{
                    "code": "CODE_EXECUTION_FAILED",
                    "severity": "blocking",
                    "detail": f"CadQuery execution failed: {str(l2_m.get('error', 'unknown'))[:260]}",
                }],
            }
    except Exception as e:
        l2 = {
            "passed": False,
            "issues": [{
                "code": "CODE_EXECUTION_FAILED",
                "severity": "blocking",
                "detail": f"CadQuery execution failed: {str(e)[:260]}",
            }],
        }

    # Filter out noisy B_REP_RADIUS_MISSING when other issues aren't present, or keep genuine blocking issues
    combined_issues = l1.get("issues", []) + l2.get("issues", [])
    blocking = [i for i in combined_issues if i.get("severity") == "blocking"]
    if not blocking:
        return idx, None

    combined = {
        "passed": False,
        "n_blocking": len(blocking),
        "n_warnings": len(combined_issues) - len(blocking),
        "issues": combined_issues,
    }
    diag = build_regeneration_diagnostic(combined, bug_code)
    repair_prompt = (
        f"{base_prompt}\n\n"
        f"=== VERIFIER DIAGNOSTIC (MUST FIX) ===\n"
        f"{diag}\n"
        f"Previous candidate program to fix:\n"
        f"```python\n{bug_code.strip()}\n```"
    )
    return idx, (uid, f"repair_{bug_kind}", repair_prompt, gt_code)


def _worker_loop(tq, rq):
    while True:
        item = tq.get()
        if item is None:
            break
        rq.put(_verify_one_bug(item))


def run_parallel_verify(tasks, n_workers=6, hard_timeout=15.0):
    t0 = time.time()
    ctx = mp.get_context("spawn")
    workers = []
    for _ in range(n_workers):
        tq, rq = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=_worker_loop, args=(tq, rq))
        p.start()
        workers.append({"p": p, "tq": tq, "rq": rq, "busy": None, "start": 0.0})

    pending = list(tasks)
    out = []
    done = 0
    timeouts = 0

    def assign(w):
        if pending:
            it = pending.pop(0)
            w["tq"].put(it)
            w["busy"] = it
            w["start"] = time.time()

    for w in workers:
        assign(w)

    while done < len(tasks):
        progressed = False
        now = time.time()
        for w in workers:
            if w["busy"] is None:
                continue
            try:
                _, res = w["rq"].get_nowait()
                if res is not None:
                    out.append(res)
                done += 1
                w["busy"] = None
                progressed = True
                if done % 400 == 0 or done == len(tasks):
                    print(
                        f"[{time.strftime('%H:%M:%S')}] [Verify-Bugs] {done}/{len(tasks)} "
                        f"(valid_repairs={len(out)}, timeouts={timeouts}, {time.time()-t0:.1f}s)",
                        flush=True,
                    )
                assign(w)
                continue
            except queue.Empty:
                pass

            if (not w["p"].is_alive()) or (now - w["start"] > hard_timeout):
                timeouts += 1
                try:
                    w["p"].kill()
                    w["p"].join(timeout=2)
                except Exception:
                    pass
                done += 1
                tq, rq = ctx.Queue(), ctx.Queue()
                p = ctx.Process(target=_worker_loop, args=(tq, rq))
                p.start()
                w["p"], w["tq"], w["rq"], w["busy"] = p, tq, rq, None
                progressed = True
                assign(w)
        if not progressed:
            time.sleep(0.03)

    for w in workers:
        try:
            w["tq"].put(None)
            w["p"].join(timeout=2)
            if w["p"].is_alive():
                w["p"].kill()
        except Exception:
            pass
    return out


def main():
    te_uids = {s["uid"] for s in json.load(open(TEST_PATH))["samples"]}
    imp_samples = json.load(open(IMPROVED_PATH))["samples"]
    imp_map = {
        s["uid"]: s
        for s in imp_samples
        if s["uid"] not in te_uids and s.get("final_modified_prompt") and s.get("final_generated_code")
    }
    print(f"Loaded {len(imp_map)} strictly non-test train UIDs from improved.json (excluded {len(te_uids)} test UIDs).", flush=True)

    extract_update_rows = []
    extract_clean_rows = []
    with open(SM_TRAIN_PATH) as f:
        for ln in f:
            r = json.loads(ln)
            uid = r["uid"]
            if uid in te_uids or uid not in imp_map:
                continue
            skill = r.get("skill")
            msgs = r.get("messages") or []
            if skill == "extract_update" and len(msgs) >= 5:
                try:
                    spec = json.loads(msgs[4]["content"])
                except Exception:
                    continue
                misleading_prose = _extract_section(msgs[1]["content"], "=== USER DESCRIPTION ===")
                qa_txt = _extract_section(msgs[3]["content"], "=== CLARIFICATION Q&A ===")
                extract_update_rows.append((uid, misleading_prose, qa_txt, spec))
            elif skill == "extract" and len(msgs) >= 3:
                try:
                    spec = json.loads(msgs[2]["content"])
                except Exception:
                    continue
                extract_clean_rows.append((uid, spec))

    print(f"Parsed {len(extract_update_rows)} extract_update specs, {len(extract_clean_rows)} clean extract specs.", flush=True)

    all_records = []
    bug_tasks = []

    # Component 1 & 2a: All 1,151 extract_update -> 3-Agent Surgical + Carryover-Injected + Hybrid + Pure Spec
    for uid, misleading_prose, qa_txt, spec in extract_update_rows:
        gt_prose = imp_map[uid]["final_modified_prompt"]
        gt_code = imp_map[uid]["final_generated_code"]

        # 1a. Three-Agent Surgical Override (clean prose + [answer-confirmed] overrides)
        p_3a = _build_surgical_override_prompt(gt_prose, spec, qa_txt)
        all_records.append(_make_record(uid, "three_agent_clean", p_3a, gt_code))

        # 1b. Three-Agent Carryover-Injected Override (forces Coder to obey [answer-confirmed] over conflicting prose!)
        carry_prose = _inject_carryover_into_prose(gt_prose, spec)
        if carry_prose is not None:
            p_carry = _build_surgical_override_prompt(carry_prose, spec, qa_txt)
            all_records.append(_make_record(uid, "three_agent_carryover", p_carry, gt_code))

        # 2a. Standalone Spec Manager Hybrid
        if misleading_prose:
            p_hyb = _build_hybrid_prompt(misleading_prose, spec, qa_txt)
            all_records.append(_make_record(uid, "standalone_hybrid", p_hyb, gt_code))

        # 2b. Pure Spec (half of extract_update)
        if RNG.random() < 0.6:
            p_pure = render_for_coder(spec, with_provenance=True)
            all_records.append(_make_record(uid, "pure_spec_misleading", p_pure, gt_code))

        # Queue repair bug candidates (against p_3a)
        for bkind, bcode in _perturb_code_candidates(gt_code, spec):
            bug_tasks.append((len(bug_tasks), uid, p_3a, gt_code, bcode, spec, bkind))

    # Component 2b (clean pure spec) + more repair tasks from clean extract specs
    RNG.shuffle(extract_clean_rows)
    for idx_c, (uid, spec) in enumerate(extract_clean_rows[:1200]):
        gt_prose = imp_map[uid]["final_modified_prompt"]
        gt_code = imp_map[uid]["final_generated_code"]
        if idx_c < 700:
            p_pure = render_for_coder(spec, with_provenance=True)
            all_records.append(_make_record(uid, "pure_spec_clean", p_pure, gt_code))
        if idx_c < 1000:
            for bkind, bcode in _perturb_code_candidates(gt_code, spec):
                bug_tasks.append((len(bug_tasks), uid, gt_prose, gt_code, bcode, spec, bkind))

    # Component 4: Clean Prose Replay (1,200 train UIDs)
    clean_pool = list(imp_map.keys())
    RNG.shuffle(clean_pool)
    for uid in clean_pool[:1200]:
        all_records.append(
            _make_record(uid, "clean_prose_replay", imp_map[uid]["final_modified_prompt"], imp_map[uid]["final_generated_code"])
        )

    # Component 3: Run REAL 6-core L1 AST + L2 OCCT B-rep Verifier on bug_tasks
    print(f"Running real 6-core L1 AST + L2 B-rep Verifier on {len(bug_tasks)} perturbed code candidates...", flush=True)
    verified_repairs = run_parallel_verify(bug_tasks, n_workers=6, hard_timeout=15.0)
    RNG.shuffle(verified_repairs)
    # Cap repair set to ~2,200 to maintain balanced mix
    for uid, subset_name, repair_prompt, gt_code in verified_repairs[:2200]:
        all_records.append(_make_record(uid, subset_name, repair_prompt, gt_code))

    # Final strict zero-leakage assertion
    for rec in all_records:
        assert rec["uid"] not in te_uids, f"LEAKAGE DETECTED: {rec['uid']}"

    # Split train / val strictly by UID (96% / 4%)
    unique_uids = sorted({r["uid"] for r in all_records})
    RNG.shuffle(unique_uids)
    val_uid_set = set(unique_uids[: max(120, int(0.04 * len(unique_uids)))])

    train_recs = [r for r in all_records if r["uid"] not in val_uid_set]
    val_recs = [r for r in all_records if r["uid"] in val_uid_set]
    RNG.shuffle(train_recs)
    RNG.shuffle(val_recs)

    with open(OUT_TRAIN, "w") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_VAL, "w") as f:
        for r in val_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n================ DATASET BUILD SUMMARY (ZERO TEST LEAKAGE) ================")
    print(f"Total records: {len(all_records)} (train={len(train_recs)}, val={len(val_recs)})")
    print(f"Unique UIDs:   {len(unique_uids)} (train={len(unique_uids)-len(val_uid_set)}, val={len(val_uid_set)}, test_overlap=0)")
    print("Subset counts (train):", dict(Counter(r["subset"] for r in train_recs)))
    print("Subset counts (val):  ", dict(Counter(r["subset"] for r in val_recs)))
    print(f"Wrote -> {OUT_TRAIN}")
    print(f"Wrote -> {OUT_VAL}")


if __name__ == "__main__":
    main()
