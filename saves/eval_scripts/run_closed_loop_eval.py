import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import copy
import json
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/home/amdin/Pro-CAD")

SPEC_MODEL_PATH = "/home/amdin/Pro-CAD/saves/spec_manager_merged"
CODER_PATH = "/home/amdin/Pro-CAD/models/ProCAD-coder"
GT_MESH_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"
OUT_ROOT = "/home/amdin/Pro-CAD/saves/eval_results"
CAD_AGENT_PYTHON = "/home/amdin/miniconda3/envs/cad-agent/bin/python"
LLAMAFACTORY_PYTHON = "/home/amdin/miniconda3/envs/llamafactory/bin/python"

WORK_JSON = os.path.join(OUT_ROOT, "test80_closed_loop_work.json")


class EvalTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise EvalTimeout("CadQuery execution timed out (25s)")


signal.signal(signal.SIGALRM, _alarm_handler)


def extract_code(response: str) -> str:
    code = (response or "").strip()
    if code.startswith("```python"):
        code = code[9:]
    elif code.startswith("```"):
        code = code[3:]
    if code.endswith("```"):
        code = code[:-3]
    return code.strip()


def build_hybrid_prompt(row, diagnostic: str = "", prev_code: str = ""):
    from src.spec_manager import render_for_coder

    spec = row.get("step3_spec") or {}
    structured = render_for_coder(spec, with_provenance=True)
    res_lines = []
    for res in spec.get("resolutions", []):
        res_lines.append(
            f"- {res.get('feature_id')}.{res.get('param')}: replace {res.get('old_value')} ({res.get('old_source')}) "
            f"with confirmed {res.get('new_value')} ({res.get('new_source')})"
        )
    res_block = ("\nConfirmed Conflict/Ambiguity Resolutions:\n" + "\n".join(res_lines)) if res_lines else ""
    qa_ans = (row.get("step2_answers") or "").strip()
    qa_block = f"\nClarification Answers Confirmed by User:\n{qa_ans}\n" if qa_ans else ""

    base = (
        f"{row.get('misleading_prompt', '')}\n\n"
        f"IMPORTANT — Apply the following verified specification (all [answer-confirmed] values, user answers, and "
        f"resolutions MUST override any conflicting or missing details in the text above):\n"
        f"{structured}{res_block}{qa_block}"
    )
    if diagnostic:
        prev_snippet = f"\nPrevious candidate program to fix:\n```python\n{prev_code}\n```\n" if prev_code else ""
        base += f"\n=== VERIFIER DIAGNOSTIC (MUST FIX) ===\n{diagnostic}{prev_snippet}"
    return base


def phase1_fix_e1_and_pass1_codegen():
    """Re-extract any empty/truncated E1 specs with max_new_tokens=3072, re-merge E2, and generate Pass-1 code."""
    import torch
    from src.inference import LLM
    from src.spec_manager import SpecManager, empty_spec, merge_specs, unresolved_fields
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    src_file = os.path.join(OUT_ROOT, "test80_spec_sft_hybrid_codegen", "clarification_batch_0001.json")
    rows = copy.deepcopy(json.load(open(src_file))["results"])

    # Identify rows where E1 had truncated to 0 features or E2 had <=1 features on multi-question samples
    need_fix = [
        i for i, r in enumerate(rows)
        if not (r.get("step3_spec") or {}).get("features")
    ]
    # Also check test80_spec_sft E1 cache: any row whose E1 failed earlier had only E2 partial features
    test_e1_check = json.load(open(os.path.join(OUT_ROOT, "test80_spec_sft", "clarification_batch_0001.json")))["results"]
    for i, r in enumerate(rows):
        # If resolutions is empty on a conflict sample, re-extract cleanly with 3072 tokens
        if r["config_name"].startswith("conflict") and not (r.get("step3_spec") or {}).get("resolutions"):
            if i not in need_fix:
                need_fix.append(i)
    need_fix = sorted(set(need_fix))
    print(f"[Phase 1] Re-running untruncated (max_new_tokens=3072) E1+E2 on {len(need_fix)}/80 samples...", flush=True)

    if need_fix:
        sm_llm = LLM(model_name=SPEC_MODEL_PATH, load_in_4bit=True)
        sm = SpecManager(llm=sm_llm)
        tok = sm_llm.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        def gen_one(msgs):
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=4096)
            in_len = inp["input_ids"].shape[1]
            inp = {k: v.to(sm_llm.model.device) for k, v in inp.items()}
            with torch.no_grad():
                out = sm_llm.model.generate(**inp, max_new_tokens=3072, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            resp = tok.decode(out[0][in_len:], skip_special_tokens=True)
            del inp, out
            return resp

        e1_fixed_ok = 0
        for idx in need_fix:
            r = rows[idx]
            out1 = gen_one(sm.extract_messages(r["misleading_prompt"]))
            sp1 = sm.parse_spec(out1) or empty_spec()
            if sp1.get("features"):
                e1_fixed_ok += 1
            qs = r.get("ground_truth_questions") or ""
            ans = r.get("step2_answers") or ""
            q_txt = qs.strip() if isinstance(qs, str) else "\n".join(f"Q{n+1}: {q}" for n, q in enumerate(qs))
            qa_txt = f"{q_txt}\nA: {ans}".strip()
            out2 = gen_one(sm.update_messages(sp1, qa_txt))
            upd = sm.parse_spec(out2)
            final_sp = merge_specs(sp1, upd) if upd is not None else sp1
            r["step3_spec"] = final_sp
            r["spec_resolutions"] = final_sp.get("resolutions", [])
            r["spec_unresolved_remaining"] = unresolved_fields(final_sp)
            r["_needs_pass1_codegen"] = True
        print(f"[Phase 1] Fixed E1+E2 specs: {e1_fixed_ok}/{len(need_fix)} non-empty!", flush=True)
        sm_llm.unload()
        torch.cuda.empty_cache()

    # Refresh Pass-1 code for any updated rows (also include qa_block on updated rows)
    regen_p1 = [i for i, r in enumerate(rows) if r.get("_needs_pass1_codegen")]
    if regen_p1:
        print(f"[Phase 1] Running Pass-1 ProCAD-coder on {len(regen_p1)} refreshed specs...", flush=True)
        coder = LLM(model_name=CODER_PATH, load_in_4bit=True)
        tok = coder.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        for idx in regen_p1:
            r = rows[idx]
            desc = build_hybrid_prompt(r)
            r["_standardized_prompt"] = desc
            msgs = [
                {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=desc)},
            ]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=4096)
            in_len = inp["input_ids"].shape[1]
            inp = {k: v.to(coder.model.device) for k, v in inp.items()}
            with torch.no_grad():
                out = coder.model.generate(**inp, max_new_tokens=1536, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
            r["step4_code"] = raw
            r["step4_code_extracted"] = extract_code(raw)
            r.pop("_needs_pass1_codegen", None)
            del inp, out
        coder.unload()
        torch.cuda.empty_cache()

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f, indent=2)
    print("[Phase 1] Saved Pass-1 work file ->", WORK_JSON, flush=True)


def score_and_verify_all(rows, code_field="step4_code_extracted"):
    from src.mesh_utils import cadquery_to_mesh, load_mesh_from_stl, normalize_mesh, mesh_to_pointcloud
    from src.evaluation import chamfer_distance
    from src.spec_verifier import verify_code_against_spec, build_reclarify_request
    from src.spec_verifier_l2 import measure_b_rep, verify_b_rep_against_spec
    from src.spec_loop import route, build_regeneration_diagnostic

    out_evals = []
    out_vers = []
    for r in rows:
        code = r.get(code_field) or ""
        uid = r["uid"]
        spec = r.get("step3_spec") or {}

        ev = {"success": False, "chamfer_distance": None, "error": None}
        gt_path = Path(GT_MESH_DIR) / f"{uid}.stl"
        signal.alarm(25)
        try:
            gt_pts = mesh_to_pointcloud(normalize_mesh(load_mesh_from_stl(str(gt_path))), 8192)
            gen_mesh = cadquery_to_mesh(code)
            gen_pts = mesh_to_pointcloud(normalize_mesh(gen_mesh), 8192)
            ev["success"] = True
            ev["chamfer_distance"] = float(chamfer_distance(gt_pts, gen_pts))
        except Exception as e:
            ev["error"] = str(e)
        finally:
            signal.alarm(0)

        l1 = verify_code_against_spec(spec, code)
        if ev["success"]:
            signal.alarm(20)
            try:
                l2_m = measure_b_rep(code)
                l2 = verify_b_rep_against_spec(spec, l2_m)
            except Exception as e:
                l2_m = {"available": False, "error": str(e)}
                l2 = {"passed": False, "issues": [{"code": "L2_ERROR", "severity": "blocking", "detail": str(e)}]}
            finally:
                signal.alarm(0)
        else:
            l2_m = {"available": False, "error": ev["error"]}
            l2 = {
                "passed": False,
                "issues": [{
                    "code": "CODE_EXECUTION_FAILED",
                    "severity": "blocking",
                    "detail": f"CadQuery execution failed with error: {str(ev['error'])[:300]}",
                }],
            }

        combined_issues = l1["issues"] + l2.get("issues", [])
        n_blocking = sum(1 for iss in combined_issues if iss.get("severity") == "blocking")
        combined = {
            "passed": n_blocking == 0,
            "n_blocking": n_blocking,
            "n_warnings": len(combined_issues) - n_blocking,
            "issues": combined_issues,
            "assumed_to_reclarify": l1.get("assumed_to_reclarify", []),
            "reclarify_request": build_reclarify_request(l1),
        }
        # Route strictly on blocking issues + V3 assumed fields (plus V2 warnings when blocking>0 or missing values)
        combined["route"] = route(combined)
        combined["regeneration_diagnostic"] = build_regeneration_diagnostic(combined, code)
        out_evals.append(ev)
        out_vers.append(combined)
    return out_evals, out_vers


def phase2_verify_pass1():
    rows = json.load(open(WORK_JSON))
    print(f"[Phase 2] Scoring & running L1+L2 Verifier on Pass-1 ({len(rows)} samples)...", flush=True)
    evals, vers = score_and_verify_all(rows, "step4_code_extracted")
    routes = Counter()
    blocking_cnt = 0
    for r, ev, ver in zip(rows, evals, vers):
        r["pass1_evaluation"] = ev
        r["pass1_verification"] = ver
        routes[ver["route"]] += 1
        if ver["n_blocking"] > 0:
            blocking_cnt += 1
    print(f"[Phase 2] Pass-1 routes: {dict(routes)} | samples with blocking L1/L2/Exec issues: {blocking_cnt}/80", flush=True)
    with open(WORK_JSON, "w") as f:
        json.dump(rows, f, indent=2)


def phase3_closed_loop_regenerate():
    """Run Round-1 Closed Loop (loop_max_rounds=1) on all samples with blocking issues or route != accept."""
    import torch
    from src.inference import LLM
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    rows = json.load(open(WORK_JSON))
    todo = [
        i for i, r in enumerate(rows)
        if r["pass1_verification"]["route"] != "accept"
    ]
    print(f"[Phase 3] Closed-Loop Round 1: regenerating {len(todo)}/80 verifier-flagged samples...", flush=True)

    if todo:
        coder = LLM(model_name=CODER_PATH, load_in_4bit=True)
        tok = coder.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        t0 = time.time()
        for cnt, idx in enumerate(todo, 1):
            r = rows[idx]
            ver = r["pass1_verification"]
            diag = ver.get("regeneration_diagnostic") or ver.get("reclarify_request") or "Ensure all confirmed specification dimensions and workplanes are implemented accurately."
            desc = build_hybrid_prompt(r, diagnostic=diag, prev_code=r.get("step4_code_extracted") or "")
            msgs = [
                {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=desc)},
            ]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=4096)
            in_len = inp["input_ids"].shape[1]
            inp = {k: v.to(coder.model.device) for k, v in inp.items()}
            with torch.no_grad():
                out = coder.model.generate(**inp, max_new_tokens=1536, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
            r["pass2_code"] = raw
            r["pass2_code_extracted"] = extract_code(raw)
            del inp, out
            if cnt % 10 == 0 or cnt == len(todo):
                print(f"  [loop-regen] {cnt}/{len(todo)} (elapsed {time.time()-t0:.0f}s)", flush=True)

        coder.unload()
        torch.cuda.empty_cache()

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f, indent=2)


def summarize(name, rows, eval_key):
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg["ALL"].append(r)
        by_cfg[r["config_name"]].append(r)

    summary = {}
    print(f"\n================ {name} ================", flush=True)
    print(f"{'Group':14s} | {'N':3s} | {'ExecOK':11s} | {'Mean CD (1e-3)':14s} | {'Med CD (1e-3)':13s} | {'<0.1e-3':7s} | {'<0.5e-3':7s} | {'IR %':6s}", flush=True)
    for grp in ["ALL", "conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        sub = by_cfg[grp]
        n = len(sub)
        cds = [r[eval_key]["chamfer_distance"] for r in sub if r[eval_key]["success"] and r[eval_key]["chamfer_distance"] is not None]
        succ = len(cds)
        ir = 1.0 - (succ / max(n, 1))
        mean_cd = statistics.mean(cds) * 1e3 if cds else float("nan")
        med_cd = statistics.median(cds) * 1e3 if cds else float("nan")
        exc = sum(1 for c in cds if c < 1e-4)
        good = sum(1 for c in cds if c < 5e-4)
        summary[grp] = {
            "n": n,
            "exec_ok": succ,
            "exec_rate": succ / max(n, 1),
            "ir_pct": ir * 100.0,
            "mean_cd_1e3": mean_cd,
            "median_cd_1e3": med_cd,
            "excellent_lt_1e4": exc / max(n, 1),
            "good_lt_5e4": good / max(n, 1),
        }
        print(
            f"{grp:14s} | {n:3d} | {succ:2d}/{n:2d} ({100*succ/n:4.0f}%) | {mean_cd:14.4f} | {med_cd:13.4f} | {100*exc/n:6.1f}% | {100*good/n:6.1f}% | {100*ir:5.1f}%",
            flush=True,
        )

    # Also compute exact 2,469-dataset weighted score (1000 clean @ 0.0749e-3, 427 us_k1, 638 us_k2, 314 cf_k1, 90 cf_k2)
    w_mean = (
        1000 * 0.0749
        + 427 * summary["underspec_k1"]["mean_cd_1e3"]
        + 638 * summary["underspec_k2"]["mean_cd_1e3"]
        + 314 * summary["conflict_k1"]["mean_cd_1e3"]
        + 90 * summary["conflict_k2"]["mean_cd_1e3"]
    ) / 2469.0
    w_ir = (
        1000 * 0.0
        + 427 * summary["underspec_k1"]["ir_pct"]
        + 638 * summary["underspec_k2"]["ir_pct"]
        + 314 * summary["conflict_k1"]["ir_pct"]
        + 90 * summary["conflict_k2"]["ir_pct"]
    ) / 2469.0
    summary["weighted_2469_table4_equivalent"] = {"mean_cd_1e3": w_mean, "ir_pct": w_ir}
    print(f"  --> Table-4 2,469-equivalent weighted Mean CD = {w_mean:.4f} (x10^-3), IR = {w_ir:.2f}%", flush=True)
    return summary


def phase4_score_closed_loop():
    rows = json.load(open(WORK_JSON))
    regen_rows = [r for r in rows if r.get("pass2_code_extracted")]
    print(f"[Phase 4] Scoring {len(regen_rows)} Pass-2 regenerated candidates & selecting strictly via GT-free L1+L2 Verifier...", flush=True)

    if regen_rows:
        evals2, vers2 = score_and_verify_all(regen_rows, "pass2_code_extracted")
        for r, ev2, ver2 in zip(regen_rows, evals2, vers2):
            r["pass2_evaluation"] = ev2
            r["pass2_verification"] = ver2

    improved_cnt = 0
    chosen_p2_cnt = 0
    for r in rows:
        ev1 = r["pass1_evaluation"]
        ver1 = r["pass1_verification"]
        if "pass2_evaluation" not in r:
            r["final_evaluation"] = ev1
            r["final_verification"] = ver1
            r["chosen_pass"] = 1
            continue

        ev2 = r["pass2_evaluation"]
        ver2 = r["pass2_verification"]

        # STRICTLY GT-FREE SELECTION RULE (uses ONLY execution success + L1/L2 verifier issues, NEVER Chamfer Distance!):
        # 1. Executable beats non-executable
        # 2. Strictly fewer blocking L1+L2 issues wins
        # 3. Equal blocking issues: fewer total warnings wins (or Pass 2 wins if Pass 1 had blocking issues)
        key1 = (0 if ev1["success"] else 1, ver1["n_blocking"], ver1["n_warnings"])
        key2 = (0 if ev2["success"] else 1, ver2["n_blocking"], ver2["n_warnings"])

        if key2 < key1 or (key2 == key1 and ver1["n_blocking"] > 0 and ev2["success"]):
            r["final_evaluation"] = ev2
            r["final_verification"] = ver2
            r["chosen_pass"] = 2
            chosen_p2_cnt += 1
            if ev1["success"] and ev2["success"] and ev2["chamfer_distance"] < ev1["chamfer_distance"]:
                improved_cnt += 1
        else:
            r["final_evaluation"] = ev1
            r["final_verification"] = ver1
            r["chosen_pass"] = 1

    print(f"[Phase 4] GT-free Verifier selected Pass-2 on {chosen_p2_cnt} samples (improved CD on {improved_cnt} already-executable + rescued exec failures).", flush=True)

    # Proxy correlation stats on Pass 1 (Claim C4)
    p1_no_block = [r["pass1_evaluation"]["chamfer_distance"] * 1e3 for r in rows if r["pass1_evaluation"]["success"] and r["pass1_verification"]["n_blocking"] == 0]
    p1_has_block = [r["pass1_evaluation"]["chamfer_distance"] * 1e3 for r in rows if r["pass1_evaluation"]["success"] and r["pass1_verification"]["n_blocking"] > 0]
    print(
        f"[Claim C4 Proxy Signal] Pass-1 L1+L2 0-blocking (n={len(p1_no_block)}): Mean CD={statistics.mean(p1_no_block):.4f}, Med CD={statistics.median(p1_no_block):.4f} | "
        f">=1-blocking (n={len(p1_has_block)}): Mean CD={statistics.mean(p1_has_block):.4f}, Med CD={statistics.median(p1_has_block):.4f}",
        flush=True,
    )

    out_summary = {
        "Pass1_OpenLoop_Untruncated": summarize("Pass-1 Open-Loop (Untruncated E1+E2 Hybrid)", rows, "pass1_evaluation"),
        "Pass2_ClosedLoop_1Round_GTFree": summarize("Closed-Loop (1-Round L1+L2 Verifier-Routed, GT-Free Selection)", rows, "final_evaluation"),
        "claim_c4_proxy_correlation": {
            "pass1_zero_blocking_n": len(p1_no_block),
            "pass1_zero_blocking_mean_cd_1e3": statistics.mean(p1_no_block) if p1_no_block else None,
            "pass1_zero_blocking_median_cd_1e3": statistics.median(p1_no_block) if p1_no_block else None,
            "pass1_has_blocking_n": len(p1_has_block),
            "pass1_has_blocking_mean_cd_1e3": statistics.mean(p1_has_block) if p1_has_block else None,
            "pass1_has_blocking_median_cd_1e3": statistics.median(p1_has_block) if p1_has_block else None,
        },
        "chosen_pass2_count": chosen_p2_cnt,
    }

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f, indent=2)
    sum_file = os.path.join(OUT_ROOT, "closed_loop_comparison_summary.json")
    with open(sum_file, "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\nSaved Closed-Loop summary -> {sum_file}", flush=True)


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "all"
    if p == "p1":
        phase1_fix_e1_and_pass1_codegen()
    elif p == "p2":
        phase2_verify_pass1()
    elif p == "p3":
        phase3_closed_loop_regenerate()
    elif p == "p4":
        phase4_score_closed_loop()
    else:
        subprocess.run([LLAMAFACTORY_PYTHON, os.path.abspath(__file__), "p1"], check=True)
        subprocess.run([CAD_AGENT_PYTHON, os.path.abspath(__file__), "p2"], check=True)
        subprocess.run([LLAMAFACTORY_PYTHON, os.path.abspath(__file__), "p3"], check=True)
        subprocess.run([CAD_AGENT_PYTHON, os.path.abspath(__file__), "p4"], check=True)
