import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import hashlib
import json
import multiprocessing as mp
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
TEST_PATH = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
GT_MESH_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"
OUT_ROOT = "/home/amdin/Pro-CAD/saves/eval_results/full2469"
os.makedirs(OUT_ROOT, exist_ok=True)

SPEC_CACHE = os.path.join(OUT_ROOT, "spec_gen_cache.jsonl")
CODER_CACHE = os.path.join(OUT_ROOT, "coder_gen_cache.jsonl")
OLD_SPEC_CACHE = "/home/amdin/Pro-CAD/saves/eval_results/gen_cache.jsonl"
OLD_CODER_CACHE = "/home/amdin/Pro-CAD/saves/eval_results/coder_gen_cache.jsonl"

WORK_JSON = os.path.join(OUT_ROOT, "full2469_work.json")
SUMMARY_JSON = os.path.join(OUT_ROOT, "full2469_closed_loop_summary.json")

CAD_AGENT_PYTHON = "/home/amdin/miniconda3/envs/cad-agent/bin/python"
LLAMAFACTORY_PYTHON = "/home/amdin/miniconda3/envs/llamafactory/bin/python"


class EvalTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise EvalTimeout("CadQuery execution timed out (25s)")


def extract_code(response: str) -> str:
    code = (response or "").strip()
    if code.startswith("```python"):
        code = code[9:]
    elif code.startswith("```"):
        code = code[3:]
    if code.endswith("```"):
        code = code[:-3]
    return code.strip()


def load_cache(*paths):
    c = {}
    for p in paths:
        if p and os.path.exists(p):
            with open(p, "r") as f:
                for line in f:
                    try:
                        o = json.loads(line)
                        c[o["key"]] = o["out"]
                    except Exception:
                        pass
    return c


def adaptive_batch_generate(llm, messages_list, cache_path, seed_cache_path=None, tag="gen", max_new_tokens=3072):
    import torch

    tok = llm.tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cache = load_cache(seed_cache_path, cache_path)
    results = [None] * len(messages_list)
    pending = []

    for idx, msgs in enumerate(messages_list):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # Include max_new_tokens bucket in key for spec gen so old 1536-truncated outputs don't poison 3072 runs
        key_raw = f"{text}||mnt={max_new_tokens}" if max_new_tokens >= 3072 else text
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        key_legacy = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
        if key in cache:
            results[idx] = cache[key]
        elif key_legacy in cache and cache[key_legacy].strip().endswith("}"):
            results[idx] = cache[key_legacy]
        else:
            est_toks = len(tok.encode(text))
            pending.append((idx, key, text, est_toks))

    print(
        f"[{time.strftime('%H:%M:%S')}] [{tag}] total={len(messages_list)}, cached={len(messages_list)-len(pending)}, to_gen={len(pending)}",
        flush=True,
    )
    if not pending:
        return results

    pending.sort(key=lambda x: x[3])
    t0 = time.time()
    pos = 0
    n_gen = 0

    with open(cache_path, "a") as cf:
        while pos < len(pending):
            t_len = pending[pos][3]
            if t_len < 1100:
                bs = 4
            elif t_len < 1700:
                bs = 3
            elif t_len < 2500:
                bs = 2
            else:
                bs = 1

            chunk = pending[pos : pos + bs]
            if len(chunk) > 1 and chunk[-1][3] >= 2500:
                chunk = pending[pos : pos + 1]
            elif len(chunk) > 2 and chunk[-1][3] >= 1700:
                chunk = pending[pos : pos + 2]
            elif len(chunk) > 3 and chunk[-1][3] >= 1100:
                chunk = pending[pos : pos + 3]

            inputs = tok(
                [c[2] for c in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            )
            padded_len = inputs["input_ids"].shape[1]
            inputs = {k: v.to(llm.model.device) for k, v in inputs.items()}

            try:
                with torch.no_grad():
                    out_ids = llm.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                    )
            except torch.OutOfMemoryError:
                del inputs
                torch.cuda.empty_cache()
                # Retry sequentially one-by-one if a long output hits VRAM cap
                out_list = []
                for c in chunk:
                    inp1 = tok(c[2], return_tensors="pt", truncation=True, max_length=4096)
                    in_l1 = inp1["input_ids"].shape[1]
                    inp1 = {k: v.to(llm.model.device) for k, v in inp1.items()}
                    with torch.no_grad():
                        o1 = llm.model.generate(
                            **inp1,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tok.pad_token_id,
                        )
                    out_list.append(tok.decode(o1[0][in_l1:], skip_special_tokens=True))
                    del inp1, o1
                    torch.cuda.empty_cache()
                for (orig_idx, key, _, _), resp in zip(chunk, out_list):
                    results[orig_idx] = resp
                    cf.write(json.dumps({"key": key, "out": resp}, ensure_ascii=False) + "\n")
                cf.flush()
                pos += len(chunk)
                n_gen += len(chunk)
                continue

            for (orig_idx, key, _, _), seq in zip(chunk, out_ids):
                resp = tok.decode(seq[padded_len:], skip_special_tokens=True)
                results[orig_idx] = resp
                cf.write(json.dumps({"key": key, "out": resp}, ensure_ascii=False) + "\n")
            cf.flush()

            del inputs, out_ids
            if padded_len >= 1800:
                torch.cuda.empty_cache()

            pos += len(chunk)
            n_gen += len(chunk)
            if n_gen % 24 < len(chunk) or pos == len(pending):
                dt = max(time.time() - t0, 0.1)
                rate = n_gen / dt
                eta_min = (len(pending) - pos) / max(rate, 1e-4) / 60.0
                print(
                    f"[{time.strftime('%H:%M:%S')}] [{tag}] {pos}/{len(pending)} "
                    f"({100*pos/len(pending):.1f}%, {rate:.2f} samples/s, bs={len(chunk)}, in_tok={padded_len}, ETA {eta_min:.1f}m)",
                    flush=True,
                )
    return results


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


def phase1_spec_manager_all():
    """Run Spec Manager E1 + E2 + deterministic merge on ALL 1,469 misleading samples."""
    import torch
    from src.inference import LLM
    from src.spec_manager import SpecManager, empty_spec, merge_specs, render_for_coder, unresolved_fields

    all_samples = json.load(open(TEST_PATH))["samples"]
    misleading = [s for s in all_samples if s.get("k", 0) > 0 and s.get("config_name") is not None]
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 1: Spec Manager E1+E2 on ALL {len(misleading)} misleading test samples ===", flush=True)

    sm_llm = LLM(model_name=SPEC_MODEL_PATH, load_in_4bit=True)
    sm = SpecManager(llm=sm_llm)

    e1_msgs = [sm.extract_messages(s["misleading_description"]) for s in misleading]
    e1_outs = adaptive_batch_generate(
        sm_llm, e1_msgs, SPEC_CACHE, OLD_SPEC_CACHE, tag="full-E1", max_new_tokens=3072
    )
    e1_specs = []
    e1_ok = 0
    for out in e1_outs:
        sp = sm.parse_spec(out)
        if sp is not None:
            e1_ok += 1
            e1_specs.append(sp)
        else:
            e1_specs.append(empty_spec())
    print(f"[{time.strftime('%H:%M:%S')}] Full E1 parseability: {e1_ok}/{len(misleading)} ({100*e1_ok/len(misleading):.2f}%)", flush=True)

    e2_msgs = []
    for s, sp1 in zip(misleading, e1_specs):
        qs = s.get("questions_to_ask") or ""
        ans = s.get("answer_to_questions") or ""
        if isinstance(ans, list):
            ans = "\n".join(str(a) for a in ans)
        q_txt = qs.strip() if isinstance(qs, str) else "\n".join(f"Q{n+1}: {q}" for n, q in enumerate(qs))
        qa_txt = f"{q_txt}\nA: {ans}".strip()
        e2_msgs.append(sm.update_messages(sp1, qa_txt))

    e2_outs = adaptive_batch_generate(
        sm_llm, e2_msgs, SPEC_CACHE, OLD_SPEC_CACHE, tag="full-E2", max_new_tokens=3072
    )
    rows = []
    e2_ok = 0
    for s, sp1, out in zip(misleading, e1_specs, e2_outs):
        upd = sm.parse_spec(out)
        if upd is not None:
            e2_ok += 1
            final_sp = merge_specs(sp1, upd)
        else:
            final_sp = sp1

        ans = s.get("answer_to_questions") or ""
        if isinstance(ans, list):
            ans = "\n".join(str(a) for a in ans)
        row = {
            "uid": s["uid"],
            "k": s.get("k"),
            "config_name": s.get("config_name"),
            "skipped": False,
            "original_prompt": s.get("original_prompt"),
            "misleading_prompt": s.get("misleading_description"),
            "step1_analysis": {
                "is_misleading": True,
                "questions": s.get("questions_to_ask") or "",
            },
            "step2_answers": ans,
            "ground_truth_questions": s.get("questions_to_ask") or "",
            "ground_truth_answers": ans,
            "original_cd_from_json": s.get("original_cd"),
            "misleading_cd_from_json": s.get("misleading_cd"),
            "evaluation_misleading": {
                "success": bool(s.get("misleading_success", False)),
                "chamfer_distance": s.get("misleading_cd"),
            },
            "step3_spec": final_sp,
            "spec_resolutions": final_sp.get("resolutions", []),
            "spec_unresolved_remaining": unresolved_fields(final_sp),
            "_standardized_prompt_pure_spec": render_for_coder(final_sp, with_provenance=True),
        }
        row["_standardized_prompt"] = build_hybrid_prompt(row)
        rows.append(row)

    print(f"[{time.strftime('%H:%M:%S')}] Full E2 parseability: {e2_ok}/{len(misleading)} ({100*e2_ok/len(misleading):.2f}%)", flush=True)
    sm_llm.unload()
    gc.collect()
    torch.cuda.empty_cache()

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Saved {len(rows)} Phase-1 rows -> {WORK_JSON}", flush=True)

    # Also run probe_spec_fidelity.py on all 1,469 samples (pure spec vs unclarified)
    for tag, field in [("full1469_unclarified", "misleading_prompt"), ("full1469_pure_spec", "_standardized_prompt_pure_spec")]:
        pdir = os.path.join(OUT_ROOT, tag)
        os.makedirs(pdir, exist_ok=True)
        prows = [dict(r, _standardized_prompt=r[field]) for r in rows]
        with open(os.path.join(pdir, "clarification_batch_0001.json"), "w") as f:
            json.dump({"batch_number": 1, "count": len(prows), "results": prows}, f)
        print(f"\n--- probe_spec_fidelity.py ({tag}) ---", flush=True)
        subprocess.run([sys.executable, "/home/amdin/Pro-CAD/probe_spec_fidelity.py", "--results_dir", pdir], check=False)


def phase2_pass1_codegen():
    """Run Pass-1 ProCAD-coder on all 1,469 misleading samples."""
    import torch
    from src.inference import LLM
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    rows = json.load(open(WORK_JSON))
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 2: Pass-1 ProCAD-coder on {len(rows)} samples ===", flush=True)

    coder = LLM(model_name=CODER_PATH, load_in_4bit=True)
    msgs_list = [
        [
            {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=r["_standardized_prompt"])},
        ]
        for r in rows
    ]
    raw_codes = adaptive_batch_generate(
        coder, msgs_list, CODER_CACHE, OLD_CODER_CACHE, tag="full-Pass1-Coder", max_new_tokens=1536
    )
    for r, raw in zip(rows, raw_codes):
        r["pass1_code"] = raw
        r["pass1_code_extracted"] = extract_code(raw)

    coder.unload()
    gc.collect()
    torch.cuda.empty_cache()

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Saved Pass-1 codes -> {WORK_JSON}", flush=True)


def _score_one_worker(item):
    idx, uid, code, spec = item
    signal.signal(signal.SIGALRM, _alarm_handler)

    from src.mesh_utils import cadquery_to_mesh, load_mesh_from_stl, normalize_mesh, mesh_to_pointcloud
    from src.evaluation import chamfer_distance
    from src.spec_verifier import verify_code_against_spec, build_reclarify_request
    from src.spec_verifier_l2 import measure_b_rep, verify_b_rep_against_spec
    from src.spec_loop import route, build_regeneration_diagnostic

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
            l2 = {"passed": False, "issues": [{"code": "L2_ERROR", "severity": "blocking", "detail": str(e)}]}
        finally:
            signal.alarm(0)
    else:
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
    combined["route"] = route(combined)
    combined["regeneration_diagnostic"] = build_regeneration_diagnostic(combined, code)
    return idx, ev, combined


def _make_failed_result(idx, code, spec, err_msg):
    from src.spec_verifier import verify_code_against_spec, build_reclarify_request
    from src.spec_loop import route, build_regeneration_diagnostic
    ev = {"success": False, "chamfer_distance": None, "error": err_msg}
    l1 = verify_code_against_spec(spec, code)
    l2 = {
        "passed": False,
        "issues": [{
            "code": "CODE_EXECUTION_FAILED",
            "severity": "blocking",
            "detail": f"CadQuery execution failed with error: {err_msg[:300]}",
        }],
    }
    combined_issues = l1["issues"] + l2["issues"]
    n_blocking = sum(1 for iss in combined_issues if iss.get("severity") == "blocking")
    combined = {
        "passed": n_blocking == 0,
        "n_blocking": n_blocking,
        "n_warnings": len(combined_issues) - n_blocking,
        "issues": combined_issues,
        "assumed_to_reclarify": l1.get("assumed_to_reclarify", []),
        "reclarify_request": build_reclarify_request(l1),
    }
    combined["route"] = route(combined)
    combined["regeneration_diagnostic"] = build_regeneration_diagnostic(combined, code)
    return idx, ev, combined


def _slot_worker_loop(in_q, out_q):
    while True:
        item = in_q.get()
        if item is None:
            break
        res = _score_one_worker(item)
        out_q.put(res)


def parallel_score(rows, code_field, tag="score", n_workers=6, hard_timeout=35.0):
    import queue as pyqueue
    items = [(i, r["uid"], r.get(code_field) or "", r.get("step3_spec") or {}) for i, r in enumerate(rows)]
    evals = [None] * len(rows)
    vers = [None] * len(rows)
    t0 = time.time()

    def spawn_slot():
        in_q = mp.Queue()
        out_q = mp.Queue()
        p = mp.Process(target=_slot_worker_loop, args=(in_q, out_q), daemon=True)
        p.start()
        return {"p": p, "in_q": in_q, "out_q": out_q, "item": None, "t_start": 0.0}

    slots = [spawn_slot() for _ in range(n_workers)]
    next_i = 0
    done_cnt = 0
    n_killed = 0
    total = len(items)

    try:
        while done_cnt < total:
            # Fill idle slots
            for s in slots:
                if s["item"] is None and next_i < total:
                    s["item"] = items[next_i]
                    s["t_start"] = time.time()
                    s["in_q"].put(s["item"])
                    next_i += 1

            progressed = False
            for k_idx, s in enumerate(slots):
                if s["item"] is None:
                    continue
                try:
                    idx, ev, ver = s["out_q"].get_nowait()
                    evals[idx] = ev
                    vers[idx] = ver
                    s["item"] = None
                    done_cnt += 1
                    progressed = True
                    if done_cnt % 200 == 0 or done_cnt == total:
                        print(f"[{time.strftime('%H:%M:%S')}] [{tag}] {done_cnt}/{total} scored ({time.time()-t0:.1f}s, timeouts/crashes={n_killed})", flush=True)
                    continue
                except pyqueue.Empty:
                    pass

                elapsed = time.time() - s["t_start"]
                if not s["p"].is_alive() or elapsed > hard_timeout:
                    idx, uid, code, spec = s["item"]
                    reason = f"Hard process timeout (>{hard_timeout:.0f}s)" if s["p"].is_alive() else f"Worker crashed (exitcode={s['p'].exitcode})"
                    if s["p"].is_alive():
                        s["p"].kill()
                    s["p"].join(timeout=2)
                    n_killed += 1
                    print(f"[{time.strftime('%H:%M:%S')}] [{tag}] WARN idx={idx} uid={uid}: {reason}", flush=True)
                    _, ev, ver = _make_failed_result(idx, code, spec, reason)
                    evals[idx] = ev
                    vers[idx] = ver
                    done_cnt += 1
                    slots[k_idx] = spawn_slot()
                    progressed = True
                    if done_cnt % 200 == 0 or done_cnt == total:
                        print(f"[{time.strftime('%H:%M:%S')}] [{tag}] {done_cnt}/{total} scored ({time.time()-t0:.1f}s, timeouts/crashes={n_killed})", flush=True)

            if not progressed:
                time.sleep(0.05)
    finally:
        for s in slots:
            if s["p"].is_alive():
                try:
                    s["in_q"].put(None)
                    s["p"].join(timeout=2)
                except Exception:
                    pass
                if s["p"].is_alive():
                    s["p"].kill()
                    s["p"].join(timeout=1)

    return evals, vers


def phase3_verify_pass1():
    rows = json.load(open(WORK_JSON))
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 3: Parallel 6-core CadQuery + L1/L2 Scoring on {len(rows)} Pass-1 samples ===", flush=True)
    evals, vers = parallel_score(rows, "pass1_code_extracted", tag="Pass1-Score")
    routes = Counter()
    for r, ev, ver in zip(rows, evals, vers):
        r["pass1_evaluation"] = ev
        r["pass1_verification"] = ver
        routes[ver["route"]] += 1
    print(f"[{time.strftime('%H:%M:%S')}] Pass-1 routes: {dict(routes)}", flush=True)
    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)


def phase4_closed_loop_codegen():
    """Run Round-1 Closed-Loop ProCAD-coder on all verifier-flagged samples (route != accept)."""
    import torch
    from src.inference import LLM
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    rows = json.load(open(WORK_JSON))
    todo = [i for i, r in enumerate(rows) if r["pass1_verification"]["route"] != "accept"]
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 4: Closed-Loop Round-1 ProCAD-coder on {len(todo)}/{len(rows)} flagged samples ===", flush=True)

    if todo:
        coder = LLM(model_name=CODER_PATH, load_in_4bit=True)
        msgs_list = []
        for idx in todo:
            r = rows[idx]
            ver = r["pass1_verification"]
            diag = ver.get("regeneration_diagnostic") or ver.get("reclarify_request") or "Ensure all confirmed specification dimensions and workplanes are implemented accurately."
            desc = build_hybrid_prompt(r, diagnostic=diag, prev_code=r.get("pass1_code_extracted") or "")
            msgs_list.append([
                {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=desc)},
            ])

        raw_codes = adaptive_batch_generate(
            coder, msgs_list, CODER_CACHE, OLD_CODER_CACHE, tag="full-Pass2-LoopCoder", max_new_tokens=1536
        )
        for idx, raw in zip(todo, raw_codes):
            rows[idx]["pass2_code"] = raw
            rows[idx]["pass2_code_extracted"] = extract_code(raw)

        coder.unload()
        gc.collect()
        torch.cuda.empty_cache()

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)


def summarize_block(name, misleading_rows, clean_samples, eval_key):
    by_cfg = defaultdict(list)
    for r in misleading_rows:
        by_cfg["MISLEADING_ALL"].append(r[eval_key])
        by_cfg[r["config_name"]].append(r[eval_key])
        by_cfg["FULL_2469"].append(r[eval_key])

    for cs in clean_samples:
        clean_ev = {"success": True, "chamfer_distance": cs.get("original_cd")}
        by_cfg["clean_k0"].append(clean_ev)
        by_cfg["FULL_2469"].append(clean_ev)

    summary = {}
    print(f"\n================ {name} ================", flush=True)
    print(f"{'Group':15s} | {'N':4s} | {'ExecOK':13s} | {'Mean CD (1e-3)':14s} | {'Med CD (1e-3)':13s} | {'<0.1e-3':7s} | {'<0.5e-3':7s} | {'IR %':6s}", flush=True)
    for grp in ["FULL_2469", "MISLEADING_ALL", "clean_k0", "conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        sub = by_cfg[grp]
        n = len(sub)
        cds = [e["chamfer_distance"] for e in sub if e.get("success") and e.get("chamfer_distance") is not None]
        succ = len(cds)
        ir = (1.0 - succ / max(n, 1)) * 100.0
        mean_cd = statistics.mean(cds) * 1e3 if cds else float("nan")
        med_cd = statistics.median(cds) * 1e3 if cds else float("nan")
        exc = sum(1 for c in cds if c < 1e-4) / max(n, 1) * 100.0
        good = sum(1 for c in cds if c < 5e-4) / max(n, 1) * 100.0
        summary[grp] = {
            "n": n,
            "exec_ok": succ,
            "exec_rate": succ / max(n, 1),
            "ir_pct": ir,
            "mean_cd_1e3": mean_cd,
            "median_cd_1e3": med_cd,
            "excellent_lt_1e4_pct": exc,
            "good_lt_5e4_pct": good,
        }
        print(
            f"{grp:15s} | {n:4d} | {succ:4d}/{n:4d} ({100*succ/n:4.1f}%) | {mean_cd:14.4f} | {med_cd:13.4f} | {exc:6.1f}% | {good:6.1f}% | {ir:5.2f}%",
            flush=True,
        )
    return summary


def phase5_score_closed_loop_and_report():
    all_samples = json.load(open(TEST_PATH))["samples"]
    clean_samples = [s for s in all_samples if s.get("k") == 0 or s.get("config_name") is None]
    rows = json.load(open(WORK_JSON))

    regen_indices = [i for i, r in enumerate(rows) if r.get("pass2_code_extracted")]
    regen_rows = [rows[i] for i in regen_indices]
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 5: Parallel Scoring {len(regen_rows)} Pass-2 Candidates & GT-Free Selection ===", flush=True)

    if regen_rows:
        evals2, vers2 = parallel_score(regen_rows, "pass2_code_extracted", tag="Pass2-Score")
        for idx, ev2, ver2 in zip(regen_indices, evals2, vers2):
            rows[idx]["pass2_evaluation"] = ev2
            rows[idx]["pass2_verification"] = ver2

    chosen_p2 = 0
    improved_cd = 0
    rescued_exec = 0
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
        # Strictly GT-free selection
        key1 = (0 if ev1["success"] else 1, ver1["n_blocking"], ver1["n_warnings"])
        key2 = (0 if ev2["success"] else 1, ver2["n_blocking"], ver2["n_warnings"])
        if key2 < key1 or (key2 == key1 and ver1["n_blocking"] > 0 and ev2["success"]):
            r["final_evaluation"] = ev2
            r["final_verification"] = ver2
            r["chosen_pass"] = 2
            chosen_p2 += 1
            if not ev1["success"] and ev2["success"]:
                rescued_exec += 1
            elif ev1["success"] and ev2["success"] and ev2["chamfer_distance"] < ev1["chamfer_distance"]:
                improved_cd += 1
        else:
            r["final_evaluation"] = ev1
            r["final_verification"] = ver1
            r["chosen_pass"] = 1

    # Also build E0 & Clean Oracle views on exact same 1,469 misleading rows
    for r in rows:
        r["e0_evaluation"] = {
            "success": bool((r.get("evaluation_misleading") or {}).get("success")),
            "chamfer_distance": r.get("misleading_cd_from_json"),
        }
        r["oracle_evaluation"] = {
            "success": True,
            "chamfer_distance": r.get("original_cd_from_json"),
        }

    p1_no_block = [r["pass1_evaluation"]["chamfer_distance"] * 1e3 for r in rows if r["pass1_evaluation"]["success"] and r["pass1_verification"]["n_blocking"] == 0]
    p1_has_block = [r["pass1_evaluation"]["chamfer_distance"] * 1e3 for r in rows if r["pass1_evaluation"]["success"] and r["pass1_verification"]["n_blocking"] > 0]
    print(
        f"\n[Claim C4 Full 1,469 Proxy Signal] 0-blocking (n={len(p1_no_block)}): Mean CD={statistics.mean(p1_no_block):.4f}, Med CD={statistics.median(p1_no_block):.4f} | "
        f">=1-blocking (n={len(p1_has_block)}): Mean CD={statistics.mean(p1_has_block):.4f}, Med CD={statistics.median(p1_has_block):.4f}",
        flush=True,
    )
    print(f"[Closed-Loop Interventions] flagged={len(regen_rows)}/{len(rows)}, chosen_pass2={chosen_p2}, improved_cd={improved_cd}, rescued_exec={rescued_exec}", flush=True)

    summary = {
        "E0_Unclarified_Baseline": summarize_block("E0 Unclarified Baseline (Full 2,469)", rows, clean_samples, "e0_evaluation"),
        "Pass1_OpenLoop_Hybrid": summarize_block("Pass-1 Open-Loop Spec Manager Hybrid (Full 2,469)", rows, clean_samples, "pass1_evaluation"),
        "Pass2_ClosedLoop_1Round_GTFree": summarize_block("Pass-2 Closed-Loop 1-Round L1+L2 GT-Free (Full 2,469)", rows, clean_samples, "final_evaluation"),
        "Clean_Original_UpperBound": summarize_block("Clean Original Upper Bound (Full 2,469)", rows, clean_samples, "oracle_evaluation"),
        "claim_c4_proxy_correlation": {
            "pass1_zero_blocking_n": len(p1_no_block),
            "pass1_zero_blocking_mean_cd_1e3": statistics.mean(p1_no_block) if p1_no_block else None,
            "pass1_zero_blocking_median_cd_1e3": statistics.median(p1_no_block) if p1_no_block else None,
            "pass1_has_blocking_n": len(p1_has_block),
            "pass1_has_blocking_mean_cd_1e3": statistics.mean(p1_has_block) if p1_has_block else None,
            "pass1_has_blocking_median_cd_1e3": statistics.median(p1_has_block) if p1_has_block else None,
        },
        "closed_loop_stats": {
            "flagged_count": len(regen_rows),
            "chosen_pass2_count": chosen_p2,
            "improved_cd_count": improved_cd,
            "rescued_exec_count": rescued_exec,
        },
    }

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[{time.strftime('%H:%M:%S')}] FULL 2,469 EVALUATION COMPLETE -> {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "all"
    if p == "p1":
        phase1_spec_manager_all()
    elif p == "p2":
        phase2_pass1_codegen()
    elif p == "p3":
        phase3_verify_pass1()
    elif p == "p4":
        phase4_closed_loop_codegen()
    elif p == "p5":
        phase5_score_closed_loop_and_report()
    elif p == "resume":
        subprocess.run([CAD_AGENT_PYTHON, os.path.abspath(__file__), "p3"], check=True)
        subprocess.run([LLAMAFACTORY_PYTHON, os.path.abspath(__file__), "p4"], check=True)
        subprocess.run([CAD_AGENT_PYTHON, os.path.abspath(__file__), "p5"], check=True)
    else:
        subprocess.run([LLAMAFACTORY_PYTHON, os.path.abspath(__file__), "p1"], check=True)
        subprocess.run([LLAMAFACTORY_PYTHON, os.path.abspath(__file__), "p2"], check=True)
        subprocess.run([CAD_AGENT_PYTHON, os.path.abspath(__file__), "p3"], check=True)
        subprocess.run([LLAMAFACTORY_PYTHON, os.path.abspath(__file__), "p4"], check=True)
        subprocess.run([CAD_AGENT_PYTHON, os.path.abspath(__file__), "p5"], check=True)
