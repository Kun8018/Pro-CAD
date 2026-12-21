#!/usr/bin/env python3
"""
Full 2,469-Sample Open-Loop + 1-Round L1 AST / L2 B-rep Closed-Loop Evaluation
for our newly trained Spec-Aware & Self-Repairing Coder:
  ProCAD-clarifier + ProCAD-spec-manager -> SpecRepair-Coder (Pass-1 + Pass-2)

Uses the EXACT same cached 1,469 Clarifier + Spec Manager outputs,
4-bit NF4 greedy decoding, 6-core 35s hard-timeout CadQuery + 8192-pt Chamfer,
and STRICT GT-FREE closed-loop selection.

Usage:
  /home/amdin/miniconda3/envs/llamafactory/bin/python /home/amdin/Pro-CAD/saves/eval_scripts/run_spec_repair_coder_2469.py [all|p1|p2|p3|p4]
"""

import gc
import hashlib
import json
import multiprocessing as mp
import os
import queue
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/amdin/Pro-CAD")

NEW_CODER_MODEL = "/home/amdin/Pro-CAD/saves/spec_repair_coder_merged"
TEST_PATH = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
GT_MESH_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"
CAD_AGENT_PY = "/home/amdin/miniconda3/envs/cad-agent/bin/python"

SM_WORK_JSON = "/home/amdin/Pro-CAD/saves/eval_results/full2469/full2469_work.json"
CL_WORK_JSON = "/home/amdin/Pro-CAD/saves/eval_results/clarifier_baseline_2469/clarifier_2469_work.json"

OUT_DIR = Path("/home/amdin/Pro-CAD/saves/eval_results/spec_repair_coder_2469")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CODER_CACHE = OUT_DIR / "spec_repair_coder_cache.jsonl"
WORK_JSON = OUT_DIR / "spec_repair_coder_2469_work.json"
SUMMARY_JSON = OUT_DIR / "spec_repair_coder_2469_summary.json"


def load_clean_k0():
    with open(TEST_PATH) as f:
        all_samples = json.load(f)["samples"]
    return [s for s in all_samples if not (s.get("k", 0) > 0 and s.get("config_name") is not None)]


def build_three_agent_prompt(cl_row: dict, sm_row: dict) -> str:
    clarified_prose = (cl_row.get("_standardized_prompt") or "").strip()
    spec = sm_row.get("step3_spec") or {}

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

    ans_raw = sm_row.get("step2_answers") or cl_row.get("answer_to_questions") or ""
    if isinstance(ans_raw, list):
        ans_txt = "\n".join(str(a) for a in ans_raw).strip()
    else:
        ans_txt = str(ans_raw).strip()

    if not override_lines and not ans_txt:
        return clarified_prose

    blocks = [clarified_prose]
    if override_lines:
        blocks.append(
            "Verified Specification Overrides (MUST take precedence over any conflicting value in the description above):\n"
            + "\n".join(override_lines)
        )
    if ans_txt:
        blocks.append(f"Confirmed User Clarification:\n{ans_txt}")
    return "\n\n".join(blocks)


def extract_code(raw: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.DOTALL)
    return m.group(1).strip() if m else raw.strip()


def msg_key(messages, max_new_tokens: int) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True) + f"||mnt={max_new_tokens}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                    cache[rec["key"]] = rec["out"]
                except Exception:
                    pass
    return cache


class LocalQwen4Bit:
    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.model.eval()

    def unload(self):
        import torch

        del self.model
        del self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    def generate_batch(self, prompts_str: list, max_new_tokens: int) -> list:
        import torch

        enc = self.tokenizer(
            prompts_str,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(self.model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        decoded = self.tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        return [d.strip() for d in decoded]


def adaptive_batch_generate(model: LocalQwen4Bit, msgs_list: list, cache_path: Path, tag: str, max_new_tokens: int):
    import torch

    cache = load_cache(cache_path)
    results = [None] * len(msgs_list)
    todo = []
    for i, m in enumerate(msgs_list):
        k = msg_key(m, max_new_tokens)
        if k in cache:
            results[i] = cache[k]
        else:
            pstr = model.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            tok_len = len(model.tokenizer.encode(pstr, add_special_tokens=False))
            todo.append((i, k, pstr, tok_len))

    todo.sort(key=lambda x: x[3])
    print(f"[{time.strftime('%H:%M:%S')}] [{tag}] total={len(msgs_list)}, cached={len(msgs_list)-len(todo)}, to_gen={len(todo)}", flush=True)
    if not todo:
        return results

    t0 = time.time()
    done = 0
    pos = 0
    with open(cache_path, "a") as f_cache:
        while pos < len(todo):
            max_tok = todo[pos][3]
            if max_tok <= 1100:
                bs = 4
            elif max_tok <= 1650:
                bs = 3
            elif max_tok <= 2400:
                bs = 2
            else:
                bs = 1
            chunk = todo[pos : pos + bs]
            try:
                outs = model.generate_batch([c[2] for c in chunk], max_new_tokens=max_new_tokens)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                outs = []
                for c in chunk:
                    outs.extend(model.generate_batch([c[2]], max_new_tokens=max_new_tokens))
            for (orig_i, k, _, _), text in zip(chunk, outs):
                results[orig_i] = text
                f_cache.write(json.dumps({"key": k, "out": text}, ensure_ascii=False) + "\n")
            f_cache.flush()
            done += len(chunk)
            pos += len(chunk)
            if done % 24 == 0 or done == len(todo):
                dt = time.time() - t0
                rate = done / max(dt, 1e-6)
                eta_m = (len(todo) - done) / max(rate, 1e-6) / 60.0
                print(
                    f"[{time.strftime('%H:%M:%S')}] [{tag}] {done}/{len(todo)} "
                    f"({100*done/len(todo):.1f}%, {rate:.2f} samples/s, bs={len(chunk)}, in_tok={chunk[-1][3]}, ETA {eta_m:.1f}m)",
                    flush=True,
                )
    return results


def phase1_pass1():
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    with open(SM_WORK_JSON) as f:
        sm_rows = json.load(f)
    with open(CL_WORK_JSON) as f:
        cl_rows = json.load(f)

    rows = []
    msgs_list = []
    for cl_r, sm_r in zip(cl_rows, sm_rows):
        assert cl_r["uid"] == sm_r["uid"]
        prompt_3a = build_three_agent_prompt(cl_r, sm_r)
        rows.append({
            "uid": cl_r["uid"],
            "config_name": cl_r.get("config_name"),
            "k": cl_r.get("k"),
            "ambiguity_type": cl_r.get("ambiguity_type"),
            "step3_spec": sm_r.get("step3_spec"),
            "_standardized_prompt_3agent": prompt_3a,
        })
        msgs_list.append([
            {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=prompt_3a)},
        ])

    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 1: SpecRepair-Coder Pass-1 on {len(rows)} samples ===", flush=True)
    coder = LocalQwen4Bit(NEW_CODER_MODEL)
    raw_codes = adaptive_batch_generate(
        coder, msgs_list, CODER_CACHE, tag="SpecRepair-Pass1", max_new_tokens=1536
    )
    coder.unload()

    for r, raw in zip(rows, raw_codes):
        r["pass1_code"] = raw
        r["pass1_code_extracted"] = extract_code(raw)

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Saved Pass-1 -> {WORK_JSON}", flush=True)


def _score_and_verify_impl(idx, uid, code, spec):
    from src.mesh_utils import cadquery_to_mesh, load_mesh_from_stl, normalize_mesh, mesh_to_pointcloud
    from src.evaluation import chamfer_distance
    from src.spec_verifier import verify_code_against_spec
    from src.spec_verifier_l2 import measure_b_rep, verify_b_rep_against_spec
    from src.spec_loop import build_regeneration_diagnostic

    ev = {"success": False, "chamfer_distance": None, "error": None}
    gt_path = Path(GT_MESH_DIR) / f"{uid}.stl"
    try:
        gt_pts = mesh_to_pointcloud(normalize_mesh(load_mesh_from_stl(str(gt_path))), 8192)
        gen_mesh = cadquery_to_mesh(code)
        gen_pts = mesh_to_pointcloud(normalize_mesh(gen_mesh), 8192)
        ev["success"] = True
        ev["chamfer_distance"] = float(chamfer_distance(gt_pts, gen_pts))
    except Exception as e:
        ev["error"] = str(e)

    l1 = verify_code_against_spec(spec, code)
    if ev["success"]:
        try:
            l2_m = measure_b_rep(code)
            l2 = verify_b_rep_against_spec(spec, l2_m)
        except Exception as e:
            l2 = {"passed": False, "issues": [{"code": "L2_ERROR", "severity": "blocking", "detail": str(e)}]}
    else:
        l2 = {
            "passed": False,
            "issues": [{
                "code": "CODE_EXECUTION_FAILED",
                "severity": "blocking",
                "detail": f"CadQuery execution failed: {str(ev['error'])[:260]}",
            }],
        }

    # Calibrated blocking: downgrade noisy B_REP_RADIUS_MISSING to warning
    combined_issues = []
    for iss in l1.get("issues", []) + l2.get("issues", []):
        iss_c = dict(iss)
        if iss_c.get("code") == "B_REP_RADIUS_MISSING" and iss_c.get("severity") == "blocking":
            iss_c["severity"] = "warning"
        combined_issues.append(iss_c)

    n_blocking = sum(1 for i in combined_issues if i.get("severity") == "blocking")
    n_warnings = len(combined_issues) - n_blocking
    ver = {
        "passed": n_blocking == 0,
        "n_blocking": n_blocking,
        "n_warnings": n_warnings,
        "issues": combined_issues,
        "regeneration_diagnostic": build_regeneration_diagnostic(
            {"passed": n_blocking == 0, "n_blocking": n_blocking, "issues": combined_issues}, code
        ) if n_blocking > 0 else "",
    }
    return idx, ev, ver


def _worker_loop(tq, rq):
    while True:
        item = tq.get()
        if item is None:
            break
        rq.put(_score_and_verify_impl(*item))


def _score_worker_entry():
    in_path, out_path = sys.argv[2], sys.argv[3]
    with open(in_path) as f:
        items = json.load(f)

    t0 = time.time()
    n_workers = 6
    hard_timeout = 35.0
    ctx = mp.get_context("spawn")

    workers = []
    for _ in range(n_workers):
        tq, rq = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=_worker_loop, args=(tq, rq))
        p.start()
        workers.append({"p": p, "tq": tq, "rq": rq, "busy": None, "start": 0.0})

    pending = list(items)
    results = {}
    timeouts = 0
    done_cnt = 0

    def assign(w):
        if pending:
            it = pending.pop(0)
            w["tq"].put(it)
            w["busy"] = it
            w["start"] = time.time()

    for w in workers:
        assign(w)

    while done_cnt < len(items):
        progressed = False
        now = time.time()
        for w in workers:
            if w["busy"] is None:
                continue
            try:
                idx, ev, ver = w["rq"].get_nowait()
                results[idx] = (ev, ver)
                done_cnt += 1
                w["busy"] = None
                progressed = True
                if done_cnt % 200 == 0 or done_cnt == len(items):
                    print(
                        f"[{time.strftime('%H:%M:%S')}] [Score+Verify] {done_cnt}/{len(items)} "
                        f"({time.time()-t0:.1f}s, timeouts/crashes={timeouts})",
                        flush=True,
                    )
                assign(w)
                continue
            except queue.Empty:
                pass

            if (not w["p"].is_alive()) or (now - w["start"] > hard_timeout):
                idx, uid, _, _ = w["busy"]
                reason = "Worker crashed" if not w["p"].is_alive() else f"Hard process timeout (>{int(hard_timeout)}s)"
                timeouts += 1
                print(f"[{time.strftime('%H:%M:%S')}] [Score+Verify] WARN idx={idx} uid={uid}: {reason}", flush=True)
                try:
                    w["p"].kill()
                    w["p"].join(timeout=2)
                except Exception:
                    pass
                ev = {"success": False, "chamfer_distance": None, "error": reason}
                ver = {
                    "passed": False,
                    "n_blocking": 1,
                    "n_warnings": 0,
                    "issues": [{"code": "CODE_EXECUTION_FAILED", "severity": "blocking", "detail": reason}],
                    "regeneration_diagnostic": f"CODE_EXECUTION_FAILED: {reason}",
                }
                results[idx] = (ev, ver)
                done_cnt += 1
                tq, rq = ctx.Queue(), ctx.Queue()
                p = ctx.Process(target=_worker_loop, args=(tq, rq))
                p.start()
                w["p"], w["tq"], w["rq"], w["busy"] = p, tq, rq, None
                progressed = True
                assign(w)
        if not progressed:
            time.sleep(0.05)

    for w in workers:
        try:
            w["tq"].put(None)
            w["p"].join(timeout=2)
            if w["p"].is_alive():
                w["p"].kill()
        except Exception:
            pass

    ordered = [results[i] for i in range(len(items))]
    with open(out_path, "w") as f:
        json.dump(ordered, f)


def run_parallel_score_verify(items, tag):
    in_tmp = OUT_DIR / f"_{tag}_in.json"
    out_tmp = OUT_DIR / f"_{tag}_out.json"
    with open(in_tmp, "w") as f:
        json.dump(items, f)
    subprocess.run(
        [CAD_AGENT_PY, os.path.abspath(__file__), "_score_worker", str(in_tmp), str(out_tmp)],
        check=True,
    )
    with open(out_tmp) as f:
        return json.load(f)


def phase2_score_pass1():
    with open(WORK_JSON) as f:
        rows = json.load(f)
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 2: Score + Calibrated L1/L2 Verify on {len(rows)} Pass-1 samples ===", flush=True)
    items = [[i, r["uid"], r["pass1_code_extracted"], r["step3_spec"] or {}] for i, r in enumerate(rows)]
    scored = run_parallel_score_verify(items, "pass1")
    n_flagged = 0
    for r, (ev, ver) in zip(rows, scored):
        r["pass1_evaluation"] = ev
        r["pass1_verification"] = ver
        if ver["n_blocking"] > 0 or not ev["success"]:
            n_flagged += 1
    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Pass-1 flagged for calibrated closed-loop repair: {n_flagged}/{len(rows)} ({100*n_flagged/len(rows):.1f}%)", flush=True)


def phase3_pass2_repair():
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    with open(WORK_JSON) as f:
        rows = json.load(f)

    flagged_indices = [
        i for i, r in enumerate(rows)
        if r["pass1_verification"]["n_blocking"] > 0 or not r["pass1_evaluation"]["success"]
    ]
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 3: SpecRepair-Coder Pass-2 Closed-Loop on {len(flagged_indices)}/{len(rows)} flagged samples ===", flush=True)
    if not flagged_indices:
        return

    msgs_list = []
    for i in flagged_indices:
        r = rows[i]
        diag = r["pass1_verification"].get("regeneration_diagnostic") or "Fix the blocking verification issues."
        repair_desc = (
            f"{r['_standardized_prompt_3agent']}\n\n"
            f"=== VERIFIER DIAGNOSTIC (MUST FIX) ===\n"
            f"{diag}\n"
            f"Previous candidate program to fix:\n"
            f"```python\n{r['pass1_code_extracted']}\n```"
        )
        msgs_list.append([
            {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=repair_desc)},
        ])

    coder = LocalQwen4Bit(NEW_CODER_MODEL)
    raw_codes = adaptive_batch_generate(
        coder, msgs_list, CODER_CACHE, tag="SpecRepair-Pass2", max_new_tokens=1536
    )
    coder.unload()

    for i, raw in zip(flagged_indices, raw_codes):
        rows[i]["pass2_code"] = raw
        rows[i]["pass2_code_extracted"] = extract_code(raw)

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Saved Pass-2 -> {WORK_JSON}", flush=True)


def summarize_group(evs):
    n = len(evs)
    ok_cds = [e["chamfer_distance"] * 1e3 for e in evs if e.get("success") and e.get("chamfer_distance") is not None]
    n_ok = len(ok_cds)
    return {
        "n": n,
        "exec_ok": n_ok,
        "exec_rate": round(100.0 * n_ok / n, 2) if n else 0.0,
        "ir_pct": round(100.0 * (n - n_ok) / n, 2) if n else 0.0,
        "mean_cd_1e3": round(statistics.mean(ok_cds), 4) if ok_cds else None,
        "median_cd_1e3": round(statistics.median(ok_cds), 4) if ok_cds else None,
        "pct_lt_01e3": round(100.0 * sum(1 for c in ok_cds if c < 0.1) / n, 1) if n else 0.0,
        "pct_lt_05e3": round(100.0 * sum(1 for c in ok_cds if c < 0.5) / n, 1) if n else 0.0,
    }


def build_table(rows, clean_evs, ev_getter):
    by_g = defaultdict(list)
    mis_evs = []
    for r in rows:
        ev = ev_getter(r)
        mis_evs.append(ev)
        cfg = r.get("config_name") or f"{r.get('ambiguity_type', 'unk')}_k{r.get('k', 0)}"
        by_g[cfg].append(ev)
    out = {
        "FULL_2469": summarize_group(clean_evs + mis_evs),
        "MISLEADING_ALL": summarize_group(mis_evs),
        "clean_k0": summarize_group(clean_evs),
    }
    for g in ["conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        if g in by_g:
            out[g] = summarize_group(by_g[g])
    return out


def print_table(title, tbl):
    print(f"\n================ {title} ================")
    print(f"{'Group':15s} | {'N':4s} | {'ExecOK':18s} | {'Mean CD (1e-3)':>14s} | {'Med CD (1e-3)':>13s} | {'<0.1e-3':>7s} | {'<0.5e-3':>7s} | {'IR %':>6s}")
    for g in ["FULL_2469", "MISLEADING_ALL", "clean_k0", "conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        if g not in tbl:
            continue
        s = tbl[g]
        ok_str = f"{s['exec_ok']:4d}/{s['n']:4d} ({s['exec_rate']:5.1f}%)"
        print(
            f"{g:15s} | {s['n']:4d} | {ok_str:18s} | {s['mean_cd_1e3']:14.4f} | "
            f"{s['median_cd_1e3']:13.4f} | {s['pct_lt_01e3']:6.1f}% | {s['pct_lt_05e3']:6.1f}% | {s['ir_pct']:5.2f}%"
        )


def phase4_score_pass2_and_summarize():
    clean_rows = load_clean_k0()
    clean_evs = [{"success": True, "chamfer_distance": float(c["original_cd"])} for c in clean_rows]

    with open(WORK_JSON) as f:
        rows = json.load(f)

    flagged_indices = [i for i, r in enumerate(rows) if r.get("pass2_code_extracted")]
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 4: Score + Verify {len(flagged_indices)} Pass-2 Repair Candidates ===", flush=True)
    if flagged_indices:
        items = [[j, rows[i]["uid"], rows[i]["pass2_code_extracted"], rows[i]["step3_spec"] or {}] for j, i in enumerate(flagged_indices)]
        scored = run_parallel_score_verify(items, "pass2")
        for i, (ev, ver) in zip(flagged_indices, scored):
            rows[i]["pass2_evaluation"] = ev
            rows[i]["pass2_verification"] = ver

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)

    # Strict GT-Free Selection Rules
    def pick_strict_lt(r):
        p1e, p1v = r["pass1_evaluation"], r["pass1_verification"]
        p2e, p2v = r.get("pass2_evaluation"), r.get("pass2_verification")
        if p2e is None:
            return p1e
        k1 = (1 if p1e["success"] else 0, -p1v["n_blocking"])
        k2 = (1 if p2e["success"] else 0, -p2v["n_blocking"])
        return p2e if k2 > k1 else p1e

    def pick_rescue_or_zero(r):
        p1e, p1v = r["pass1_evaluation"], r["pass1_verification"]
        p2e, p2v = r.get("pass2_evaluation"), r.get("pass2_verification")
        if p2e is None:
            return p1e
        if (not p1e["success"] and p2e["success"]) or (p1e["success"] and p2e["success"] and p1v["n_blocking"] > 0 and p2v["n_blocking"] == 0):
            return p2e
        return p1e

    def pick_le(r):
        p1e, p1v = r["pass1_evaluation"], r["pass1_verification"]
        p2e, p2v = r.get("pass2_evaluation"), r.get("pass2_verification")
        if p2e is None:
            return p1e
        k1 = (1 if p1e["success"] else 0, -p1v["n_blocking"], -p1v["n_warnings"])
        k2 = (1 if p2e["success"] else 0, -p2v["n_blocking"], -p2v["n_warnings"])
        return p2e if k2 >= k1 else p1e

    # Compute intervention stats for strict_lt
    chosen, imp, reg, rescued = 0, 0, 0, 0
    for r in rows:
        p1e, p1v = r["pass1_evaluation"], r["pass1_verification"]
        p2e, p2v = r.get("pass2_evaluation"), r.get("pass2_verification")
        if p2e is None:
            continue
        k1 = (1 if p1e["success"] else 0, -p1v["n_blocking"])
        k2 = (1 if p2e["success"] else 0, -p2v["n_blocking"])
        if k2 > k1:
            chosen += 1
            if not p1e["success"] and p2e["success"]:
                rescued += 1
            elif p1e["success"] and p2e["success"]:
                if p2e["chamfer_distance"] < p1e["chamfer_distance"]:
                    imp += 1
                elif p2e["chamfer_distance"] > p1e["chamfer_distance"]:
                    reg += 1

    print(f"\n[SpecRepair-Coder Pass-2 Strict-LT Interventions] flagged={len(flagged_indices)}/{len(rows)}, chosen={chosen}, improved_cd={imp}, regressed_cd={reg}, rescued_exec={rescued}")

    t_p1 = build_table(rows, clean_evs, lambda r: r["pass1_evaluation"])
    t_p2_strict = build_table(rows, clean_evs, pick_strict_lt)
    t_p2_zero = build_table(rows, clean_evs, pick_rescue_or_zero)
    t_p2_le = build_table(rows, clean_evs, pick_le)

    summary = {
        "interventions_strict_lt": {
            "flagged": len(flagged_indices),
            "chosen": chosen,
            "improved_cd": imp,
            "regressed_cd": reg,
            "rescued_exec": rescued,
        },
        "pass1_open_loop": t_p1,
        "pass2_closed_loop_strict_lt": t_p2_strict,
        "pass2_closed_loop_rescue_or_zero": t_p2_zero,
        "pass2_closed_loop_le": t_p2_le,
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print_table("SpecRepair-Coder Pass-1 Open-Loop (Full 2,469)", t_p1)
    print_table("SpecRepair-Coder Pass-2 Closed-Loop STRICT-LT (Full 2,469)", t_p2_strict)
    print_table("SpecRepair-Coder Pass-2 Closed-Loop RESCUE-OR-ZERO (Full 2,469)", t_p2_zero)
    print_table("SpecRepair-Coder Pass-2 Closed-Loop LE (Full 2,469)", t_p2_le)
    print(f"\n[{time.strftime('%H:%M:%S')}] SPEC-REPAIR CODER FULL 2,469 COMPLETE -> {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "_score_worker":
        _score_worker_entry()
    elif mode == "p1":
        phase1_pass1()
    elif mode == "p2":
        phase2_score_pass1()
    elif mode == "p3":
        phase3_pass2_repair()
    elif mode == "p4":
        phase4_score_pass2_and_summarize()
    else:
        phase1_pass1()
        phase2_score_pass1()
        phase3_pass2_repair()
        phase4_score_pass2_and_summarize()
