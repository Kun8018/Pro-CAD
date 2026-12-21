#!/usr/bin/env python3
"""
Three-Agent Synergy Evaluation (Full 2,469 Test Set, Gold-Answer Protocol):
  ProCAD-clarifier (in-distribution prose rewrite)
    + ProCAD-spec-manager (surgical [answer-confirmed] & resolutions overrides)
    -> ProCAD-coder (frozen 4-bit NF4 greedy)
    -> 6-core 35s hard-timeout CadQuery + 8192-pt Chamfer Distance

Zero redundant Clarifier / Spec Manager inference: reuses the exact cached
1,469 outputs from clarifier_2469_work.json and full2469_work.json.

Usage:
  /home/amdin/miniconda3/envs/llamafactory/bin/python /home/amdin/Pro-CAD/saves/eval_scripts/run_three_agent_2469.py [all|p1|p2]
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

CODER_MODEL = "/home/amdin/Pro-CAD/models/ProCAD-coder"
TEST_PATH = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
GT_MESH_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"
CAD_AGENT_PY = "/home/amdin/miniconda3/envs/cad-agent/bin/python"

SM_WORK_JSON = "/home/amdin/Pro-CAD/saves/eval_results/full2469/full2469_work.json"
CL_WORK_JSON = "/home/amdin/Pro-CAD/saves/eval_results/clarifier_baseline_2469/clarifier_2469_work.json"

OUT_DIR = Path("/home/amdin/Pro-CAD/saves/eval_results/three_agent_2469")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CODER_CACHE = OUT_DIR / "three_agent_coder_cache.jsonl"
WORK_JSON = OUT_DIR / "three_agent_2469_work.json"
SUMMARY_JSON = OUT_DIR / "three_agent_2469_summary.json"


def load_clean_k0():
    with open(TEST_PATH) as f:
        all_samples = json.load(f)["samples"]
    return [s for s in all_samples if not (s.get("k", 0) > 0 and s.get("config_name") is not None)]


def build_three_agent_prompt(cl_row: dict, sm_row: dict) -> str:
    """
    Combine ProCAD-clarifier's in-distribution standardized prose with
    Spec Manager's surgical [answer-confirmed] overrides and resolutions.
    """
    clarified_prose = (cl_row.get("_standardized_prompt") or "").strip()
    spec = sm_row.get("step3_spec") or {}

    override_lines = []
    seen = set()

    # 1. Explicit resolutions (old_value -> new_value)
    for res in spec.get("resolutions") or []:
        fid = res.get("feature_id") or "feature"
        param = res.get("param") or "param"
        old_v = res.get("old_value")
        new_v = res.get("new_value")
        if new_v is None:
            continue
        key = (fid, param)
        seen.add(key)
        if old_v is not None and old_v != new_v:
            override_lines.append(
                f"- {fid}.{param} = {new_v} [answer-confirmed] (MUST override any stale/conflicting value {old_v})"
            )
        else:
            override_lines.append(f"- {fid}.{param} = {new_v} [answer-confirmed]")

    # 2. Any additional answer-confirmed parameters not already listed in resolutions
    for feat in spec.get("features") or []:
        if feat.get("_obsolete"):
            continue
        fid = feat.get("id") or "feature"
        for param, pinfo in (feat.get("parameters") or {}).items():
            if not isinstance(pinfo, dict):
                continue
            if pinfo.get("source") == "answer-confirmed" and pinfo.get("value") is not None:
                key = (fid, param)
                if key in seen:
                    continue
                seen.add(key)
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


def phase1_coder():
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    with open(SM_WORK_JSON) as f:
        sm_rows = json.load(f)
    with open(CL_WORK_JSON) as f:
        cl_rows = json.load(f)
    assert len(sm_rows) == len(cl_rows) == 1469

    rows = []
    msgs_list = []
    for cl_r, sm_r in zip(cl_rows, sm_rows):
        assert cl_r["uid"] == sm_r["uid"]
        prompt_3a = build_three_agent_prompt(cl_r, sm_r)
        rec = {
            "uid": cl_r["uid"],
            "config_name": cl_r.get("config_name"),
            "k": cl_r.get("k"),
            "ambiguity_type": cl_r.get("ambiguity_type"),
            "_standardized_prompt_3agent": prompt_3a,
        }
        rows.append(rec)
        msgs_list.append([
            {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=prompt_3a)},
        ])

    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 1: Three-Agent ProCAD-coder on {len(rows)} samples ===", flush=True)
    coder = LocalQwen4Bit(CODER_MODEL)
    raw_codes = adaptive_batch_generate(
        coder, msgs_list, CODER_CACHE, tag="three-agent-Coder", max_new_tokens=1536
    )
    coder.unload()

    for r, raw in zip(rows, raw_codes):
        r["pass1_code"] = raw
        r["pass1_code_extracted"] = extract_code(raw)

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Saved Three-Agent coder outputs -> {WORK_JSON}", flush=True)


def _score_one_worker_impl(idx, uid, code):
    from src.mesh_utils import cadquery_to_mesh, load_mesh_from_stl, normalize_mesh, mesh_to_pointcloud
    from src.evaluation import chamfer_distance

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
    return idx, ev


def _worker_loop(task_q, res_q):
    while True:
        item = task_q.get()
        if item is None:
            break
        idx, uid, code = item
        res_q.put(_score_one_worker_impl(idx, uid, code))


def _score_worker_entry():
    in_path = sys.argv[2]
    out_path = sys.argv[3]
    with open(in_path) as f:
        items = json.load(f)

    t0 = time.time()
    n_workers = 6
    hard_timeout = 35.0
    ctx = mp.get_context("spawn")

    workers = []
    for _ in range(n_workers):
        tq = ctx.Queue()
        rq = ctx.Queue()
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
                idx, ev = w["rq"].get_nowait()
                results[idx] = ev
                done_cnt += 1
                w["busy"] = None
                progressed = True
                if done_cnt % 200 == 0 or done_cnt == len(items):
                    print(
                        f"[{time.strftime('%H:%M:%S')}] [3Agent-Score] {done_cnt}/{len(items)} "
                        f"scored ({time.time()-t0:.1f}s, timeouts/crashes={timeouts})",
                        flush=True,
                    )
                assign(w)
                continue
            except queue.Empty:
                pass

            elapsed = now - w["start"]
            dead = not w["p"].is_alive()
            if dead or elapsed > hard_timeout:
                idx, uid, _ = w["busy"]
                reason = "Worker crashed" if dead else f"Hard process timeout (>{int(hard_timeout)}s)"
                timeouts += 1
                print(f"[{time.strftime('%H:%M:%S')}] [3Agent-Score] WARN idx={idx} uid={uid}: {reason}", flush=True)
                try:
                    w["p"].kill()
                    w["p"].join(timeout=2)
                except Exception:
                    pass
                results[idx] = {"success": False, "chamfer_distance": None, "error": reason}
                done_cnt += 1
                tq = ctx.Queue()
                rq = ctx.Queue()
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


def phase2_score():
    clean_rows = load_clean_k0()
    with open(WORK_JSON) as f:
        rows = json.load(f)

    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 2: Parallel 6-core CadQuery + Chamfer Scoring on {len(rows)} samples ===", flush=True)
    in_tmp = OUT_DIR / "_score_in.json"
    out_tmp = OUT_DIR / "_score_out.json"
    with open(in_tmp, "w") as f:
        json.dump([[i, r["uid"], r["pass1_code_extracted"]] for i, r in enumerate(rows)], f)

    subprocess.run(
        [CAD_AGENT_PY, os.path.abspath(__file__), "_score_worker", str(in_tmp), str(out_tmp)],
        check=True,
    )
    with open(out_tmp) as f:
        evs = json.load(f)
    for r, ev in zip(rows, evs):
        r["evaluation"] = ev

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)

    clean_evs = [{"success": True, "chamfer_distance": float(c["original_cd"])} for c in clean_rows]
    by_group = defaultdict(list)
    for r in rows:
        cfg = r.get("config_name") or f"{r.get('ambiguity_type', 'unk')}_k{r.get('k', 0)}"
        by_group[cfg].append(r["evaluation"])

    summary = {
        "FULL_2469": summarize_group(clean_evs + [r["evaluation"] for r in rows]),
        "MISLEADING_ALL": summarize_group([r["evaluation"] for r in rows]),
        "clean_k0": summarize_group(clean_evs),
    }
    for g in ["conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        if g in by_group:
            summary[g] = summarize_group(by_group[g])

    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ THREE-AGENT (ProCAD-clarifier + Spec Manager -> ProCAD-coder, Full 2,469) ================")
    print(f"{'Group':15s} | {'N':4s} | {'ExecOK':18s} | {'Mean CD (1e-3)':>14s} | {'Med CD (1e-3)':>13s} | {'<0.1e-3':>7s} | {'<0.5e-3':>7s} | {'IR %':>6s}")
    for g in ["FULL_2469", "MISLEADING_ALL", "clean_k0", "conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        if g not in summary:
            continue
        s = summary[g]
        ok_str = f"{s['exec_ok']:4d}/{s['n']:4d} ({s['exec_rate']:5.1f}%)"
        print(
            f"{g:15s} | {s['n']:4d} | {ok_str:18s} | {s['mean_cd_1e3']:14.4f} | "
            f"{s['median_cd_1e3']:13.4f} | {s['pct_lt_01e3']:6.1f}% | {s['pct_lt_05e3']:6.1f}% | {s['ir_pct']:5.2f}%"
        )
    print(f"\n[{time.strftime('%H:%M:%S')}] THREE-AGENT FULL 2,469 COMPLETE -> {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "_score_worker":
        _score_worker_entry()
    elif mode == "p1":
        phase1_coder()
    elif mode == "p2":
        phase2_score()
    else:
        phase1_coder()
        phase2_score()
