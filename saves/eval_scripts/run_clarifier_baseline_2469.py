#!/usr/bin/env python3
"""
Apples-to-Apples Full 2,469-Sample Baseline Evaluation:
  BBexist/ProCAD-clarifier -> BBexist/ProCAD-coder
using the EXACT same gold-answer protocol, 4-bit greedy decoding,
6-core 35s hard-timeout CadQuery + 8192-pt Chamfer Distance scoring,
and probe_spec_fidelity.py carryover audit as run_full2469_eval.py.

Usage:
  /home/amdin/miniconda3/envs/llamafactory/bin/python /home/amdin/Pro-CAD/saves/eval_scripts/run_clarifier_baseline_2469.py [all|p1|p2|p3]
"""

import gc
import hashlib
import json
import multiprocessing as mp
import os
import queue
import re
import signal
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/amdin/Pro-CAD")

CLARIFIER_MODEL = "/home/amdin/Pro-CAD/models/ProCAD-clarifier"
CODER_MODEL = "/home/amdin/Pro-CAD/models/ProCAD-coder"
TEST_DIR = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
GT_MESH_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"
CAD_AGENT_PY = "/home/amdin/miniconda3/envs/cad-agent/bin/python"

OUT_DIR = Path("/home/amdin/Pro-CAD/saves/eval_results/clarifier_baseline_2469")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLARIFIER_CACHE = OUT_DIR / "clarifier_gen_cache.jsonl"
CODER_CACHE = OUT_DIR / "coder_gen_cache.jsonl"
WORK_JSON = OUT_DIR / "clarifier_2469_work.json"
SUMMARY_JSON = OUT_DIR / "clarifier_2469_summary.json"
PROBE_DIR = OUT_DIR / "probe_clarifier_1469"
PROBE_SUMMARY = OUT_DIR / "probe_clarifier_fidelity_summary.json"


def _alarm_handler(signum, frame):
    raise TimeoutError("Execution timed out")


def load_full_2469():
    with open(TEST_DIR) as f:
        all_samples = json.load(f)["samples"]
    clean_rows = [s for s in all_samples if not (s.get("k", 0) > 0 and s.get("config_name") is not None)]
    misleading_rows = [s for s in all_samples if s.get("k", 0) > 0 and s.get("config_name") is not None]
    return clean_rows, misleading_rows


def _parse_questions_list(qs):
    if isinstance(qs, list):
        out = [str(q).strip() for q in qs if str(q).strip()]
        return out if out else ["Please clarify the ambiguous or missing dimensions."]
    if isinstance(qs, str) and qs.strip():
        lines = [ln.strip() for ln in qs.strip().splitlines() if ln.strip()]
        cleaned = [re.sub(r"^\d+[\.\)]\s*", "", ln).strip() for ln in lines]
        cleaned = [c for c in cleaned if c]
        return cleaned if cleaned else [qs.strip()]
    return ["Please clarify the ambiguous or missing dimensions."]


def _extract_standardized_prompt(response: str) -> str:
    """Exact copy of pipeline.py._extract_standardized_prompt."""
    try:
        cleaned_response = response.strip()
        if cleaned_response.startswith("```"):
            match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned_response, re.DOTALL)
            if match:
                cleaned_response = match.group(1)

        json_match = re.search(
            r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*"standardized_prompt"[^}]*\}',
            cleaned_response,
            re.DOTALL,
        )
        if json_match:
            parsed = json.loads(json_match.group(0))
            if parsed.get("standardized_prompt"):
                return parsed["standardized_prompt"]
        parsed = json.loads(cleaned_response)
        if parsed.get("standardized_prompt"):
            return parsed["standardized_prompt"]
    except Exception:
        pass
    return response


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


def phase1_clarifier():
    from config.clarification import ASK_AGENT_SYSTEM_PROMPT, ASK_AGENT_USER_PROMPT_TEMPLATE

    _, misleading_rows = load_full_2469()
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 1: ProCAD-clarifier Step-3 on {len(misleading_rows)} misleading samples ===", flush=True)

    msgs_list = []
    for r in misleading_rows:
        mp_text = r.get("misleading_description") or r.get("misleading_prompt")
        q_list = _parse_questions_list(r.get("questions_to_ask"))
        step1_assistant = "```json\n" + json.dumps({"is_misleading": True, "questions": q_list}, indent=2) + "\n```"
        ans_raw = r.get("answer_to_questions") or ""
        if isinstance(ans_raw, list):
            ans = "\n".join(str(a) for a in ans_raw).strip()
        else:
            ans = str(ans_raw).strip()
        msgs_list.append([
            {"role": "system", "content": ASK_AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": ASK_AGENT_USER_PROMPT_TEMPLATE.format(prompt=mp_text)},
            {"role": "assistant", "content": step1_assistant},
            {"role": "user", "content": ans},
        ])

    clarifier = LocalQwen4Bit(CLARIFIER_MODEL)
    raw_responses = adaptive_batch_generate(
        clarifier, msgs_list, CLARIFIER_CACHE, tag="clarifier-Step3", max_new_tokens=1536
    )
    clarifier.unload()

    parsed_ok = 0
    rows = []
    for r, raw in zip(misleading_rows, raw_responses):
        std = _extract_standardized_prompt(raw)
        if std and std != raw:
            parsed_ok += 1
        rec = dict(r)
        rec["misleading_prompt"] = r.get("misleading_description") or r.get("misleading_prompt")
        rec["step3_corrected_description"] = raw
        rec["_standardized_prompt"] = std
        rows.append(rec)

    print(
        f"[{time.strftime('%H:%M:%S')}] ProCAD-clarifier Step-3 JSON standardized_prompt extracted: "
        f"{parsed_ok}/{len(rows)} ({100*parsed_ok/len(rows):.2f}%)",
        flush=True,
    )

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Saved Phase-1 clarifier outputs -> {WORK_JSON}", flush=True)

    # Run probe_spec_fidelity.py carryover audit on all 1,469 clarifier outputs
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROBE_DIR / "clarification_batch_0001.json", "w") as f:
        json.dump({"batch_number": 1, "count": len(rows), "results": rows}, f)
    print(f"[{time.strftime('%H:%M:%S')}] Running probe_spec_fidelity.py on all 1,469 ProCAD-clarifier outputs...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "/home/amdin/Pro-CAD/probe_spec_fidelity.py",
            "--results_dir",
            str(PROBE_DIR),
        ],
        check=False,
    )


def phase2_coder():
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE

    with open(WORK_JSON) as f:
        rows = json.load(f)
    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 2: ProCAD-coder on {len(rows)} ProCAD-clarifier standardized prompts ===", flush=True)

    msgs_list = [
        [
            {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=r["_standardized_prompt"])},
        ]
        for r in rows
    ]

    coder = LocalQwen4Bit(CODER_MODEL)
    raw_codes = adaptive_batch_generate(
        coder, msgs_list, CODER_CACHE, tag="clarifier-Coder", max_new_tokens=1536
    )
    coder.unload()

    for r, raw in zip(rows, raw_codes):
        r["pass1_code"] = raw
        r["pass1_code_extracted"] = extract_code(raw)

    with open(WORK_JSON, "w") as f:
        json.dump(rows, f)
    print(f"[{time.strftime('%H:%M:%S')}] Saved Phase-2 coder outputs -> {WORK_JSON}", flush=True)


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
                        f"[{time.strftime('%H:%M:%S')}] [Clarifier-Score] {done_cnt}/{len(items)} "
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
                print(f"[{time.strftime('%H:%M:%S')}] [Clarifier-Score] WARN idx={idx} uid={uid}: {reason}", flush=True)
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


def phase3_score():
    clean_rows, _ = load_full_2469()
    with open(WORK_JSON) as f:
        rows = json.load(f)

    print(f"[{time.strftime('%H:%M:%S')}] === PHASE 3: Parallel 6-core CadQuery + Chamfer Scoring on {len(rows)} samples ===", flush=True)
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

    clean_evs = [
        {"success": True, "chamfer_distance": float(c["original_cd"])}
        for c in clean_rows
    ]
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

    print("\n================ ProCAD-clarifier -> ProCAD-coder (Full 2,469, Gold-Answer Protocol) ================")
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
    print(f"\n[{time.strftime('%H:%M:%S')}] CLARIFIER BASELINE FULL 2,469 COMPLETE -> {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "_score_worker":
        _score_worker_entry()
    elif mode == "p1":
        phase1_clarifier()
    elif mode == "p2":
        phase2_coder()
    elif mode == "p3":
        phase3_score()
    else:
        phase1_clarifier()
        phase2_coder()
        phase3_score()
