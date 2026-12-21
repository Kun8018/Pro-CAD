#!/usr/bin/env python3
"""
Track A1 Zero-API Local Cross-Replacement Ablations (Full 2,469 Test Set):
  1. Pure Spec (Spec Manager)        -> SpecRepair-Coder (Ours)
  2. ProCAD-clarifier (Original)     -> SpecRepair-Coder (Ours)
  3. Standalone Hybrid (Spec Manager)-> SpecRepair-Coder (Ours)
  4. E0 Unclarified (Misleading)     -> Qwen2.5-7B-Instruct (Base)

Reuses cached Clarifier + Spec Manager outputs, runs 4-bit NF4 greedy decoding
with per-batch JSONL caching (100% resumable) + 6-core 35s hard-timeout
CadQuery & 8,192-pt Chamfer Distance scoring.

Usage:
  /home/amdin/miniconda3/envs/llamafactory/bin/python /home/amdin/Pro-CAD/saves/eval_scripts/run_track_a_ablations_2469.py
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

SPEC_REPAIR_CODER = "/home/amdin/Pro-CAD/saves/spec_repair_coder_merged"
QWEN_BASE_MODEL = "/home/amdin/Pro-CAD/models/Qwen2.5-7B-Instruct"
TEST_PATH = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
GT_MESH_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"
CAD_AGENT_PY = "/home/amdin/miniconda3/envs/cad-agent/bin/python"

SM_WORK_JSON = "/home/amdin/Pro-CAD/saves/eval_results/full2469/full2469_work.json"
CL_WORK_JSON = "/home/amdin/Pro-CAD/saves/eval_results/clarifier_baseline_2469/clarifier_2469_work.json"

OUT_DIR = Path("/home/amdin/Pro-CAD/saves/eval_results/track_a_ablations_2469")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = OUT_DIR / "track_a_ablations_summary.json"


def load_clean_k0():
    with open(TEST_PATH) as f:
        all_samples = json.load(f)["samples"]
    return [s for s in all_samples if not (s.get("k", 0) > 0 and s.get("config_name") is not None)]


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


def adaptive_batch_generate(model: LocalQwen4Bit, msgs_list: list, cache_path: Path, tag: str, max_new_tokens: int = 1536):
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
            if done % 48 == 0 or done == len(todo):
                dt = time.time() - t0
                rate = done / max(dt, 1e-6)
                eta_m = (len(todo) - done) / max(rate, 1e-6) / 60.0
                print(
                    f"[{time.strftime('%H:%M:%S')}] [{tag}] {done}/{len(todo)} "
                    f"({100*done/len(todo):.1f}%, {rate:.2f} samples/s, bs={len(chunk)}, in_tok={chunk[-1][3]}, ETA {eta_m:.1f}m)",
                    flush=True,
                )
    return results


def _score_one_impl(idx, uid, code):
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


def _worker_loop(tq, rq):
    while True:
        item = tq.get()
        if item is None:
            break
        rq.put(_score_one_impl(*item))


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
                idx, ev = w["rq"].get_nowait()
                results[idx] = ev
                done_cnt += 1
                w["busy"] = None
                progressed = True
                if done_cnt % 300 == 0 or done_cnt == len(items):
                    print(f"[{time.strftime('%H:%M:%S')}] [Score] {done_cnt}/{len(items)} ({time.time()-t0:.1f}s, timeouts={timeouts})", flush=True)
                assign(w)
                continue
            except queue.Empty:
                pass

            if (not w["p"].is_alive()) or (now - w["start"] > hard_timeout):
                idx, uid, _ = w["busy"]
                reason = "Worker crashed" if not w["p"].is_alive() else f"Hard timeout (>{int(hard_timeout)}s)"
                timeouts += 1
                try:
                    w["p"].kill()
                    w["p"].join(timeout=2)
                except Exception:
                    pass
                results[idx] = {"success": False, "chamfer_distance": None, "error": reason}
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


def score_and_summarize(tag, meta_rows, raw_codes, clean_evs):
    codes = [extract_code(c) for c in raw_codes]
    in_tmp = OUT_DIR / f"_{tag}_score_in.json"
    out_tmp = OUT_DIR / f"_{tag}_score_out.json"
    with open(in_tmp, "w") as f:
        json.dump([[i, r["uid"], code] for i, (r, code) in enumerate(zip(meta_rows, codes))], f)
    subprocess.run([CAD_AGENT_PY, os.path.abspath(__file__), "_score_worker", str(in_tmp), str(out_tmp)], check=True)
    evs = json.load(open(out_tmp))

    by_g = defaultdict(list)
    for r, ev in zip(meta_rows, evs):
        cfg = r.get("config_name") or f"{r.get('ambiguity_type', 'unk')}_k{r.get('k', 0)}"
        by_g[cfg].append(ev)

    tbl = {
        "FULL_2469": summarize_group(clean_evs + evs),
        "MISLEADING_ALL": summarize_group(evs),
        "clean_k0": summarize_group(clean_evs),
    }
    for g in ["conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        if g in by_g:
            tbl[g] = summarize_group(by_g[g])

    print(f"\n================ {tag} (Full 2,469) ================")
    for g in ["FULL_2469", "MISLEADING_ALL", "conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        if g not in tbl:
            continue
        s = tbl[g]
        print(f"{g:15s} | ExecOK={s['exec_ok']:4d}/{s['n']:4d} ({s['exec_rate']:5.1f}%) | Mean={s['mean_cd_1e3']} | Med={s['median_cd_1e3']} | IR={s['ir_pct']:5.2f}%")
    return tbl


def main():
    from config.code_generation import CODE_GENERATION_SYSTEM_PROMPT, CODE_GENERATION_USER_PROMPT_TEMPLATE
    from src.spec_manager import render_for_coder

    clean_rows = load_clean_k0()
    clean_evs = [{"success": True, "chamfer_distance": float(c["original_cd"])} for c in clean_rows]

    sm_rows = json.load(open(SM_WORK_JSON))
    cl_rows = json.load(open(CL_WORK_JSON))
    assert len(sm_rows) == len(cl_rows) == 1469

    def make_msgs(descs):
        return [
            [
                {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=d)},
            ]
            for d in descs
        ]

    summary = json.load(open(SUMMARY_JSON)) if SUMMARY_JSON.exists() else {}

    # --- Group 1: SpecRepair-Coder (3 front-ends, load model ONCE!) ---
    sr_tasks = [
        (
            "pure_spec_to_specrepair",
            [render_for_coder(r.get("step3_spec") or {}, with_provenance=True) for r in sm_rows],
        ),
        (
            "clarifier_to_specrepair",
            [r.get("_standardized_prompt") or "" for r in cl_rows],
        ),
        (
            "hybrid_to_specrepair",
            [r.get("_standardized_prompt") or "" for r in sm_rows],
        ),
    ]

    need_sr = [t for t in sr_tasks if t[0] not in summary]
    if need_sr:
        print(f"[{time.strftime('%H:%M:%S')}] Loading SpecRepair-Coder for {len(need_sr)} Track A1 runs...", flush=True)
        coder = LocalQwen4Bit(SPEC_REPAIR_CODER)
        for tag, descs in need_sr:
            cache_p = OUT_DIR / f"{tag}_cache.jsonl"
            raw = adaptive_batch_generate(coder, make_msgs(descs), cache_p, tag=tag, max_new_tokens=1536)
            summary[tag] = score_and_summarize(tag, sm_rows, raw, clean_evs)
            with open(SUMMARY_JSON, "w") as f:
                json.dump(summary, f, indent=2)
        coder.unload()

    print(f"\n[{time.strftime('%H:%M:%S')}] ALL TRACK A1 LOCAL ABLATIONS COMPLETE -> {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_score_worker":
        _score_worker_entry()
    else:
        main()
