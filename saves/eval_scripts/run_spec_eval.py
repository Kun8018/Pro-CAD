import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, "/home/amdin/Pro-CAD")

from src.inference import LLM
from src.spec_manager import (
    SpecManager,
    VALID_SOURCES,
    ANSWER_CONFIRMED,
    empty_spec,
    merge_specs,
    normalize_spec,
    render_for_coder,
    unresolved_fields,
    values_equal,
)

MODEL_PATH = "/home/amdin/Pro-CAD/saves/spec_manager_merged"
VAL_PATH = "/home/amdin/Pro-CAD/training/data/spec_manager_sft_val.jsonl"
TEST_PATH = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
OUT_ROOT = "/home/amdin/Pro-CAD/saves/eval_results"
CACHE_PATH = os.path.join(OUT_ROOT, "gen_cache.jsonl")
os.makedirs(OUT_ROOT, exist_ok=True)


def load_cache():
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    cache[obj["key"]] = obj["out"]
                except Exception:
                    pass
    return cache


def generate_cached(llm: LLM, messages_list, tag="gen", max_new_tokens=1536):
    """Adaptive token-budgeted left-padded batching (bs=3 short, bs=2 medium, bs=1 long) + persistent JSONL cache."""
    tok = llm.tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cache = load_cache()
    results = [None] * len(messages_list)
    pending = []

    for idx, msgs in enumerate(messages_list):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
        if key in cache:
            results[idx] = cache[key]
        else:
            est_toks = len(tok.encode(text))
            pending.append((idx, key, text, est_toks))

    if not pending:
        print(f"  [{tag}] all {len(messages_list)} loaded from cache!", flush=True)
        return results

    pending.sort(key=lambda x: x[3])
    print(f"  [{tag}] {len(messages_list) - len(pending)} cached, {len(pending)} to generate...", flush=True)

    t0 = time.time()
    n_gen = 0
    pos = 0

    with open(CACHE_PATH, "a") as cf:
        while pos < len(pending):
            max_est = pending[pos][3]
            if max_est < 1600:
                bs = 3
            elif max_est < 2500:
                bs = 2
            else:
                bs = 1
            chunk = pending[pos : pos + bs]
            # cap batch if largest item in chunk crosses threshold
            if len(chunk) > 1 and chunk[-1][3] >= 2500:
                chunk = pending[pos : pos + 1]
            elif len(chunk) > 2 and chunk[-1][3] >= 1600:
                chunk = pending[pos : pos + 2]

            batch_texts = [c[2] for c in chunk]
            inputs = tok(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            )
            padded_len = inputs["input_ids"].shape[1]
            inputs = {k: v.to(llm.model.device) for k, v in inputs.items()}

            with torch.no_grad():
                out_ids = llm.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                )

            for (orig_idx, key, _, _), seq in zip(chunk, out_ids):
                resp = tok.decode(seq[padded_len:], skip_special_tokens=True)
                results[orig_idx] = resp
                cache[key] = resp
                cf.write(json.dumps({"key": key, "out": resp}, ensure_ascii=False) + "\n")
            cf.flush()

            del inputs, out_ids
            if padded_len >= 1800:
                torch.cuda.empty_cache()

            pos += len(chunk)
            n_gen += len(chunk)
            if n_gen % 12 < len(chunk) or pos == len(pending):
                dt = max(time.time() - t0, 0.1)
                print(
                    f"  [{tag}] {pos}/{len(pending)} new ({n_gen/dt:.2f} samples/s, bs={len(chunk)}, in_tok={padded_len}, elapsed {dt:.0f}s)",
                    flush=True,
                )

    return results


def eval_test_handoff_and_probe(llm: LLM, per_cfg=20):
    tag_name = f"test{per_cfg * 4}"
    print(f"\n=== STAGE 1: Stratified Test Benchmark ({per_cfg} x 4 = {per_cfg*4} misleading samples) ===", flush=True)
    all_samples = json.load(open(TEST_PATH))["samples"]
    by_cfg = defaultdict(list)
    for s in all_samples:
        cfg = s.get("config_name")
        if cfg is not None:
            by_cfg[cfg].append(s)

    rng = random.Random(42)
    selected = []
    for cfg in sorted(by_cfg.keys()):
        pool = list(by_cfg[cfg])
        rng.shuffle(pool)
        selected.extend(pool[: min(per_cfg, len(pool))])

    print(f"Selected {len(selected)} test samples across {sorted(by_cfg.keys())}", flush=True)
    sm = SpecManager(llm=llm)

    # 1. E1 extraction on misleading_description
    print("Step E1: Extracting initial specs from misleading descriptions...", flush=True)
    e1_msgs = [sm.extract_messages(s["misleading_description"]) for s in selected]
    e1_outs = generate_cached(llm, e1_msgs, tag="test-E1", max_new_tokens=1536)
    e1_specs = []
    e1_ok = 0
    for out in e1_outs:
        sp = sm.parse_spec(out)
        if sp is not None:
            e1_ok += 1
            e1_specs.append(sp)
        else:
            e1_specs.append(empty_spec())
    print(f"E1 parseability on test split: {e1_ok}/{len(selected)} ({100*e1_ok/len(selected):.1f}%)", flush=True)

    # 2. E2 update with dataset's clarification Q&A
    print("Step E2: Updating specs with clarification Q&A and running deterministic merge...", flush=True)
    e2_msgs = []
    for s, sp1 in zip(selected, e1_specs):
        qs = s.get("questions_to_ask") or []
        ans = s.get("answer_to_questions") or ""
        if isinstance(ans, list):
            ans = "\n".join(str(a) for a in ans)
        if isinstance(qs, str):
            q_txt = qs.strip()
        else:
            q_txt = "\n".join(f"Q{n+1}: {q}" for n, q in enumerate(qs))
        qa_txt = f"{q_txt}\nA: {ans}".strip()
        e2_msgs.append(sm.update_messages(sp1, qa_txt))

    e2_outs = generate_cached(llm, e2_msgs, tag="test-E2", max_new_tokens=2560)
    final_specs = []
    e2_ok = 0
    for sp1, out in zip(e1_specs, e2_outs):
        upd = sm.parse_spec(out)
        if upd is not None:
            e2_ok += 1
            final_specs.append(merge_specs(sp1, upd))
        else:
            final_specs.append(sp1)
    print(f"E2 parseability on test split: {e2_ok}/{len(selected)} ({100*e2_ok/len(selected):.1f}%)", flush=True)

    variants = {
        f"{tag_name}_unclarified": lambda s, sp: s["misleading_description"],
        f"{tag_name}_spec_sft": lambda s, sp: render_for_coder(sp, with_provenance=True),
        f"{tag_name}_spec_sft_noprov": lambda s, sp: render_for_coder(sp, with_provenance=False),
    }

    for dirname, render_fn in variants.items():
        dpath = os.path.join(OUT_ROOT, dirname)
        os.makedirs(dpath, exist_ok=True)
        rows = []
        for s, sp in zip(selected, final_specs):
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
                    "questions": s.get("questions_to_ask") or [],
                },
                "step2_answers": ans,
                "ground_truth_questions": s.get("questions_to_ask") or [],
                "ground_truth_answers": ans,
                "original_cd_from_json": s.get("original_cd"),
                "misleading_cd_from_json": s.get("misleading_cd"),
                "evaluation_misleading": {
                    "success": s.get("misleading_success", False),
                    "chamfer_distance": s.get("misleading_cd"),
                },
                "_standardized_prompt": render_fn(s, sp),
            }
            if "spec_sft" in dirname:
                row["step3_spec"] = sp
                row["spec_resolutions"] = sp.get("resolutions", [])
                row["spec_unresolved_remaining"] = unresolved_fields(sp)
            rows.append(row)

        with open(os.path.join(dpath, "clarification_batch_0001.json"), "w") as f:
            json.dump({"batch_number": 1, "count": len(rows), "results": rows}, f, indent=2)

        print(f"\n--- probe_spec_fidelity.py on {dirname} ---", flush=True)
        subprocess.run(
            [sys.executable, "/home/amdin/Pro-CAD/probe_spec_fidelity.py", "--results_dir", dpath],
            check=False,
        )


def eval_validation_split(llm: LLM):
    print("\n=== STAGE 2: Evaluating full 210-sample held-out validation split ===", flush=True)
    records = [json.loads(line) for line in open(VAL_PATH)]
    turns = []
    for rec in records:
        msgs = rec["messages"]
        assistant_turn_num = 0
        for m_idx, m in enumerate(msgs):
            if m["role"] == "assistant":
                assistant_turn_num += 1
                skill = "E3_questions" if rec.get("skill") == "questions" else (
                    "E1_extract" if assistant_turn_num == 1 else "E2_update"
                )
                turns.append({
                    "uid": rec.get("uid"),
                    "kind": rec.get("kind"),
                    "skill": skill,
                    "prompt_msgs": msgs[:m_idx],
                    "gt_text": m["content"],
                    "prev_gt_spec": json.loads(msgs[2]["content"]) if skill == "E2_update" else None,
                })

    print(f"Total validation turns to generate: {len(turns)}", flush=True)
    outputs = generate_cached(llm, [t["prompt_msgs"] for t in turns], tag="val210", max_new_tokens=1536)

    stats = {
        "total_turns": len(turns),
        "strict_json_ok": 0,
        "parsed_json_ok": 0,
        "by_skill": defaultdict(lambda: {"n": 0, "json_ok": 0}),
        "total_params_checked": 0,
        "illegal_sources": 0,
        "e1_param_recall_hits": 0,
        "e1_param_recall_total": 0,
        "e1_source_exact_hits": 0,
        "e2_merged_param_hits": 0,
        "e2_merged_param_total": 0,
        "e2_confirmed_hits": 0,
        "e2_confirmed_total": 0,
        "e3_clean_zero_q_ok": 0,
        "e3_clean_total": 0,
        "e3_mis_count_exact": 0,
        "e3_mis_nonempty": 0,
        "e3_mis_total": 0,
    }

    sm_helper = SpecManager(llm=llm)

    def _param_map(spec):
        out = {}
        for f in spec.get("features", []):
            t = f.get("type", "")
            out.setdefault(t, []).append(f.get("parameters", {}))
        flat = {}
        for t, plist in out.items():
            for occ, pdict in enumerate(plist):
                for pname, entry in pdict.items():
                    flat[(t, occ, pname)] = entry
        return flat

    for t, out in zip(turns, outputs):
        sk = t["skill"]
        stats["by_skill"][sk]["n"] += 1
        strict_parsed = None
        try:
            strict_parsed = json.loads(out.strip())
            stats["strict_json_ok"] += 1
        except Exception:
            pass

        parsed = strict_parsed if isinstance(strict_parsed, dict) else (
            sm_helper.parse_questions(out) if sk == "E3_questions" else sm_helper.parse_spec(out)
        )
        if parsed is not None:
            stats["parsed_json_ok"] += 1
            stats["by_skill"][sk]["json_ok"] += 1

        gt_obj = json.loads(t["gt_text"])

        if sk in ("E1_extract", "E2_update") and isinstance(strict_parsed, dict):
            for feat in strict_parsed.get("features", []):
                if isinstance(feat, dict):
                    for _, p in feat.get("parameters", {}).items():
                        stats["total_params_checked"] += 1
                        if not isinstance(p, dict) or p.get("source") not in VALID_SOURCES:
                            stats["illegal_sources"] += 1

            pred_spec = normalize_spec(strict_parsed)
            gt_spec = normalize_spec(gt_obj)

            if sk == "E1_extract":
                gt_map = _param_map(gt_spec)
                pr_map = _param_map(pred_spec)
                for k, gt_e in gt_map.items():
                    stats["e1_param_recall_total"] += 1
                    pr_e = pr_map.get(k)
                    if pr_e is not None and values_equal(gt_e, pr_e):
                        stats["e1_param_recall_hits"] += 1
                        if pr_e.get("source") == gt_e.get("source"):
                            stats["e1_source_exact_hits"] += 1
            else:
                merged_pred = merge_specs(t["prev_gt_spec"], pred_spec)
                gt_map = _param_map(gt_spec)
                pr_map = _param_map(merged_pred)
                for k, gt_e in gt_map.items():
                    stats["e2_merged_param_total"] += 1
                    pr_e = pr_map.get(k)
                    if gt_e.get("source") == ANSWER_CONFIRMED:
                        stats["e2_confirmed_total"] += 1
                        if pr_e is not None and values_equal(gt_e, pr_e) and pr_e.get("source") == ANSWER_CONFIRMED:
                            stats["e2_confirmed_hits"] += 1
                    if pr_e is not None and values_equal(gt_e, pr_e):
                        stats["e2_merged_param_hits"] += 1

        elif sk == "E3_questions":
            qs = strict_parsed.get("questions") if isinstance(strict_parsed, dict) else (
                parsed if isinstance(parsed, list) else []
            )
            qs = qs if isinstance(qs, list) else []
            gt_qs = gt_obj.get("questions", [])
            if t["kind"] == "clean" or len(gt_qs) == 0:
                stats["e3_clean_total"] += 1
                if len(qs) == 0:
                    stats["e3_clean_zero_q_ok"] += 1
            else:
                stats["e3_mis_total"] += 1
                if len(qs) > 0:
                    stats["e3_mis_nonempty"] += 1
                if len(qs) == len(gt_qs):
                    stats["e3_mis_count_exact"] += 1

    stats["by_skill"] = dict(stats["by_skill"])
    val_out = os.path.join(OUT_ROOT, "val210_spec_manager_metrics.json")
    with open(val_out, "w") as f:
        json.dump(stats, f, indent=2)
    print("Saved validation metrics ->", val_out, flush=True)
    print(json.dumps(stats, indent=2), flush=True)


def main():
    print("Loading merged SFT Spec Manager in 4-bit...", flush=True)
    llm = LLM(model_name=MODEL_PATH, load_in_4bit=True)
    eval_test_handoff_and_probe(llm, per_cfg=20)
    eval_validation_split(llm)
    llm.unload()
    gc.collect()
    torch.cuda.empty_cache()
    print("\nALL SPEC MANAGER EVALUATIONS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
