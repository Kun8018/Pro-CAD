#!/usr/bin/env python3
"""A/B benchmark: teacher extraction pass-rate and latency across Ark models.

Same 8 underspec samples, same deterministic filters as to_sft_spec_manager.
Results append to /tmp/teacher_bench.jsonl so partial progress survives.
"""
import json
import sys
import time

sys.path.insert(0, ".")
from src.inference import LLM
from src.spec_manager import SpecManager, merge_specs, unresolved_fields
from to_sft_spec_manager import (
    covers_all_values,
    qa_text_from_sample,
    numeric_index,
)

MODELS = [
    "doubao-seed-2.0-mini",   # baseline from earlier rounds
    "deepseek-v4.1-flash",
    "deepseek-v4-flash",
    "glm-5.4",
    "kimi-k2-8-preview",
    "kimi-k2.7-code",
]
OUT = "/tmp/teacher_bench.jsonl"

d = json.load(open("dataset/selected_misleading_samples_test"))
rows = [s for s in d["samples"] if s.get("config_name") == "underspec_k1"][:8]

for model in MODELS:
    t0 = time.time()
    try:
        llm = LLM(model_name=model)
        sm = SpecManager(model_name=model, llm=llm)
        passed, fails, parse_fails = 0, [], 0
        for s in rows:
            r1 = llm.inference(sm.extract_messages(s["misleading_description"]),
                               max_new_tokens=4096)
            ro = llm.inference(sm.extract_messages(s["original_prompt"]),
                               max_new_tokens=4096)
            spec1, spec_orig = sm.parse_spec(r1), sm.parse_spec(ro)
            if not spec1 or not spec_orig:
                parse_fails += 1
                fails.append((s["uid"], "parse"))
                continue
            qa, _ = qa_text_from_sample(s)
            u = unresolved_fields(spec1)
            ru = llm.inference(sm.update_messages(spec1, qa, u),
                               max_new_tokens=4096)
            upd = sm.parse_spec(ru)
            spec2 = merge_specs(spec1, upd) if upd else spec1
            ok, missing = covers_all_values(
                numeric_index(spec_orig), numeric_index(spec2))
            if ok:
                passed += 1
            else:
                fails.append((s["uid"], missing[:2]))
        dt = time.time() - t0
        rec = {"model": model, "passed": passed, "total": len(rows),
               "parse_fails": parse_fails, "seconds": round(dt, 1),
               "per_sample": round(dt / len(rows), 1), "fails": fails}
    except Exception as e:
        rec = {"model": model, "error": str(e)[:200]}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
