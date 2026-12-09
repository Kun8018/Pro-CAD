"""
GPU smoke test for the local Coder on a small GPU (e.g. RTX 3080 10 GB).

Loads ProCAD-coder (4-bit NF4 unless --full), generates CadQuery code for one
or a few test-split prompts, executes it through cadquery, and reports:
  - load/generation peak VRAM (proves the 10 GB budget)
  - execution success / failure class
  - L2 B-rep measurements when a structured spec is not involved
    (this is the exact local path used by --resume-codegen-from)

No API key, no GT mesh, no clarifier calls: the Coder sees the prompt
directly (equivalent to the E0 single-coder condition).

Usage:
    python smoke_gpu.py --model_path ./models/ProCAD-coder --n 3 --load-4bit
"""

import argparse
import gc
import json
import os
import time

import torch

from src.inference import LLM
from src.mesh_utils import cadquery_to_mesh
from config.code_generation import (
    CODE_GENERATION_SYSTEM_PROMPT,
    CODE_GENERATION_USER_PROMPT_TEMPLATE,
)


def extract_code(response: str) -> str:
    code = response.strip()
    if code.startswith("```python"):
        code = code[9:]
    elif code.startswith("```"):
        code = code[3:]
    if code.endswith("```"):
        code = code[:-3]
    return code.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="./models/ProCAD-coder")
    ap.add_argument("--test_json", default="./dataset/selected_misleading_samples_test")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--prompt-field", default="original_prompt",
                    choices=["original_prompt", "misleading_description"])
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()

    with open(args.test_json, "r") as f:
        data = json.load(f)
    samples = [s for s in data["samples"] if s.get(args.prompt_field)][:args.n]
    if not samples:
        raise SystemExit("No samples found")

    print(f"Loading Coder from {args.model_path} ({'4-bit' if args.load_4bit else 'native'})...")
    t0 = time.time()
    llm = LLM(model_name=args.model_path, load_in_4bit=args.load_4bit)
    torch.cuda.synchronize()
    load_mb = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Loaded in {time.time() - t0:.0f}s, peak VRAM after load: {load_mb:.0f} MiB")

    msgs = [[
        {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
        {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(
            description=s[args.prompt_field])},
    ] for s in samples]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    responses = llm.batch_inference(
        msgs, batch_size=args.n, max_new_tokens=args.max_new_tokens, temperature=0.0)
    gen_mb = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Generation: {time.time() - t0:.0f}s for {len(msgs)} samples, "
          f"peak VRAM: {gen_mb:.0f} MiB\n")

    for s, resp in zip(samples, responses):
        code = extract_code(resp)
        print("=" * 70)
        print(f"uid={s['uid']} k={s.get('k')} config={s.get('config_name')}")
        try:
            mesh = cadquery_to_mesh(code)
            print(f"EXEC OK: watertight={mesh.is_watertight} "
                  f"faces={len(mesh.faces)} extents="
                  f"{[round(x, 2) for x in mesh.extents]}")
        except Exception as e:
            print(f"EXEC FAIL: {type(e).__name__}: {str(e)[:300]}")
        print("--- code (head) ---")
        print(code[:400])

    print("\n" + "=" * 70)
    print(f"RESULT: load {load_mb:.0f} MiB, gen peak {gen_mb:.0f} MiB "
          f"(card total 10240 MiB)")

    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
