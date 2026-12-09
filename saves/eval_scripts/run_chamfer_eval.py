import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import hashlib
import json
import signal
import statistics
import subprocess
import sys
import time
from collections import defaultdict

sys.path.insert(0, "/home/amdin/Pro-CAD")

CODER_PATH = "/home/amdin/Pro-CAD/models/ProCAD-coder"
GT_MESH_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"
OUT_ROOT = "/home/amdin/Pro-CAD/saves/eval_results"
CODER_CACHE = os.path.join(OUT_ROOT, "coder_gen_cache.jsonl")
CAD_AGENT_PYTHON = "/home/amdin/miniconda3/envs/cad-agent/bin/python"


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


def load_cache():
    c = {}
    if os.path.exists(CODER_CACHE):
        for line in open(CODER_CACHE):
            try:
                o = json.loads(line)
                c[o["key"]] = o["out"]
            except Exception:
                pass
    return c


def generate_codes(llm, prompts, tag="coder"):
    import torch
    from config.code_generation import (
        CODE_GENERATION_SYSTEM_PROMPT,
        CODE_GENERATION_USER_PROMPT_TEMPLATE,
    )

    tok = llm.tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cache = load_cache()
    outputs = [None] * len(prompts)
    pending = []

    for idx, desc in enumerate(prompts):
        msgs = [
            {"role": "system", "content": CODE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": CODE_GENERATION_USER_PROMPT_TEMPLATE.format(description=desc)},
        ]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
        if key in cache:
            outputs[idx] = cache[key]
        else:
            pending.append((idx, key, text, len(tok.encode(text))))

    if not pending:
        print(f"  [{tag}] all {len(prompts)} loaded from cache!", flush=True)
        return outputs

    pending.sort(key=lambda x: x[3])
    t0 = time.time()
    pos = 0
    n_gen = 0
    with open(CODER_CACHE, "a") as cf:
        while pos < len(pending):
            bs = 3 if pending[pos][3] < 1600 else (2 if pending[pos][3] < 2600 else 1)
            chunk = pending[pos : pos + bs]
            if len(chunk) > 1 and chunk[-1][3] >= 2600:
                chunk = pending[pos : pos + 1]
            elif len(chunk) > 2 and chunk[-1][3] >= 1600:
                chunk = pending[pos : pos + 2]

            inputs = tok(
                [c[2] for c in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            )
            padded_len = inputs["input_ids"].shape[1]
            inputs = {k: v.to(llm.model.device) for k, v in inputs.items()}
            with torch.no_grad():
                gen = llm.model.generate(
                    **inputs,
                    max_new_tokens=1536,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                )
            for (orig_idx, key, _, _), seq in zip(chunk, gen):
                resp = tok.decode(seq[padded_len:], skip_special_tokens=True)
                outputs[orig_idx] = resp
                cf.write(json.dumps({"key": key, "out": resp}, ensure_ascii=False) + "\n")
            cf.flush()
            del inputs, gen
            pos += len(chunk)
            n_gen += len(chunk)
            if n_gen % 12 < len(chunk) or pos == len(pending):
                dt = max(time.time() - t0, 0.1)
                print(f"  [{tag}] {pos}/{len(pending)} ({n_gen/dt:.2f} samples/s, elapsed {dt:.0f}s)", flush=True)
    return outputs


def build_hybrid_prompt(row):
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
    return (
        f"{row.get('misleading_prompt', '')}\n\n"
        f"IMPORTANT — Apply the following verified specification (all [answer-confirmed] values and resolutions "
        f"override any conflicting or missing details in the text above):\n"
        f"{structured}{res_block}"
    )


def run_codegen_phase():
    from src.inference import LLM

    print(f"Loading ProCAD-coder in 4-bit from {CODER_PATH}...", flush=True)
    coder = LLM(model_name=CODER_PATH, load_in_4bit=True)

    base_rows = json.load(open(os.path.join(OUT_ROOT, "test80_spec_sft", "clarification_batch_0001.json")))["results"]
    runs = [
        ("test80_spec_sft_hybrid", [dict(r, _standardized_prompt=build_hybrid_prompt(r)) for r in base_rows]),
        ("test80_spec_sft", [dict(r) for r in base_rows]),
        ("test80_spec_sft_noprov", json.load(open(os.path.join(OUT_ROOT, "test80_spec_sft_noprov", "clarification_batch_0001.json")))["results"]),
    ]

    for variant, rows in runs:
        prompts = [r["_standardized_prompt"] for r in rows]
        print(f"\nGenerating CadQuery code for {variant} ({len(prompts)} samples)...", flush=True)
        raw_codes = generate_codes(coder, prompts, tag=variant)
        for r, raw in zip(rows, raw_codes):
            r["step4_code"] = raw
            r["step4_code_extracted"] = extract_code(raw)

        out_dir = os.path.join(OUT_ROOT, f"{variant}_codegen")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "clarification_batch_0001.json"), "w") as f:
            json.dump({"batch_number": 1, "count": len(rows), "results": rows}, f, indent=2)

    coder.unload()
    print("\nCodegen complete! Launching cad-agent Chamfer & B-rep scorer...", flush=True)
    subprocess.run([CAD_AGENT_PYTHON, os.path.abspath(__file__), "--phase", "score"], check=True)


def summarize_variant(name, rows):
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg["ALL"].append(r)
        by_cfg[r["config_name"]].append(r)

    summary = {}
    print(f"\n================ {name} ================", flush=True)
    print(f"{'Group':14s} | {'N':3s} | {'ExecOK':11s} | {'Mean CD (1e-3)':14s} | {'Med CD (1e-3)':13s} | {'<0.1e-3':7s} | {'<0.5e-3':7s} | {'L1+L2 Pass':10s}", flush=True)
    for grp in ["ALL", "conflict_k1", "conflict_k2", "underspec_k1", "underspec_k2"]:
        sub = by_cfg[grp]
        n = len(sub)
        cds = [r["evaluation"]["chamfer_distance"] for r in sub if r["evaluation"]["success"] and r["evaluation"]["chamfer_distance"] is not None]
        succ = len(cds)
        mean_cd = statistics.mean(cds) * 1e3 if cds else float("nan")
        med_cd = statistics.median(cds) * 1e3 if cds else float("nan")
        exc = sum(1 for c in cds if c < 1e-4)
        good = sum(1 for c in cds if c < 5e-4)
        v_ok = sum(1 for r in sub if (r.get("step5_verification") or {}).get("passed"))
        summary[grp] = {
            "n": n,
            "exec_ok": succ,
            "exec_rate": succ / max(n, 1),
            "mean_cd_1e3": mean_cd,
            "median_cd_1e3": med_cd,
            "excellent_lt_1e4": exc / max(n, 1),
            "good_lt_5e4": good / max(n, 1),
            "verifier_pass_rate": v_ok / max(n, 1),
        }
        print(
            f"{grp:14s} | {n:3d} | {succ:2d}/{n:2d} ({100*succ/n:4.0f}%) | {mean_cd:14.4f} | {med_cd:13.4f} | {100*exc/n:6.1f}% | {100*good/n:6.1f}% | {100*v_ok/n:9.1f}%",
            flush=True,
        )
    return summary


def run_score_phase():
    from pathlib import Path
    from src.mesh_utils import cadquery_to_mesh, load_mesh_from_stl, normalize_mesh, mesh_to_pointcloud
    from src.evaluation import chamfer_distance
    from src.spec_verifier import verify_code_against_spec
    from src.spec_verifier_l2 import measure_b_rep, verify_b_rep_against_spec

    def eval_one(code, uid, spec):
        res = {"success": False, "chamfer_distance": None, "error": None}
        gt_path = Path(GT_MESH_DIR) / f"{uid}.stl"
        if not gt_path.exists():
            res["error"] = "missing gt stl"
            return res, None
        signal.alarm(25)
        try:
            gt_pts = mesh_to_pointcloud(normalize_mesh(load_mesh_from_stl(str(gt_path))), 8192)
            gen_mesh = cadquery_to_mesh(code)
            gen_pts = mesh_to_pointcloud(normalize_mesh(gen_mesh), 8192)
            cd = float(chamfer_distance(gt_pts, gen_pts))
            res["success"] = True
            res["chamfer_distance"] = cd
        except Exception as e:
            res["error"] = str(e)
        finally:
            signal.alarm(0)

        ver = None
        if spec and code:
            l1 = verify_code_against_spec(spec, code)
            if res["success"]:
                signal.alarm(20)
                try:
                    l2_m = measure_b_rep(code)
                    l2 = verify_b_rep_against_spec(spec, l2_m)
                except Exception:
                    l2 = {"passed": False, "issues": [{"code": "L2_TIMEOUT"}]}
                finally:
                    signal.alarm(0)
            else:
                l2 = {"passed": False, "issues": [{"code": "EXEC_FAIL"}]}
            ver = {
                "passed": bool(l1["passed"]) and (l2["passed"] is not False),
                "l1_passed": bool(l1["passed"]),
                "l2_passed": l2["passed"],
                "n_issues": len(l1["issues"]) + len(l2.get("issues", [])),
            }
        return res, ver

    all_summaries = {}
    base_rows = json.load(open(os.path.join(OUT_ROOT, "test80_spec_sft", "clarification_batch_0001.json")))["results"]
    e0_rows = [
        {
            "config_name": r["config_name"],
            "evaluation": {
                "success": bool((r.get("evaluation_misleading") or {}).get("success")),
                "chamfer_distance": r.get("misleading_cd_from_json"),
            },
        }
        for r in base_rows
    ]
    oracle_rows = [
        {
            "config_name": r["config_name"],
            "evaluation": {"success": True, "chamfer_distance": r.get("original_cd_from_json")},
        }
        for r in base_rows
    ]
    all_summaries["E0_Unclarified_Baseline"] = summarize_variant("E0_Unclarified_Baseline (from dataset)", e0_rows)
    all_summaries["Clean_Original_UpperBound"] = summarize_variant("Clean_Original_UpperBound (from dataset)", oracle_rows)

    for variant in ["test80_spec_sft_hybrid", "test80_spec_sft", "test80_spec_sft_noprov"]:
        fpath = os.path.join(OUT_ROOT, f"{variant}_codegen", "clarification_batch_0001.json")
        data = json.load(open(fpath))
        rows = data["results"]
        print(f"\nScoring CadQuery meshes & Chamfer Distance for {variant} ({len(rows)} samples)...", flush=True)
        for r in rows:
            ev, ver = eval_one(r.get("step4_code_extracted") or "", r["uid"], r.get("step3_spec"))
            r["evaluation"] = ev
            if ver is not None:
                r["step5_verification"] = ver
        with open(fpath, "w") as f:
            json.dump(data, f, indent=2)
        all_summaries[variant] = summarize_variant(variant, rows)

    sum_path = os.path.join(OUT_ROOT, "chamfer_comparison_summary.json")
    with open(sum_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved complete Chamfer comparison -> {sum_path}", flush=True)


if __name__ == "__main__":
    if "--phase" in sys.argv and sys.argv[sys.argv.index("--phase") + 1] == "score":
        run_score_phase()
    else:
        run_codegen_phase()
