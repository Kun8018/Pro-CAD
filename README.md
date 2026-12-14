# ProCAD

Official code for ICML 2026 paper **"Clarify Before You Draw: Proactive Agents for Robust Text-to-CAD Generation"** ([arXiv:2602.03045](https://arxiv.org/abs/2602.03045)).

![ProCAD overview](image.png)

ProCAD is a two-agent system for text-to-CAD generation that **resolves specification issues before code synthesis**:

1. **Clarifier** — detects ambiguous or conflicting prompts and asks targeted clarifying questions
2. **Coder** — converts the clarified description into executable [CadQuery](https://github.com/CadQuery/cadquery) code

Pre-trained checkpoints and data are released on Hugging Face:

- 🧠 **Coder** — [BBexist/ProCAD-coder](https://huggingface.co/BBexist/ProCAD-coder)
- ❓ **Clarifier** — [BBexist/ProCAD-clarifier](https://huggingface.co/BBexist/ProCAD-clarifier)
- 📦 **Dataset** — [BBexist/ProCAD](https://huggingface.co/datasets/BBexist/ProCAD)

---

# 🔎 VerdictCAD — spec-grounded verification layer (research extension)

**VerdictCAD** is the research track in this fork: a *verify-after-you-draw*
layer built **on top of** ProCAD, not a replacement. ProCAD's Clarifier and
Coder remain exactly as upstream; VerdictCAD adds a structured,
provenance-tagged specification, a two-channel spec-grounded verifier, and a
closed-loop router that turns verifier verdicts into the next agent action.

> **ProCAD** resolves ambiguity *before* code synthesis — *clarify before you
> draw*. **VerdictCAD** judges the result *after* synthesis against the
> confirmed specification and routes failures back into the loop — *verify
> after you draw*.

## Architecture

```
 user prompt
     │
     ▼
 Clarifier (ProCAD) ── targeted Q&A ──► simulated user
     │
     ▼
 Spec Manager ── structured spec: a feature graph in which every value
     │            carries provenance (user-stated / answer-confirmed /
     │            agent-assumed / inferred)
     ▼
 Coder (ProCAD) ── CadQuery program
     │
     ▼
 Spec-grounded Verifier
   ├─ L1 (src/spec_verifier.py)      static AST check, no execution:
   │                                  V1 confirmed value missing,
   │                                  V2 unsupported literal,
   │                                  V3 agent-assumed field used
   └─ L2 (src/spec_verifier_l2.py)   executes the program and measures the
                                      B-rep (bbox, volume, topology, cyl.
                                      radii): catches "value right, op wrong"
     │
     ▼
 Loop router (src/spec_loop.py) ── REGENERATE (field-level diagnostic to the
     │                              Coder) / RECLARIFY (another Spec Manager
     │                              question) / ACCEPT, capped by LoopBudget
     └──────────────► feedback into the next round
```

## What VerdictCAD adds

| Component | File | Role |
|---|---|---|
| Spec Manager | `src/spec_manager.py` | Provenance-tagged feature graph replacing the free-text `standardized_prompt` hand-off; deterministic merge/conflict kernel plus LLM extraction |
| Verifier L1 (AST) | `src/spec_verifier.py` | Field-by-field code-vs-spec check by static analysis — no GPU, no GT mesh, no execution |
| Verifier L2 (B-rep) | `src/spec_verifier_l2.py` | Executes the CadQuery program and compares measured geometry back to spec fields; cadquery is imported lazily |
| Loop router | `src/spec_loop.py` | Pure routing core (`REGENERATE` / `RECLARIFY` / `ACCEPT`) with `LoopBudget`; LLM-backed re-invocation stays in `pipeline.py` |
| Spec-fidelity probe | `probe_spec_fidelity.py` | Audits the original ProCAD Clarifier→Coder hand-off (dropped / unsupported / carryover), deterministic and LLM channels |
| Provenance back-projection | `src/spec_provenance.py` + `annotate_spec_provenance.py` | Reconstructs four-class provenance for the construction-spec dataset from its interaction fields; pure functions, offline tests and `--validate` against `what_changed`/answers |
| Spec Manager SFT | `to_sft_spec_manager.py` | Teacher-distillation data with deterministic-kernel canonical labels (see `training/SPEC_MANAGER_TRAINING.md`) |
| Companion visual analysis | `paper/` | Verify-then-diagnose visualization method over the same per-field verdicts |

Design docs: `THIRD_AGENT_IDEA.md` (research route and routing rules),
`JUDGE_AMBIGUITY_RESOLUTION.md` (evaluation protocol),
`CONTRIBUTIONS_AND_WORKLOAD.md`, and `CADFACTORY_AND_SPEC_DESIGN.md`.
Running instructions and pipeline flags are in the
*Spec Manager + spec-grounded Verifier* section below.

## Relationship to ProCAD

VerdictCAD is a research extension of
[`BoYuanVisionary/Pro-CAD`](https://github.com/BoYuanVisionary/Pro-CAD)
(ICML 2026). All original ProCAD code, checkpoints and data remain usable
unchanged; the VerdictCAD additions are the `spec_*` modules in `src/`, the
probe and SFT scripts, the `spec_*` configs, and the `--use-spec-manager`
pipeline path. If you use this fork, cite the ProCAD paper (see
[Citation](#citation)) alongside any VerdictCAD publication.

---

## Installation

ProCAD ships with an [Apptainer](https://apptainer.org/) definition file (`cad-agent.def`) that pins the exact runtime used in the paper.

```bash
git clone https://github.com/BoYuanVisionary/Pro-CAD.git
cd Pro-CAD

# Build the image once
apptainer build cad-agent.sif cad-agent.def

# Open a GPU shell with your data mounted
singularity shell --nv --bind /path/to/data:/data cad-agent.sif
```
## Configuration

Copy the example config and set your API keys via environment variables:

```bash
cp config/config.yaml.example config/config.yaml

export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export OPENROUTER_API_KEY=sk-or-...
```

### Environment variables

| Variable | Used by | Default |
|---|---|---|
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` | LLM API clients | — |
| `DATA_ROOT` | DeepCAD / text2cad root (mesh + CadQuery GT) | `./data` |
| `DEEPCAD_PATH` | Local DeepCAD repo (used by `src/preprocessing.py`) | `./data/DeepCAD` |
| `GT_MESH_DIR` | Ground-truth STL meshes (`pipeline.py`, `batch_label.py`) | `./data/text2cad/deepcad_mesh` |
| `UID_FILE` | Train/val/test UID split (`generate_misleading.py`) | `./dataset/train_val_test.json` |
| `IMPROVED_DATA_DIR` | `improved.json` file or dir (`generate_misleading.py`) | `./sft/improved_data` |
| `MISLEADING_JSON` | Filtered misleading samples for the pipeline (`pipeline.py`) | `./dataset/selected_misleading_samples_test` |
| `BATCH_DATA_DIR` | Input for `generate_misleading.py` | `./sft/filter_data` |
| `MISLEADING_OUTPUT_DIR` | Output dir for `generate_misleading.py` (overrides per-type default) | — |
| `OUTPUT_DIR` | Clarification pipeline results (`pipeline.py`) | `./clarification_results` |
| `CLARIFY_AGENT_MODEL` | Clarifier model id (`pipeline.py`) | `gpt-4o-mini-2024-07-18` |
| `ANSWER_MODEL` | User-simulator model id (`pipeline.py`) | `gpt-5-mini-2025-08-07` |
| `CODE_GEN_MODEL` | Coder model id or local path (`pipeline.py`) | `BBexist/ProCAD-coder` |
| `SPEC_MANAGER_MODEL` | Spec Manager model id (`pipeline.py --use-spec-manager`) | `gpt-4o-mini-2024-07-18` |
| `TOOLS_DIR` | Auxiliary tool path (`batch_label.py`) | `.` |

## Data

Grab the four dataset files from [`BBexist/ProCAD`](https://huggingface.co/datasets/BBexist/ProCAD) with `hf download BBexist/ProCAD --repo-type dataset --local-dir ./dataset`; for Chamfer evaluation, obtain the ground-truth STL meshes from [DeepCAD](https://github.com/ChrisWu1997/DeepCAD) and point `GT_MESH_DIR` at them.

## Quick start

Run the full clarification pipeline on the misleading test split:

```bash
python pipeline.py \
  --json_path dataset/selected_misleading_samples_test \
  --output_dir ./clarification_results
```

### Text-only mode (no GPU, no GT mesh)

`--skip-codegen` runs only Steps 1–3 (detect → ask/answer → corrected description): the local Coder is never loaded, CadQuery/mesh dependencies are imported lazily, and no Chamfer evaluation is performed. This is enough for analyzing the Clarifier → Coder hand-off and runs on a CPU-only machine with just the dataset JSONs:

```bash
python pipeline.py \
  --json_path dataset/selected_misleading_samples_test \
  --output_dir ./clarification_results_textonly \
  --skip-codegen
```

### Two-machine workflow: text on a laptop, codegen on a GPU box

The Clarifier / answer / judge stages need API keys but no GPU; the local Coder needs a GPU but no API key. Split them across machines:

```bash
# machine A (API key, CPU): Steps 1-3 only
python pipeline.py --json_path dataset/selected_misleading_samples_test \
  --output_dir ./clarification_results_textonly --skip-codegen
#   copy that directory to the GPU machine (rsync / git-lfs / scp)

# machine B (GPU, no API key): consumes the text output, loads ONLY the Coder
python pipeline.py \
  --resume-codegen-from ./clarification_results_textonly \
  --output_dir ./clarification_results_full \
  --load-4bit --batch_size 4 --inference_batch_size 2
```

`--resume-codegen-from DIR` reads the prior `clarification_batch_*.json`, runs Step 4 (codegen + Chamfer) and Step 5 (deterministic L1+L2 verification, including rows that carry `step3_spec`), and writes new batch files. It is itself resumable: rows already present in `--output_dir` are skipped. `--load-4bit` loads the 7B Coder in NF4 (~5 GB weights) for 10–12 GB GPUs.

`--loop-max-rounds N` (default 0 = open loop) closes the loop after Step 5: `regenerate` routes get one diagnostic-fed re-generation (works on a GPU-only box), `reclarify` routes get one extra answer+Spec-Manager round then regenerate (needs API models; codegen-only runs mark them `pending_reclarify`). First-pass results are preserved; attempts land in `step6_loop_attempts`.

Quick GPU sanity check without any API/GT: `python smoke_gpu.py --load-4bit --n 3` (loads the Coder, generates and executes code, reports VRAM).

### Spec-fidelity probe

`probe_spec_fidelity.py` audits the single hand-off between the two agents — the `standardized_prompt` the Coder receives — against the ground-truth information set (original prompt + Q&A answers). It reports three defect classes per sample, grouped by misleading type:

- **dropped** — geometric fact present in the source, missing from the standardized prompt
- **unsupported** — value in the standardized prompt with no source support (invention)
- **carryover** — wrong value from the misleading prompt survives clarification

The default channel is deterministic (numeric slot extraction with unit normalization); `--with-llm` adds a fact-level semantic judge. Both channels also report mean Chamfer distance of defective vs. clean samples when evaluations are present:

```bash
# deterministic, CPU-only — works on --skip-codegen output
python probe_spec_fidelity.py --results_dir ./clarification_results

# add the LLM semantic judge
python probe_spec_fidelity.py --results_dir ./clarification_results --with-llm
```

### VerdictCAD: running the Spec Manager + spec-grounded Verifier track

`THIRD_AGENT_IDEA.md` documents the motivation and research design. In short: the Clarifier → Coder hand-off is a single free-text `standardized_prompt` — an information bottleneck with no execution-time feedback loop. The VerdictCAD components address it:

3. **Spec Manager** (`src/spec_manager.py`) — replaces the free-text hand-off with a structured feature graph where **every value carries provenance**: `user-stated`, `answer-confirmed`, `agent-assumed`, or `inferred`. Clarification answers override carried-over wrong values by provenance rank; extra question rounds are driven only by unresolved (missing/assumed) fields.
4. **Spec-grounded Verifier** (`src/spec_verifier.py`) — aligns the generated CadQuery code back to the spec field by field via static AST analysis (no code execution, no GT mesh): dropped confirmed values, unsupported invented literals, and unconfirmed assumed values — the last are routed back to the Clarifier rather than patched in the code.

```bash
# full third-agent run (structured, provenance-tagged hand-off + verification)
python pipeline.py \
  --json_path dataset/selected_misleading_samples_test \
  --output_dir ./clarification_results_spec \
  --use-spec-manager

# ablation: same JSON schema handed to the Coder, but provenance stripped and
# no proactive question rounds ("structured prompt only")
python pipeline.py \
  --json_path dataset/selected_misleading_samples_test \
  --output_dir ./clarification_results_spec_noprov \
  --use-spec-manager --spec-no-provenance
```

Flags: `--use-spec-manager`, `--spec-no-provenance` (ablation), `--spec-extra-rounds N` (default 1), `--spec-manager-model`. Each result stores `step3_spec` (structured spec), `spec_resolutions` (machine-readable change log), `spec_unresolved_remaining`, and `step5_verification` (per-field verdicts + `reclarify_request`). The Clarifier's original `standardized_prompt` is preserved as `step3_clarifier_standardized_prompt` for A/B comparison.

**L2 B-rep channel and closed-loop routing.** When code generation runs, Step 5 automatically combines the L1 AST verdicts with L2 B-rep measurements (`src/spec_verifier_l2.py`: bounding box, volume, topology, cylindrical radii) and feeds the combined result to the deterministic router in `src/spec_loop.py`. The router returns one of `REGENERATE` (a confirmed value was dropped/altered or the measured geometry disagrees — the Coder is re-run with a field-level diagnostic from `build_regeneration_diagnostic`), `RECLARIFY` (an `agent-assumed` field was realized — the Spec Manager asks another question), or `ACCEPT`; a `LoopBudget` caps interventions per sample. Results additionally store `step5_verification_l1` and `step5_verification_l2`. On machines without cadquery, L2 degrades gracefully to a `B_REP_UNAVAILABLE` result instead of failing.

**Tests and SFT.** The deterministic logic (merge, provenance, unresolved detection, hand-off rendering, L1/L2 verification, routing, probe parsing) has 64 offline tests across five files — no API key and no CAD stack needed:

```bash
python tests/test_spec_manager.py
python tests/test_spec_verifier.py
python tests/test_spec_verifier_l2.py
python tests/test_spec_loop.py
python tests/test_probe_spec_fidelity.py
```

To distill the prompt-based Spec Manager into an open Qwen model, `to_sft_spec_manager.py` builds the SFT set (labels canonicalized through the deterministic kernel, not teacher raw outputs); see `training/SPEC_MANAGER_TRAINING.md` and the two configs `training/configs/qwen2-5_full_sft_spec_manager.yaml` (full fine-tune) and `qwen2-5_qlora_spec_manager.yaml` (12 GB QLoRA).

## Training

SFT uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). See `training/README.md` for setup (install LLaMA-Factory, then copy the ProCAD data + configs from `training/`).

Four configs are provided:

| Config | Role |
|---|---|
| `training/configs/qwen2-5_full_sft.yaml` | **Coder** — CadQuery code generation |
| `training/configs/qwen2-5_full_sft_misleading.yaml` | **Clarifier** — misleading-prompt detection + clarifying questions |
| `training/configs/qwen2-5_full_sft_spec_manager.yaml` | **VerdictCAD — Spec Manager**, full fine-tune |
| `training/configs/qwen2-5_qlora_spec_manager.yaml` | **VerdictCAD — Spec Manager**, QLoRA for 12 GB GPUs |

Released checkpoints: [**BBexist/ProCAD-coder**](https://huggingface.co/BBexist/ProCAD-coder) · [**BBexist/ProCAD-clarifier**](https://huggingface.co/BBexist/ProCAD-clarifier).

---

## Repository layout

### Top-level scripts

| Script | Purpose |
|---|---|
| `pipeline.py` | **Main entry.** Full clarification pipeline in batches: detect misleading → ask/answer → corrected CadQuery → Chamfer eval |
| `batch_label.py` | Batch LLM labeling + Chamfer eval over splits |
| `generate_misleading.py` | Generate misleading prompts (`--type underspec` or `--type conflict`, K=1,2,3) |
| `check_leakage.py` | Detect raw-code leakage in modified prompts |
| `to_sft.py` | Convert misleading samples to SFT conversation format |
| `analyze_results.py` | Success rate, Chamfer stats, question-quality / ambiguity-resolution judges |
| `probe_spec_fidelity.py` | **VerdictCAD.** Audit the Clarifier→Coder hand-off (dropped / unsupported / carryover), deterministic + LLM channels |
| `annotate_spec_provenance.py` | **VerdictCAD.** Attach `spec_provenance` (four-class tags) to a spec dataset; `--report --validate` |
| `to_sft_spec_manager.py` | **VerdictCAD.** Build canonicalized SFT data for the Qwen Spec Manager |

### `config/`

| File | Purpose |
|---|---|
| `config.yaml.example` | Model + API settings template (copy to `config.yaml`, uses `${ENV_VAR}`) |
| `clarification.py` | Clarifier prompts and judge prompts |
| `code_generation.py` | CadQuery code-generation prompts |
| `code_leakage_check.py` | Code-leakage detection prompts |
| `misleading_prompt.py` | Ambiguity-type library |
| `ambiguity_under_specified.py` | Few-shot examples — missing/under-defined parameters |
| `direct_conflict_same_feature_two_values.py` | Few-shot examples — conflicting values |
| `prompt_comparison.py` | GPT-based description comparison |
| `prompt_verification.py` | Description ↔ code consistency check |
| `spec_manager.py` | **VerdictCAD.** Spec Manager prompts: schema, provenance rules, extract/update/questions |
| `spec_verification.py` | **VerdictCAD.** Spec-grounded Verifier LLM judge prompt (semantic channel) |
| `spec_fidelity_audit.py` | **VerdictCAD.** Fact-level judge prompt for `probe_spec_fidelity.py` |
| `prompts.py` | General CAD code-generation prompt |

### `src/`

| File | Purpose |
|---|---|
| `ask_agent.py` | `AskAgent` — detects ambiguity, generates clarifying questions |
| `spec_manager.py` | **VerdictCAD — Spec Manager.** Structured, provenance-tagged feature graph; unresolved-field-driven questions; Coder hand-off rendering (with/without provenance ablation) |
| `spec_verifier.py` | **VerdictCAD — Verifier L1 (AST).** Static AST check of CadQuery code against spec fields (V1/V2/V3); no execution, no GT mesh |
| `spec_verifier_l2.py` | **VerdictCAD — Verifier L2 (B-rep).** Executes the program and measures bbox/volume/topology/radii back against the spec; pure comparison kernel, lazy cadquery import |
| `spec_loop.py` | **VerdictCAD — loop router.** Deterministic REGENERATE/RECLARIFY/ACCEPT routing plus `LoopBudget` and field-level regeneration diagnostics |
| `spec_provenance.py` | **VerdictCAD — provenance back-projection.** Pure rules turning interaction fields into user-stated/answer-confirmed/agent-assumed/inferred tags on construction-spec numbers |
| `inference.py` | Unified LLM wrapper (OpenAI-compatible API or local HF transformer) |
| `evaluation.py` | Chamfer distance, judge F1/precision/recall for question quality |
| `mesh_utils.py` | STL loading, point-cloud sampling, CadQuery → mesh |
| `data_loader.py` | Dataset loaders and UID/description/code/mesh accessors |
| `preprocessing.py` | Build meshes from DeepCAD JSON, filter near-duplicates |
| `processing.py` | Filter samples by Chamfer criteria |
| `user.py` | Simulated user (expert/intermediate/novice/confused personas) |
| `visualization.py` | Headless mesh/point-cloud rendering |

### `training/`

Project-specific SFT deltas — data files, `dataset_info.json` fragment, and training YAMLs for LLaMA-Factory. See `training/README.md`.

---

## Citation

```bibtex
@article{yuan2026procad,
  title   = {Clarify Before You Draw: Proactive Agents for Robust Text-to-CAD Generation},
  author  = {Yuan, Bo and Zhao, Zelin and Molodyk, Petr and Hu, Bin and Chen, Yongxin},
  journal = {arXiv preprint arXiv:2602.03045},
  year    = {2026}
}
```

# Group Contributions

All four group members contributed equally to the project, with an agreed individual contribution of 25% each.

-   Xinyu Wan (25%): Research and material organization, dataset preparation and annotation, and presentation slide preparation.
-   Chen Zhang (25%): Research and material organization, selection of evaluation methods, and experimental evaluation design.
-   Kun Zhang (25%): Research and material organization, source code investigation, and model training.
-   nayun feng (25%): Research and material organization, source code investigation, and preparation of model fine-tuning code.

## License

Released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Acknowledgements

ProCAD partially uses code and dataset from these excellent projects — thanks to their authors:

- [**DeepCAD**](https://github.com/ChrisWu1997/DeepCAD) — Wu et al., *"DeepCAD: A Deep Generative Network for Computer-Aided Design Models"* (ICCV 2021). Source of the CAD sequences and ground-truth meshes used for evaluation.
- [**Text2CAD**](https://github.com/SadilKhan/Text2CAD) — Khan et al., *"Text2CAD: Generating Sequential CAD Models from Beginner-to-Expert Level Text Prompts"* (NeurIPS 2024). Source of expert-level text prompts and dataset splits.
- [**cadrille**](https://github.com/col14m/cadrille) — Kolodiazhnyi et al., *"cadrille: Multi-modal CAD Reconstruction with Online Reinforcement Learning"* (ICLR 2026). Base of the container environment (`cad-agent.def`) and the CadQuery execution harness.
