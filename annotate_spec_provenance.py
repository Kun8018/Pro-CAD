#!/usr/bin/env python3
"""
VerdictCAD — back-project provenance tags onto the construction-spec dataset.

Reads a ProCAD_original_plus_spec file ({metadata, samples:[...]}), attaches a
parallel `spec_provenance` record to every sample (the original `spec` and all
source fields are untouched), and writes the same envelope out.

    python annotate_spec_provenance.py \
        --input  ~/Downloads/ProCAD_original_plus_spec/selected_misleading_samples_test \
        --output ./spec_provenance_out/selected_misleading_samples_test \
        --report --validate

`--validate` cross-checks the projection against the independently authored
`what_changed` / `answer_to_questions` fields and reports agreement; it needs
no extra data and runs offline.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.spec_manager import (  # noqa: E402
    AGENT_ASSUMED,
    ANSWER_CONFIRMED,
    USER_STATED,
)
from src.spec_provenance import annotate_sample  # noqa: E402

SOURCE_ORDER = (USER_STATED, ANSWER_CONFIRMED, AGENT_ASSUMED, "inferred")


def load_samples(path):
    with open(path) as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "samples" in payload:
        return payload, payload["samples"]
    if isinstance(payload, list):
        return {}, payload
    raise ValueError(f"unrecognized dataset envelope in {path}")


def attach_provenance(samples):
    for row in samples:
        row["spec_provenance"] = annotate_sample(row)
    return samples


def distribution_report(samples):
    by_config = {}
    overall = Counter()
    for row in samples:
        rec = row["spec_provenance"]
        cfg = rec["config_name"]
        by_config.setdefault(cfg, Counter()).update(rec["summary"])
        overall.update(rec["summary"])
    print("== provenance distribution (overall) ==")
    total = sum(overall.values())
    for src in SOURCE_ORDER:
        print(f"  {src:18s} {overall[src]:7d}  {100*overall[src]/total:5.1f}%")
    print("\n== by config (row-normalized) ==")
    for cfg in sorted(by_config):
        c = by_config[cfg]
        n = sum(c.values())
        cells = "  ".join(
            f"{src.split('-')[0]}={100*c[src]/n:5.1f}%" for src in SOURCE_ORDER)
        print(f"  {cfg:15s} n={n:7d}  {cells}")


def validation_report(samples):
    """Cross-check against what_changed / answer_to_questions.

    Two directional checks:
      recovery  — answer-only numbers (absent from the visible description)
                  must be labelled answer-confirmed;
      restating — numbers present in both answer and visible text must not be
                  promoted (conflict arbitration is the only exception).
    """
    rec_ok = rec_bad = rest_ok = rest_bad = 0
    conflict_arbitrated = 0
    unsupported = Counter()
    for row in samples:
        cfg = row.get("config_name")
        if not cfg:
            continue
        answer = row.get("answer_to_questions", "")
        visible = row.get("misleading_description", "")
        answer_tokens = set(re.findall(r"-?\d+(?:\.\d+)?", answer))
        visible_tokens = set(re.findall(r"-?\d+(?:\.\d+)?", visible))
        wc_tokens = set(re.findall(r"-?\d+(?:\.\d+)?",
                                   row.get("what_changed", "")))
        for ann in row["spec_provenance"]["annotations"]:
            token = (str(int(ann["value"]))
                     if float(ann["value"]) == int(ann["value"])
                     else str(ann["value"]))
            if token not in answer_tokens:
                pass
            elif token not in visible_tokens:
                if ann["source"] == ANSWER_CONFIRMED:
                    rec_ok += 1
                else:
                    rec_bad += 1
            else:
                if ann["source"] == ANSWER_CONFIRMED:
                    if cfg.startswith("conflict") and token in wc_tokens:
                        conflict_arbitrated += 1
                    else:
                        rest_bad += 1
                else:
                    rest_ok += 1
            if ann["reason"].endswith("without-text-support"):
                unsupported[(cfg, ann["source"])] += 1
    print("\n== validation against interaction fields ==")
    print(f"  recovered values (answer-only): {rec_ok+rec_bad}  "
          f"correctly answer-confirmed: {rec_ok}  errors: {rec_bad}")
    print(f"  restated values (in both texts): {rest_ok+rest_bad}  "
          f"kept user-stated: {rest_ok}  wrongful promotions: {rest_bad}")
    print(f"  conflict arbitrations labelled answer-confirmed: "
          f"{conflict_arbitrated}")
    print("\n== text-unsupported nodes (the novel signal) ==")
    for (cfg, src), count in sorted(unsupported.items()):
        print(f"  {cfg:15s} {src:18s} {count}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", help="output path; omitted = dry run")
    ap.add_argument("--report", action="store_true",
                    help="print provenance distribution")
    ap.add_argument("--validate", action="store_true",
                    help="cross-check against what_changed/answers")
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N samples")
    args = ap.parse_args()

    envelope, samples = load_samples(args.input)
    if args.limit:
        samples = samples[:args.limit]
    attach_provenance(samples)

    if args.report:
        distribution_report(samples)
    if args.validate:
        validation_report(samples)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        out = envelope if envelope else samples
        with open(args.output, "w") as f:
            json.dump(out, f, ensure_ascii=False)
        print(f"\nwrote {len(samples)} annotated samples -> {args.output}")
    elif not (args.report or args.validate):
        ap.error("nothing to do: pass --output, --report or --validate")


if __name__ == "__main__":
    main()
