#!/usr/bin/env python3
"""
File-based "manual teacher" for the Spec Manager SFT set (no API needed).

Same pipeline / filters / canonicalisation as to_sft_spec_manager.py, but the
three teacher calls (E1 extract, E2 update, E3 questions) are answered by an
agent that writes JSON files instead of an API call.

    python manual_teacher.py prep  --n 100            # pick uids, write task files
    python manual_teacher.py stage2 <uid>             # print E2/E3 requests for a uid
    python manual_teacher.py build                    # filter + append to the jsonl

Work dir: training/data/manual_teacher/
  <uid>.meta.json         config_name, k
  <uid>.mis_prompt.txt    misleading description  (input of E1)
  <uid>.orig_prompt.txt   original description    (input of E1, filter reference only)
  <uid>.qa.txt            clarification Q&A       (input of E2)
  <uid>.mis.json          [agent]  spec extracted from mis_prompt
  <uid>.orig.json         [agent]  spec extracted from orig_prompt
  <uid>.upd.json          [agent]  updated spec after applying Q&A
  <uid>.q.json            [agent]  {"questions": [...]}  (only if unresolved)
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.spec_manager import (SpecManager, merge_specs, unresolved_fields,
                              template_questions)
from config.spec_manager import SPEC_MANAGER_SYSTEM_PROMPT, QUESTIONS_SYSTEM_PROMPT
import to_sft_spec_manager as T

DATA = "training/data"
WORK = f"{DATA}/manual_teacher"
OUT = f"{DATA}/spec_manager_sft.jsonl"
TRAIN = "dataset/selected_misleading_samples_train"
TEACHER_TAG = "manual-claude"

sm = SpecManager(model_name="manual", llm=object())


def _read(p):
    with open(p) as f:
        return f.read()


def _uids_in(path):
    s = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                s.add(json.loads(line)["uid"])
            except Exception:
                pass
    return s


def prep(n, seed, max_chars):
    os.makedirs(WORK, exist_ok=True)
    taken = _uids_in(OUT)
    taken |= {os.path.basename(p).split(".")[0]
              for p in glob.glob(f"{WORK}/*.meta.json")}
    pool = [s for s in T.load_samples(TRAIN) if int(s.get("k", 0) or 0) > 0
            and s["uid"] not in taken
            and len(s.get("misleading_description") or "") <= max_chars]
    by_cfg = {}
    for s in pool:
        by_cfg.setdefault(s["config_name"], []).append(s)
    rnd = random.Random(seed)
    cfgs = sorted(by_cfg)
    per = len(pool) if n <= 0 else max(1, n // len(cfgs))
    picked = []
    seen = set()
    for c in cfgs:  # one sample per uid overall (files are keyed by uid)
        rnd.shuffle(by_cfg[c])
        got = 0
        for s in by_cfg[c]:
            if got >= per:
                break
            if s["uid"] in seen:
                continue
            seen.add(s["uid"]); picked.append(s); got += 1
    for s in picked:
        u = s["uid"]
        qa_text, _ = T.qa_text_from_sample(s)
        open(f"{WORK}/{u}.meta.json", "w").write(json.dumps(
            {"uid": u, "config_name": s["config_name"], "k": s["k"]}))
        open(f"{WORK}/{u}.mis_prompt.txt", "w").write(
            s.get("misleading_description") or s.get("misleading_prompt"))
        open(f"{WORK}/{u}.orig_prompt.txt", "w").write(s["original_prompt"])
        open(f"{WORK}/{u}.qa.txt", "w").write(qa_text)
    open(f"{WORK}/SYSTEM_PROMPT.txt", "w").write(SPEC_MANAGER_SYSTEM_PROMPT)
    open(f"{WORK}/QUESTIONS_SYSTEM_PROMPT.txt", "w").write(QUESTIONS_SYSTEM_PROMPT)
    print(f"prepared {len(picked)} uids", Counter(s["config_name"] for s in picked))
    print("uids:", " ".join(s["uid"] for s in picked))


def stage2(uid):
    p = f"{WORK}/{uid}.mis.json"
    spec1 = sm.parse_spec(_read(p)) if os.path.exists(p) else None
    if spec1 is None:
        print(f"ERROR: {p} missing or not parseable JSON")
        return 1
    qa = _read(f"{WORK}/{uid}.qa.txt")
    un = unresolved_fields(spec1)
    print("##### E2 UPDATE REQUEST (system prompt = SYSTEM_PROMPT.txt) -> write", f"{uid}.upd.json")
    print(sm.update_messages(spec1, qa, un)[1]["content"])
    if un:
        print(f"\n##### E3 QUESTIONS REQUEST (system prompt = QUESTIONS_SYSTEM_PROMPT.txt) -> write {uid}.q.json")
        print(sm.questions_messages(spec1, un, max_questions=5)[1]["content"])
    else:
        print("\n##### NO UNRESOLVED FIELDS -> do NOT write q.json")
    return 0


def build():
    done = {(json.loads(l)["uid"], json.loads(l)["skill"]) for l in open(OUT)} \
        if os.path.exists(OUT) else set()
    reasons, written = Counter(), Counter()
    out = open(OUT, "a")
    for mp in sorted(glob.glob(f"{WORK}/*.meta.json")):
        meta = json.load(open(mp))
        u = meta["uid"]
        if (u, "extract_update") in done:
            reasons["already_in_output"] += 1
            continue
        paths = {k: f"{WORK}/{u}.{k}.json" for k in ("mis", "orig", "upd", "q")}
        if not all(os.path.exists(paths[k]) for k in ("mis", "orig", "upd")):
            reasons["not_finished"] += 1
            continue
        spec1 = sm.parse_spec(_read(paths["mis"]))
        spec_orig = sm.parse_spec(_read(paths["orig"]))
        upd = sm.parse_spec(_read(paths["upd"]))
        if spec1 is None or spec_orig is None or upd is None:
            reasons["unparseable"] += 1
            continue
        spec2 = merge_specs(spec1, upd)
        i_o, i_1, i_2 = (T.numeric_index(x) for x in (spec_orig, spec1, spec2))
        ok, _ = T.covers_all_values(i_o, i_2)
        if not ok:
            reasons["answers_not_landed"] += 1
            continue
        if "conflict" in meta["config_name"] and not T.preserved_wrong_value(i_o, i_1):
            reasons["teacher_corrected_conflict"] += 1
            continue
        if not T.update_took_effect(spec1, spec2):
            reasons["update_no_effect"] += 1
            continue
        un = unresolved_fields(spec1)
        qa = _read(f"{WORK}/{u}.qa.txt")
        mis = _read(f"{WORK}/{u}.mis_prompt.txt")
        common = {"uid": u, "kind": "misleading", "config_name": meta["config_name"],
                  "k": meta["k"], "teacher": TEACHER_TAG}
        recs = [{**common, "skill": "extract_update",
                 "messages": T.build_extract_update_record(sm, spec1, spec2, mis, qa, un)}]
        if un:
            qs = sm.parse_questions(_read(paths["q"])) if os.path.exists(paths["q"]) else []
            if (not qs or not T.questions_grounded(qs, spec1)
                    or any(T.question_leaks_value(q) for q in qs)):
                reasons["teacher_questions_replaced"] += 1
                qs = template_questions(un, max_questions=5)
            qs = qs[:len(un) + 1]
            if qs and T.questions_grounded(qs, spec1):
                recs.append({**common, "skill": "questions",
                             "messages": T.build_questions_record(sm, spec1, un, qs)})
            else:
                reasons["questions_ungrounded"] += 1
        for r in recs:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            written[r["skill"]] += 1
    out.close()
    print("written:", dict(written))
    print("reasons:", dict(reasons))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_chars", type=int, default=5000)
    s = sub.add_parser("stage2")
    s.add_argument("uid")
    sub.add_parser("build")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.n, a.seed, a.max_chars)
    elif a.cmd == "stage2":
        sys.exit(stage2(a.uid))
    else:
        build()
