"""
Build ground-truth STL meshes only for the UIDs referenced by a ProCAD
misleading-samples JSON (or the train/val/test split file).

The HF dataset BBexist/ProCAD ships JSON only; Chamfer evaluation needs
{uid}.stl files produced from DeepCAD cad_json via src/preprocessing.py.
Tessellating every DeepCAD model is slow, so this script restricts the build
to the UIDs the experiment actually uses.

Requirements:
  - DeepCAD repo cloned at $DEEPCAD_PATH (default ./data/DeepCAD), which
    provides cadlib/
  - DeepCAD cad_json data extracted under
    $DATA_ROOT/DeepCAD/dataset/data/cad_json/<xxxx>/<uid>.json

Usage:
    python build_meshes_for_split.py \
        --samples_json dataset/selected_misleading_samples_test \
        --output_dir ./data/text2cad/deepcad_mesh \
        --n_jobs 8

The output dir is what pipeline.py reads via $GT_MESH_DIR.
"""

import argparse
import glob
import json
import os

from joblib import Parallel, delayed

from src.preprocessing import process_one, uid_to_json_path, JSON_DIR


def _uids_from_samples(path: str):
    with open(path, "r") as f:
        data = json.load(f)
    uids = {s.get("uid") for s in data.get("samples", []) if s.get("uid")}
    return uids


def _uids_from_split(path: str):
    with open(path, "r") as f:
        data = json.load(f)
    uids = set()

    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "uid" and isinstance(v, str):
                    uids.add(v)
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)

    _walk(data)
    return uids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples_json", action="append", default=[],
                    help="ProCAD misleading-samples JSON (repeatable)")
    ap.add_argument("--split_json", default=None,
                    help="train_val_test.json-style UID split file")
    ap.add_argument("--json_dir", default=JSON_DIR,
                    help="DeepCAD cad_json directory")
    ap.add_argument("--output_dir",
                    default=os.environ.get("GT_MESH_DIR",
                                           "./data/text2cad/deepcad_mesh"))
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N missing UIDs (debug)")
    args = ap.parse_args()

    uids = set()
    for p in args.samples_json:
        uids |= _uids_from_samples(p)
    if args.split_json:
        uids |= _uids_from_split(args.split_json)
    uids = sorted(uids)

    os.makedirs(args.output_dir, exist_ok=True)
    existing = {os.path.splitext(f)[0]
                for f in os.listdir(args.output_dir) if f.endswith(".stl")}
    missing = [u for u in uids if u not in existing]
    if args.limit:
        missing = missing[:args.limit]

    print(f"UIDs referenced: {len(uids)}, already built: "
          f"{len(uids) - len(missing)}, to build: {len(missing)}")

    # fail fast if DeepCAD cad_json is absent
    if missing and not os.path.exists(uid_to_json_path(missing[0], args.json_dir)):
        raise SystemExit(
            f"DeepCAD cad_json not found (looked for "
            f"{uid_to_json_path(missing[0], args.json_dir)}). Clone DeepCAD and "
            f"extract its cad_json dataset, or set DEEPCAD_PATH / DATA_ROOT.")

    results = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(process_one)(uid, args.json_dir, args.output_dir)
        for uid in missing
    )
    if results:
        ok = sum(r["status"] == "success" for r in results)
        skipped = sum(r["status"] == "skipped" for r in results)
        failed = sum(r["status"] == "failed" for r in results)
        print(f"\nSuccess: {ok}  Skipped: {skipped}  Failed: {failed}")
        print(f"Output: {args.output_dir}")
        stls = glob.glob(os.path.join(args.output_dir, "*.stl"))
        print(f"Total STLs in dir: {len(stls)}")


if __name__ == "__main__":
    main()
