import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, "/home/amdin/Pro-CAD")
from src.mesh_utils import cadquery_to_mesh

IMPROVED_PATH = "/home/amdin/Pro-CAD/dataset/improved.json"
TEST_PATH = "/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test"
OUT_DIR = "/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh"


def build_one(item):
    uid, code = item
    stl_path = os.path.join(OUT_DIR, f"{uid}.stl")
    if os.path.exists(stl_path) and os.path.getsize(stl_path) > 0:
        return "skipped"
    try:
        mesh = cadquery_to_mesh(code)
        mesh.export(stl_path)
        return "ok"
    except Exception as e:
        return f"fail:{e}"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    imp = json.load(open(IMPROVED_PATH))["samples"]
    code_by_uid = {s["uid"]: s["final_generated_code"] for s in imp if s.get("final_generated_code")}
    test = json.load(open(TEST_PATH))["samples"]
    test_uids = sorted({s["uid"] for s in test if s["uid"] in code_by_uid})

    items = [(u, code_by_uid[u]) for u in test_uids]
    print(f"Building reference STL meshes for {len(items)} test UIDs -> {OUT_DIR}", flush=True)
    t0 = time.time()
    ok = sk = fl = 0
    with mp.Pool(processes=6) as pool:
        for idx, r in enumerate(pool.imap_unordered(build_one, items, chunksize=8), 1):
            if r == "ok":
                ok += 1
            elif r == "skipped":
                sk += 1
            else:
                fl += 1
            if idx % 100 == 0 or idx == len(items):
                print(f"  [stl] {idx}/{len(items)} (ok={ok}, skipped={sk}, fail={fl}, {time.time()-t0:.1f}s)", flush=True)
    print(f"Done in {time.time() - t0:.1f}s: ok={ok}, skipped={sk}, failed={fl}", flush=True)


if __name__ == "__main__":
    main()
