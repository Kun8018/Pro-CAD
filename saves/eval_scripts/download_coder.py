import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

REPO = "BBexist/ProCAD-coder"
LOCAL_DIR = "/home/amdin/Pro-CAD/models/ProCAD-coder"
SHARDS = [
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
]
SEG_SIZE = 16 * 1024 * 1024  # 16 MiB segments
WORKERS = 8


def get_remote_size(url):
    for attempt in range(1, 10):
        try:
            r = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=30, allow_redirects=True)
            r.raise_for_status()
            cr = r.headers.get("Content-Range", "")
            if "/" in cr:
                return int(cr.split("/")[-1])
            return int(r.headers["Content-Length"])
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] size probe retry {attempt}: {e}", flush=True)
            time.sleep(3)
    raise RuntimeError(f"Could not get size for {url}")


def download_shard_multistream(filename):
    final_path = os.path.join(LOCAL_DIR, filename)
    part_path = final_path + ".part"
    meta_path = final_path + ".ranges.json"

    if os.path.exists(final_path) and os.path.getsize(final_path) > 1_000_000_000:
        print(f"[{time.strftime('%H:%M:%S')}] {filename} already complete, skipping.", flush=True)
        return

    url = f"https://huggingface.co/{REPO}/resolve/main/{filename}"
    total_size = get_remote_size(url)

    # Preserve contiguous prefix already downloaded by earlier single-stream run
    done_ranges = set()
    if os.path.exists(meta_path):
        done_ranges = set(json.load(open(meta_path))["done"])
        prefix_bytes = json.load(open(meta_path)).get("prefix_bytes", 0)
    else:
        prefix_bytes = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        # round down to safety margin of 1 MiB
        prefix_bytes = max(0, prefix_bytes - 1024 * 1024)

    fd = os.open(part_path, os.O_CREAT | os.O_RDWR, 0o664)
    os.ftruncate(fd, total_size)

    segments = []
    idx = 0
    pos = prefix_bytes
    while pos < total_size:
        end = min(pos + SEG_SIZE - 1, total_size - 1)
        segments.append((idx, pos, end))
        pos = end + 1
        idx += 1

    todo = [s for s in segments if s[0] not in done_ranges]
    already_bytes = prefix_bytes + sum((e - s + 1) for (i, s, e) in segments if i in done_ranges)
    print(
        f"[{time.strftime('%H:%M:%S')}] {filename}: total {total_size/(1024**2):.1f} MiB, "
        f"preserved {already_bytes/(1024**2):.1f} MiB, remaining {len(todo)}/{len(segments)} segments ({WORKERS} threads)",
        flush=True,
    )

    lock = threading.Lock()
    bytes_done = already_bytes
    t0 = time.time()
    new_bytes = 0

    def fetch_seg(seg):
        nonlocal bytes_done, new_bytes
        seg_id, start, end = seg
        expected = end - start + 1
        for attempt in range(1, 20):
            try:
                buf = bytearray()
                cur = start
                with requests.get(
                    url,
                    headers={"Range": f"bytes={cur}-{end}"},
                    stream=True,
                    timeout=45,
                    allow_redirects=True,
                ) as r:
                    if r.status_code not in (200, 206):
                        r.raise_for_status()
                    for chunk in r.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            buf.extend(chunk)
                if len(buf) != expected:
                    raise IOError(f"short read {len(buf)} != {expected}")
                os.pwrite(fd, bytes(buf), start)
                with lock:
                    done_ranges.add(seg_id)
                    bytes_done += expected
                    new_bytes += expected
                    if len(done_ranges) % 8 == 0 or len(done_ranges) == len(segments):
                        with open(meta_path, "w") as mf:
                            json.dump({"prefix_bytes": prefix_bytes, "done": sorted(done_ranges)}, mf)
                        dt = max(time.time() - t0, 0.1)
                        spd = (new_bytes / (1024**2)) / dt
                        pct = 100.0 * bytes_done / total_size
                        print(
                            f"[{time.strftime('%H:%M:%S')}] {filename}: "
                            f"{bytes_done/(1024**2):.0f}/{total_size/(1024**2):.0f} MiB ({pct:.1f}%, {spd:.2f} MiB/s)",
                            flush=True,
                        )
                return
            except Exception as e:
                if attempt == 20:
                    raise
                time.sleep(min(2 * attempt, 15))

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = [pool.submit(fetch_seg, s) for s in todo]
            for fut in as_completed(futs):
                fut.result()
    finally:
        os.close(fd)

    os.rename(part_path, final_path)
    if os.path.exists(meta_path):
        os.remove(meta_path)
    print(f"[{time.strftime('%H:%M:%S')}] COMPLETED {filename}!", flush=True)


def main():
    for s in SHARDS:
        download_shard_multistream(s)
    print(f"[{time.strftime('%H:%M:%S')}] ALL PROCAD-CODER SHARDS READY!", flush=True)


if __name__ == "__main__":
    main()
