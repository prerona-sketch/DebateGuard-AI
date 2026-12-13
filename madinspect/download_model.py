"""Resumable parallel download of Qwen2.5-0.5B-Instruct weights.

A single connection to the Hugging Face CDN is very slow on this network.
Parallel range requests are substantially faster. Tokenizer files are copied
from the existing Hugging Face cache.
"""

import glob
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors"
TOTAL = 988097824
WORKERS = 8
DEST_DIR = os.path.join(os.path.expanduser("~"), ".cache", "mad-mm", "Qwen2.5-0.5B-Instruct")
DEST = os.path.join(DEST_DIR, "model.safetensors")


def copy_tokenizer():
    pattern = os.path.join(
        os.path.expanduser("~"),
        ".cache", "huggingface", "hub",
        "models--Qwen--Qwen2.5-0.5B-Instruct", "snapshots", "*",
    )
    snaps = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    if not snaps:
        raise SystemExit("Tokenizer snapshot not found. Run a Hugging Face download of the config files first.")
    snap = snaps[0]
    os.makedirs(DEST_DIR, exist_ok=True)
    for name in os.listdir(snap):
        src = os.path.join(snap, name)
        if os.path.isfile(src) and name != "model.safetensors":
            shutil.copy2(src, os.path.join(DEST_DIR, name))
    print(f"Copied tokenizer files from {snap}", flush=True)


def download_part(item):
    index, start, end = item
    part = f"{DEST}.part{index}"
    expected = end - start + 1
    for attempt in range(8):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > expected:
            os.remove(part)
            have = 0
        if have == expected:
            return
        req_start = start + have
        request = urllib.request.Request(
            URL,
            headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={req_start}-{end}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "ab") as handle:
                status = getattr(response, "status", None)
                if status != 206:
                    raise RuntimeError(f"expected HTTP 206, got {status}")
                while True:
                    buf = response.read(256 * 1024)
                    if not buf:
                        break
                    handle.write(buf)
        except Exception as exc:
            print(f"part {index} retry {attempt + 1}: {exc}", flush=True)
            time.sleep(2)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have != expected:
        raise SystemExit(f"part {index} incomplete: {have} != {expected}")


def main():
    os.makedirs(DEST_DIR, exist_ok=True)
    copy_tokenizer()
    if os.path.exists(DEST) and os.path.getsize(DEST) == TOTAL:
        print(DEST, flush=True)
        return
    chunk = (TOTAL + WORKERS - 1) // WORKERS
    ranges = []
    for index in range(WORKERS):
        start = index * chunk
        end = min(TOTAL - 1, (index + 1) * chunk - 1)
        if start <= end:
            ranges.append((index, start, end))
    print(f"Downloading {TOTAL} bytes with {len(ranges)} connections", flush=True)
    started = time.time()
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futures = [pool.submit(download_part, item) for item in ranges]
        while any(not future.done() for future in futures):
            got = 0
            for index, start, end in ranges:
                part = f"{DEST}.part{index}"
                if os.path.exists(part):
                    got += os.path.getsize(part)
            elapsed = max(time.time() - started, 1e-6)
            print(
                f"downloaded {got / 1024 / 1024:.1f} / {TOTAL / 1024 / 1024:.1f} MB "
                f"({got / 1024 / 1024 / elapsed:.2f} MB/s)",
                flush=True,
            )
            time.sleep(10)
        for future in futures:
            future.result()
    with open(DEST, "wb") as out:
        for index, start, end in ranges:
            part = f"{DEST}.part{index}"
            expected = end - start + 1
            size = os.path.getsize(part)
            if size != expected:
                raise SystemExit(f"part {index} size {size} != {expected}")
            with open(part, "rb") as handle:
                shutil.copyfileobj(handle, out, length=1024 * 1024)
    if os.path.getsize(DEST) != TOTAL:
        raise SystemExit(f"final size {os.path.getsize(DEST)} != {TOTAL}")
    for index, _, _ in ranges:
        os.remove(f"{DEST}.part{index}")
    print(DEST, flush=True)


if __name__ == "__main__":
    main()
