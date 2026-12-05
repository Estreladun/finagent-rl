#!/usr/bin/env python3
"""Direct 24-thread AWS CloudFront CDN chunk downloader bypassing hf-mirror FileMetadataError."""

from __future__ import annotations

import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq


def fast_download(urls: list[str], out_path: str, workers: int = 24, chunk_mb: int = 4) -> None:
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 100_000:
        if out_path.endswith(".parquet"):
            try:
                pq.ParquetFile(out_path)
                print(f"[SKIP] already valid: {out_path}")
                return
            except Exception:
                pass
        else:
            print(f"[SKIP] already exists: {out_path}")
            return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    final_url, total = None, 0
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                final_url = resp.url
                cr = resp.headers.get("Content-Range", "")
                total = int(cr.split("/")[-1]) if "/" in cr else int(resp.headers["Content-Length"])
                if total > 1000:
                    break
        except Exception as exc:
            print(f"  probe failed ({u[:60]}...): {exc}")
    if not final_url or total <= 0:
        raise RuntimeError(f"Could not resolve download URL from {urls}")

    tmp_path = out_path + ".part"
    fd = os.open(tmp_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
    os.ftruncate(fd, total)

    step = chunk_mb * 1024 * 1024
    ranges = [(s, min(total - 1, s + step - 1)) for s in range(0, total, step)]
    done_bytes = 0
    t0 = time.time()

    def get_chunk(rng: tuple[int, int]) -> int:
        s, e = rng
        expect = e - s + 1
        for attempt in range(6):
            try:
                r = urllib.request.Request(
                    final_url,
                    headers={"Range": f"bytes={s}-{e}", "User-Agent": "Mozilla/5.0"},
                )
                data = urllib.request.urlopen(r, timeout=45).read()
                if len(data) == expect:
                    os.pwrite(fd, data, s)
                    return expect
            except Exception:
                time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Chunk {s}-{e} failed after 6 retries")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for got in pool.map(get_chunk, ranges):
                done_bytes += got
                dt = max(0.1, time.time() - t0)
                print(
                    f"\r  {os.path.basename(out_path)}: {done_bytes/1048576:.1f}/{total/1048576:.1f} MB "
                    f"({done_bytes/1048576/dt:.2f} MB/s)",
                    end="",
                    flush=True,
                )
        print()
    finally:
        os.close(fd)

    os.replace(tmp_path, out_path)


def main() -> None:
    targets = [
        (
            [
                "https://hf-mirror.com/datasets/kensho/DocFinQA/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
                "https://huggingface.co/datasets/kensho/DocFinQA/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            ],
            "/hy-tmp/raw_datasets/DocFinQA/train.parquet",
        ),
        (
            [
                "https://hf-mirror.com/datasets/kensho/DocFinQA/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
                "https://huggingface.co/datasets/kensho/DocFinQA/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
            ],
            "/hy-tmp/raw_datasets/DocFinQA/validation.parquet",
        ),
        (
            [
                "https://hf-mirror.com/datasets/kensho/DocFinQA/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
                "https://huggingface.co/datasets/kensho/DocFinQA/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
            ],
            "/hy-tmp/raw_datasets/DocFinQA/test.parquet",
        ),
        (
            [
                "https://hf-mirror.com/datasets/PatronusAI/financebench/resolve/main/financebench_merged.jsonl",
                "https://huggingface.co/datasets/PatronusAI/financebench/resolve/main/financebench_merged.jsonl",
            ],
            "/hy-tmp/finagent/backend/data/financebench_repo/financebench_open_source.jsonl",
        ),
    ]
    for urls, out in targets:
        fast_download(urls, out)

    for split in ("train", "validation", "test"):
        pf = pq.ParquetFile(f"/hy-tmp/raw_datasets/DocFinQA/{split}.parquet")
        print(f"[VERIFIED] {split}.parquet rows={pf.metadata.num_rows}")
    fb = Path("/hy-tmp/finagent/backend/data/financebench_repo/financebench_open_source.jsonl")
    print(f"[VERIFIED] financebench lines={sum(1 for x in fb.open(encoding='utf-8') if x.strip())}")


if __name__ == "__main__":
    main()
