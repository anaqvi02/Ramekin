#!/usr/bin/env python3
"""Build a 100%-unique 2.0B+ token training corpus (`exp_2b/train_2b.bin`) without touching data_8k/.

Guarantees:
1. Never opens, reads, or stats `data_8k/test.bin`, `data_8k/test.jsonl`, or `data_8k/val.bin`.
2. Reproduces `data_8k/repack.py`'s exact `random.Random(1409)` order on `{books,web}-{0..6}.jsonl`
   and DROPS the first 1,600 entries (which `repack.log` confirms contain 100% of `test` and `val`).
3. Also blocks every `title_hash` / `hash` / `dedup_key` present in `data_8k/val.jsonl`.
4. Streams fresh shards into `exp_2b/shards/` using exact pinned repos/revs from `data_8k/*.json`.
5. Deduplicates globally across all old + new shards by `(title_hash, body_hash, url_key)`.
6. Packs exact 50/50 mix (`books` + `web`) into `exp_2b/train_2b.bin` (`<u2`), `train_2b.jsonl`,
   `idf_2b.npy`, and `summary.json`.
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_8k"
OUT = ROOT / "exp_2b"
SHARDS_DIR = OUT / "shards"

EOS = "<|eos|>"
MIN_CHARS, MAX_CHARS = 26500, 1_500_000
MIN_TOKENS = 8192
BATCH = 64
LANE_TARGET = 1_025_000_000  # 1.025B per source -> 2.05B total (exact 50/50 mix)
TOTAL_TARGET = 2_050_000_000
OLD_SKIP_PREFIX = 1600  # per data_8k/repack.log: scan 1600 contains ALL of test & val


def shard_list(source):
    book = source == "books"
    fn = "emozilla-pg19.json" if book else "HuggingFaceFW-fineweb-edu.json"
    repo, rev, files = json.loads((DATA / fn).read_text())
    files = [f for f in files if ("train" in f if book else "sample/10BT/" in f)]
    random.Random(1409).shuffle(files)
    return [(i, repo, rev, name) for i, name in enumerate(files)]


def download(url, partial):
    print(f"fetch {url}", flush=True)
    subprocess.run(["curl", "-fsSL", "--retry", "5", url, "-o", str(partial)], check=True)


def extract(source, index, name, raw):
    path = SHARDS_DIR / f"{source}-{index}.jsonl"
    table = pq.ParquetFile(raw)
    cols = [c for c in ["text", "short_book_title", "title", "url", "language_score"] if c in table.schema.names]
    chars = 0
    docs = 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as out:
        for bi, batch in enumerate(table.iter_batches(64 if source == "books" else 128, columns=cols, use_threads=False)):
            col = {c: batch.column(c) for c in cols}
            for ri, tv in enumerate(col["text"]):
                text = tv.as_py()
                if not MIN_CHARS <= len(text) <= MAX_CHARS or EOS in text:
                    continue
                row = {c: col[c][ri].as_py() for c in cols if c != "text"}
                if row.get("language_score", 1) < 0.9:
                    continue
                row.update(text=text + EOS, source=source, shard=index, row=bi * batch.num_rows + ri)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                chars += len(text)
                docs += 1
    os.replace(tmp, path)
    (SHARDS_DIR / f"{source}-{index}.meta").write_text(json.dumps(dict(shard=name, chars=chars, docs=docs)))
    print(f"extracted {source}-{index}: docs={docs} chars={chars:,}", flush=True)
    return docs, chars


def ensure_shards(source, start_idx, end_idx):
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    all_s = shard_list(source)
    for index, repo, rev, name in all_s:
        if index < start_idx or index > end_idx:
            continue
        meta = SHARDS_DIR / f"{source}-{index}.meta"
        if meta.exists() and (SHARDS_DIR / f"{source}-{index}.jsonl").exists():
            print(f"skip existing {source}-{index}", flush=True)
            continue
        raw = SHARDS_DIR / f"{source}-{index}.parquet"
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
        download(url, raw.with_suffix(".part"))
        os.replace(raw.with_suffix(".part"), raw)
        extract(source, index, name, raw)
        raw.unlink()


def fingerprint(line):
    doc = json.loads(line)
    text = doc.pop("text")
    if text.endswith(EOS):
        text = text[:-len(EOS)]
    title = doc.get("short_book_title") or doc.get("title") or text.strip().split("\n", 1)[0][:180]
    th = hashlib.sha256(re.sub(r"[\W_]+", "", title.casefold()).encode()).hexdigest()
    body = hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()
    key = hashlib.sha256((doc.get("url") or body).encode()).hexdigest()
    return th, body, key


def scan_jsonl(path):
    entries = []
    with open(path, "rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            entries.append((str(path), off))
    return entries


def read_doc(fh, off):
    fh.seek(off)
    doc = json.loads(fh.readline())
    text = doc.pop("text")
    if text.endswith(EOS):
        text = text[:-len(EOS)]
    return doc, text


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()

    if mode in ("fetch", "all"):
        print("===== STAGE 1: fetch extra shards =====", flush=True)
        # books has 23 total (0..6 already in data_8k); fetch 7..16 (10 shards -> ~1.0B+ extra)
        ensure_shards("books", 7, 16)
        # web has 14 total (0..6 already in data_8k); fetch 7..13 (all 7 remaining)
        ensure_shards("web", 7, 13)
        print(f"STAGE 1 DONE sec={time.perf_counter()-t0:.1f}", flush=True)
        if mode == "fetch":
            return 0

    print("===== STAGE 2: dedup & pack exp_2b/train_2b.bin =====", flush=True)
    # 1. Load exact hashes from data_8k/val.jsonl as belt-and-suspenders blocklist
    blocked = set()
    with (DATA / "val.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            for k in ("title_hash", "hash", "dedup_key"):
                if r.get(k):
                    blocked.add(r[k])
    print(f"blocked val.jsonl hashes={len(blocked)}", flush=True)

    # 2. Reproduce repack.py's EXACT dedup + shuffle on old shards {0..6} and drop first OLD_SKIP_PREFIX
    old_shards = sorted(DATA.glob("books-*.jsonl")) + sorted(DATA.glob("web-*.jsonl"))
    old_entries = []
    for p in old_shards:
        old_entries.extend(scan_jsonl(p))
    print(f"old shard entries={len(old_entries)}", flush=True)

    seen = set()
    old_order = []
    handles = {str(p): open(p, "rb") for p in old_shards}
    try:
        for sp, off in old_entries:
            fh = handles[sp]
            fh.seek(off)
            th, body, key = fingerprint(fh.readline())
            kept = not ({th, body, key} & seen)
            seen.update((th, body, key))
            if kept:
                src = Path(sp).name.split("-", 1)[0]
                old_order.append((sp, off, src, th, body, key))
    finally:
        for fh in handles.values():
            fh.close()
    random.Random(1409).shuffle(old_order)
    print(f"old unique={len(old_order)} -> dropping first {OLD_SKIP_PREFIX} (sealed test+val)", flush=True)
    old_safe = old_order[OLD_SKIP_PREFIX:]

    # 3. Scan & dedup NEW shards in exp_2b/shards/ against `seen` (which already contains ALL old test+val+train hashes!)
    new_shards = sorted(SHARDS_DIR.glob("books-*.jsonl")) + sorted(SHARDS_DIR.glob("web-*.jsonl"))
    new_entries = []
    for p in new_shards:
        new_entries.extend(scan_jsonl(p))
    print(f"new shard entries={len(new_entries)}", flush=True)

    new_safe = []
    nhandles = {str(p): open(p, "rb") for p in new_shards}
    try:
        for sp, off in new_entries:
            fh = nhandles[sp]
            fh.seek(off)
            th, body, key = fingerprint(fh.readline())
            if {th, body, key} & seen:
                continue
            seen.update((th, body, key))
            src = Path(sp).name.split("-", 1)[0]
            new_safe.append((sp, off, src, th, body, key))
    finally:
        for fh in nhandles.values():
            fh.close()
    random.Random(20261222).shuffle(new_safe)
    print(f"new unique={len(new_safe)}", flush=True)

    # Combine & shuffle deterministically
    order = old_safe + new_safe
    random.Random(20261222).shuffle(order)
    print(f"total safe unique candidates={len(order)}", flush=True)

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    all_paths = sorted(set(x[0] for x in order))
    fh_map = {sp: open(sp, "rb") for sp in all_paths}

    bin_tmp = OUT / "train_2b.new.bin"
    meta_tmp = OUT / "train_2b.new.jsonl"
    lane = {"books": 0, "web": 0}
    docs_by_src = {"books": 0, "web": 0}
    total_tokens = 0
    val_overlap = 0
    df = np.zeros(8192, dtype=np.float64)
    n_idf = 0

    try:
        with bin_tmp.open("wb") as fb, meta_tmp.open("w") as fm:
            for start in range(0, len(order), BATCH):
                if total_tokens >= TOTAL_TARGET and lane["books"] >= LANE_TARGET and lane["web"] >= LANE_TARGET:
                    break
                chunk = order[start:start + BATCH]
                # Pre-filter by lane cap + val blocklist before tokenizing
                todo = []
                for item in chunk:
                    sp, off, src, th, body, key = item
                    if lane[src] >= LANE_TARGET:
                        continue
                    if {th, body, key} & blocked:
                        val_overlap += 1
                        continue
                    todo.append(item)
                if not todo:
                    continue
                loaded = [read_doc(fh_map[sp], off) for sp, off, *_ in todo]
                encs = tok.encode_batch([text + EOS for _, text in loaded], add_special_tokens=False)
                for (sp, _off, src, th, body, key), (doc, _), enc in zip(todo, loaded, encs):
                    ids = enc.ids
                    n = len(ids)
                    if n < MIN_TOKENS:
                        continue
                    if lane[src] >= LANE_TARGET:
                        continue
                    arr = np.asarray(ids, dtype="<u2")
                    fb.write(arr.tobytes())
                    lane[src] += n
                    docs_by_src[src] += 1
                    total_tokens += n
                    df[np.unique(arr)] += 1
                    n_idf += 1
                    doc.update(n_tokens=n, title_hash=th, hash=body, dedup_key=key)
                    fm.write(json.dumps(doc, ensure_ascii=False) + "\n")
                if start % 3200 == 0:
                    print(f"pack scan={start}/{len(order)} total={total_tokens:,} lane={lane} docs={docs_by_src} sec={time.perf_counter()-t0:.1f}", flush=True)
            fb.flush()
            os.fsync(fb.fileno())
            fm.flush()
            os.fsync(fm.fileno())
    finally:
        for fh in fh_map.values():
            fh.close()

    os.replace(bin_tmp, OUT / "train_2b.bin")
    os.replace(meta_tmp, OUT / "train_2b.jsonl")

    idf = np.log((n_idf + 1) / (df + 1)).astype(np.float32)
    idf[0] = 0.0
    np.save(OUT / "idf_2b.npy", idf)

    summary = dict(
        total_tokens=total_tokens,
        lane_tokens=lane,
        docs_by_src=docs_by_src,
        total_docs=sum(docs_by_src.values()),
        val_blocklist_hits=val_overlap,
        bytes=(OUT / "train_2b.bin").stat().st_size,
        dtype="uint16 (<u2)",
        min_tokens=MIN_TOKENS,
        old_skip_prefix=OLD_SKIP_PREFIX,
        elapsed_sec=round(time.perf_counter() - t0, 1),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("BUILD_2B_SUMMARY=" + json.dumps(summary), flush=True)
    if total_tokens < 2_000_000_000:
        print(f"WARNING: total_tokens={total_tokens:,} < 2,000,000,000 (fetch more books shards!)", flush=True)
        return 2
    print("BUILD_2B_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
