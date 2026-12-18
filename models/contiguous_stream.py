"""Contiguous document-aware stream for chunked 8k TBPTT (resets strictly on <|eos|>)."""
import json
from pathlib import Path
import numpy as np
import torch


class ContiguousChunkStream:
    """Packs dataset rows into B independent contiguous streams with monotonic doc_id tracking."""

    def __init__(self, pack_root: Path, batch: int, chunk: int, eos_id: int = 2, pad_id: int = 0):
        m = json.loads((pack_root / "pack.json").read_bytes())
        n = m["rows"]
        self.rows = np.memmap(pack_root / "rows.u16", dtype="<u2", mode="r", shape=(n, 256))
        self.order = np.load(pack_root / "order.npy", mmap_mode="r", allow_pickle=False)
        self.batch, self.chunk, self.eos, self.pad = batch, chunk, eos_id, pad_id
        # Flatten non-pad tokens per stream shard cleanly on demand via per-stream row cursors
        self.n_rows = n
        self.shard = n // batch
        self.row_idx = [b * self.shard for b in range(batch)]
        self.buf = [np.empty(0, dtype=np.int64) for _ in range(batch)]
        self.doc_ids = np.zeros(batch, dtype=np.int64)
        self.last_eos = np.ones(batch, dtype=np.bool_)  # start of stream = fresh doc

    def _refill(self, b: int, need: int):
        parts = [self.buf[b]]
        have = len(self.buf[b])
        while have < need:
            r = self.rows[self.order[self.row_idx[b]]]
            self.row_idx[b] = (self.row_idx[b] + 1) % self.n_rows
            if self.row_idx[b] == b * self.shard:
                # Stream wrapped: insert EOS boundary so state never leaks across wrap
                parts.append(np.array([self.eos], dtype=np.int64))
                have += 1
            valid = r[r != self.pad].astype(np.int64)
            parts.append(valid)
            have += len(valid)
        self.buf[b] = np.concatenate(parts)

    def draw_chunk(self):
        """Returns (x [B, chunk], y [B, chunk], seg [B, chunk], prev_seg [B])."""
        x = torch.empty((self.batch, self.chunk), dtype=torch.long)
        y = torch.empty((self.batch, self.chunk), dtype=torch.long)
        seg = torch.empty((self.batch, self.chunk), dtype=torch.int32)
        prev_seg = torch.from_numpy(self.doc_ids.copy()).to(torch.int32)
        for b in range(self.batch):
            self._refill(b, self.chunk + 1)
            toks = self.buf[b][: self.chunk + 1]
            self.buf[b] = self.buf[b][self.chunk :]
            x[b] = torch.from_numpy(toks[:-1])
            y[b] = torch.from_numpy(toks[1:])
            is_eos = (toks[:-1] == self.eos)
            # Increment monotonic doc_id whenever <|eos|> appears so state resets strictly at <|eos|>
            cumsum = np.cumsum(is_eos, dtype=np.int64)
            seg[b] = torch.from_numpy(self.doc_ids[b] + cumsum).to(torch.int32)
            self.doc_ids[b] += int(cumsum[-1])
        y.masked_fill_(x.eq(self.eos) | x.eq(self.pad), -100)
        return x, y, seg, prev_seg
