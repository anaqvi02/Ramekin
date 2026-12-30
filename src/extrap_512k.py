"""Extreme-length extrapolation & decode/memory test: 64k, 128k, 256k, 512k for g2.7 vs AR++."""
import json
import time
from pathlib import Path
import numpy as np
import torch

BINS = [
    (0, 8192), (8192, 32768), (32768, 65536),
    (65536, 131072), (131072, 262144), (262144, 524288),
]


def load_model(name):
    if name == 'g27':
        import g27
        m = g27.build(torch.from_numpy(np.load('data_8k/idf.npy')).float(), 'cuda')
    else:
        import baselines
        m = baselines.build(name, 'cuda')
    ck = torch.load(f'checkpoints/{name}.pt', map_location='cuda', weights_only=False)
    m.load_state_dict(ck['model'])
    return m.eval()


def state_bytes(state):
    if state is None:
        return 0
    if isinstance(state, torch.Tensor):
        return state.numel() * state.element_size()
    if isinstance(state, dict):
        return sum(state_bytes(v) for v in state.values())
    if isinstance(state, (list, tuple)):
        return sum(state_bytes(v) for v in state)
    return 0


@torch.no_grad()
def eval_nll_long(model, name, docs):
    """Score longest Val-Dev books (up to 353k+ tokens) in bins up to 512k."""
    sums = np.zeros(len(BINS), dtype=np.float64)
    counts = np.zeros(len(BINS), dtype=np.int64)
    per_doc = []
    chunk = 256 if name == 'g27' else 4096
    buf = torch.zeros((1, chunk), dtype=torch.long, device='cuda')
    for di, doc in enumerate(docs):
        n_targets = len(doc) - 1
        seq = torch.from_numpy(doc.astype(np.int64)).cuda()
        ds = np.zeros(len(BINS), dtype=np.float64)
        dc = np.zeros(len(BINS), dtype=np.int64)
        state = None
        oom_err = None
        try:
            for start in range(0, n_targets, chunk):
                end = min(start + chunk, n_targets)
                n = end - start
                if name == 'g27':
                    buf.zero_()
                    buf[0, :n] = seq[start:end]
                    x = buf
                else:
                    x = seq[start:end].unsqueeze(0)
                y = seq[start + 1:end + 1]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, state = model.logits(x, state)
                loss = torch.nn.functional.cross_entropy(
                    logits[0, :n].float(), y, reduction='none'
                ).double().cpu().numpy()
                pos = np.arange(start, end)
                for bi, (lo, hi) in enumerate(BINS):
                    mask = (pos >= lo) & (pos < hi)
                    if mask.any():
                        ds[bi] += loss[mask].sum()
                        dc[bi] += int(mask.sum())
        except torch.OutOfMemoryError as err:
            oom_err = str(err).splitlines()[0]
            torch.cuda.empty_cache()
        sums += ds
        counts += dc
        per_doc.append(dict(doc=di, length=int(n_targets), sums=ds.tolist(), counts=dc.tolist(), oom=oom_err))
        print(f'[NLL {name}] doc {di+1}/{len(docs)} len={n_targets:,} oom={oom_err} '
              f'bins={[round(ds[i]/dc[i], 3) if dc[i] else None for i in range(len(BINS))]}', flush=True)
    summary = [
        dict(lo=lo, hi=hi, nll=(float(sums[i]/counts[i]) if counts[i] else None), tokens=int(counts[i]))
        for i, (lo, hi) in enumerate(BINS)
    ]
    return dict(summary=summary, per_doc=per_doc)


@torch.no_grad()
def eval_decode_512k(model, name, lengths=(65536, 131072, 262144, 524288), steps=16):
    """Prefill to L (chunked), then time 16 steady-state B=1 decode steps + state bytes + peak VRAM."""
    results = {}
    chunk = 256 if name == 'g27' else 8192
    for L in lengths:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            state = None
            buf = torch.randint(1, 8192, (1, chunk), device='cuda')
            # Prefill L tokens in fixed chunks
            t_pre = time.perf_counter()
            for _ in range(L // chunk):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    _, state = model.logits(buf, state)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t_pre
            s_bytes = state_bytes(state)

            # Steady-state B=1 decode (16 steps; g27 re-evaluates its 256-tok window or 1-tok chunk)
            step_tok = torch.randint(1, 8192, (1, 1), device='cuda')
            if name == 'g27':
                # Warmup 1 step then time 16 single-token calls (padded to 16 inside g27.compute)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    _, state = model.logits(step_tok, state)
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    _, state = model.logits(step_tok, state)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            results[str(L)] = dict(
                prefill_s=round(prefill_s, 3),
                decode_tok_s=round(steps / dt, 2),
                state_bytes=int(s_bytes),
                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                oom=False,
            )
        except torch.OutOfMemoryError as err:
            results[str(L)] = dict(oom=True, error=str(err).splitlines()[0])
            torch.cuda.empty_cache()
        print(f'[DECODE {name}] L={L:,} -> {results[str(L)]}', flush=True)
    return results


if __name__ == '__main__':
    import sys
    names = sys.argv[1:] or ['g27', 'ar']
    val = np.fromfile('data_8k/val.bin', dtype='<u2')
    eos = np.flatnonzero(val == 0)
    docs = [val[int(eos[i]):int(eos[i+1])] for i in range(len(eos)-1)]
    docs.sort(key=len, reverse=True)
    top_docs = docs[:5]  # top 5 longest books: 353k, 331k, 308k, 305k, 303k tokens!
    print('Top 5 Val-Dev books:', [len(d)-1 for d in top_docs], flush=True)

    out_path = Path('eval/extrap_512k.json')
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in names:
        m = load_model(name)
        nll_res = eval_nll_long(m, name, top_docs)
        dec_res = eval_decode_512k(m, name)
        out[name] = dict(nll=nll_res, decode=dec_res)
        out_path.write_text(json.dumps(out, indent=2))
        del m
        torch.cuda.empty_cache()
    print('DONE eval/extrap_512k.json for', names, flush=True)
