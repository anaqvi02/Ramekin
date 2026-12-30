"""Val-Dev only evaluation. Produces NLL position bins with paired 95% document bootstrap CIs vs AR++."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch

SEED = 1409
BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]


def load_model(name):
    if name in ('g27', 'g28', 'g29', 'g210', 'g30'):
        mod = __import__(name)
        m = mod.build(torch.from_numpy(np.load('data_8k/idf.npy')).float(), 'cuda')
    else:
        import baselines
        m = baselines.build(name, 'cuda')
    ck = torch.load(f'checkpoints/{name}.pt', map_location='cuda', weights_only=False)
    m.load_state_dict(ck['model'])
    return m.eval()


@torch.no_grad()
def doc_bin_losses(model, name, doc_tokens, device='cuda'):
    """Score a single document (starting with EOS=0, no trailing EOS) up to 32768 target tokens."""
    max_len = min(len(doc_tokens), 32769)
    seq = torch.from_numpy(doc_tokens[:max_len].astype(np.int64)).to(device)
    n_targets = max_len - 1
    sums = np.zeros(len(BINS), dtype=np.float64)
    counts = np.zeros(len(BINS), dtype=np.int64)

    # Fixed chunk width (padded on the last chunk, unscored past n) so torch.compile compiles ONCE.
    chunk = 256 if name in ('g27', 'g28', 'g29', 'g210', 'g30') else 4096
    state = None
    buf = torch.zeros((1, chunk), dtype=torch.long, device=device)
    for start in range(0, n_targets, chunk):
        end = min(start + chunk, n_targets)
        n = end - start
        if name in ('g27', 'g28', 'g29', 'g210', 'g30'):
            buf.zero_()
            buf[0, :n] = seq[start:end]
            x = buf
        else:
            x = seq[start:end].unsqueeze(0)
        y = seq[start + 1:end + 1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, state = model.logits(x, state)
        z = logits[0, :n].float()
        loss = torch.nn.functional.cross_entropy(z, y, reduction='none').double().cpu().numpy()
        positions = np.arange(start, end)
        for bi, (lo, hi) in enumerate(BINS):
            mask = (positions >= lo) & (positions < hi)
            if mask.any():
                sums[bi] += loss[mask].sum()
                counts[bi] += int(mask.sum())
    return sums, counts


def load_val_docs(max_docs=64):
    val = np.fromfile('data_8k/val.bin', dtype='<u2')
    if (val == 0).sum() < 2 or val.max() >= 8192:
        raise ValueError('invalid validation tokens')
    eos_pos = np.flatnonzero(val == 0)
    docs = []
    for i in range(len(eos_pos) - 1):
        a, b = int(eos_pos[i]), int(eos_pos[i + 1])
        if b - a - 1 >= 8192:
            docs.append(val[a:b])
        if len(docs) >= max_docs:
            break
    if not docs:
        raise ValueError('no val docs >= 8192 tokens')
    return docs


def summarize_and_compare(eval_dir: Path, names):
    data = {n: json.loads((eval_dir / f'nll-{n}.json').read_text()) for n in names}
    rng = np.random.default_rng(SEED)
    summary = {}
    ar_docs = data.get('ar', {}).get('per_doc')
    for name in names:
        per_doc = data[name]['per_doc']
        n_docs = len(per_doc)
        rows = []
        for bi, (lo, hi) in enumerate(BINS):
            s = np.array([d['sums'][bi] for d in per_doc], dtype=np.float64)
            c = np.array([d['counts'][bi] for d in per_doc], dtype=np.int64)
            valid = c > 0
            if not valid.any():
                rows.append(dict(lo=lo, hi=hi, nll=None, tokens=0, docs=0))
                continue
            sv, cv = s[valid], c[valid]
            point = float(sv.sum() / cv.sum())
            idx = rng.integers(0, len(sv), size=(2000, len(sv)))
            boot = sv[idx].sum(axis=1) / cv[idx].sum(axis=1)
            row = dict(
                lo=lo, hi=hi, nll=point,
                ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                tokens=int(cv.sum()), docs=int(valid.sum()),
            )
            if ar_docs is not None and name != 'ar':
                s_ar = np.array([d['sums'][bi] for d in ar_docs], dtype=np.float64)[valid]
                c_ar = np.array([d['counts'][bi] for d in ar_docs], dtype=np.int64)[valid]
                diff_pt = float(sv.sum() / cv.sum() - s_ar.sum() / c_ar.sum())
                boot_diff = sv[idx].sum(axis=1) / cv[idx].sum(axis=1) - s_ar[idx].sum(axis=1) / c_ar[idx].sum(axis=1)
                row['diff_vs_ar'] = diff_pt
                row['diff_vs_ar_ci95'] = [float(np.quantile(boot_diff, 0.025)), float(np.quantile(boot_diff, 0.975))]
            rows.append(row)
        summary[name] = dict(docs=n_docs, bins=rows)
    (eval_dir / 'nll-summary.json').write_text(json.dumps(summary, indent=2))
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+')
    parser.add_argument('--docs', type=int, default=64)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    eval_dir = Path('eval')
    eval_dir.mkdir(exist_ok=True)
    docs = load_val_docs(args.docs)
    n32 = sum(1 for d in docs if len(d) - 1 >= 32768)
    print(f'Loaded {len(docs)} val docs ({n32} >= 32768 tok), total {sum(len(d)-1 for d in docs):,} tokens', flush=True)
    for name in args.names:
        out = eval_dir / f'nll-{name}.json'
        if out.exists() and not args.force:
            print('skip', name, flush=True)
            continue
        torch.manual_seed(SEED)
        m = load_model(name)
        per_doc = []
        t0 = time.monotonic()
        for i, doc in enumerate(docs):
            try:
                sums, counts = doc_bin_losses(m, name, doc)
                per_doc.append(dict(doc=i, length=int(len(doc) - 1), sums=sums.tolist(), counts=counts.tolist()))
            except torch.OutOfMemoryError as err:
                print(f'OOM {name} doc {i} len {len(doc)-1}: {err}', flush=True)
                per_doc.append(dict(doc=i, length=int(len(doc) - 1), sums=[0.0]*len(BINS), counts=[0]*len(BINS), oom=True))
                torch.cuda.empty_cache()
            if (i + 1) % 8 == 0 or i == 0 or i + 1 == len(docs):
                print(f'{name} doc {i+1}/{len(docs)} elapsed={time.monotonic()-t0:.1f}s', flush=True)
        out.write_text(json.dumps(dict(name=name, docs=len(docs), per_doc=per_doc), indent=1))
        del m
        torch.cuda.empty_cache()
    if all((eval_dir / f'nll-{n}.json').exists() for n in args.names):
        summarize_and_compare(eval_dir, args.names)
