"""Evaluate paired recall scenes from last-token correct-minus-foil margins."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch


def load(name):
    if name in ('g27', 'g28', 'g29', 'g210', 'g30'):
        mod = __import__(name)
        model = mod.build(torch.from_numpy(np.load('data_8k/idf.npy')).float(), 'cuda')
    else:
        import baselines
        model = baselines.build(name, 'cuda')
    ck = torch.load(f'checkpoints/{name}.pt', map_location='cuda', weights_only=False)
    model.load_state_dict(ck['model'])
    return model.eval()


@torch.no_grad()
def forward_last_logits(model, name, x):
    """Run x [B, L] (chunked by 2048 for g27, full or chunked for baselines) and return [B, V] FP32 logits at last pos."""
    B, L = x.shape
    if name in ('g27', 'g28', 'g29', 'g210', 'g30'):
        state = None
        buf = torch.zeros((B, 256), dtype=torch.long, device=x.device)
        for start in range(0, L, 256):
            end = min(start + 256, L)
            n = end - start
            buf.zero_()
            buf[:, :n] = x[:, start:end]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, state = model.logits(buf, state)
        return logits[:, n - 1].float()
    else:
        # For L <= 32768 single call; for L > 32768 chunk by 32768 with cache (or single call for AR if fits).
        if L <= 32768:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, _ = model.logits(x)
            return logits[:, -1].float()
        state = None
        for start in range(0, L, 32768):
            end = min(start + 32768, L)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, state = model.logits(x[:, start:end], state)
        return logits[:, -1].float()


@torch.no_grad()
def margins(model, name, rows):
    width = max(len(r[0]) for r in rows)
    bs = 64 if name in ('g27', 'g28', 'g29', 'g210', 'g30') else (1 if width >= 32768 else (4 if width >= 8192 else 8))
    gaps = []
    for chunk in range(0, len(rows), bs):
        batch = rows[chunk:chunk + bs]
        x = torch.tensor([r[0] for r in batch], dtype=torch.long, device='cuda')
        z = forward_last_logits(model, name, x)
        pick = torch.tensor([[r[1], r[2]] for r in batch], device='cuda')
        v = z.gather(-1, pick)
        gaps.extend((v[:, 0] - v[:, 1]).cpu().tolist())
    return gaps


if __name__ == '__main__':
    import recall
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    tok = Tokenizer.from_file('data_8k/tokenizer.json')
    Path('eval').mkdir(exist_ok=True)
    for name in args.names:
        model = load(name)
        results = {}
        for label, rows in recall.conditions(tok):
            if args.limit:
                rows = rows[:args.limit]
            try:
                results[label] = recall.scores(margins(model, name, rows))
                r = results[label]
                print(name, label, f"S={r['S']:.3f} |B|={r['absB']:.3f} both={r['both']}/{r['pairs']}", flush=True)
            except torch.OutOfMemoryError as err:
                results[label] = dict(oom=True, error=str(err).splitlines()[0])
                print(name, label, 'OOM', flush=True)
                torch.cuda.empty_cache()
        Path(f'eval/recall-{name}.json').write_text(json.dumps(results, indent=1))
        del model
        torch.cuda.empty_cache()
    print('DONE')
