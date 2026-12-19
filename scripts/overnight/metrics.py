"""Validation-only overnight metrics for the instrumented CAM variants."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

import recall

DATA = Path(__file__).resolve().parents[2] / 'data_8k'
QUICK = {'neutral_L1024', 'neutral_L4096', 'neutral_L8192', 'neutral_L32768',
         'correction_L914', 'competing_L8192'}
CHUNK = 256


@lru_cache(maxsize=1)
def _documents():
    val = np.fromfile(DATA / 'val.bin', dtype='<u2')
    eos = np.flatnonzero(val == 0)
    starts = np.flatnonzero(np.diff(eos) > 8192)[:64]
    docs = [torch.tensor(val[eos[i]:min(eos[i + 1], eos[i] + 32769)].astype(np.int64))
            for i in starts]
    return sorted(docs, key=len)


def _validation(model, device):
    docs = _documents()
    sums = torch.zeros(3, dtype=torch.float64, device=device)
    counts = torch.zeros_like(sums)
    for start in range(0, len(docs), 16):
        batch = docs[start:start + 16]
        lengths = torch.tensor([len(doc) - 1 for doc in batch], device=device)
        width = ((len(batch[-1]) - 2) // CHUNK + 1) * CHUNK
        tokens = torch.zeros(len(batch), width + 1, dtype=torch.long)
        for i, doc in enumerate(batch):
            tokens[i, :len(doc)] = doc
        tokens = tokens.to(device)
        state = None
        positions = torch.arange(CHUNK, device=device)
        for s in range(0, width, CHUNK):
            logits, state = model.logits(tokens[:, s:s + CHUNK].contiguous(), state)
            targets = tokens[:, s + 1:s + CHUNK + 1]
            valid = s + positions < lengths[:, None]
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1).float(), targets.masked_fill(~valid, -100).flatten(),
                reduction='none')
            total, count = loss.double().sum(), valid.sum()
            sums[0] += total
            counts[0] += count
            if 4096 <= s < 8192 or s >= 16384:
                index = 1 if s < 8192 else 2
                sums[index] += total
                counts[index] += count
    return (sums / counts).tolist()


@lru_cache(maxsize=2)
def _suite(full):
    tokenizer = Tokenizer.from_file(str(DATA / 'tokenizer.json'))
    batches = {}
    for label, rows in recall.conditions(tokenizer, count=32, seed=1409):
        if full or label in QUICK:
            ids, gold, foil = zip(*rows)
            batches[label] = (torch.tensor(ids, dtype=torch.int32), torch.tensor([gold, foil]).T)
    if not QUICK <= batches.keys():
        raise ValueError(f'Missing recall conditions: {QUICK - batches.keys()}')
    return batches


def _score(model, tokens, choices, capture):
    stats = {}

    def reader_hook(j, idx, p, vis):
        # Kernel layout: batch, block, head, query, selected slot.
        last = p[:, -1, :, -1].float()
        stats[j] = torch.stack((last.amax(-1).mean(), (1 - last.sum(-1)).mean()))

    state = None
    for s in range(0, tokens.size(1), CHUNK):
        chunk = tokens[:, s:s + CHUNK].contiguous()
        if capture and s + CHUNK == tokens.size(1):
            previous = model.reader_hook
            model.reader_hook = reader_hook
            try:
                logits, state = model.logits(chunk, state)
            finally:
                model.reader_hook = previous
        else:
            logits, state = model.logits(chunk, state)
    values = logits[:, chunk.size(1) - 1].float().gather(1, choices)
    scores = recall.scores((values[:, 0] - values[:, 1]).tolist())
    diagnostics = {}
    if capture:
        pmax, sink = torch.stack([stats[0], stats[1]]).T.tolist()
        used = (state['cam']['used'] >= 0.5).float().mean().item()
        diagnostics = dict(pmax=pmax, sink=sink, used=used)
    return [scores['margin'], scores['both']], diagnostics


@torch.no_grad()
def evaluate(model, full=False) -> dict:
    device = next(model.parameters()).device
    training = model.training
    model.eval()
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            nll, n4, n16 = _validation(model, device)
            result = dict(nll=nll, n4=n4, n16=n16, recall={})
            for label, (tokens, choices) in _suite(full).items():
                score, diagnostics = _score(model, tokens.to(device, dtype=torch.long),
                                            choices.to(device), label == 'neutral_L1024')
                result['recall'][label] = score
                result.update(diagnostics)
        json.dumps(result, allow_nan=False)
        return result
    finally:
        model.train(training)
