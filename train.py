"""Shared arena trainer. One process per trial. Never reads the test split."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from stream import BUDGET, GLOBAL, SMOKE, STEPS, ContiguousChunkStream

DATA = Path('data_8k')
CK = Path('checkpoints')
SEED = 1409
NAMES = ('g27', 'g28', 'g29', 'g210', 'g30', 'ar', 'mamba', 'delta')
stop = False


def interrupt(*_):
    global stop
    stop = True


def lr_at(step, peak, steps=STEPS):
    """Published 380-warmup cosine; the 200-step check keeps the warmup and compresses the tail."""
    warm = 380 if steps == STEPS else max(1, steps//4)
    if step < warm:
        return peak * (step + 1) / warm
    elapsed = step + 1 - warm
    phase = 1. if elapsed >= steps - warm else elapsed / (steps - warm)
    return peak * (.55 + .45 * math.cos(math.pi * phase))



def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        if path.suffix == '.pt':
            torch.save(obj, f)
        else:
            f.write((json.dumps(obj, sort_keys=True, allow_nan=False) + '\n').encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def source_hash():
    paths = sorted(Path('models').glob('*.py')) + [Path(p) for p in ('train.py','stream.py','job.sh')]
    return hashlib.sha256(''.join(f'{p}:{sha(p)}\n' for p in paths).encode()).hexdigest()


def construct(name):
    if name in ('g27', 'g28', 'g29', 'g210', 'g30'):
        mod = __import__(name)
        prior = torch.from_numpy(np.load(DATA/'idf.npy')).float()
        if prior.shape != (8192,) or not prior.isfinite().all():
            raise ValueError('invalid IDF')
        model = mod.build(prior, 'cuda')
    else:
        import baselines
        model = baselines.build(name, 'cuda')
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embeddings = [p for p in model.parameters() if p.shape == (8192,512)]
    if abs(params-25_000_000)>125_000 or len(embeddings)!=1 or not embeddings[0].requires_grad:
        raise ValueError((params,len(embeddings)))
    print('params', params, 'backbone', params - 4194304)
    return model.train(), params


def optimizer(model, peak):
    weights = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    decay, other = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if id(p) in weights and p.shape != (8192,512) else other).append(p)
    return torch.optim.AdamW([dict(params=decay, weight_decay=.1), dict(params=other, weight_decay=0.)],
                             lr=peak, betas=(.9,.95), fused=True)


def check_inputs():
    files = ('train.bin','tokenizer.json','idf.npy')
    if (DATA/'train.bin').stat().st_size < 2*BUDGET:
        raise ValueError('short training split')
    # Verified below: the seeded lane layout scores exactly the published 500M budget.
    val = np.fromfile(DATA/'val.bin', dtype='<u2')
    if val.size < 4_000_000 or val.max() >= 8192:
        raise ValueError('short or invalid validation split')
    return {p:sha(DATA/p) for p in files}


def load_data(stream):
    # GPU-resident narrow token buffer; no iterations over the filesystem during training.
    n = stream.base + stream.budget
    data = np.memmap(DATA/'train.bin', dtype='<u2', mode='c', shape=(n,))
    if data.max() >= 8192:
        raise ValueError('token outside vocabulary')
    ids = torch.empty(n+1, device='cuda', dtype=torch.int16)
    ids[0] = 0
    ids[1:].copy_(torch.from_numpy(data.view(np.int16)))
    return ids


def save(path, model, opt, contract, step, state, elapsed):
    atomic(path, dict(model=model.state_dict(), opt=opt.state_dict(), contract=contract,
                      step=step, scored=min(BUDGET,step*GLOBAL), state=state, elapsed=elapsed,
                      random=random.getstate(), cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(),
                      numpy=np.random.get_state()))


def run(name, smoke, peak):
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGUSR1, interrupt)
    job = os.environ['SLURM_JOB_ID']
    print('job',job,os.uname().nodename,torch.cuda.get_device_name(),name,'smoke',smoke)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    stream = ContiguousChunkStream(name in ('g27', 'g28', 'g29', 'g210', 'g30'), smoke, chunk_width=512 if name in ('g29', 'g210', 'g30') else 256)
    assert stream.budget == (SMOKE*GLOBAL if smoke else BUDGET) and GLOBAL == 65_536
    inputs = check_inputs()
    code = source_hash()
    if not smoke:
        rpath = Path(f'release-{name}.json')
        if not rpath.exists():
            rpath = Path('release.json')
        release = json.loads(rpath.read_text())
        if release['inputs'] != inputs:
            raise ValueError('preflight inputs mismatch')
        evidence = release['smoke'][name]
        if evidence['name'] != name or evidence['steps'] != SMOKE or evidence['status'] != 'pass':
            raise ValueError(name)
        peak = evidence['peak']
    data = load_data(stream)
    model, params = construct(name)
    print('BACKBONE',type(model.backbone).__name__ if hasattr(model,'backbone') else type(model).__mro__[1].__name__)
    opt = optimizer(model, peak)
    contract = dict(name=name, seed=SEED, code=code, inputs=inputs, peak=peak, params=params,
                    batch=GLOBAL, budget=stream.budget, warmup=380)
    print('contract',json.dumps(contract))
    path = CK/f'{name}.pt'
    first, state, elapsed = 0, None, 0.
    if not smoke and path.exists():
        ck = torch.load(path,map_location='cpu',weights_only=False)
        first = ck['step']
        same = all(ck['contract'][k]==contract[k] for k in ('name','seed','inputs','peak','params','batch','budget','warmup'))
        if not same or first>=STEPS or ck['scored']!=first*GLOBAL:
            raise ValueError('refusing incompatible or completed checkpoint')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        state = torch.utils._pytree.tree_map_only(torch.Tensor,lambda t:t.cuda(),ck['state'])
        torch.set_rng_state(ck['cpu']); torch.cuda.set_rng_state(ck['gpu'])
        random.setstate(ck['random']); np.random.set_state(ck['numpy'])
        elapsed = ck['elapsed']
        print('resumed',first,elapsed)
        del ck
    end = SMOKE if smoke else STEPS
    torch.cuda.synchronize()
    start = last = time.monotonic()
    seen = previous = first*GLOBAL
    losses = []
    for step in range(first,end):
        lr = lr_at(step,peak)
        for group in opt.param_groups:
            group['lr'] = lr
        opt.zero_grad(set_to_none=True)
        target = min(GLOBAL,stream.budget-seen)
        total = 0
        nll = 0.
        for x,y,count in stream.chunks(data,step):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                ce, aux, state = model(x,y,state=state)
                loss = (ce.float()+aux)*(count/target)
            loss.backward()
            nll = nll + ce.detach().float()*(count/target)
            total += count
        if total != target or (name in ('g27', 'g28', 'g29', 'g210', 'g30') and state is None):
            raise RuntimeError('invalid accumulation or missing carry')
        if step==first:
            missing = [k for k,p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing:
                raise RuntimeError(f'missing gradients: {missing}')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        value = nll.item()
        if not math.isfinite(value) or not norm.item()>0:
            raise FloatingPointError((step,value,norm))
        opt.step()
        losses.append(value)
        seen += total
        done = step+1

        if done-first in (1,5) or done%25==0 or done==end or stop:
            torch.cuda.synchronize()
            now = time.monotonic()
            print(json.dumps(dict(step=done,scored=seen,nll=value,mean25=float(np.mean(losses[-25:])),
                                  lr=lr,norm=norm.item(),tps=(seen-previous)/(now-last),
                                  elapsed=elapsed+now-start,peak_bytes=torch.cuda.max_memory_allocated())))
            last,previous = now,seen
        if not smoke and (done%500==0 or done==end or stop):
            save(path,model,opt,contract,done,state,elapsed+time.monotonic()-start)
        if stop and done!=end:
            raise SystemExit(75)
    if seen != stream.budget:
        raise RuntimeError(seen)
    result = dict(**contract,job=job,steps=end,scored=seen,status='pass',
                  initial=float(np.mean(losses[:20])),final=float(np.mean(losses[-20:])),
                  seconds=elapsed+time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
    if smoke:
        if result['final'] >= result['initial']:
            raise RuntimeError('LR check failed: no improvement')
        atomic(Path(f'logs/smoke-{name}-{job}.json'), result)
    else:
        result['sha256'] = sha(path)
        atomic(CK/f'{name}.json',result)
    print('DONE',json.dumps(result))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--peak',type=float,default=6e-4)
    args = parser.parse_args()
    run(args.name,args.smoke,args.peak)
