import gc, hashlib, json, os, random, sys, traceback
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from variants import build
from training import train
from metrics import evaluate

ROOT = Path('/tmp/overnight_loop')
BASE = Path('checkpoints/g30.pt')
N = 'neutral_L1024'
CHANGES = ['swax','conv','gate','tau','priority']
HEADER = 'rung|change|base_ckpt|val_nll|nll_4k_8k|nll_16k_32k|L1024 (margin, both/32)|L4096|L8192|corr_L914|p_max (L3/L5)|p_sink|used_frac|status'
rows = [HEADER, '|'.join(['---']*14)]
deltas = []

def atomic(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        if isinstance(value,str): f.write(value.encode())
        else: torch.save(value,f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def record(r, change, base, m, status):
    data = ['—']*10
    if m:
        data = [f'{m[k]:.6f}' for k in ('nll','n4','n16')]
        for label in (N,'neutral_L4096','neutral_L8192','correction_L914'):
            a,b = m['recall'][label]
            data.append(f'{a:+.5f}, {b}/32')
        data += ['/'.join(f'{v:.5f}' for v in m[k]) for k in ('pmax','sink')]
        data.append(f"{m['used']:.5f}")
    rows.append('|'.join([str(r),change,str(base),*data,status.replace('|','/').replace('\n',' ')]))
    print(rows[-1]); atomic(ROOT/'leaderboard.md','\n'.join(rows)+'\n')

def init(recipe, base):
    random.seed(1409); np.random.seed(1409); torch.manual_seed(1409)
    model = build(recipe)
    if base:
        weights = torch.load(base,map_location='cpu',weights_only=False)['model']
        missing, extra = model.load_state_dict(weights,strict=False)
        assert not extra and all(k.startswith('cam.') and any(s in k for s in ('conv','gate','tau','filters','post')) for k in missing), (missing,extra)
        for k in ['cam.read_scales','cam.salience_proj.bias']:
            assert torch.equal(weights[k],model.state_dict()[k])
        print('new parameters',missing)
    else:
        with torch.no_grad(): model.cam.read_scales.fill_(2.)
    return model.cuda()

def score(model,path,full=False):
    model.short=False; model.eval(); torch.cuda.empty_cache()
    with torch.no_grad(): m=evaluate(model,full=full)
    atomic(path,json.dumps(m,allow_nan=False,indent=2))
    model.train(); torch.cuda.empty_cache()
    return m

def run(r, change, recipe, base, retry=False, official=False):
    folder=ROOT/('g212_500m' if official else f'r{r}_{int(retry)}')
    folder.mkdir(exist_ok=True)
    model=init(recipe,base)
    for step,opt in train(model,recipe,retry,official):
        path=folder/f'{step}.pt'
        atomic(path,dict(model=model.state_dict(),opt=opt.state_dict(),step=step,recipe=recipe,retry=retry,
                         cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state()))
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        atomic(path.with_suffix('.sha256'),digest+'  '+path.name+'\n')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        assert all(torch.isfinite(t).all() for t in saved['model'].values())
        model.load_state_dict(saved['model']); del saved
        m=score(model,path.with_suffix('.json'),official)
        if step==763: record(f'{r}/50M',change,base,m,'INTERIM retry='+str(retry))
    assert step==(7630 if official else 1526)
    return m,path

def promote(m,best_count,margin,pmax):
    a,b=m['recall'][N]
    return m['nll']<=3.206 and (b>=best_count+2 or (a>=margin+.15 and mean(m['pmax'])>=pmax+.08))

def victory(m):
    return m['nll']<=3.200 and m['recall'][N][1]>=16 and m['recall']['neutral_L8192'][1]>=10

def main():
    recipe=['arm1_bptt_contiguous2048']; base=BASE
    best=score(init(recipe,base),ROOT/'baseline.json')
    record(0,'frozen',base,best,'BASE')
    count,pmax=0,.16
    official_result='Not triggered.'
    for r,change in enumerate(CHANGES,1):
        gc.collect(); torch.cuda.empty_cache()
        if r==5 and not (count>=10 and (best['recall']['correction_L914'][0]<=0 or best['recall']['neutral_L32768'][1]==0)):
            record(r,change,base,None,'SKIPPED: trigger unmet'); break
        candidate=recipe+[change]
        for retry in (False,True):
            try:
                m,path=run(r,change,candidate,base,retry)
                break
            except Exception as exc:
                traceback.print_exc()
                reason=f'{type(exc).__name__}: {str(exc)[:220]}'
                record(r,change,base,None,('FAILED: ' if retry else 'RETRY: ')+reason)
            gc.collect(); torch.cuda.empty_cache()
        else: continue
        a,b=m['recall'][N]; old=best['recall'][N]
        deltas.append((change,mean(m['pmax'])-mean(best['pmax']),b-old[1],a-old[0]))
        if not promote(m,count,old[0],pmax):
            reason='NLL exceeds 3.206' if m['nll']>3.206 else 'neither recall gate met'
            record(r,change,base,m,'REVERTED: '+reason); continue
        record(r,change,base,m,'PROMOTED')
        best,base,recipe,count,pmax=m,path,candidate,b,mean(m['pmax'])
        if victory(best):
            gc.collect(); torch.cuda.empty_cache()
            try:
                final,ckpt=run('iso','official',recipe,None,official=True)
                record('iso','official','scratch',final,'EVALUATED')
                official_result=f'{ckpt}; full suite in {ckpt.with_suffix(".json")}.'
            except Exception as exc:
                traceback.print_exc(); official_result='FAILED: '+str(exc)[:220]
                record('iso','official','scratch',None,official_result)
            break
    notes=[]
    for idx,label in enumerate(('mean p_max','L1024 both','L1024 margin'),1):
        if deltas:
            d=max(deltas,key=lambda z:z[idx]); notes.append(f'- Largest signed change in {label}: {d[0]} {d[idx]:+.5f}.')
    report=['# NiceFish overnight',f'BEST_RECIPE: `{recipe}`; BEST_CKPT: `{base}`.',f'Official: {official_result}', '\n'.join(rows),
            '100M vs actual parent; continued training is not separately controlled. Promotion starts at 0 both and 0.16 mean p_max. Correction uses margin; collapse means zero 32k pairs.',
            '\n'.join(notes),'Reproduce in a fresh node-local directory:', '```bash\ncd /work/ah2naqvi/caldera/arena_8k_g27\nsbatch scripts/overnight/job.sh\n```']
    atomic(ROOT/'MORNING_REPORT.md','\n\n'.join(report)+'\n'); print('REPORT_READY')

if __name__=='__main__':
    if '--smoke' in sys.argv:
        recipe=['arm1_bptt_contiguous2048','swax']
        model=init(recipe,BASE)
        list(train(model,recipe,False,False,smoke=True))
        print('SMOKE_PASS')
    else:
        main()
        print((ROOT/'MORNING_REPORT.md').read_text())
