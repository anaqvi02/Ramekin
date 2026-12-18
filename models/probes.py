"""Locked prompt generators plus a controlled unique-object capacity experiment."""
from pathlib import Path
import random
from tokenizers import Tokenizer
import torch

ROOT=Path('/work/ah2naqvi/caldera')
tok=Tokenizer.from_file(str(ROOT/'b7/bpe_4096.json'))
def enc(text): return tok.encode(text).ids
places=[w for w in 'box bag house room car garden park kitchen bed basket tree forest shop school boat barn yard cave castle tent'.split() if len(enc(' '+w))==1]
objects='ball toy hat doll book apple key cup shoe bear cake stick'.split()

def pairs(mode, length=7018, count=32):
    rng=random.Random(1000)
    rows=[]
    for k in range(count):
        a,b=rng.sample(objects,2)
        l,r=rng.sample(places,2)
        loc=r if k%2 else l
        neutral=next(z for z in ('house','room','park') if z not in (l,r))
        sentence=lambda w: enc(f' The {b} is in the {w}.')
        rep,other=sentence(loc),sentence(neutral)
        assert len(rep)==len(other)==7
        n=(length-18)//7
        if mode=='early': filler=rep*20+other*(n-20)
        elif mode=='late': filler=other*(n-20)+rep*20
        elif mode=='neutral': filler=other*n
        else:
            assert mode=='matched'
            filler=rep*n
        for u,v in ((l,r),(r,l)):
            x=enc(f'Tom put the {a} in the {u}.')+filler+enc(f' Where is the {a}? The {a} is in the')
            assert len(x)==18+7*n
            rows.append((x,enc(' '+u)[0],enc(' '+v)[0]))
    return rows

def capacity(n):
    # 32 paired scenes, same queried object, location alternatives and tail at every load.
    # Replace filler with facts, rather than changing the distance to the first fact.
    nouns='ball toy hat doll book apple key cup shoe bear cake stick cat dog bird fish car tree flower chair bed table bag box duck frog pencil kite rabbit mouse baby boy girl man woman horse pig cow sheep goat door window house garden park school mother father dad mom friend brother sister lady child sun moon star cloud rain snow rock stone water food milk bread egg cookie candy ice cream juice banana orange pear red blue yellow green pink white black brown shirt dress coat sock hand head foot eye ear nose mouth leg arm hair paper picture song game story smile bath brush train boat truck plane bike road street river lake hill beach sand sky grass day night light basket teddy blanket pillow bell rope wheel tail puppy kitten chicken lion tiger elephant monkey bunny turtle butterfly bee ant spider snake bear wolf fox prince princess king queen fairy dragon cake pot spoon bowl plate fork knife pan cake crown ring watch clock phone computer door wall floor roof wood stick leaf seed plant pet bug shoe sock toy'.split()
    vocab=list(dict.fromkeys(w for w in nouns if len(enc(' '+w))==1))
    assert len(vocab)>=64,len(vocab)
    pad=(enc(' It was a sunny day. They smiled and played together.')*180)
    rows=[]
    for i in range(32):
        rng=random.Random(8000+i)
        names=rng.sample(vocab,64); a=names[0]
        l,r=rng.sample(places,2); other=[z for z in places if z not in (l,r)]
        facts=[enc(f' The {w} is in the {rng.choice(other)}.') for w in names[1:]]
        body=sum(facts[:n-1],[])
        q=enc(f' Where is the {a}? The {a} is in the')
        for u,v in ((l,r),(r,l)):
            first=enc(f'Tom put the {a} in the {u}.')
            x=first+body+pad[-(1024-len(first)-len(body)-len(q)):]+q
            assert len(x)==1024 and x[-128-len(q):-len(q)]==pad[-128:]
            rows.append((x,enc(' '+u)[0],enc(' '+v)[0]))
    return rows

def scores(gaps):
    g=torch.tensor(gaps).reshape(-1,2)
    assert torch.isfinite(g).all()
    return dict(correct=int((g>0).sum()),total=g.numel(),both=int((g>0).all(1).sum()),pairs=len(g),margin=float(g.mean()),gaps=g.tolist())
