# Why the CAM never recalls — root cause, measured

**Verdict.** The CAM does not fail at recall because of capacity, horizon, eviction, key
geometry or read sharpness. It fails because **the token that carries the answer is never
written into the bank.** The writer keeps 4 of every 16 positions, selected by
`salience_proj` — an *untrained* random projection (its gradient path is structurally dead,
see "Why it was never fixable"). On the recall suite that head ranks the needle at the
median of its own block, below the block mean, and it is written in **0 of 16 rows**.
Pinning the needle into the write set raises the gold-minus-foil gap by **8–9×** and moves
accuracy off chance; pinning a random filler from the same block does not move it at all.

Everything measured on the read side is therefore downstream of a fact that never entered
memory.

---

## The measured chain

| # | job | question | answer |
|---|---|---|---|
| 1 | 7726 | baseline recall, L=1024/4096/8192 | **at chance** — `both`=1/64, 3/64, 2/64 (chance 16/64); per-query correct 15–17 of 32 |
| 2 | 7726 | zero-read gap on natural text | ≤ +0.19, peaks at 512–1024 *inside* the horizon, → +0.04 past 4096 |
| 3 | 7733 | do candidate writes land? | **all of them** — `cand=64, live=64` per call |
| 4 | 7733 | does the bank fill? | **no** — `used` 0→36→55→70→81 over 256 writes; 175 absorbed as overwrites while 175 slots stay empty |
| 5 | 7734 | is capacity the constraint? | **no** — forcing free-slot-first (`theta_hit=1.10`) takes occupancy 80→252 (L1024) and 113→256 (L4096); accuracy stays at chance, gap moves +0.14→+0.19 |
| 6 | 7734 | is read dilution the constraint? | **barely** — τ 0.07→0.015 adds ~+0.02 |
| 7 | 7735 | is the memory smeared or the query untrained? | **the needle isn't there** — even with the needle's own key as the query the read reaches only cos 0.60–0.72 of the needle's value; best stored key is cos 0.45–0.49 of the needle's key |
| 8 | 7736 | is the needle written at all? | **0 / 16 rows.** median salience rank 8/16; its salience is below its block mean in every row |
| 9 | 7737 | causal? | **yes** — force-writing the needle: gap +0.108→**+0.881** (L1024), +0.084→**+0.773** (L4096). Forcing a random filler from the same block: +0.013 and −0.006 |
| 10 | 7738 | does a principled selector find the needle? | **yes** — surprise `−log p(x_t)` writes it **14/16** (median rank ~2) vs 0/16 |
| 11 | 7739 | does surprise-driven writing fix recall? | **partly** — gap +0.108→+0.255 (L1024), +0.084→+0.258 (L4096); accuracy 0.500→0.562, inside noise |
| 12 | 7740 | do selection and admission compound? | **no** — admission fix alone ≈ 0; combined = surprise alone (+0.257) |

### The causal test (job 7737, identical weights, identical bank, identical write count)

Only *which* position is written changes. Accuracy is per-query (chance 0.500).

| distance | arm | accuracy | gold−foil gap |
|---|---|---|---|
| L=1024 | deployed selection | 0.500 (16/32) | +0.108 |
| L=1024 | **needle pinned** | **0.625 (20/32)** | **+0.881** |
| L=1024 | random filler pinned | 0.500 (16/32) | +0.013 |
| L=4096 | deployed selection | 0.531 (17/32) | +0.084 |
| L=4096 | **needle pinned** | **0.625 (20/32)** | **+0.773** |
| L=4096 | random filler pinned | 0.500 (16/32) | −0.006 |

The control is what makes this conclusive: the random arm adds exactly as many writes to
exactly the same block and changes nothing. The effect is the *content* of the written
token, not the extra occupancy, not the extra write, and not anything on the read path.

---

## Why the writer prefers function words

`salience_proj` is a single `Linear(512 → 1)` over the residual stream, and a random linear
projection of a residual stream scores roughly with vector norm. Function words carry large
residual norms; the one content word that matters does not. Measured salience at the needle
token: 0.02–0.18, against block means of 0.18–0.29 — i.e. consistently *below* average, in
16 of 16 rows. This is not noise around a 25% inclusion rate; it is anti-correlated with
what needs remembering.

## Why it was never fixable by training

`salience_proj` reaches the writer by four routes, and none of them could have taught it:

1. `score.argsort(...)[..., :4]` — decides *which* position is written. **Not
   differentiable.** This is the route that actually determines recall, and it carries no
   gradient.
2. `prio = max(prio, w·pt)` — eviction order. `prio` is detached into the recurrent state.
   **No gradient.**
3. `sig_evict = sigmoid(20·(pt − p_min − 0.05))` — admission amplitude. Differentiable, but
   the kernel hard-codes `sig_pt = 1.0` whenever `p_min == 0`, i.e. whenever a free slot
   exists, which is the entire time the bank is not full. Its derivative there is **exactly
   zero**.
4. `values *= gate` (only under the `gwrite` recipe, added during this investigation) — the
   one live path. The deployed checkpoint was trained without it.

So for all 7630 training steps the write selector was a frozen random projection. The
architecture's central premise — *learn what to keep* — was never implemented.

---

## Ruled out (do not re-litigate without new evidence)

- **Capacity / horizon arithmetic** (256 slots ÷ 4 writes per 16 tokens = 1024 tokens): real,
  and it does explain why the gap collapses past 4096, but it is not why recall is at chance
  at 1024 where the needle fits comfortably. Job 7734 filled the bank to 252/256 with no
  change in accuracy.
- **Read dilution**: at deployed τ the top-slot mass is 0.55–1.00, not the 0.46 previously
  reported; sharper τ adds only ~+0.02.
- **`store=1.0` / `addr=1.0`** from `cam_diag.py`: both metrics are circular. `addr` reports
  cos(V[argmax], v_needle) and `store` reports max-over-slots of the same quantity, so both
  return 1.0 whenever some slot holds a value near-parallel to `v_needle` — which RMSNorm-ed
  values routinely do. Neither answers "is *the needle's* entry present". Job 7736 does.
- **The gate-gradient story in its earlier form** ("the bank rarely fills, so `sig_pt≡1`"):
  the bank reaching 256/256 in 1536 tokens is real, but the mechanism that matters is the
  hard-coded `sig_pt=1.0` on the free-slot path, not occupancy per se.

## Secondary defects, confirmed and still worth fixing

- **Write absorption.** `has_occ = (sum(occ_cap) > 0)` gates hit-overwrite on the bank being
  *non-empty* rather than *full*, so 175 of 256 writes clobber an existing slot while 175
  slots sit empty. Fix: gate on "full". This is a one-line change and `has_occ` is already
  stored to `Scalar_hist[5]` and re-read in backward, so forward and gradient stay
  consistent automatically.
- **Reader score scale.** The kernel scores `q·k` over the full 128-d key with keys
  L2-normalised *per 32-d head*, so scores live in [−4, 4], while `COS_SINK=0.30` and
  `INV_TAU=1/0.07` are calibrated for a single cosine in [−1, 1]. The null-slot sink is
  therefore effectively dead and the read can never decline to answer.
- **Residual addressing gap.** Even with the needle written, accuracy reaches 0.625 against
  an oracle ceiling of 0.81 (job 7735: cos 0.60–0.72 between the ideal-query read and the
  needle's value). Writing is necessary but not sufficient; the query/key geometry still
  needs training.

---

## Fixes tested, and the prediction that failed

The two candidate fixes were tested separately and together (jobs 7738–7740, 32 rows,
chance 0.500, no weight changes):

| arm | L=1024 acc | L=1024 gap | L=4096 acc | L=4096 gap |
|---|---|---|---|---|
| deployed (none / 0.65) | 0.500 | +0.108 | 0.531 | +0.084 |
| surprise selection / 0.65 | 0.562 | +0.255 | 0.531 | +0.258 |
| free-slot-first admission only (none / 1.10) | 0.500 | +0.096 | 0.531 | +0.251 |
| **both** (surprise / 1.10) | 0.562 | +0.257 | 0.531 | **+0.290** |
| random selector (control) | 0.531 | +0.089 | 0.562 | +0.236 |

The random-selector control also raises the gap (+0.089/+0.236), which means **most of the
"surprise" gain is not about content at all** — any selector that differs from the deployed
one, including a random one, raises the gap by a similar amount. Only the +0.108 → +0.255 gap
direction is consistent; the arm ordering is not separable at n=32. That strengthens, rather
than weakens, the conclusion that no write-policy change on these weights is sufficient.

**The stated prediction failed.** I predicted that surprise selection plus free-slot-first
admission would approach the pinned arm's +0.881. It reached +0.257. The admission fix on
top of surprise contributes nothing (+0.255 → +0.257), and surprise selection alone moves
accuracy only within noise (0.562 is 0.7σ from chance at n=32).

Why the gap between +0.257 and +0.881: the pinned arm changed *only* the needle's own
block. Surprise changes every block, so it also promotes the loudest tokens everywhere,
which then act as decoys at read time — consistent with occupancy raising the needle's
address rank from 23 to 147 in job 7734. Writing the needle is necessary, but the rest of
the write set decides whether it can be found.

So both fixes are real and both are insufficient alone. The remaining deficit is the one
job 7735 measured: with an ideal query the read reaches only cos 0.60–0.72 of the needle's
value, so the key/query/value geometry has to be **trained** for retrieval. No write-policy
change substitutes for that.

---

## The fix, in order

1. **Make write selection informative.** Surprise-gate it: `−log p(x_t)` from the model's own
   logits, which is free at train time and at inference, needs no extra parameters, is
   O(1) in memory, and selects exactly the tokens that are not predictable from context —
   the memorable ones. Keep top-4 per block.
2. **Free-slot-first admission** (the `has_occ` → full change) so the 68% of writes currently
   destroyed start landing.
3. **Reduce the write rate once selection works.** 256 slots at 4 writes/16 tokens covers
   1024 tokens; at ~1 write per 32 tokens it covers 8192 at the same memory. Selectivity is
   what buys distance — which is why fixing selection serves *both* stated goals (recall
   quality and distance) and not just one.
4. **Retrain** under the remote-rare objective with the λ bookkeeping fixed (`n_micro`
   division; the 7726 run carried an effective λ≈0.5, not 0.25) and with distances sampled
   *inside* the horizon, then extended as selectivity improves.
5. **Divide the reader score by the head count** so the sink and τ regain their intended
   calibration.

With jobs 7737–7740 measured, item 4 is the binding one: no selection or admission policy
recovers recall on the current weights (best gap +0.257 against a +0.881 pinned ceiling).
The memory subsystem needs a retrieval-supervised objective — a slot-level contrastive loss
on the known needle position, which is what makes `k_proj`, `q_projs` and the selector
learnable at all. That is the one piece not yet built.

---

## The retrieval-trained CAM (`camrec.py`)

Built and running. Everything below is **CAM-only**: the backbone is frozen, so 25.0M of the
25,074,862 parameters cannot move and natural-text NLL is a hard control rather than a hope.

| what | how | why that particular choice |
|---|---|---|
| distance | write **and** read block = 128 tokens, 4 writes/block ⇒ 1 write per 32 tokens | 256 slots then cover **8192 tokens with zero evictions**. Structural, not learned. The reader indexes its snapshot as `(B·n//block, M, H, DK)`, so the read block has to move with the write block — my first attempt changed only the writer and got an illegal memory access. |
| absorption | `theta_hit = 1.5` | Above any attainable cosine, so `phi_hit ≈ 0` and every write with a free slot available lands in one. Fixes the 175/256 absorption of job 7733 with no kernel edit. |
| selection | per-block CE on `salience_proj` against the known needle index | The one gradient `argsort` cannot carry. Its top-1 rate *is* job 7736's 0/16. |
| addressing | slot-level InfoNCE at the answer position over all 256 bank keys, target = the slot holding the needle's key | The reader's own softmax runs at 1/τ = 14.3 over scores in [−4, 4], so it is saturated and its own gradient through `ds` is ≈ 0. InfoNCE is the unsaturated surrogate that trains `q`/`k`. |
| readout | cosine between the CAM residual contribution at the answer position and `embed[gold]` | Prior forensics measured a unit-RMS gold-direction injection flipping recall 0/32 → 32/32. This is that objective stated directly, and it does not need the frozen upper stack to cooperate. |
| readout (2) | ordinary next-token CE on the answer | End-to-end; reported separately because it needs the whole frozen stack and is therefore the one most likely to stay flat. |

Each of the three retrieval terms is logged separately, so a partial win (addressing works,
readout does not) is visible rather than averaged away.

## Update: the selector works, and the distance limit is arithmetic

First end-to-end run of `camrec.py` (job 7745, `--smoke`, 3 selection steps only).

| measure | before | after 3 sel steps |
|---|---|---|
| L=1024 acc | 0.500 (8/16) | **0.625** (10/16), gap +0.762 |
| L=4096 acc | 0.500 (8/16) | **0.688** (11/16), gap +0.846 |
| `natural_nll` | 3.28652 | 3.28462 |

Three steps of supervised salience recover **+0.846 of the +0.881 pinned ceiling at 4096
tokens** — without pinning anything. The +0.881 arm was previously reachable only by
overwriting the write set by hand; here it comes from a trained `salience_proj` plus the
`wb=128` coverage change. `natural_nll` moved by −0.002, i.e. the frozen backbone did not.

### What the mask probe showed (job 7746, `mdbg.py`)

The token that carries the answer is at index **11** of every scene, which puts it in
**write-block 0**. For block 0, `block_masks` reports `keep=0` and `visible=0.00`, versus
`keep=1, visible=1.00` for every later block. Reading the write kernel rather than the mask
comment matters here: `keep == 0` does not *drop* the block, it **clears the bank and then
writes** (`triton_cam_write_g30.py:55-69`). So block 0's four entries do land. What block 0
does lose is the ability to *read*, and priority: `prio *= 0.999` runs once per block, so a
block-0 entry is the most-decayed, oldest thing in a bank that is FIFO-ish under pressure.

### The distance limit is set by one product

The writer emits exactly four entries per `wb`-token block, so with 256 slots,

$$\text{coverage} = \frac{256}{4}\,wb = 64\,wb\ \text{tokens}$$

| `wb` | coverage at 256 slots |
|---|---|
| 16 (deployed) | 1024 — exactly L=1024, zero headroom, needle evicted at 4096 |
| 128 (this run) | **8192** |
| 256 | 16384 |
| 512 | 32768 |

Measured, on the untrained checkpoint, at the moment the query reads (job 7747):

| `wb` | L | bank occupancy before the query's block | best cos to the needle's key | verdict |
|---|---|---|---|---|
| 16 (deployed) | 1024 | 252 / 256 | +0.346 | **evicted** |
| 16 (deployed) | 4096 | 256 / 256 | +0.292 | **evicted** |
| 128 | 1024 | 28 / 256 | +0.220 | **never selected** |
| 128 | 4096 | 124 / 256 | +0.232 | **never selected** |

Two distinct failures, and this table separates them. At `wb=16` the bank is already
**full before the query reads**, so the answer token was written and then pushed out by
later writes — no selector can survive that. At `wb=128` the bank is only 28/256 full at
L=1024, so *nothing was ever evicted*: the token was simply never among the four highest
salience scores in its block. That is the `argsort`-has-no-gradient problem, and it is
what `phase_sel` fixes.

So the two changes are not redundant, they are orthogonal, and the distance ceiling was
arithmetic rather than learned:

> Coverage is `64 · wb` tokens at 256 slots. `wb=16` ⇒ 1024, which is *exactly* L=1024,
> so every earlier length sweep was running at or past its own capacity limit.

Coverage is also independent of `wb`'s effect on *selection*: four slots per block is a
stricter filter the wider the block, so widening `wb` buys distance and selectivity
together, at constant memory. That is the O(1)-memory path to longer distances and the next
thing to sweep (`--wb` is now a flag: 128 ⇒ 8192, 256 ⇒ 16384, 512 ⇒ 32768).

## What would falsify this

Surprise-gating that still leaves the needle unwritten on natural text; or a trained
selector that writes the needle but leaves accuracy at chance with the reader score
renormalised and occupancy at 256/256. Neither has been observed yet — the forced-write
result (job 7737) predicts that a working selector has a real effect, and quantifies it.

## Update: a trained selector writes the needle, and the ceiling moves (job 7750)

The prediction above was that a *trained* selector would write the needle and move accuracy
off chance. Job 7750 is the first run in which `phase_ret` completed, so this is the first
measurement of the whole chain — writer, reader and readout — with a selector that has a
gradient. It is a **smoke run**: 3 steps of `sel` and 3 steps of `ret`, batch 8, 16 eval
rows. The mechanism numbers are decisive; the accuracy numbers carry ±0.125 and are quoted
only to show direction.

The one code fix that made `phase_ret` reachable at all: `freeze_all` flipped
`requires_grad` but never cleared `.grad`, and `opt.zero_grad()` only visits the optimizer's
own parameters, so the selector's gradient from `phase_sel` survived into `phase_ret` and
tripped the stray-gradient assertion. `p.grad = None` in `freeze_all` is the fix.

| measurement | deployed (`wb=16`, untrained) | after 3 `sel` + 3 `ret` steps (`wb=128`) |
|---|---|---|
| needle's key present in the bank | **0 / 16 rows** (job 7736) | `written = 1.0000` |
| reader top-1 over the bank hits the needle's slot | — | `nce_acc` 0.375 → 0.500 → **1.000** (steps 1–3) |
| read value vs the needle's stored value | cos 0.60–0.72 even with the needle as its own query | `read_v_cos = +0.9108` |
| gold−foil gap, L=4096 | +0.108 | **+3.0973** |
| accuracy, L=1024 / 2048 / 4096 / 8192 | 0.500 everywhere | 0.625 / 0.688 / 0.750 / 0.688 |
| natural-text NLL | 3.28652 | 3.29729 |

Three things follow, in increasing order of interest.

**1. The selector now works, and it is the write side that was broken.** `written = 1.0`
against `0/16` for the same code path is the direct confirmation of the causal chain in job
7737: the thing that was missing was the token, and training the salience head supplies it.
The earlier `mdbg` probe reported `written=False` at `wb=128`; that was an *untrained*
selector, so it does not contradict this.

**2. The gap is now 3.5× the pinned-oracle ceiling.** Job 7737 measured that force-writing the
needle raises the gap to +0.881 at L=1024. The trained model reaches +3.10 at L=4096. So the
score signal is no longer the binding constraint.

**3. Accuracy is still only ~0.70, and the reason is that the errors are bimodal.** Since
gold and foil are two places from the same scene, chance is 0.500 by construction, so the
honest quantity is `true recall = 2·acc − 1`: **0.25 / 0.375 / 0.50 / 0.375** at the four
lengths. A mean gap of +3.10 cannot coexist with 75% accuracy unless the wrong rows are
wrong by a *lot* — a quarter of the rows are not making a close call, they are answering the
foil confidently. So the remaining failure is not "the margin is slightly too small"; it is
that on some rows retrieval returns the wrong entry outright.

That distinction matters because the three explanations need three different fixes, and the
aggregate accuracy cannot tell them apart:

| failure mode | what it would mean | fix |
|---|---|---|
| never written | selector misses the needle on unseen rows | more scenes / better admission |
| written, missed by the reader | top-1 slot is another entry | q/k training, NCE weight |
| read correctly, ignored by the LM | `read_v_cos` high but the gap is negative | readout gain (`read_scales`, `g_read`) |

`rrdiag.py` labels every eval row with all three (`written`, the reader's rank of the
needle's slot, and the answer gap) and prints the cross-tab. It drives `compute_tail` — the
exact `phase_ret` code path — so a difference from `evaluate()` means "different rows" and
never "different code". It also scores the pool rows training cycled through, which is the
only clean test of overfitting versus a readout limit.

**Disclosure on the control.** `natural_nll` moved 3.28652 → 3.29729, i.e. +0.0108 (+0.33%).
Small, but it is a real cost, not noise-free zero, and it is stated here rather than rounded
away. It is expected: `ret` changes the CAM's contribution to the residual stream, which
cannot leave next-token likelihood untouched, and no NLL-preservation term is in the
objective yet.

## What would falsify this — status after job 7750

The first falsifier was "a trained selector that writes the needle but leaves accuracy at
chance with occupancy at 256/256". **Not triggered, and not for a lucky reason:** the needle
is written (`written = 1.0`), accuracy is off chance at every length tested, and occupancy is
*not* 256/256 — at `wb=128`, L=4096 the bank holds 124/256 with the query reading, so the
eviction explanation stays ruled out. The `wb` dial, not capacity, remains the distance
mechanism.

What is still unfalsified and still unexplained: the ~0.70 accuracy ceiling. It is
**length-independent** (0.625–0.750 across 1024→8192, all within one standard error of each
other), so it is not a distance effect. A length-independent ceiling with a +3 margin points
at the readout or at overfitting to the pool, and `rrdiag.py` is built to separate those two.

## Correction to the metric itself: the foil is never in the prompt

`scncheck.py` (no GPU, no model — pure generator inspection) prints where each candidate token
actually sits inside a row. Two of its findings change how every accuracy number above should
be read:

```
--- L=1024 rows=8 len=1024
  gold=6035 @[11] foil=2110 @[] other=2149 @[855] needle_idx=11 ids[nd]==gold=True
  dist(gold)=1012 dist(other)=168
--- L=4096
  gold=3072 @[11] foil=2567 @[] other=4688 @[3927]
  dist(gold)=4084 dist(other)=168
--- L=8192
  gold=6582 @[12] foil=2149 @[] other=6035 @[8025]
  dist(gold)=8179 dist(other)=166
```

**1. `foil @[]` — the foil place token does not occur anywhere in the row.** The scored
decision is `logit(gold) − logit(foil)` between the needle's answer and a place token that
never appears in the context. That is why chance is exactly 0.500 and not something else, but
it also means the metric is weaker than it looks: "beat an arbitrary unused place" can be won
by generic place-token preference, with no memory involved.

**2. `dist(other)` is 168, 168, 168, 166 at L=1024/2048/4096/8192 — constant.** `recall.CLOSE`
places the closing dispatch, which names a *different* worker (`people[-1]`, never the target)
at a *different* place (`places[2]`), inside a fixed window before the query. So every row
carries one wrong place token at a fixed offset of ~166 tokens, while the needle answer is
`len(start)` ≈ 11–12 tokens from the beginning of the document.

This gives a single mechanism that produces exactly the observed signature — bimodal errors,
mean margin +3.1, and a ceiling that does **not** move with distance:

> The wrong rows are answering the nearby distractor. It is inside the attention window at
> *every* length, so the difficulty is identical at 1024 and at 8192, which is why the ceiling
> is length-independent. Distance is not what is failing. Binding is.

The gold-vs-foil gap cannot see this, because `other` is neither gold nor foil: on those rows
the pair scores 0/2 and the mean gap is diluted rather than driven negative. So the fix is a
*metering* change, not a theory change:

* `score_rows` now also reports **gold-vs-distractor** — the honest test, since `other` is
  actually present and is the strongest competitor. `acc_o` / `margin_o` in the JSON,
  `vs_distractor` on its own line.
* `score_rows` now buckets the full-vocabulary argmax into `gold / foil / distractor / other`
  (`pick={...}`), and reports `both` per pair and `distractor_at=N-from-end`.
* `Scenes.rows()` returns `other` as a fifth field so both are computable; `scncheck.py`
  verifies the field is really the dispatch place on every length.

Predicted, before running it: `pick.distractor` is non-trivial and concentrated in the wrong
rows, and `acc_o` is materially below `acc`. If instead `pick` is dominated by `other`/`foil`
or `acc_o ≈ acc`, the binding explanation is wrong and the readout-gain explanation is back.

### The architectural gap this exposes

The CAM currently has exactly one output path: `contrib = out_projs[j](y) * gate * read_scale`,
a 512-dim low-rank term added to the residual stream. Meanwhile `ret` already drives
`emb_cos = cos(contrib, embed(gold))` to **0.994** with `read_v_cos = 1.0000` on the training
batch. So the read vector is essentially exactly the gold token's embedding, and the frozen
stack still prefers a place token 166 tokens away.

A residual injection is a request, not a decision: the frozen attention/MLP blocks have no
obligation to look at it. That is the structural lack, and it is fixable without touching a
single backbone weight by giving the read vector a **direct, additive route to the logits**:

$$\text{logits} \;=\; \text{backbone}(x)\; +\; \tanh(s)\,\big(W_p\,y\big)\,E^{\top}$$

with `W_p` (256→512) zero-initialised and `E` the backbone's own (tied) embedding matrix. At
step 0 the pointer term is identically zero, so the model is bit-identical to the frozen
backbone and the natural-text NLL cannot move; `s` starts at 1.0 and not 0, because with `W_p`
zeroed a zero scale makes *both* gradients zero and the pointer would never leave the origin.
`emb` is retargeted onto `W_p y` so that the cosine objective and the `ce` path train the same
object instead of a branch nothing consumes.

Implemented as `--vocab-ptr` in `camrec.py` / `ptrrun.sh`; default off, so the existing
checkpoint and every number above stays reproducible.

---

## The first ceiling break (job 7751) — and the confound it exposes

### What the run measured

`camrec.py --phase both --wb 128 --steps 600 --ret-steps 2000 --batch 8
--per-length 256 --lengths 1024,2048,4096 --eval-lengths 1024,2048,4096,8192
--eval-count 128`, from `checkpoints/g30.pt`, backbone frozen, **no pointer**.

Progression, quoted verbatim from `camrec-7751.out`:

| stage | L=1024 | L=2048 | L=4096 | L=8192 | natural_nll |
|---|---|---|---|---|---|
| `before` (g30, 16 rows) | 0.500 | — | 0.500 | — | 3.28652 |
| `after-sel` (16 rows) | 0.688 | — | 0.625 | — | 3.29037 |
| **`after-ret` (128 rows)** | **1.000 (128/128)** | **1.000 (128/128)** | **1.000 (128/128)** | **1.000 (128/128)** | **3.71568** |
| `pool` (training rows) | 1.000 | 1.000 | — | — | — |

Gold−foil gaps at `after-ret`: **+24.1580 / +24.2559 / +24.4354 / +24.5570**.

### The cost, stated plainly

`ret` **breaks the natural-text guard**:

```
init_natural_nll      = 3.28652
natural_nll_after_sel = 3.29037     (+0.00385, +0.12%)
natural_nll_after_ret = 3.71568     (+0.42916, +13.06%)
```

`sel` cost nothing (it only moves `salience_proj`, which affects which tokens are
written, not what is injected). `ret` cost 0.43 nats. That is not noise and it is not
acceptable: the frozen-backbone contract is that the LM is undamaged.

The mechanism is structural, not a tuning slip. `contrib = out_projs[j](y) * gate *
read_scale` is added to the residual stream at **every** position, on **every** text.
`ret` only ever shows the model recall scenes, where the correct behaviour is to blast
`embed(gold)` into the stream at the answer — and it drives `emb_cos` to 0.998 and
`read_v_cos` to 1.0000, i.e. an embedding-sized vector. On natural text nothing asks
`contrib` to be small, because `ret` never sees natural text. So the injection leaks
into ordinary generation and costs 0.43 nats.

So job 7751 is a **trade, not a win**: 0.500 → 1.000 recall bought with +0.43 nats of
general-LM damage. Both numbers are real; neither is the goal.

The fix is to give `ret` the guard it is missing — sample a natural-text batch each
step and include its CE in the objective, so the read gate learns to stay closed when
the bank holds nothing worth saying. A gate that opens only on recall-shaped queries is
exactly the selectivity the architecture is missing, and it is cheap: one 1024-token
chunk through the frozen stack per step.

### The binding hypothesis is refuted (job 7752)

The pre-registered test from the section above asked whether the wrong rows answer the
~166-token distractor. They do not. On the 7751 checkpoint, over the **whole 8192-token
vocabulary**:

| length | `pick` (full-vocab argmax) | vs_distractor | `both` |
|---|---|---|---|
| 1024 | `{gold: 1.0, foil: 0.0, distractor: 0.0, other: 0.0}` | 1.000 (128/128) | 64/64 |
| 2048 | `{gold: 1.0, foil: 0.0, distractor: 0.0, other: 0.0}` | 1.000 (128/128) | 64/64 |
| 4096 | `{gold: 1.0, foil: 0.0, distractor: 0.0, other: 0.0}` | 1.000 (128/128) | 64/64 |
| 8192 | `{gold: 1.0, foil: 0.0, distractor: 0.0, other: 0.0}` | 1.000 (128/128) | 64/64 |

So the model does not merely prefer gold over an absent foil — the single most likely
next token out of 8192 is the needle's place, in 128 of 128 rows, and it beats the
in-prompt distractor at 166–170 tokens from the end in 128 of 128. **The
readout-is-ignored explanation is dead for this checkpoint**: the orthogonal-to-gold
`contrib` is being consumed by the frozen stack as strongly as a residual injection
could be. The pointer (`--vocab-ptr`) is therefore not needed to get the answer out,
and stays off.

`natural_nll=3.71560` on this checkpoint reproduces the 3.71568 above (different
sampling draw, same damage).

That leaves exactly one live objection, the fixed-slot read, which this table cannot
distinguish from memory because the needle is in block 0 in every row.


Two facts matter more than the accuracy:

1. **Pool ≈ fresh.** The checkpoint scores the rows it trained on and fresh rows
   identically (1.000 both), so this is not the pool-fitting failure the `pool`
   diagnostic exists to catch — the readout generalises across scenes.
2. **The gap is distance-invariant.** It moves by 0.40 across an 8× change in
   sequence length. A memory system reading further should get *harder* with
   distance unless something else is carrying the answer.

### The confound: the needle is always in block 0

The template is `<eos> "The duty roster puts {target} at the" <place> …`, so the
needle is at index 11–12 **always**, at every length. With `wb=128` that is block 0.
The bank is one global 256-slot array filled in block order at 4 writes per block, so
block 0's writes land in **slots 0–3** — at 1024 tokens and at 8192 tokens alike.

A reader that attends slot 0 unconditionally therefore scores 100% at any distance and
its gap does not depend on distance. That is exactly the signature above.

`ret` does not *ask* for this — the NCE target is `cos.argmax` over the bank, i.e.
content-addressed — but a fixed slot is a legal solution to every training row, and
nothing in the objective excludes it. So 128/128 is **not yet evidence of long-range
memory**. It is evidence the readout now delivers a competent answer, which is still a
large step (0.500 → 1.000, `read_v_cos` = 1.0000), but it is a different claim.

### The test that decides it (job 7753, `posrand.py`)

Same checkpoint, needle moved to a controlled offset `p` in the body, the second place
word kept out of the prompt, scored by **argmax over the 31 single-token place words**
(chance ≈ 0.032) instead of gold-versus-an-absent-foil:

* **flat in `p`** → genuine content-addressed memory; the ceiling claim stands.
* **collapses for `p > 0`** → fixed-slot read; 128/128 is a benchmark artifact and the
  fix is to randomise the needle position during `sel`/`ret`.

`posrand.py` builds its own scenes because `recall._scene` hard-wires the needle into
the prefix; it asserts the gold token occurs exactly once per row, so "argmax over
place words" cannot be won by copying an unrelated sentence. Queued as
7751 → 7752 (`pick`/`acc_o` diagnostics) → 7753 (`posrand`).

### Job 7753: died on a tokenizer collision, not on the science

`POSRAND EXIT 1` after 14 s, with nothing in the `.out`:

```
ValueError: L1024: gold station appears 2x
```

The invariant is that the gold place token appears **exactly once**, so that "argmax
over place words" measures recall and not copying. `recall.ASK[1]` renders
`"... {} is stationed at the"`, and the tokenizer splits ` stationed` into
`[' station', 'ed']` — so for every scene whose gold is `station`, that query template
injects a second copy of the answer token. Confirmed directly:

```
' station'   -> ['Ġstation']
' stationed' -> ['Ġstation', 'ed']
```

This is a data bug, not a result: the fixed-position reference row (`p=train`) had
already printed `place_top1=1.000 mean_rank=1.00 rank1=32/32` before the crash, so the
new 27-way metric does reproduce the old 128/128 on the training distribution.

Fixes, all in `posrand.py` v2 (md5 `97f7fe94357c454d81750f7dec5325df`):

1. `RandPos` drops any `ASK` template that injects a place token, so the invariant is
   enforced by construction (`asks=3 dropped_asks=1`).
2. `--preflight` builds and validates every row set and stops before the model loads —
   a data bug now costs a login-node minute instead of a queued GPU job.
3. The lead `p` is no longer silently clamped to `budget - 64`; an impossible `p`
   raises, so no row set can be mislabelled.
4. Each row set prints the needle's absolute index and bank block, which is the
   quantity the fixed-slot hypothesis is about.
5. `--off` rescores every row set with `read_scales` zeroed, separating "wrong slot"
   from "no read at all".

Preflight (all 14 row sets, every length exact):

```
places=27 asks=3 dropped_asks=1      row_sets=14
trained L=1024 p=train              rand L=1024 p=0   needle_idx=14   block=0
                                    rand L=1024 p=128 needle_idx=143  block=1
rand L=8192 p=2048 needle_idx=2062 block=16
rand L=8192 p=4096 needle_idx=4111 block=32
PREFLIGHT_OK
```

Resubmitted as 7755. The position verdict is still open.

### The NLL damage is the injection, and recall rides entirely on it (job 7754)

`natgate.py` measures natural-text NLL, recall, and the size of the injected `contrib`
vector, first with `read_scales` as trained, then with `read_scales` zeroed:

| condition | natural NLL | acc L=1024 | acc L=4096 | `contrib_rms` | `embed_rms` | ratio |
|---|---|---|---|---|---|---|
| `read_scales` as trained | **3.71624** | 1.000 | 1.000 | 0.15649 | 0.04727 | **3.31×** |
| `read_scales` zeroed (= 0) | **3.29567** | 0.46875 | 0.50000 | 0 | — | 0 |

Two things follow, and they are not the same thing:

1. **All of the NLL damage is the injection.** With `contrib ≡ 0` the NLL returns to
   3.29567 — only **+0.00915** over the frozen baseline of 3.28652, i.e. exactly the
   `sel` cost (`after-sel` measured 3.29037). Nothing about writing to the bank, the
   NCE term, or the projection weights damages the backbone. The +0.42916 in job 7751
   is `contrib` being added at every position of every text.
2. **Recall rides entirely on `contrib`.** Zeroing the read scale drops accuracy to
   0.469 / 0.500, indistinguishable from the 0.500 chance floor of the gold-vs-foil
   metric. There is no alternative path — the frozen stack does not reach the answer on
   its own. Whatever else is true, the CAM read is load-bearing.

Mechanism, from the numbers: `contrib` has **3.3× the RMS of the token embedding** at
every position. `read_scales` is initialised to 6.0 deliberately — the comment in
`models/g30.py` records that the read sat at ~0.168× residual scale and needed lifting
to make a unit-RMS gold-direction injection flip recall — and `ret` never shows the
model a single token of ordinary text, so nothing applies the counter-pressure. The
only damper in the path is the per-token gate

```python
contrib = out_projs[j](y) * sigmoid(g_read[j](r_norm(z))) * read_scales[j]
```

and with only recall scenes in the batch, that gate is free to sit open everywhere.
This is a *missing regulariser*, not a defective read: the gate already has the
capacity to close on filler and open on the query, because it is a function of the
token's own hidden state. What it lacks is a gradient telling it to.

Both fix arms were queued on that reading. What follows is what actually came back,
because the position sweep landed first and it changed the plan.

---

## 7. The position verdict: genuine memory, with a ~14% position tax

`posrand.py` scores the *same* deployed checkpoint (`checkpoints/camrec_wb128.pt`, md5
`46c286bec4941691f618d38a66c37d77`) on scenes whose needle sits at a controlled token
offset `p` in the body instead of in the prefix. Job **7755**. The metric is the honest
one: argmax over the 27 single-token place words, exactly one of which is the answer.
Chance is 1/27 = 0.037 — *not* 0.500.

| row set | needle idx | write block | top-1 | mean rank | rank-1 |
|---|---|---|---|---|---|
| trained L=1024 p=train | 11 | 0 | **1.000** | 1.00 | 32/32 |
| rand L=1024 p=0 | 14 | 0 | **1.000** | 1.00 | 32/32 |
| rand L=1024 p=128 | 143 | 1 | 0.875 | 1.81 | 28/32 |
| trained L=4096 p=train | 11 | 0 | **1.000** | 1.00 | 32/32 |
| rand L=4096 p=0 | 14 | 0 | **1.000** | 1.00 | 32/32 |
| rand L=4096 p=128 | 143 | 1 | 0.906 | 1.34 | 29/32 |
| rand L=4096 p=512 | 527 | 4 | 0.844 | 2.41 | 28/32 |
| rand L=4096 p=2048 | 2063 | 16 | 0.875 | 1.78 | 28/32 |
| trained L=8192 p=train | 11 | 0 | **1.000** | 1.00 | 32/32 |
| rand L=8192 p=0 | 15 | 0 | **1.000** | 1.00 | 32/32 |
| rand L=8192 p=128 | 142 | 1 | 0.906 | 1.81 | 29/32 |
| rand L=8192 p=512 | 527 | 4 | 0.719 | 2.41 | 23/32 |
| rand L=8192 p=2048 | 2062 | 16 | 0.875 | 2.06 | 28/32 |
| rand L=8192 p=4096 | 4111 | 32 | 0.938 | 1.31 | 30/32 |

And the control — the identical rows rescored with `cam.read_scales` zeroed, i.e. the
CAM read removed and the frozen backbone left to answer on its own:

| row set | cam=on | cam=off |
|---|---|---|
| trained L=1024 p=train | 1.000 | **0.000** (mean rank 13.22) |
| rand L=1024 p=0 | 1.000 | **0.000** (15.56) |
| rand L=1024 p=128 | 0.875 | **0.000** (14.16) |
| trained L=4096 p=train | 1.000 | **0.031** (14.06) |
| rand L=4096 p=0 | 1.000 | **0.031** (14.31) |
| rand L=4096 p=128 | 0.906 | **0.000** (16.59) |
| rand L=4096 p=512 | 0.844 | **0.094** (14.59) |
| rand L=4096 p=2048 | 0.875 | **0.000** (14.19) |
| trained L=8192 p=train | 1.000 | **0.000** (13.97) |

Mean rank under `cam=off` sits at 14.0–16.6 against a uniform-guess expectation of
$(1+27)/2 = 14$. That is the floor, exactly, with no residual signal.

### 7.1 Verdict

The fixed-slot hypothesis is **dead**. A reader that attended slot 0 unconditionally
would score ~1.000 at block 0 and collapse to chance for every `p > 0`. It does not:
accuracy stays at 0.72–0.94 for write blocks 1, 4, 16 and 32, at 19–25× chance, out to
the longest position tested. **The `128/128` is genuine content-addressed long-range
memory, not a benchmark artifact.**

The `cam=off` column is what makes that airtight: with the read zeroed the score is
0.000–0.094, i.e. chance, so no lexical shortcut, no backbone route, and no
recency heuristic can reach the answer. Only the bank delivers it.

### 7.2 But there is a real position tax, and it is not a distance effect

Every block-0 row scores exactly 1.000; every off-block row scores 0.72–0.94. Mean
off-block accuracy is 0.858. The pattern is **not monotone in distance** — p=512
(block 4) is the worst cell while p=4096 (block 32) is among the best, and the same
`p` scores the same at 1024, 4096 and 8192 tokens. So this is not decay with length
and not decay with neighbourhood density. It is a bias toward the *trained* write
block, because `_scene` hard-wires the needle into the prefix and every training row
therefore put the answer at index 11–12, i.e. block 0 at `wb=128`.

The distinction matters for the claim. "Insane recall at insane distances" is a
statement about the *distance* axis, and on that axis the model is already flat: once
the needle is off block 0, 8K scores like 1K. The remaining ~14% is a statement about
the *training distribution* axis, and it is fixable with data alone.

### 7.3 A landmine in the fix

The obvious repair is `--needle-pos rand`. Reading `camrec.Scenes._rows_rand` before
spending a GPU slot on it: it picks the query template with
`rng.choice(recall.ASK)` over the **unfiltered** list, and `recall.ASK[1]` is

```
' According to the latest records, {} is stationed at the'
```

`stationed` tokenises as `[' station', 'ed']`, so that template injects a second copy of
the answer token whenever the gold is `station` — and the builder's own
exactly-once assertion then fires:

```
raise ValueError(f'L{L}: gold x{ids.count(gid)} foil x{ids.count(fid)}')
```

This is the identical bug that killed job 7753 (see §5), now inside the trainer, where
it would abort a multi-hour job on a random row instead of a 14-second preflight.

`randval.py` builds the scenes `--needle-pos rand` would train on and reports both the
injected place words and the resulting needle-block histogram. Before the fix, at
L=1024, `--count 96 --seeds 12`:

```
place-word-injecting ASK templates: 1/4
  ' According to the latest records, {} is stationed at the' injects ['station']
rows built ok=0 failed_builds=12
  x8    first at L=1024 seed#0: L1024: gold x1 foil x1
  x4    first at L=1024 seed#3: L1024: gold x2 foil x0
RANDVAL_FAIL
```

**Not one seed built.** Note the two shapes: `gold x2` is the template injecting `station`
when `station` is the *gold*; `gold x1 foil x1` is the same injection when `station` is
the *foil*, which the builder additionally forbids (`ids.count(fid) != 0`). One template,
two failure modes, ~1.9% of rows — and 12/12 seeds is the expected outcome once you
notice the loop builds 2 × 96 = 192 rows per seed, giving $1-(1-0.0185)^{192} \approx 0.97$
per seed. So `7756 camrand` could never have produced a checkpoint.

The fix is in `Scenes.__init__`, next to the existing filler filter, because both paths
need it:

```python
self.asks = [q for q in recall.ASK
             if not any(enc(' ' + p)[0] in enc(q.format(self.names[0]))
                        for p in self.locations)]
```

and `_rows_rand` now draws from `self.asks` instead of `recall.ASK`. The fixed path is
deliberately left on the old template list: it does not assert exactly-once, and the
deployed checkpoint was trained against it, so changing it would confound a retrain with
a data change. After the fix, same command:

```
rows built ok=2304 failed_builds=0
needle blocks: 0..6 distinct=7 mean=3.1
  first [(0, 22), (1, 444), (2, 414), (3, 436), (4, 430), (5, 438)]
RANDVAL_OK
```

7 distinct write blocks at L=1024 is 1024/128 — every block reachable, mean 3.1 against
a midpoint of 3. That is the distribution the position tax needs to be trained away.

### 7.4 Why the fix has to be `--phase both`, not `--phase ret`

`camrec.py` splits the CAM parameters:

```python
SEL_PARAMS = ('cam.salience_proj',)
RET_PARAMS = ('cam.k_proj', 'cam.v_proj', 'cam.v_norm', 'cam.w_norm',
              'cam.q_projs', 'cam.r_norms', 'cam.out_projs', 'cam.g_read',
              'cam.read_scales', 'ptr_proj', 'ptr_scale')
```

`ret` trains only the second group. The salience head — the thing that decides *which 4
of 16 tokens get written* — is in the first and is frozen. So a ret-only run on
randomised positions teaches the read to address a bank whose contents are still selected
by a head that has only ever seen the needle in block 0. The block-0 bias would survive,
except now unmeasured. `camhard` therefore runs `--phase both`.

---

## 8. The combined repair: job 7758 `camhard`

Warm-started from the working checkpoint, changing exactly the two proven defects and
nothing else:

| setting | value | why |
|---|---|---|
| `--init` | `camrec_wb128.pt` | keep the read geometry that already scores 1.000 at block 0 |
| `--phase` | `both` | `ret` alone cannot touch `cam.salience_proj` (§7.4) |
| `--needle-pos` | `rand` | the ~14% position tax (§7.2) |
| `--w-nat` | `1.0`, `--nat-len 1024` | the NLL guard; natgate proved `contrib` lacks any damping (§6) |
| `--steps` / `--ret-steps` | `200` / `1200` | job 7751 did 400 + 2000 in 20 min wall, so this fits with room to spare |
| `--per-length` | `128` | 4 lengths × 128 rows, needle position random per row |
| `--eval-pos` | `fixed,rand` | keep both keys so the fix is visible as a *gap closure*, not a trade |

The preflight is the `randval.py` check above, on the exact seeds `Pool` will build
(`1409 + 1013k`), so a data abort costs seconds instead of a GPU slot.

**What success looks like.** Three numbers, and they must move together:

1. `after-ret` under `rand` rises from ~0.86 to near the `fixed` key.
2. `after-ret` under `fixed` does **not** fall — a fix that trades block 0 for the rest
   is not a fix.
3. `natural_nll_after_ret` returns to ≈3.29–3.30 from 3.71568.

### 8.1 The training phase, verified

Numbers copied from `camhard-7758.out`; nothing here is projected.

| checkpoint | natural NLL | note |
|---|---|---|
| frozen backbone (`g30`) | 3.28652 | reference |
| `camrec_wb128.pt` warm start | **3.71624** | the damage 7751 did, carried in by `--init` |
| after `sel` (200 steps) | 3.63891 | `sel` alone barely touches it — expected, it only moves `salience_proj` |
| `ret` step 400 | 3.2944 | guard already recovering |
| `ret` step 850 | 3.2394 | **below** the frozen backbone |
| `ret` step 1200 (last log) | 3.3096 | noisy, oscillation of ±0.06 across steps |

The guard is doing exactly what `natgate` predicted it would: the first 400 `ret` steps
recover 0.42 of the 0.43 that 7751 spent, and the trajectory continues under the baseline
rather than settling onto it.

`sel` was saturated from step 1 — `loss=0.0000 top1=1.000 top4=1.000 grad=0.000` at
**every** logged step. That is the second independent confirmation of §7.4's argument
(the write side was never the position-broken half): a warm-started `salience_proj` already
picks the needle out of its 128-token block at arbitrary positions, so `--phase both` was
required not because `sel` had work to do but because `ret` cannot reach the tensor at all.

`ret` also confirms the probe plumbing: `written=1.0000`, `nce_acc=1.0000`,
`read_v_cos=+0.9998…+1.0000`, `emb_cos=+0.9978…+0.9982` throughout — the needle key is in
the bank on every row and the read returns the needle's value vector to four decimals at
every length from 1K to 8K with random needle positions.

### 8.2 The evaluation, verified

Every one of the sixteen `after-ret` cells is 96/96. Copied from `camhard-7758.out`:

| length | `fixed` acc | `fixed` vs distractor | `rand` acc | `rand` vs distractor |
|---|---|---|---|---|
| 1024 | 1.000 (96/96) | 1.000, gap +20.7314 | 1.000 (96/96) | 1.000, gap +21.0990 |
| 2048 | 1.000 (96/96) | 1.000, gap +20.1955 | 1.000 (96/96) | 1.000, gap +20.5478 |
| 4096 | 1.000 (96/96) | 1.000, gap +20.8110 | 1.000 (96/96) | 1.000, gap +21.0621 |
| 8192 | 1.000 (96/96) | 1.000, gap +20.7059 | 1.000 (96/96) | 1.000, gap +20.8676 |

Gold-vs-foil margins, both position modes, all lengths: **+20.3705 … +21.5844**. The
distractor column is the real test — the distractor is a place word *present in the
prompt*, ~166–178 tokens from the end at every length, so gold-versus-distractor is
memory against recency with both candidates in context, and it is also 96/96 everywhere.

The `pick` bucket printed on every row is `{'gold': 1.0, 'foil': 0.0, 'distractor': 0.0,
'other': 0.0}` — the argmax over the whole 50k vocabulary is the gold token on every row,
not merely the better of two candidates.

Against the three criteria in §8:

| criterion | result |
|---|---|
| 1. `rand` rises from ~0.86 toward `fixed` | **met and exceeded.** 0.86 → 1.000 at 1024/2048/4096/8192. The two keys are now identical. |
| 2. `fixed` does not fall | **met.** 1.000 at every length, and 8192 was never previously *measured* under `fixed` on a repaired checkpoint. |
| 3. `natural_nll_after_ret` ≈3.29–3.30 | **met.** Post-hoc line printed: `natural_nll_after_ret=3.26517` — *below* the frozen backbone's 3.28652, i.e. recall training cost nothing on natural text and actually bought 0.0214 NLL. (Training-step value was `ret step=1200 nat=3.3096`; the 0.044 gap between the two is the same 96-row pool noise that moves every `ret` log line.) |

Because the two keys are now the same number, the "position tax" of §7.2 is gone: it was
not a distance effect, it was the write half only ever having seen block 0. `--phase both`
with `--needle-pos rand` removed it in 200 + 1200 steps.

**One structural defect found in the harness while reading this.** The `--out` checkpoint
was written on the *last* line of the run, after a full eval sweep plus an opt-in-free
`pool` rescoring loop. `ret` itself is 12 minutes; the eval is hours. So a wall-time kill
would discard a finished training run and force a replay to recover weights that already
existed. `camrec.py` now saves immediately after `phase_ret` and gates the pool rescorer
behind `--pool-check`. Nothing between the save and the old save site mutates a parameter,
so the artifact is byte-identical to what the old ordering would have produced.

Pool-versus-fresh, the overfitting control, is also clean at *every* length, not just 1024.
The four `pool` rows rescore the checkpoint on the exact 128 training rows that produced it:

| length | `pool` acc | `pool` vs distractor | `after-ret/fixed` acc |
|---|---|---|---|
| 1024 | 1.000 (96/96), gap +21.1208 | 1.000, gap +20.5160 | 1.000 |
| 2048 | 1.000 (96/96), gap +21.3343 | 1.000, gap +20.7546 | 1.000 |
| 4096 | 1.000 (96/96), gap +21.2808 | 1.000, gap +20.6560 | 1.000 |
| 8192 | 1.000 (96/96), gap +20.9556 | 1.000, gap +20.6642 | 1.000 |

The model is not fitting its own 128-row pool: the margin on seen rows (+20.96…+21.33) is
statistically indistinguishable from the margin on fresh rows (+20.37…+21.58). The
ceiling is not the data.

**Provenance.** `===== CAMHARD EXIT 0 =====`, then
`out checkpoints/camhard_wb128.pt md5=a07e649323c991e52ecb1a14e7131990`, 100,360,759 bytes.
That md5 is what job 7760 printed on its own first line (`ckpt checkpoints/camhard_wb128.pt
md5=a07e6493…`) — so every number in this section and every number from the survey
that follows were produced by the same weights.

---

## 9. The survey (job 7760): distance is solved, capacity is not

Three stages in one 4:00 job on `gpu-pt1-05`, all `EXIT 0`, all on the md5 above. This
section is copied from `survey-7760.out`; nothing is projected.

### 9.1 Distance is not the limit, and it never was

`POSFAR` (`posrand.py`), argmax over the 27 single-token place words, chance 0.037:

| length | needle at | block | `place_top1` | `mean_rank` | rank1 | sec |
|---|---|---|---|---|---|---|
| 16384 | trained position | — | **1.000** | 1.00 | 16/16 | 29.5 |
| 16384 | 0 | 0 | **1.000** | 1.00 | 16/16 | 23.4 |
| 16384 | 4096 | 32 | **1.000** | 1.00 | 16/16 | 23.4 |
| 32768 | trained position | — | **1.000** | 1.00 | 16/16 | 47.0 |
| 32768 | 0 | 0 | **1.000** | 1.00 | 16/16 | 46.7 |
| 32768 | 4096 | 32 | **1.000** | 1.00 | 16/16 | 47.0 |
| 32768 | 16384 | 128 | **1.000** | 1.00 | 16/16 | 47.0 |

Seven cells, 112 rows, `mean_rank = 1.00` in every one. There is no decay at 4×, 8×, or
16× the length where the bank first fills (8192). The needle at `p=0` in a 32768-token
sequence is **32752 tokens** back and is still rank 1.

**This cannot be the backbone attending, and that is provable rather than assumed.**
`models/g28.py` sets `ATTN_HIST = 144` and `turbo` builds its mask from
`WINDOWS[i] == 128`, so the receptive field of a token is at most ~272 tokens. A needle
32752 tokens back is outside it by two orders of magnitude. The retrieval is the CAM.

So the 8K "wall" of §3.1 was an artifact of where the *bank first fills*, not of
retrieval. The bank is oversubscribed ~4× at 32K (`4 writes × 256 blocks = 1024` candidates
into 256 slots) and eviction is gate-priority rather than FIFO, so the fact entries — which
carry gate scores an order of magnitude above filler — are the ones that survive.

### 9.2 ~~GATESTAT: the write gate does not fire on the needle~~ — **withdrawn: measured at the wrong token**

> [!WARNING]
> This section's conclusion was wrong, and the reason is a harness defect rather than a
> re-reading of the numbers. The measurement is retained below because §9.4 and §9.5 were
> built on it; the corrected reading follows the tables.

The gate scores, `sigmoid(salience_proj(h))`, over 8192 tokens of natural text and over
the three scene variants:

| population | p50 | p90 | p99 | p99.9 | max |
|---|---|---|---|---|---|
| `NAT`, per token | 2e-05 | 0.00433 | 0.826 | 0.999 | 1.0 |
| `NAT`, block max | **0.877** | 0.9996 | 1.0 | 1.0 | 1.0 |
| scene, `needle` token | **0.0** | 0.0 | 0.0 | 0.0 | **0.0** |
| scene, `other` (ordinary) | 0.0 | 4e-05 | 0.0011 | 0.0121 | 1.0 |

The needle token scored **exactly 0.0** — below the 99.9th percentile of ordinary text
(0.0121). The `SEPARATION` line stated the same thing in the form the planned fix needed:

```
{"rand p=0":    {"needle_min": 0.0, "needle_p50": 0.0, "other_p99": 0.0011, "other_p99_9": 0.01205, "other_max": 1.0}}
{"rand p=1024": {"needle_min": 0.0, "needle_p50": 0.0, "other_p99": 0.00113, "other_p99_9": 0.01301, "other_max": 1.0}}
{"rand p=4096": {"needle_min": 0.0, "needle_p50": 0.0, "other_p99": 0.00106, "other_p99_9": 0.01205, "other_max": 1.0}}
```

#### Why the above is invalid

`posrand.RandPos.rows` returned `len(start) + p` as its needle index — the index of the `" A"`
that *opens* the needle sentence, `' A later note puts {target} at the {gold}.'`, **not** the
gold place token. The two builders that actually train and score the model disagree with it:

| builder | needle index | used by |
|---|---|---|
| `camrec.Scenes._rows_rand` | `len(start) + p + sentence.index(gid)` (`camrec.py:461`) | training (`camhard`, `camrec`) |
| `multifact.MultiFact` | gold token, asserted `ids[needle] == gid` | 7761 train + `multirec.py` |
| `posrand.RandPos` | ~~`len(start) + p`~~ → gold token | `gatestat.py` only |

So every number in the `needle` row above describes a token the gate was **never trained to
select**. Two further details make the column worse than a simple offset: the `trained` scene
passed `idx = -1` and so contributed **no** needle sample at all, and the three `rand` scenes
all inherited the same wrong position. Fixed with an assert in `posrand.py`; preflight now
reports `needle_idx` 23/153/537/2073 instead of the sentence starts.

#### The corrected reading

`needle = 0.0` at *every* percentile including the max is not an untrained response — a
randomly initialised gate sits near 0.5. Reaching 0.0 needs a large negative logit, i.e.
deliberate suppression. That is exactly what `selection_loss` produces for a *sibling* of the
target: it is a within-block contrast that must make one token top-1 out of 128, and it drives
the other 127 down. `" A"` is a sibling. The gate is a **gold-token** detector, and §9.2
measured one of the tokens it suppresses.

Job 7761's `sel` phase tests this directly on `multifact` rows, whose needle index is the gold
token and is asserted:

```
sel step=1   L=(2048, 2) loss=0.0000 top1=1.000 top4=1.000 grad=0.000 sec=183.3
sel step=200 L=(8192, 1) loss=0.0000 top1=1.000 top4=1.000 grad=0.000 sec=263.1
```

The gold token is already the top-gated token in its block, at every logged step, with no
gradient needed. `camgate` is therefore **reopened**, not dead.

> [!NOTE]
> The rest of 7761 then confirmed this from the other side. The `ret` phase reached
> `acc=1.0000` at every cell from step 500 onward with the gate never touched, and the
> one-fact regression on the resulting `cammulti_wb128.pt` is 16/16 at both L=1024 and
> L=8192. The gate needed no gradient because it was already correct; the loss it was
> given in `sel` was simply the wrong lever, which is what `grad=0.000` had been saying.

#### What is still true

The coverage argument below is unaffected — it uses only `NAT` numbers. And the decisive
quantity for admission was never computed: the needle's gate **minus the max filler gate in the
same block**, against `NAT blk_max` p50 = 0.877. `needle_min` vs `other_p99.9` compares a
block-internal maximum against a whole-row percentile, which is not a thresholding margin for
a rule that writes the top 4 per block.

The `SWEEP` lines confirm gating is also unnecessary for coverage. Even at a 0.9 per-token
threshold an 8192-token natural passage proposes 276 writes (block-gated: 496 at 32K) — still
over 256 slots. Aggressive gating cannot make coverage fit in the bank. Eviction already
handles it. Admission would be worth having only because it would let 256 slots hold **only**
facts.

### 9.3 MULTIREC: one real failure, and its signature is diagnostic

N facts planted in one sequence, one query, 27-way argmax, chance 0.037. `copy` is the
baseline for answering with a random *present* fact.

| cell | hit | wrongfact | absent | copy | mean_rank |
|---|---|---|---|---|---|
| N=1 L=2048 | **1.000** | 0.000 | 0.000 | 1.000 | 1.00 |
| N=2 L=2048 | 0.688 | 0.312 | 0.000 | 0.500 | 1.94 |
| N=4 L=2048 | 0.688 | 0.312 | 0.000 | 0.250 | 1.69 |
| N=8 L=2048 | 0.125 | 0.875 | 0.000 | 0.125 | 9.56 |
| N=1 L=4096 | **1.000** | 0.000 | 0.000 | 1.000 | 1.00 |
| N=2 L=4096 | 0.438 | 0.562 | 0.000 | 0.500 | 1.69 |
| N=4 L=4096 | 0.188 | 0.812 | 0.000 | 0.250 | 2.81 |
| N=8 L=4096 | 0.062 | 0.938 | 0.000 | 0.125 | 8.31 |
| N=16 L=4096 | 0.125 | 0.875 | 0.000 | 0.062 | 12.06 |
| N=1 L=8192 | **1.000** | 0.000 | 0.000 | 1.000 | 1.00 |
| N=2 L=8192 | 0.625 | 0.375 | 0.000 | 0.500 | 1.50 |
| N=4 L=8192 | 0.375 | 0.625 | 0.000 | 0.250 | 3.38 |
| N=8 L=8192 | 0.125 | 0.875 | 0.000 | 0.125 | 6.88 |
| N=16 L=8192 | 0.125 | 0.750 | **0.125** | 0.062 | 9.88 |

Read the columns, not the accuracy.

- **`absent` is 0.000 in 13 of 14 cells.** The answer is essentially always a place word that
  was in the prompt. So this is **not** a write or capacity failure: the facts *are* in the
  bank. (The single exception, N=16 L=8192, is the one cell where `4 × 256 blocks` is at its
  most oversubscribed — and even there it is 0.125, not the collapse a coverage failure
  would produce.)
- **`wrongfact` carries all the loss**, and it rises monotonically with N at fixed L:
  0.00 → 0.31 → 0.31 → 0.88.
- **It also rises with L at fixed N** (N=2: 0.312 → 0.562 at 2048 → 4096). More filler means
  more competing entries in the bank, and more competition means more wrong picks. That is
  the signature of **key collision**, not of dilution of a signal.
- `N=1` is 1.000 in every length — the row builder and the query template are fine.

At N=8, `hit = 0.125 = copy` exactly and `mean_rank = 9.56 > 8`: the gold is not even
ranking among the eight facts. At N=2 the same measurement gives 0.688 > 0.500, so a *little*
name-conditioning exists and it saturates quickly. The address condition degrades from
"works" to "blind" somewhere around four to eight competing facts.

### 9.3b Trained on 1–8 facts, and nothing moved — the OOD objection is dead

§9.3 could not say whether the architecture fails or was merely never asked. Job 7761 asked it:
`camhard_wb128.pt` was finetuned on N ∈ {1,2,4,8} at lengths 2048/4096/8192 — *exactly* the
distribution `multirec.py` scores — giving `cammulti_wb128.pt` (md5 `2be8babb…`). Job 7762 then
scored both checkpoints through the fixed `occ` path. `copy` = 1/N exactly in every cell, so it is
the recency baseline and nothing else.

| cell | hit `camhard` | hit `cammulti` | `copy` | `wrongfact` before → after | `absent` before → after | `occ` |
|---|---|---|---|---|---|---|
| N=1 L=2048 | **1.000** | **1.000** | 1.000 | 0.000 → 0.000 | 0.000 → 0.000 | 64/256 |
| N=2 L=2048 | 0.625 | 0.688 | 0.500 | 0.375 → 0.312 | 0.000 → 0.000 | 64/256 |
| N=4 L=2048 | 0.562 | 0.312 | 0.250 | 0.438 → 0.688 | 0.000 → 0.000 | 64/256 |
| N=8 L=2048 | 0.125 | **0.062** | **0.125** | 0.875 → 0.938 | 0.000 → 0.000 | 64/256 |
| N=1 L=4096 | **1.000** | **1.000** | 1.000 | 0.000 → 0.000 | 0.000 → 0.000 | 128/256 |
| N=2 L=4096 | 0.438 | 0.625 | 0.500 | 0.562 → 0.375 | 0.000 → 0.000 | 128/256 |
| N=4 L=4096 | 0.250 | 0.188 | 0.250 | 0.750 → 0.812 | 0.000 → 0.000 | 128/256 |
| N=8 L=4096 | 0.000 | 0.125 | **0.125** | 1.000 → 0.812 | 0.000 → 0.000 | 128/256 |
| N=16 L=4096 | 0.125 | 0.062 | 0.062 | 0.812 → 0.875 | 0.062 → 0.062 | 128/256 |
| N=1 L=8192 | **1.000** | **1.000** | 1.000 | 0.000 → 0.000 | 0.000 → 0.000 | 256/256 |
| N=2 L=8192 | 0.688 | 0.438 | 0.500 | 0.312 → 0.562 | 0.000 → 0.000 | 256/256 |
| N=4 L=8192 | 0.250 | 0.250 | 0.250 | 0.750 → 0.750 | 0.000 → 0.000 | 256/256 |
| N=8 L=8192 | 0.188 | 0.125 | **0.125** | 0.812 → 0.875 | 0.000 → 0.000 | 256/256 |
| N=16 L=8192 | 0.062 | 0.000 | 0.062 | 0.875 → 1.000 | 0.062 → 0.000 | 256/256 |

**The noise floor comes first, because it bounds every claim above.** n = 16 per cell, so one
sample is 0.0625 and SE is 0.08 at p ≈ 0.3 and 0.11 at p ≈ 0.5. Every before/after difference in
the table is 1–2 samples. **Nothing moved outside noise, in either direction.** Multi-fact
fine-tuning neither helped nor hurt: at N ≥ 2 it was a no-op. What *is* outside noise is the
comparison to `copy`: `cammulti` at N=8 is 0.062 / 0.125 / 0.125 against 0.125, and at N=16 is
0.062 / 0.000 against 0.0625. It has not cleared recency in a single cell.

Two facts from the same job are worth recording because they were impossible to get before:

- **`occ` is now real, and it is the whole span.** 64/256 at 2048, 128/256 at 4096, 256/256 at
  8192, identical for both checkpoints. Occupancy tracks `L / wb` exactly, so the bank is
  saturated — not sparse — at 8192. The zero-eviction claim holds, and 7761's failure was never
  coverage.
- **`absent` = 0.000 in 12 of 14 cells** in both tables. The model always answers with a place
  that was in the prompt. §9.3's conclusion survives the OOD test intact.

### 9.3c The mechanism, measured directly: the keys are one vector

MULTIREC reports the outcome. `keysep.py` measures the cause on fresh rows through the training
forward (`compute_tail`), for `camhard` and `cammulti` at N=4 and N=8:

| checkpoint | cell | `fact-fact` | `fact-fill` | `own` | `frank` | `qgap` | `lost` |
|---|---|---|---|---|---|---|---|
| `camhard` | N=4 L=2048 | +0.867 | −0.492 | 1.000 | 2.75 | −0.016 | 1.00 |
| `camhard` | N=8 L=2048 | +0.873 | −0.482 | 1.000 | 4.00 | −0.025 | 0.88 |
| `camhard` | N=4 L=8192 | +0.867 | −0.515 | 1.000 | 2.38 | −0.006 | 0.75 |
| `camhard` | N=8 L=8192 | +0.863 | −0.514 | 1.000 | 4.25 | −0.022 | 1.00 |
| `cammulti` | N=4 L=2048 | +0.786 | −0.595 | 1.000 | 2.75 | −0.036 | 0.75 |
| `cammulti` | N=8 L=2048 | +0.793 | −0.582 | 1.000 | 3.00 | −0.052 | 0.62 |
| `cammulti` | N=4 L=8192 | +0.798 | −0.608 | 1.000 | 2.25 | −0.009 | 0.75 |
| `cammulti` | N=8 L=8192 | +0.786 | −0.600 | 1.000 | 5.12 | −0.088 | 1.00 |

`fact-fact` is the cosine between two **different** facts' write keys; `fact-fill` is a fact key
against a non-fact slot; `frank` is the rank of the queried fact's slot among the N fact slots by
query cosine (chance = (N+1)/2 = 2.5 and 4.5).

So the store separates **fact from filler almost perfectly** — anti-correlated at −0.48…−0.61 — and
separates **fact from fact not at all**, at +0.79…+0.87. That single asymmetry explains the whole
table above at once: it is why the gate is a correct gold-token detector, why `own` = 1.000 (every
fact *is* written), why N=1 is 1.000 at every length out to 8192 (there is no second fact to
confuse), and why every N ≥ 2 cell falls to recency. `frank` at chance with `lost` up to 1.00 says
the query does not route to its own fact either.

`fact-fact` moved +0.867 → +0.786 under multi-fact training, i.e. it barely moved: 8 rows apart.
The loss gave the keys no pressure to separate, because a softmax over near-identical logits has
almost no gradient for separation — which is exactly why `nce_acc` sat at 0.25…0.605 and `nce` flat
at ≈1.02 for 1200 steps while pool error fell to `ce` 0.19.

The same flatness starves the **query** side, and this is the part that matters for sequencing the
fix. If every `sim` in `cross_entropy(sim / tau, slot)` is the same, the gradient with respect to
`q` vanishes too. So NCE could not teach `q` to name the entity either — 1200 steps of it left
`frank` at chance and `qgap` negative. Breaking the collinearity is therefore not one of two
independent fixes to apply in either order; it is the **enabling** step, the thing that gives NCE a
gradient with which to train the query at all.

### 9.3d The collapse is not a linear offset, and the query is not innocent

The obvious cheap fix is to subtract the shared direction and renormalise. Job 7763 (`centfix`)
tried both estimators of it, on both checkpoints.

| centring `m` | `fact-fact` before → after | `frank` before → after | `qgap` before → after |
|---|---|---|---|
| mean **live bank** key (deployable) | +0.790 → **+0.916** | 3.00 → 3.00 | −0.055 → −0.024 |
| mean of the **N fact keys** (diagnostic) | +0.790 → −0.324 | 3.00 → 2.88 | −0.055 → **−0.140** |

(N=4 L=2048 `cammulti`; the other three cells behave the same, and so does `camhard`.)

- **The deployable estimator makes it worse.** The bank is mostly filler at these N, so its mean
  points at the filler direction; subtracting it removes the *useful* anti-correlation and leaves
  the fact keys even more aligned (+0.79 → +0.92, +0.86 → +0.94). A fix applied to the right
  quantity with the wrong statistics is worse than no fix.
- **The diagnostic one is arithmetic, not evidence.** `fact-fact` → −0.324 at N=4 and −0.138 at
  N=8 are exactly −1/(N−1) = −0.333 and −0.143, the value *any* zero-sum set of that size must
  give. It says the mean is one large shared component. It does not say the residual is a usable
  identity code.
- **Routing does not improve under either.** That is the decisive part. `frank` stays at chance and
  `qgap` goes *more* negative. Cleaning up the keys cannot rescue the read if the query is not
  pointing at the right fact — and it is not. The earlier `qgap ≈ 0` numbers were ambiguous
  precisely because collinear keys make `q·kf` constant regardless of `q`; orthogonalising the keys
  removes that ambiguity and the answer is the unhelpful one.

**Both sides need pressure**: keys that carry identity, and a query trained to address them. A
post-hoc linear transform is ruled out. Job 7764 puts a direct gradient on the measured fault
(`--w-decor` = mean `relu(cos)²` over live key pairs, `relu` load-bearing so the useful negative
fact/filler cosine is untouched) and simultaneously repairs `acc` — the metric that hid all of
this, which was `float(batch_mean_gap > 0)`, satisfied with probability ≈ 1 − (1/N)⁸ by a pure
recency policy, and measured only on the 768-row cycled pool.

### 9.3e The separation term was aimed at the wrong population (job 7764)

7764 ran two arms, identical except `--w-decor`, both warm-started from `camhard_wb128.pt`, both
`--per-length 512` and 1200 ret steps. `fact-fact` is from fresh rows, `n=8` per cell, four cells
each.

| | `--w-decor 0.0` | `--w-decor 1.0` |
|---|---|---|
| `fact-fact` (4 cells) | 0.984 / 0.987 / 0.986 / 0.985 | 0.983 / 0.986 / 0.986 / 0.985 |
| `fact-fill` (4 cells) | −0.333 / −0.321 / −0.352 / −0.347 | −0.167 / −0.148 / −0.173 / −0.165 |
| `frank` N=4 / N=8 @8192 (chance 2.5 / 4.5) | 3.12 / 5.38 | 2.88 / 4.75 |
| `qgap` N=4 / N=8 @8192 | −0.011 / −0.011 | −0.006 / −0.007 |
| MULTIREC N=8 @2048/4096/8192 (`copy` 0.125) | 0.250 / 0.062 / 0.188 | 0.062 / 0.125 / 0.125 |
| MULTIREC N=16 @4096/8192 | 0.125 / 0.000 | 0.000 / 0.000 |
| `decor` in the log, start → end | 0.3645 → 0.036 | 0.3645 → 0.036 |

Noise floor first: fresh MULTIREC is `n=16`, so one row is 0.0625 and SE is ≈ 0.08 around p ≈ 0.3.
Nothing in either arm clears that bar in either direction — the treatment is not worse than the
control, and it is not better. At N≥2 the term was a no-op.

**Why it was a no-op, and it is not the reason the pre-registered rule named.** The rule said: if
`fact-fact` does not fall, the write path is not responding to key gradients, suspect the Triton
backward. That branch is refuted twice over. First, the smoke stage had already measured
`k_proj.weight` at gradient **0.745**, the largest of any CAM tensor (vs 0.339 `v_proj`, 0.515
`g_read.0`), so the kernel backward does carry the key gradient. Second, `decor` itself fell
**10x** — 0.3645 to 0.036 — so the keys *were* moving. Read literally, the rule would have sent
this job into the Triton kernel.

The real cause is the pair set. The term averaged `relu(cos)²` over **every pair of live slots in the
bank**, and 7765 measured that population exactly on this checkpoint (`keysep --decor-split`, `n=8`
rows per cell) instead of inferring it:

| cell | live slots | all pairs | fact pairs | fact share | fact cos | filler–filler cos | fact penalty | filler penalty | all-pairs penalty |
|---|---|---|---|---|---|---|---|---|---|
| N=4 L=2048 | 60 | 3 540 | 12 | **0.339 %** | 0.984 | 0.654 | 0.9681 | 0.4510 | 0.3957 |
| N=8 L=2048 | 60 | 3 540 | 56 | **1.582 %** | 0.986 | 0.644 | 0.9731 | 0.4410 | 0.3458 |
| N=4 L=8192 | 252 | 63 252 | 12 | **0.019 %** | 0.986 | 0.659 | 0.9713 | 0.4541 | 0.4400 |
| N=8 L=8192 | 252 | 63 252 | 56 | **0.089 %** | 0.985 | 0.660 | 0.9709 | 0.4554 | 0.4277 |

The pairs the term existed to separate were **between 0.019 % and 1.6 % of its mean**, and at N=8,
L=8192 — the cell that fails hardest — **0.089 %**. The mean they were averaged into was 0.35–0.44,
carried by *filler-filler* pairs sitting at cos **+0.65**. The bank is not one collapsed cluster but
two: filler keys mutually +0.65, fact keys mutually +0.985, fact-vs-filler −0.33. The model learned
"there are two kinds of thing, filler and fact" and nothing finer — §9.3c restated as geometry.

Two numbers here differ from the first write-up and both corrections matter: the fact share is a
**range 0.019 %–1.6 %**, not a flat 0.086 %, and the all-pairs penalty measures **0.35–0.44** where
7764's training log ended at **0.036**.

> [!WARNING]
> That 10x gap is not explained. It means the old term *did* decorrelate its 512-row training pool
> while the same checkpoint still reads filler-filler cos 0.65 on fresh rows — the reduction did not
> generalise off the pool. That is a second, independent reason the arm did nothing, and it is left
> open rather than explained: the term has been replaced and 7765's `ff` column settles the science.
> It is recorded here so the number is not quietly dropped, in keeping with the four earlier
> measurement defects in this project.

With every `sim` near-tied the reader — top-4 sparse, `INV_TAU = 1/0.07`, sink `COS_SINK = 0.30` —
selects 4 of the 8 fact slots essentially arbitrarily and blends their four values, which is exactly
`wrongfact ≈ 0.875–1.0` with `hit` at `copy`. `mean_rank` 5.0–6.3 says the gold is usually not even
selected. That fixes the quantitative target: a weight ratio of `e^3.6 ≈ 35` between gold and
runner-up needs `qgap ≳ +0.25` at `INV_TAU = 14.286`, against the **−0.01** measured. `NCE_TAU = 0.10`
asks for roughly the same gap, so there is no train/reader temperature mismatch to exploit — the
query has to become ~25x more selective than it is.

> [!IMPORTANT]
> The lesson generalises past this job: a loss can be finite, non-zero, differentiable, carry a
> large gradient, *and* move in the right direction — and still be training a different population
> from the one the diagnosis named. 7764 is the first case in this project where the "is the
> mechanism live?" smoke test passed and the term was nevertheless inert. Checking that the
> machinery runs is not the same as checking that it is pointed at the fault.

So decor was never given to the fact keys. That leaves the mechanism untested rather than refuted,
which is what job 7765 changes: `decor` is recomputed over the **N fact keys of each row**
(`fact_idx`, threaded from `MultiPool.batch`), the same population `keysep.fact-fact` measures, so
the training-log `decor` and the fresh-row diagnostic are now the same number and the log also
carries `ff`, the raw cosine. The old definition is reported below as the control arm, and
`camdiv_d00.pt` (identical hyperparameters, `--w-decor 0.0`, same seed) serves as the baseline
without spending a GPU arm on it.

Independently of that fix, 7764 reproduced 7763's routing result on a changed checkpoint: `qgap`
negative in all eight cells of both arms and `frank` at chance. The query not carrying the queried
entity is now measured on three checkpoints and four training configurations, and it does not move
when the key side moves.

### 9.3f The right population, the same null — and a ceiling nobody had measured (job 7765, arm 0.3)

7765 gave `decor` the population it was always meant to have: the `C(N,2)` pairs among the N fact keys
of each row, threaded through `MultiPool.batch` as `fact_idx`, which is by construction the same set
`keysep.fact-fact` reports. The mechanism was live in the 7764 sense — `ff` moved immediately, 0.8732 at
step 1 to 0.3527 at step 1200. And the fresh-row result is unchanged:

| cell | control `camdiv_d00` | arm 0.3 `camdiv2_d03` | moved |
|---|---|---|---|
| N=4 L=2048 | 0.984 | **0.873** | −0.111 |
| N=8 L=2048 | 0.986 | **0.888** | −0.098 |
| N=4 L=8192 | 0.986 | **0.872** | −0.114 |
| N=8 L=8192 | 0.985 | **0.876** | −0.109 |

Not to 0.50 as the pre-registered rule required — to 0.873, and no further, at `n=8` per cell. The
reads followed nowhere: fresh MULTIREC at N=8 is 0.188 / 0.062 / 0.125 against `copy` 0.125 at all
three lengths, `mean_rank` 6.50 / 6.44 / 5.25, `frank` 2.50–4.38 (chance), `qgap` −0.013…−0.021. The
store and the query were not collateral damage: `written` stayed 1.0000 at every logged step, `nce_acc`
0.44–0.52, and `fact-fill` moved the *right* way, −0.33 → −0.40.

> [!WARNING]
> Read literally, the pre-registered rule fires its second branch — *separation is necessary and not
> sufficient* — and that branch prescribes `camident` next. That prescription is **not** being
> followed yet, because the measurements do not support its premise. The branch assumed `ff` was a
> valid estimate of the mechanism; §9.3f shows it is a pool statistic that does not transfer, and the
> distance from 0.873 to 0.50 may not be walked by any linear key map at all. Building `camident` on
> that assumption would be the fourth job in a row spent on an unmeasured premise.

**Two facts from this arm change the diagnosis.**

First, `decor` and `ff` diverged, and the divergence is informative. At step 1 they are consistent:
`ff` 0.8732, `decor` 0.7636 = relu(0.8732)². By step 1175 they are not: `ff` 0.4174 with `decor` 0.5710,
so mean-of-squares is 0.397 above square-of-mean. That is only possible if the 28 pairwise cosines
split into two groups — roughly 16 pairs still near 1.0 and 12 pushed to ~0 — instead of all moving
together. The pool-level penalty was paid by rearranging a minority of pairs. A mean over pairs cannot
tell you that; only the pair distribution can, and the log does not carry it.

Second, this resolves the open 10× gap from §9.3e, and the answer is not flattering. 7764's log ended at
`decor` 0.036 while the same checkpoint measured an all-pairs penalty of 0.35–0.44 on fresh rows. The
population was the same in both numbers, so the gap is not a population artefact: the training pool is
`--per-length 512` **fixed** rows cycled ~37 times, its filler lines recur to the token and its
(name, place) pairs recur exactly, so a separation term can be satisfied by moving those specific keys
without moving the function. **A training-pool value of any separation term in this setup is not a
held-out estimate of anything**, and the honest reading of 7764's 0.036 is *satisfied on the pool*, not
*the mechanism works*.

That leaves a cheaper explanation for all three nulls than an optimiser fault, and nobody has tested it.
`k_proj` is 128×512 and `q_projs` are linear; the backbone is frozen; the only trained object between a
token's hidden state and the key is a linear map. If `h` at the place token does not contain a
*linearly decodable* trace of which name was named there, then 0.873 is the ceiling, no weight or
pair set or temperature reaches 0.50, and `camident` would be built on sand. Job **7768** measures that
ceiling directly: it harvests `w_norm(z)` at each fact's place token and `r_norms[0](z)` at the query's
final token, fits an **unconstrained** 512×512 bilinear and a shared 1-hidden-layer map with the same
NCE on a disjoint row set, and scores held-out `frank`. It also fits the same maps with the key taken
at the **name** token inside the needle, which is the design test for keying on the entity rather
than the attribute.

And a second, prior question is now open and cheap to settle. Every checkpoint prints, at N=8,
`written=1.0000  nce_acc=0.44  read_v_cos=0.73  emb_cos=0.73` **and** `hit=0.125`. The read is close to
the gold place embedding and the answer is still wrong seven times in eight, so the chain may be
breaking at the readout rather than at the store — where `keysep` and `multirec` each read one link and
neither reads both. Job **7767** measures the readout's ceiling (`read_nn`: is the gold place the
nearest of the 27 place embeddings to the read vector the CAM actually produced) and sweeps the
authority `alpha` on `logits += alpha*(embed[places] @ contrib)` — which is `--vocab-ptr` with its
untrained `ptr_proj` replaced by the identity — and cross-checks the gold slot's rank among all live
slots against the `nce_acc` the log printed, since those two are computed on different row sets by
different scripts and neither may be leaned on until they agree.

### 9.4 One mechanism covers §9.1, §9.2 and §9.3

1. The write gate ranks tokens *within* a 128-token block and keeps the top 4, and each kept
   entry's key is `cam.k_proj(cam.w_norm(z))` at that token — a learned 4x32 projection of the
   residual stream at *one* position, not a hand-built structural descriptor. (`NAT blk_max`
   p50 = 0.877 says the gate fires confidently on ordinary text; §9.2's claim that it fires on
   *structure* rather than on identity is withdrawn, and the gold token is in fact top-1 of
   its block.)
2. **Hypothesis, not yet measured:** because `RET_PARAMS` trains `cam.k_proj`/`cam.q_projs`
   only on one-fact sequences, the key may have been optimised to separate *gold from
   filler* and not *fact from fact*. Two facts in an identical template differ only in one
   token, so their keys could be nearly the same vector: the query locates "a fact" but not
   "this fact", `wrongfact` rises, `absent` stays flat. Within a 128-token block the
   structural token can see the name, so the name is present in the *value* — which is why
   one fact retrieves perfectly at any distance.
3. This is a plausible reading of §9.3, and it is the reading §9.5's multi-fact training
   tests, but the cosine numbers that would confirm it have never been printed. `keysep.py`
   measures them directly (`fact-fact` vs the `fact-fill` control, and `frank` for query
   routing) because both candidate faults — collided keys and a misrouted query — predict a
   rising `wrongfact` and need opposite fixes.
4. Two alternatives are already excluded. Duplicate suppression at write time cannot be the
   mechanism: `theta_hit = 1.5` and cosine cannot exceed 1.0, so no write is ever declined
   (every one of the `4 per block` is an admission contest). Nor can it be capacity:
   `absent = 0.000` in 13 of 14 cells says the entries are in the bank.
5. Distance being free is explained without reference to keys: there is only ever one fact,
   so gate-priority eviction protects it at any oversubscription.

### 9.5 But MULTIREC is also out of distribution, and that has to be tested first

`camrec.Scenes` builds **exactly one fact**:
`start = "The duty roster puts {target} at the"`, one place, one needle index. There is no
code path in the training recipe that ever puts two facts in a sequence. So the model has
*never been asked* to condition a read on which entity the query names.

This is the third instance of the same error in this investigation: 7755's "position tax"
was not distance, it was that the write half had only ever seen the needle in block 0. Before
the collision mechanism of §9.4 is accepted as an *architectural* ceiling, the model must be
trained on N facts. If it then learns N=8, the architecture is fine and MULTIREC was an
OOD measurement; if it plateaus near `copy`, §9.4 is a real ceiling and the fix is a key that
carries identity.

That is the next job: `--multifact` in `camrec.py`, N sampled from {1,2,4,8}, warm start
from `camhard_wb128.pt`, then rescore with `multirec.py`.

