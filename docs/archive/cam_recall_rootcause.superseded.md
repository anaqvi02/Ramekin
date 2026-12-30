# Why the CAM never recalled — verified causes and the fix in flight

Status: diagnosis complete and evidenced; the fix is training as job `7726`.

## The question this settles

`g30` reaches NLL 3.1256 and loses +0.124 when the CAM read is zeroed, so the CAM is
doing *something*. Yet recall sits at `both = 2/32` at every distance from 1024 to 8192.
This note records what is actually broken, with the commanded output that shows it.

## Cause 1 — the write gate has never received a gradient

`variants.write_cam` builds a selection score from `cam.salience_proj(h)` and feeds it to
the Triton writer. Reading `scripts/cam_write_arm1.py` (the deployed writer) end to end, the
gate value `pt` reaches the bank by four routes, and only two of them are differentiable:

| Route | Code | Gradient to `salience_proj` |
|---|---|---|
| which 4 of 16 positions are written | `score.argsort(...)[..., :4]` | **no** — an ordering returns indices |
| retention order | `prio = max(prio, w_write*pt)`, then `argmin` for eviction | **no** — `prio` is detached into state |
| admission amplitude | `sig_evict = sigmoid(20*(pt - p_min - 0.05))` | yes — differentiated at lines 223-225 |
| write strength (needs `'gwrite'`) | `values = values * gate` | yes — added by this fix |

So an earlier claim that *no* differentiable path exists was wrong: the admission amplitude
is differentiable, and the backward kernel does accumulate it into `dGates`. What is true is
that the measured gradient is exactly zero, so that path must be producing nothing in
practice. The kernel shows how:

```
p_min = tl.min(prio_occ)                       # a free slot carries prio == 0
is_occupied_min = (p_min > 0.0)                # false while ANY slot is empty
sig_pt = tl.where(p_min > 0.0, sig_evict, 1.0) # hard-coded 1.0 -> derivative exactly 0
d_pt = d_sig_pt * sig_pt * (1 - sig_pt) * 20   # == 0
```

Admission is switched off, and its derivative is exactly zero, for as long as a single slot
is free — and a 2048-token row only asks for 128 writes against 256 slots, while `keep == 0`
on a segment boundary resets the bank outright. That mechanism is what `gate_grad.py`
measures (job 7729): it primes the bank with 1536 real tokens, prints the occupancy actually
reached, and isolates the writer's `dGates` from the `gwrite` path, instead of inferring a
cause from a zero.

Either way the consequences stand: selection and retention have never been optimised, so
where the needle lands and how long it survives are both arbitrary.

Evidence, from the step-1 gradient dump in job `7725`:

```
# deployed selection path (recipe without 'gwrite')
salience_proj.weight: 0.0        salience_proj.bias: 0.0

# same model, same data, write strength now multiplied by the gate ('gwrite')
salience_grad {'salience_proj.weight': 0.052657824009656906,
               'salience_proj.bias':   0.004822731018066406}
```

`training.py` raises if any trainable parameter has `grad is None`, and it did not raise — so
the parameter is in the graph and its derivative is zero, not missing. Which term zeroes it
is the open question `gate_grad.py` answers.

Fix shipped: `variants.py` now multiplies the stored value by the gate when `'gwrite'` is in
the recipe, giving write strength a real gradient. This adds no parameters and does not
change the checkpoint layout. It was measured non-zero before being relied on
(`salience_proj.weight` 0.0556 in job 7726 phase 2, step 1).

## Cause 2 — nothing in the objective ever asked for recall

`training.py` computes plain next-token cross entropy. `recall.py` is a held-out probe and
never enters a loss. The horizon arithmetic is what makes this fatal rather than merely
suboptimal:

| Quantity | Value | Consequence |
|---|---|---|
| Local attention | `WINDOWS = (64,64,64,64,128,128)` | beyond ~128 tokens the CAM is the only channel |
| Training sequence | 2048 tokens | distances 160–1024 exist in every batch |
| Store horizon | 256 slots at 4 writes / 16 tokens = 1024 | 160–1024 is *satisfiable* |

A window in which recall was both necessary and achievable existed in every single batch
for the whole 500M-token run, and the loss never once rewarded using it. The model
therefore learned the thing the loss paid for — local smoothing — which is exactly what
the +0.124 zero-read cost measures.

## Cause 3 — the historical `2/32` is below chance, not near it

`neutral_L{L}` places the needle at the front and the query at the end, so L *is* the
distance. `scores()` counts a pair as `both` only when **both** orderings of the place pair
are answered correctly. Two independent coin flips give `0.25 × 32 = 8/32`.

| Distance | `both/32` | Chance |
|---|---|---|
| 1024 | 2 | 8 |
| 4096 | 4 | 8 |
| 8192 | 3 | 8 |

Every rung is *below* chance. This is not a model that almost recalls; it is a model
answering with a fixed preference for one place regardless of content. Any future claim
must beat 8/32, not 0/32.

## What the read path can actually do (job 7725, `cam_diag.py`)

For the same `neutral_L1024` prompts, replacing **every** slot's value with the needle's
value, versus with an arbitrary filler position's value, leaves everything else identical:

| Arm | Mean `logit(gold) − logit(foil)` | Rows answered correctly |
|---|---|---|
| untouched | +0.077 | 50.0% |
| every slot = needle value | **+2.122** | **81.3%** |
| every slot = random filler value | +0.113 | 54.7% |

The control is what makes this readable: a filler value in the same code path moves almost
nothing, so the +2.12 is the read→`out_proj`→logits path working, not a perturbation
artifact. **Everything downstream of the bank is fine.** Separately `p_max = 0.463`: the
reader already puts 46% of its softmax mass on a single slot, so addressing is not diffuse.

Two numbers from that run must be discarded. `store = 1.000` and `addr = 1.000` on all 64
rows are computed from the *oracle* run's `snaps`, which by construction holds `v_needle`
in every slot; the cosine is 1.0 because the thing being compared was just injected. They
measure nothing and are not used anywhere below.

## Baseline on held-out natural text

`rrt_eval.py` on `g30`, 12 held-out documents, rare tokens only, bucketed by distance to the
previous occurrence. `zero` is the identical pass with the CAM read forced to zero, so
`gap = zero − real` is the number of nats the bank is actually contributing at that distance.

| Bucket | n | real | zero | gap |
|---|---|---|---|---|
| `local<=128` | 1558 | 3.7833 | 3.8647 | +0.0813 |
| 128–160 | 146 | 4.8713 | 5.2551 | +0.3839 |
| 160–256 | 339 | 4.9998 | 5.1198 | +0.1200 |
| 256–512 | 652 | 5.0984 | 5.2273 | +0.1289 |
| 512–1024 | 922 | 4.6278 | 4.8153 | +0.1875 |
| 1024–2048 | 1326 | 4.9821 | 5.0708 | +0.0887 |
| 2048–4096 | 1856 | 5.0331 | 5.0927 | +0.0596 |
| 4096–8192 | 1768 | 5.0676 | 5.1084 | +0.0408 |
| 8192+ | 208 | 5.1587 | 5.1400 | −0.0188 |

Three things follow. The instrument works: the local bucket is 1.0–1.7 nats cheaper than
every remote bucket for the same token class, so retrieval is detectable when it is possible.
The `gap` column is nonetheless tiny everywhere — at most 0.19 nats — and its peak is the
512–1024 bucket, the largest bucket *inside* the horizon, while beyond 4096 it decays to
0.04 and then goes negative. That is a bank contributing almost nothing, and contributing
least exactly where it was supposed to help. The `128–160` gap of +0.38 is the largest of
all, which fits the same story: that is the edge of the 144-token attention window, so the
CAM is briefly substituting for attention and then nothing else.

## The fix that is running

`rrt.py` keeps the standard loss untouched and adds an auxiliary term on positions where
the target token is rare in the 2048-token row and was last seen 160–1024 tokens earlier —
beyond the local window, inside the horizon, natural text only, no new parameters, same
batch layout. The distance cap matters: without it 22% of selected positions sit past the
1024-token horizon and carry irreducible loss.

Measured density at step 1 (`job 7725`):

```
aux_positions_per_step=4886 frac=0.07455 distance_hist={256:751, 512:1451, 1024:1633, 2048:1051}
```

so 3835 of 4886 selected positions are inside the horizon and therefore achievable.

## Where the capacity actually runs out

This is arithmetic, not measurement, and it bounds everything above. The bank holds 256
slots and the writer admits 4 per 16-token block, so a slot is retired after
`256 / (4/16) = 1024` tokens. Distances beyond that are not hard to learn, they are
unrepresentable: the needle is gone before the query arrives, and no loss function can
recover it. A 1024-token horizon is also the reason the objective was capped at 1024.

Two further constraints sit on top of it:

- **Training rows are 2048 tokens.** Eviction pressure only exists once the bank overflows
  inside a row, so with 4 writes/block the only window in which the model can ever see a
  write evicted is tokens 1024–2048. A *longer* horizon trained at the same row length would
  mean the bank never fills, no eviction ever happens, and there is nothing to learn from.
- **`prio` decays 0.999 per block**, so retention is a soft LFU, not FIFO: a high-gate write
  genuinely outlives a low-gate one. That is the one route by which a *trained* gate could
  extend reach past the arithmetic horizon — which is a second reason the gate being
  untrained matters.

So the horizon knob has to be explicit rather than implicit. `variants.py` now accepts a
`writek<N>` recipe token that admits only the `N` most salient positions per block (the other
candidates are marked invalid, so the kernel shape and parameter count are unchanged):

| `write_k` | horizon | effect |
|---|---|---|
| 4 (current) | 1024 | 16:4 compression, bank overflows mid-row |
| 2 | 2048 | matches the row length exactly |
| 1 | 4096 | 16:1 compression, bank never fills inside a 2048-token row |

Staged, not deployed: the file is written and syntax-checked but deliberately kept off the
cluster until job 7729 has finished, so the measurements now running cannot be perturbed by
an unexecuted code path. The next job after these is the `write_k` arm plus a `lam = 0`
control — the same steps, schedule and data with the auxiliary term switched off — because
`std` fell from 3.43 to 3.19 during fine-tuning on its own, and without that control an
improvement cannot be attributed to the objective.

## How the result will be judged

Primary measure is `rrt_eval.py`, on held-out natural text: cross entropy at
remote-far positions bucketed by distance, with a **zero-read control**, plus a `local<=128`
reference bucket where local attention *can* copy. If the instrument works, local must be
far cheaper than the remote buckets; if the fix works, the `zero − real` gap must open in
the remote buckets and be traceable to the CAM. A good NLL is not evidence here.

Secondary measure is `recall_eval.py`: four seeds, chance 8/32, transfer to the probe.

Job 7726 phase 1 (baseline) has completed and is in the table above. Its phase 2 fine-tune,
the `lam = 0` control, the retention curve and the gate-gradient isolation have not yet
reported. Nothing in this document is a claim about the fix working; the section on the
capacity ceiling is arithmetic from source, and the pending numbers are listed in
`how the result will be judged`.
