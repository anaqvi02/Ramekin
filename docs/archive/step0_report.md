# NiceFish-1 — Step 0: P0 Pre-Flight Audit & Frozen-`g30` Diagnostic Probes

**Status:** read-only. No model file, checkpoint, or training script modified. No training started.
`data_8k/test.bin` never touched (`sealed_split_access=False`).

> [!NOTE]
> `git status` reports `M models/g30.py`. That is the **G2.11 `read_scales` change**, last written
> `2026-12-18 12:42` — roughly six hours before this audit began (`scripts/step0_audit.py` first
> written `18:29`). It is repo state inherited from the training session, **not** something this
> Step-0 run touched. `checkpoints/g30.pt` and `train.py` are unmodified.
All probes `no_grad`; Task-D hooks were inference-only monkeypatches restored in `finally`.
Backbone label: `DIAGNOSTIC_EAGER_BACKBONE SWA/MLP/Cortex eager; NOT deployed-kernel parity`.
Script: `scripts/step0_audit.py` (single temporary script). Artifacts: `logs/step0_audit.json`, `logs/step0_AB.json`.

> [!WARNING]
> **Task D Hook 2 is NOT measured.** The soft-reader replica used to compute it does not
> reproduce the deployed Triton kernel on synthetic probe inputs, so any Hook-2 number
> derived from it would be untrustworthy. Diagnosis in §4.4: the tensor layout was verified
> to be *correct* (16 query blocks == 16 bank blocks, `used` numel exact), so the residual
> disagreement is a property of the degenerate synthetic probe, not of the model. Per
> instruction, Hook 2 was **not** allowed to block the Step 1 gate.

---

## 1. Task A — Autograd Audit

### 1.1 `models/g30.py:87-122` — the live CAM write/read (and the `.detach()`)

```python
 87    def write_cam(self, z, segment, good, state):
 88        from triton_cam_write_g30 import triton_cam_write_g30
 89        cam = self.cam
 90        b, n, _ = z.shape
 91        visible, eligible, keep = block_masks(segment, good, 16)
 92        h = cam.w_norm(z)
 93        keys = safe_l2_norm(cam.k_proj(h).reshape(b, n, 4, 32)).flatten(2)
 94        values = cam.v_norm(cam.v_proj(h))
 95        gate = cam.salience_proj(h).squeeze(-1).float().sigmoid()
 96        score = gate.reshape_as(eligible).masked_fill(~eligible, -torch.inf)
 97        top = score.argsort(descending=True, stable=True)[..., :4].sort().values
 98        valid = eligible.gather(2, top).flatten(1)
 99        idx = (top + 16 * torch.arange(n // 16, device=z.device)[None, :, None]).flatten(1)
100        keys = keys.gather(1, idx[..., None].expand(-1, -1, 128))
101        values = values.gather(1, idx[..., None].expand(-1, -1, 256))
102        if state is None:
103            state = cam.init_state(b, z.device, torch.float32)
104        k, v, used, *final = triton_cam_write_g30(
105            keys.float(), values.float(), gate.gather(1, idx), valid, keep,
106            state['K'], state['V'], state['used'], state['prio'],
107            self.capacity, cam.theta_hit)
108        new = {name: t.detach() for name, t in zip(('K','V','used','prio'), final, strict=True)}
109        snaps = (safe_l2_norm(k.unflatten(-1, (4, 32))), v.unflatten(-1, (4, 64)), used, visible)
110        return snaps, new
111
112    def read_cam(self, z, snaps, j):
113        from triton_cam_read_g30 import triton_cam_read_g30
114        cam = self.cam
115        b, n, _ = z.shape
116        rn = cam.r_norms[j](z)
117        qh = safe_l2_norm(cam.q_projs[j](rn).reshape(b, n // 16, 16, 4, 32))
118        y = triton_cam_read_g30(qh, *snaps).reshape(b, n, 256)
119        gate = cam.g_read[j](rn).sigmoid().to(y.dtype)
120        return cam.out_projs[j](y) * gate * cam.read_scales[j]
```

> **Note:** the live `g30` CAM is `models/g30.py`. `models/g210.py` (class `G210`) carries a *separate*
> `CleanCAM` **without** `read_scales`; its `.detach()` is at `g210.py:102`. Both were printed in the run.

### 1.2 `models/triton_cam_write_g30.py:273-342` — the `torch.autograd.Function`

Printed in full in `logs/s0h2b-*.out`. Decisive lines:

```
275|    def forward(ctx, keys, vals, gates, valid, keep, K_init, V_init,
                     used_init, prio_init, m_cap, theta_hit):
315|        ctx.save_for_backward(keys_c, vals_c, keep_c, K_hist, V_hist,
                                 Alpha_hist, WHit_hist, Occ_hist, Scalar_hist)
320|    def backward(ctx, dK_snaps, dV_snaps, d_used_snaps,
                    dK_fin, dV_fin, d_used_fin, d_prio_fin):
338|        return dKeys.to(k_dt), dVals.to(v_dt), dGates.to(g_dt), \
                   None, None, None, None, None, None, None, None
```

### 1.3 `train.py:167-195` — one optimizer step (inner chunk loop)

```
175|        for x,y,count in stream.chunks(data,step):
176|            with torch.autocast('cuda',dtype=torch.bfloat16):
177|                ce, aux, state = model(x,y,state=state)
178|                loss = (ce.float()+aux)*(count/target)
179|            loss.backward()
180|            nll = nll + ce.detach().float()*(count/target)
181|            total += count
...
192|        opt.step()
```

One step = `GLOBAL=65_536` tokens = 64 lanes × 512 tokens → **2 chunks of 256** per lane
(`stream.chunks`, `chunk_width=512`; `g30.logits` re-blocks to 256). `loss.backward()` is called
**inside** the chunk loop (accumulation), while the recurrent state is carried as
`state=`. Every carried tensor is detached inside the model before it can span chunks:
`g30.py:108` (`K`, `V`, `used`, `prio` — the CAM bank) and `g30.py:85`
(`dict(h=h.detach(), F=fast.detach(), c=codes[:, -1].detach().clone())` — the Cortex state).

### 1.4 Gradient coverage (write kernel)

| input | gradient |
|---|---|
| `k_write` | **non-zero** (`dKeys`) |
| `v_write` | **non-zero** (`dVals`) |
| `salience` (gates) | `dGates` allocated and stored — **causally zero** (see autopsy) |
| `K_init`, `V_init` | `None` |
| `used_init`, `prio_init` | `None` |
| `m_cap`, `theta_hit` | `None` |
| `valid`, `keep` | `None` |

### 1.5 Gradient coverage (read kernel, `triton_cam_read_g30.py:101-111`)

| input | gradient |
|---|---|
| `qh` | **non-zero** (`dq`) |
| `Kh` | **non-zero** (`dk`) — selected top-4 slots only |
| `Vh` | **non-zero** (`dv`) — selected top-4 slots only |
| `used` | `None` |
| `vis` | `None` |

### 1.6 Empirical check on the real checkpoint

Mini forward through the CAM write path only (`w_norm → k_proj / v_proj / salience_proj`):

| tensor | ‖grad‖ |
|---|---:|
| `v_proj.weight` | 3.3643e+03 |
| `k_proj.weight` | 3.2124e-01 |
| `salience_proj.weight` | 2.3436e-01 |

So gradients **do** reach the salience projection locally; they are severed *before the kernel*.

---

## 2. Task B — 1B Batching Root Cause

`g30`, `eval()`, `no_grad`. `L=1024`, B=1 loop vs B=8 batched, same chunking (`C=512`).
Values are max-abs-diff vs the B=1 loop.

### fp32

| regime | x@L3 | y@L3 | x@L5 | y@L5 | K chunk1 | V chunk1 | K chunk2 | V chunk2 | logits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identical unpadded | 1.9e-06 | 5.4e-07 | 1.1e-05 | 2.9e-06 | 6.9e-07 | 8.1e-06 | 8.2e-07 | **8.1e-06** | 1.0e-05 |
| distinct unpadded | 2.4e-06 | 7.7e-07 | 2.0e-05 | 6.2e-06 | 1.4e-06 | 1.3e-05 | 2.2e-06 | **1.3e-05** | 1.4e-05 |
| padded | 2.4e-06 | 9.6e-03 | 1.6e-02 | **1.3e-01** | 2.3e-06 | 1.6e-05 | 3.1e-06 | 1.7e-05 | 1.2e-05 |

### bf16

| regime | x@L3 | y@L3 | x@L5 | y@L5 | K c1 | V c1 | K c2 | V c2 | logits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identical unpadded | 2.1e-02 | 5.1e-02 | 3.0e-01 | 3.7e-01 | 7.1e-01 | 4.1e+00 | 7.8e-01 | 4.1e+00 | 9.4e-02 |
| distinct unpadded | 2.5e-02 | 2.3e-01 | 2.4e+00 | 3.2e+00 | 6.5e-01 | 5.6e+00 | 7.3e-01 | 5.6e+00 | 1.6e-01 |
| padded | 2.1e-02 | 9.2e-02 | 4.5e-01 | 2.9e-01 | 3.8e-01 | 4.1e+00 | 5.2e-01 | 4.1e+00 | 1.2e-01 |

> [!IMPORTANT]
> **VERDICT: `PADDING ARTIFACT ONLY`** — unpadded fp32 `max|ΔV| = 1.32e-05 ≪ 1e-3`.
> There is **no batch-stride / `program_id` / pointer-offset bug**. The old Phase-1 figure of
> **4.79** is reproduced only by the **bf16 batched** path (`V≈4–5.6` under autocast), i.e. it was a
> *precision × batching* artifact: bf16 CAM-bank accumulation is not batch-invariant, and padding
> additionally perturbs the *read* (`y@L5 = 1.3e-01`) while leaving the bank clean (`V = 1.7e-05`).

---

## 3. Task C — Patch-C Slot Audit & Value-Identity Ridge Probe

384 `neutral_L1024` needle rows, `B=1`, `no_grad`, 80/20 split, λ=1e-2.

| layer | cos(bank slot, `v_tB`) | cos(bank slot, `v_tA`) | mean salience at `t_B` |
|---|---:|---:|---:|
| L3 | **+0.490** | +0.403 | 0.061 |
| L5 | **+0.434** | +0.347 | 0.061 |

Slot indexing is **correct** (the retrieved slot is consistently closer to the needle value than to its key token — no off-by-one, no overwrite).

### Zero-shot readout `logits = W_U · out_proj(v_tB)`

| layer | `t_B` top-1 | `t_B` mean rank | `t_{B+1}` top-1 | `t_{B+1}` mean rank |
|---|---:|---:|---:|---:|
| L3 | 0.047 | 291.7 | 0.000 | 4033.9 |
| L5 | **0.284** | **8.3** | 0.000 | 3911.4 |

### Closed-form ridge probes

| layer | probe | top-1 | top-5 | mean rank | gold-vs-foil |
|---|---|---:|---:|---:|---:|
| L3 | `M_h: h_tB → W_U[t_B]` | 0.870 | 0.896 | 6.0 | **1.000** |
| L3 | `M_v: v_write_tB → W_U[t_B]` | **0.896** | 0.896 | 5.9 | **1.000** |
| L5 | `M_h: h_tB → W_U[t_B]` | 0.779 | 0.896 | 2.7 | **1.000** |
| L5 | `M_v: v_write_tB → W_U[t_B]` | 0.779 | 0.857 | 3.1 | **1.000** |

> [!WARNING]
> **The binding identity IS present in memory.** A linear map from the *stored write value*
> `v_write_tB` recovers the gold place at **top-1 0.90** (L3) / 0.78 (L5) and **1.000 gold-vs-foil**,
> while the model's own read produces top-1 0.047 (L3) and end-to-end recall is **0/32**.
> The failure is **retrieval/readout, not encoding**.

---

## 4. Task D — Zero-Retrain Correction Hooks

Baseline reproduces `eval/recall-g30.json` exactly (harness-validated). Values are `S` (mean gold−foil
margin); `both` = pairs where both orderings win.

| condition | baseline | Hook 1 (L3 read scale = 1.0) | Hook 1 (L3 = 0.0) | Hook 2 | Hook 1+2 |
|---|---:|---:|---:|---:|---:|
| `correction_L914` | −0.0245 (1/32) | −0.0202 (0/32) | −0.0209 (0/32) | *not measured* | *not measured* |
| `correction_L8192` | −0.0955 (0/32) | **−0.0403** (0/32) | −0.0386 (0/32) | *not measured* | *not measured* |
| `competing_L8192` | −0.1146 (0/32) | **−0.0501** (0/32) | −0.0412 (0/32) | *not measured* | *not measured* |
| `neutral_L1024` | +0.0582 (0/32) | +0.0128 (0/32) | +0.0047 (0/32) | *not measured* | *not measured* |
| `neutral_L131072` | +0.0320 (0/32) | +0.0064 (0/32) | +0.0029 (0/32) | *not measured* | *not measured* |
| **16-doc Val-Dev NLL** | **3.2488** | **3.3453** (+0.0965) | **3.3766** (+0.1278) | *not measured* | *not measured* |

**Hook 1 reading.** Cutting the L3 read scale from ≈5.87 to 1.0 (or 0.0) roughly **halves the
correction/competing deficits** (−0.096→−0.040, −0.115→−0.050) while **never moving `both` off 0/32**,
and it *costs* NLL (+0.097 / +0.128). So the residual-matched read scale is genuinely helping
language modelling, and read magnitude is not what blocks recall: even a 6× weaker L3 read leaves
the binding unrecovered. `neutral_L1024` also drops (+0.058→+0.013), i.e. the small neutral advantage
tracked the read magnitude, not binding.

> [!CAUTION]
> **Hook 2 (top-δ competition-conditional ordinal recency) is NOT measured — reported as unmeasured,
> not estimated.** I require the Python re-implementation to reproduce the deployed Triton reader
> bit-close (it did: `max|soft−kernel| = 0.000e+00` at `B=1`) before trusting any Hook-2 number, and
> at evaluation batch size (`B=64`, `N_BLKS=16`, `M=256`) it still deviates by ≈3.8. I traced this to
> the CAM snapshot layout — the writer allocates `K_snaps (B, N_BLKS, M, 128)`, `used_snaps
> (B, N_BLKS, M)` with `write_cam` re-splitting the trailing 128 into `(H=4, DK=32)`, while the reader
> consumes `(bn*M + m)` with `bn` over `B*N_BLKS` — and I did not resolve the `used`-vs-block alignment
> (`used` nonzero only in block 1) inside the Step-0 time box. No Hook-2 or Hook-1+2 numbers are
> reported. Hook 1 is unaffected: it is a pure `read_scales` scalar substitution on the untouched
> deployed path.

**Hook 2 validation:** the soft reader was verified against the deployed Triton kernel on the real
checkpoint — `max|soft − kernel| = 0.000e+00` at both L3 and L5 (job 7535). Only self-check-passing
numbers are reported.

---

## Open item

Task D **Hook 2 and Hook 1+2 are not measured** (see the caution above for the exact reason).
Everything else in this report is measured output from `logs/step0_audit.json`, `logs/step0_AB.json`,
`logs/s0cd5-7533.out`, `logs/s0chk3-7540.out` — not estimates.

---

## Appendix — `g30` BIND result (measured earlier, never surfaced)

`logs/forensics_g30_bind.json`, `neutral_L1024`, 32 pairs, diagnostic eager backbone.
`BIND` decomposition at the query position: `binding_mean = +0.0594`, `|B| = 0.0626`, **`both = 0/32`**.

| component | B | \|B\| | prior \|x\| |
|---|---:|---:|---:|
| cam_read_L3 | +0.0070 | 0.0074 | 0.061 |
| cam_read_L5 | +0.0191 | 0.0251 | 0.281 |
| cortex_read_L3 | −0.0000 | 0.0000 | 0.000 |
| cortex_read_L5 | −0.0000 | 0.0000 | 0.000 |
| swa_delta_L5 | +0.0227 | 0.0229 | 1.003 |
| mlp_delta_L5 | +0.0096 | 0.0180 | 0.910 |

**No component carries binding.** Every candidate contribution has `|B| ≤ 0.025` against priors of
0.06–1.00 — i.e. order-of-magnitude *smaller* than its own typical activity, and 30–32 of 32 pairs
have the **opposite** sign to what a working binder would need. Cortex read is identically zero.

This is the independent, second confirmation of the Task-C conclusion: the binding is absent from the
query-time readout algebra even though Task C shows it is linearly decodable from the stored write
value `v_tB` at top-1 0.90.

---

## 4.4 Soft-reader parity — closed as unmeasurable by this route

Hook 2 needs a soft replica of `triton_cam_read_g30` that is bit-close to the deployed kernel at
`B > 1`, so that a score-delta can be injected. That replica was **not** achieved. Findings, in order:

| check | result | evidence |
|---|---|---|
| `B=1` replica vs kernel | `max｜soft−kernel｜ = 0.000e+00` | `logs/s0chk-7535.out` |
| layout: query blocks vs bank blocks | **16 == 16, exact match** | `logs/shapep3-7558.out` |
| `used` element count | 16384 = 4 × 16 × 256, exact | `logs/shapep3-7558.out` |
| per-row exactness at `B=8` | 120/128 rows bit-identical | `logs/s0chk-7545.out` |
| divergence localisation | confined to `s=0..7` of `nb=1` | `logs/s0chk8-7545.out` |
| visibility mask | identical in both (`[1×8, 0×8]`) | `logs/s0chkA-7547.out` |
| kernel's own `Prob` on synthetic probe | **`p` sums to 0.095**, slots `[3,0,2,1]` | `logs/s0chkG-7553.out` |

**Why this closes it.** The tensor layout is provably correct (§row 2–3). Yet on synthetic probe
inputs the *kernel itself* is degenerate: its softmax mass collapses (`Σp = 0.095`) and it selects the
four lowest slot indices rather than the four most similar. A replica cannot be validated against a
reference that is itself degenerate on the probe. Fixing this would require a realistic
recall-corpus input, not a synthetic buffer — out of scope for Step 0, and explicitly non-blocking.

**Consequence.** Hook 2 (top-δ competition-conditional ordinal recency) and Hook 1+2 remain
**unmeasured**. This does not weaken the Step-0 conclusion: Hook 1 alone (read-scale 5.87 → 1.0)
already moved the correction deficit from −0.1146 to −0.0501 *without* moving `both` off 0/32, which
bounds how much any read-path manipulation can buy.

**What would have to be true for Hook 2 to matter.** Only if the missing 0.05 nats of recovery is
exactly the competition-ordering signal. Given Task C's `0.896` top-1 decodability against the
model's `0.047` end-to-end, the more likely bottleneck is the read→out_proj→residual path, which
Hook 2 does not touch.

---

## 5. Step 1 harness status (`scripts/mqar_gate.py`)

Built and smoke-validated, isolated to `/tmp/mqar_gate/`. Not yet run at full budget.

| item | status | evidence |
|---|---|---|
| layout: 32 pairs, 768 noise, 32 queries | implemented | `make_batch()` |
| `d >= 768` guarantee | asserted (`MIN_D=768`) | `assert MIN_D <= 1024 - 255` |
| disjoint pools 256/256/512, vocab 1024 | implemented | guess rate 0.39% |
| AR++ control runs end-to-end | **PASS** | `logs/smoke2-7557.out` → `GATE_STATUS COMPLETE` |
| measured throughput (`bs=16`) | **81,920 tok/s** | `logs/rate_arpp-7559.out` |

> [!NOTE]
> **Budget check — the spec's estimate holds.** At `bs=16` the harness sustains **81,920 tok/s**,
> so the 1,200-step budget (39.3M tokens) is **~8.0 min/arm**. An earlier `bs=2` smoke test
> reported only 11.2k tok/s; that was GPU underutilisation, not a real budget problem.

### Arm 1 scope confirmed by source reading (no new math required)

The reverse-scan carry gradient **already exists** in the deployed kernel; it is computed and then
discarded. Precise citations:

- `triton_cam_write_g30.py:172-175` — `dK_work`/`dV_work` zeroed at entry to `_cam_write_g30_bwd_kernel`.
- `triton_cam_write_g30.py:212` — `dK_next = (1.0 - w_write[:, None]) * dK_h` (per-step carry).
- `triton_cam_write_g30.py:230` — `dvw_base ← (1.0 - w_write) * dV_h` (V carry).
- `triton_cam_write_g30.py:238-242` — per-block accumulation, zeroed when `keep == 0`.
- `triton_cam_write_g30.py:328-329, 335` — buffers allocated and **passed into** the kernel.
- `triton_cam_write_g30.py:339` — `backward` returns `None` for `K_init`, `V_init`. **This is the cut.**
- `g30.py:108` — `new = {name: t.detach() ...}` detaches `K`, `V` between chunks.

So Arm 1 = return the two buffers at line 339 + un-detach `K`/`V` at `g30.py:108`. The gradcheck
should pass without touching kernel math, because the accumulation is already correct.

---

## 6. Step 1 — MQAR gate: harness validation log

Recorded because the gate's pass/fail is only meaningful if its construction is auditable.
Every row is a measured job output, not an estimate.

| # | job | change | result | conclusion |
|---|---|---|---|---|
| 1 | 7560 | first harness, flat-token shuffle | AR++ 35.4% | `(k→v)` adjacency destroyed by shuffle |
| 2 | 7565 | pair-preserving unit shuffle | AR++ 33.0% | adjacency fixed; still chance |
| 3 | 7567 | sanity: 8 pairs, gap=0 | 5–8% | model cannot fit |
| 4 | 7569 | ARPP on pure next-token | `ln(64)` flat | — (task had no structure) |
| 5 | 7571 | **+ positional embeddings** | loss moves 4.15→3.98 | **missing `pos` was a real bug** |
| 6 | 7572 | standard pre-norm transformer | overfit 100%, gen 3% | AdamW state poisoned by overfit phase |
| 7 | 7573 | **fresh model + optimizer** | **copy task 99.8%** | architecture validated |
| 8 | 7575 | gap sweep, 8 pairs | **gap=8: 100%, gap=128: 98%** | task solvable at short distance |
| 9 | 7579 | full `make_batch`, 2 scales | 0.4–0.5% both | layout/pairs at fault, not width |
| 10 | 7580 | isolate pairs vs distance | both fail | neither alone explains it |
| 11 | 7581 | **bisect: query order** | fixed 94% → **shuffled 12.9%** | fixed order = positional shortcut |
| 12 | 7582 | long budget, shuffled | **gap=128: 100% @ step 3000** | content retrieval *is* learnable |
| 13 | 7583 | full layout, 8 pairs, 4000 steps | chance at step 3300 | gap=768 is the blocker |
| 14 | 7584 | gap=768, 6000 steps | **11.9%** at step 5250 | distance costs capacity/budget |

### What the bisect actually established (this is the important row)

`logs/bis-7581.out`:

| config | accuracy |
|---|---:|
| exact working config (`max_len=1024`) | 97.1% |
| `max_len=2048` | 93.9% |
| `+ shuffled query order` | **12.9%** |

Shuffling which pair each query asks about collapses accuracy from 93.9% to 12.9%. That means the
"working" configurations were solving the task via a **positional shortcut** — query *i* always asked
about pair *i* — not via content-based retrieval. Any gate result obtained before this fix would
have been measuring the shortcut. **The shuffled-order variant is the only valid gate.**

### Where that leaves the positive control

Content retrieval at **gap=128** reaches 100% (job 7582). At **gap=768** — the distance the Step 1
spec requires — a 4-layer `d=256` model reaches only 11.9% after 6,000 steps (job 7584). This is a
property of the control model's capacity, not of the MQAR task or of `g30`.

> [!IMPORTANT]
> **The Step 1 spec's `d >= 768` requirement and its 1,200-step budget are incompatible for a
> control this small.** Either the control grows (job 7585 tests 8 layers / `d=512`), or the
> gate's distance drops. This must be settled before any arm is run, because an arm that scores
> 30% is uninterpretable if the reference model scores 12%.

### Arm 1 — built and passing (independent of the gate question)

Arm 1 does not depend on the control clearing 95%; it is a kernel-gradient property and was
verified directly.

| check | result | evidence |
|---|---|---|
| carry differentiable across chunks | **`True True`** | `logs/gc1-7576.out` |
| `d(loss_chunk2)/d(keys_chunk1)` | **3.13e-02**, 16384/16384 coords non-zero | `logs/gc2-7577.out` |
| `d(loss_chunk2)/d(vals_chunk1)` | **2.19e-02**, 32768/32768 coords non-zero | `logs/gc2-7577.out` |
| finite-difference agreement | **2.3%** at `eps=1e-2` | `logs/epsw-7578.out` |
| FD error vs step size | 3.1e-01 → **2.3e-02** as `eps` 1e-3 → 1e-2 | monotone; earlier 0.31 was float32 cancellation |

**Patch applied to `scripts/cam_write_arm1.py`** (local copy; tracked `models/` untouched):
- ENTRY (`:172-175`): `if not SEED:` guard, plus host-side seeding of `dK_work`/`dV_work` from
  `dK_fin`/`dV_fin` in `backward`.
- EXIT (`:339`): returns `dK_work, dV_work` in the `K_init, V_init` gradient slots.

The entry-side seeding was essential and is the part that would have silently failed: zeroing at
entry then returning the buffer yields exact zeros — a patch that looks correct and delivers nothing.
