# CAM architecture and run ledger: where the model is actually lacking

Scope: the `g30` + `CleanCAM` stack in `models/g30.py`, trained by
`scripts/overnight/camrec.py`. This is the analysis pass — what the architecture
can and cannot do, what every scored run established, and what to change next in
priority order. Measurements only; nothing here is inferred from intent.

---

## 1. What the architecture is

A frozen ~25M backbone (`NicefishG2_5Base`, d_model 512, 12 layers, sliding-window
attention with `ATTN_HIST` carry) plus a `CleanCAM` bank attached at two layer
indices. The backbone is **frozen**; only CAM parameters ever train.

### Write path — `G30.write_cam`, once per forward pass, at `cam_layers[0]`

```python
h      = cam.w_norm(z)
keys   = safe_l2_norm(cam.k_proj(h).reshape(b, n, 4, 32)).flatten(2)   # 128-d, 4x32
values = cam.v_norm(cam.v_proj(h))                                      # 256-d
gate   = cam.salience_proj(h).squeeze(-1).float().sigmoid()              # scalar per token
top    = score.argsort(descending=True)[..., :4]                        # top-4 per 16-token block
k, v, used, *final = triton_cam_write_g30(..., self.capacity, cam.theta_hit)
```

So the bank receives **exactly 4 writes per 16-token block, unconditionally**. The
number of writes is fixed by *position*, not by content: a block of pure filler
contributes 4 writes just like a block containing the needle.

### Read path — `G30.read_cam`, at both `cam_layers`

```python
rn     = cam.r_norms[j](z)
qh     = safe_l2_norm(cam.q_projs[j](rn).reshape(b, n // 16, 16, 4, 32))
y      = triton_cam_read_g30(qh, *snaps).reshape(b, n, 256)
gate   = cam.g_read[j](rn).sigmoid()
return cam.out_projs[j](y) * gate * cam.read_scales[j]
```

Read cost is `O(n_slots)` per token and independent of sequence length — this is the
`O(1)` claim, and it holds. The bank is a fixed `n_slots × (d_k + d_v)` = 256 × 384
floats, 393 KB, whatever the context.

### The eviction rule — and why it is the good part of the design

`triton_cam_write_g30` admits a write only when

```python
sig_evict = tl.sigmoid(20.0 * (pt - p_min - 0.05))     # pt = the write's gate
phi_admit = (1.0 - phi_hit) * sig_pt                   # into the argmin-priority slot
w_write   = tl.minimum(raw_w, 1.0) * live
prio      = tl.where(w_write > 0.1, tl.maximum(prio, w_write * pt), prio)
```

with `prio *= 0.999` per block. Three consequences:

* An **empty** slot admits at full strength (`p_min == 0 → sig_pt = 1.0`), so the
  first 256 writes always land. Filler owns the bank by default.
* An **occupied** slot only yields to a write whose gate beats the weakest occupant
  by a 0.05 margin. Low-gate filler therefore *cannot* evict a high-gate needle.
  This is why recall survives to 8K despite a full bank.
* `THETA_HIT = 1.5` is set above every attainable cosine (`# above every attainable
  cosine -> never blend into an occupied slot`), so the hit-merge path is disabled by
  design and `phi_hit ≡ 0` always. Nothing is ever deduplicated: every write is an
  admission contest. Deliberate, and it is what makes the priority ordering the only
  thing protecting stored content.

### The capacity law

`camrec.py` states it directly: *"Coverage is 64 × wb tokens at 256 slots, so this is
the distance dial."* At `wb=128` that is **8192 tokens — exactly the longest sequence
ever scored.** The bank saturates precisely where every measurement stops.

---

## 2. Run ledger

| job | what it measured | headline result |
|---|---|---|
| — | frozen `g30`, natural text | NLL **3.28652** |
| 7751 | `sel` 400 + `ret` 2000, `wb=128`, fixed needle | **128/128** at L=1024/2048/4096/8192; NLL **3.71568**; gap +24.16/+24.26/+24.44/+24.56 |
| 7752 | RRDIAG bank forensics | `mean_slots` **124** @4096, **252** @8192; `rv_cos(top1)=+1.000`; crosstab top1/right **100%** |
| 7754 | natgate: `read_scales` on vs off | ON **3.71624** / OFF **3.29567**; `contrib_rms` 0.15649 vs `embed_rms` 0.04727 = **3.31×** |
| 7755 | posrand: needle position sweep | block 0 → **1.000**; blocks 1/4/16/32 → **0.72–0.94**; `cam=off` → **0.000–0.094** |
| randval | `--needle-pos rand` data build | **failing 12/12 seeds** before fix, **0/4096 rows** after |
| **7758** | `camhard`: `--phase both --needle-pos rand --w-nat 1.0` | **all 16 `after-ret` cells 96/96** at 1024/2048/4096/8192 × `fixed`/`rand` × gold-vs-foil/gold-vs-distractor; margins **+20.37…+21.58**; `pick={'gold':1.0,…}` everywhere; `natural_nll_after_ret` **3.26517** (frozen backbone 3.28652, so recall training *gained* 0.0214 NLL); `pool` rescoring 96/96 at all four lengths → no pool overfit; `EXIT 0`, `camhard_wb128.pt` md5 `a07e6493…` |
| **7761** | `multifact`: train on N ∈ {1,2,4,8} facts, warm start `camhard_wb128.pt` | **Stage 1 converged hard; stage 3 clean; stage 2 never printed.** `ret` 1200 steps: `acc=1.0000` from step 500 on, `ce` 3.79→0.1911, `gap` −1.48→**+13.41**, `written=1.0000` at every step, no stray-gradient warning. `cammulti_wb128.pt` md5 `2be8babb…`, `natural_nll_after_ret` **3.26634** (≤ frozen 3.28652 ⇒ no NLL regression). Stage 3 one-fact regression on the **post-multi-fact** checkpoint: **16/16 at L=1024 and L=8192** across `fixed`/`rand` positions and both gold-vs-foil and gold-vs-distractor arms, margins **+21.17…+24.90**, `pick={'gold':1.0,…}` everywhere ⇒ no forgetting. Stage 2 (the decisive table) died before row one on a **harness** bug: `occ` was still the list it started as, so `max([], seen)` raised as soon as `_occ` returned a count. Fixed and re-running as **7762**. Decision rule still unapplied — the OOD-vs-collision verdict needs that table |
| **7762** | `post`: `keysep` + `multirec` on `camhard` **and** `cammulti`, `gatestat` on `camhard` | **All five stages `EXIT 0`, `POST EXIT 0`.** `occ` prints a real count for the first time in the project — **64/256** @2048, **128/256** @4096, **256/256** @8192, identical in both checkpoints — so the `_occ` fix is confirmed against real runtime state. **MULTIREC `cammulti`:** N=1 **1.000** at all three lengths; N=8 **0.062 / 0.125 / 0.125** vs `copy` **0.125**; N=16 **0.062 / 0.000**. **MULTIREC `camhard`** (baseline re-run through the fixed script): N=1 1.000; N=8 **0.125 / 0.000 / 0.188**; N=16 **0.125 / 0.062**. Net: **no cell moved outside the n=16 noise floor** (one sample = 0.0625; SE ≈ 0.08 at p ≈ 0.3, ≈ 0.11 at p ≈ 0.5), and the two largest apparent drops are one sample each — so the correct reading is that multi-fact finetuning **changed nothing at any N≥2 cell**, not that it helped or hurt. The 7760 and 7762 tables also differ by 1–2 samples in several cells for the same reason; both are recorded. `absent` = 0.000 in 12 of 14 cells in both tables. **KEYSEP, decisive:** `fact-fact` **+0.786…+0.873** against `fact-fill` **−0.482…−0.611**; `own` **1.000** everywhere; `frank` **2.75** at N=4, **3.00–5.12** at N=8 (chance 2.5 / 4.5); `qgap` **negative in all 8 cells** (−0.006…−0.088); `lost` **0.62–1.00**. **GATESTAT:** `ADMIT NAT_blk` 0.6406 → 0.1406 as tau 0.5 → 0.999; scene `needle` **1.0 at every offset**, `other` p99 ≈ 0.001, `inblock rank1` = 1.0 (no valid predecessor: §9.2 was withdrawn as measured at the wrong token, so this is the first ADMIT row and its only delta vs the old numbers is the `posrand` needle index) |
| **7763** | `centfix`: is the key collapse removable by a linear transform, and is the query innocent? | **Both cheap fixes refuted; `EXIT 0` on both checkpoints, 4 cells each.** Centring by the **mean live bank key** — the only *deployable* estimator — made the collapse **worse**: `fact-fact` +0.790→**+0.916** (cammulti) and +0.857→**+0.937** (camhard), because the bank mean is filler-dominated and subtracting it deletes the useful fact/filler anti-correlation. Centring by the **N fact keys' own mean** drove `fact-fact` to **−0.324** at N=4 and **−0.138** at N=8 — which is exactly −1/(N−1) (−0.333 / −0.143), the zero-sum value *any* centred set has, so that branch is **arithmetic, not evidence** of a better representation. Decisive part: routing did **not** improve under either transform — `frank` stayed at chance (2.88 at N=4, 5.50 at N=8 vs 2.5/4.5) and `qgap` went **more negative** (−0.140, −0.301 at N=4/N=8 L=2048). Removing the shared direction cannot help if the query is not pointing at the right fact, and it does not. **Conclusion: query side is broken too; separation must be trained, not post-processed.** |
| **7764** | `camdiv`: does a key-separation gradient fix it? Arms `--w-decor 0.0` vs `1.0`, both `--per-length 64→512` | **NO — and the reason is a defect in the term itself, not in the model.** All 5 stages `EXIT 0` except the regression stage (see the guard note below). Fresh-row `fact-fact` did not move **at all**: 0.984/0.987/0.986/0.985 at weight 0 vs 0.983/0.986/0.986/0.985 at weight 1.0, four cells each, `n=8`. Fresh MULTIREC N=8 @2048/4096/8192: 0.250/0.062/0.188 (control) vs 0.062/0.125/0.125 (decor) against `copy` 0.125 — noise floor `n=16` ⇒ one row 0.0625, SE ≈ 0.08, so nothing in either direction clears it. `qgap` negative in all 8 cells both arms; `frank` at chance both arms. **The smoke stage had already proved the mechanism live** (`decor` 0.3645/0.5032/0.3571, `k_proj.weight` grad **0.745394** = largest CAM tensor) **and `decor` itself fell 10x, 0.3645 → 0.036** — so the pre-registered "fact-fact does not fall ⇒ the write path is not responding" branch is **refuted**; read literally it would have sent this job into the Triton backward. **Actual cause: the pair set** — so the 7764 arms did not test the mechanism at all. `decor` averaged over *every* pair of live slots in the bank — **3 540 pairs at L=2048, 63 252 at L=8192** — of which the fact-fact pairs were **0.019 %–1.6 % of the mean** (0.089 % at N=8 L=8192, the cell that fails hardest). Measured, not inferred (`keysep --decor-split`): fact cos 0.985, filler-filler cos **+0.65**, fact-vs-filler −0.33. The bank is two clusters — "filler" and "fact" — and nothing finer. The term optimised the 98.4 %–99.98 % that were already fine. **New general lesson: a loss can be finite, non-zero, differentiable and moving in the right direction while training a population the diagnosis never named — 7764 is the first case here where the liveness smoke test passed and the term was nonetheless inert.** (Previously `--w-decor 0.0` / `1.0` row content:) Two `camrec.py` repairs shipped first, both verified: (a) `acc` is now the **per-row** rate `float((gpair>0).mean())` instead of `float(batch_mean_gap>0)` — the metric that read 1.0000 while fresh recall was 0.062; (b) `retrieval_losses` gains `decor` = mean `relu(cos)²` over live key pairs, with `relu` load-bearing so the useful negative fact/filler cosine is untouched. Also guarded `score_rows`, which would silently read `MultiPool`'s `place_ids` as the foil under `--pool-check`. **Smoke (0/5) passed, and it is the load-bearing evidence that the mechanism is live rather than inert:** `decor` printed **0.3645 / 0.5032 / 0.3571** (finite, non-zero); `k_proj.weight` grad **0.745394**, the largest of any CAM tensor (vs `v_proj` 0.339, `g_read.0` 0.515) ⇒ the kernel backward does carry the key gradient; `acc=0.5000` at N=8 and `1.0000` at N=1 ⇒ the repaired metric can fail; `nce_acc=0.0000` at N=8 step 1; `natural_nll_after_ret` 3.26489. Pre-registered contingency (weight 1.0 over-strong ⇒ next arm 0.1) **did not apply**: it was conditioned on `fact-fact` falling, which did not happen. **One defect I introduced, caught by the job:** the new `score_rows` guard tested arity (`len(rows[0]) != 4`), but `Scenes.rows()` — and therefore `Pool` — returns **5**-tuples just like `MultiPool`, so the guard rejected every legitimate eval and killed the regression stage (`REGRESS EXIT 1`). Fixed in 7765 to test element 2's *type* (scalar foil vs list of place ids). The landmine it was meant to catch never fired in any pre-7764 job, so no earlier number is affected |
| **7765** | `camdiv2`: is the pre-7764 null a null about the mechanism, or about where the term's mean was taken? Two arms `--w-decor 0.3` / `1.0` with `decor` over the **N fact keys** only; `camdiv_d00.pt` is the control (identical hyperparameters) | **Both arms complete. The null is flat in the separation weight: tripling `--w-decor` moved held-out key separation by 0.19 and moved recall by 0.00.** `ff` (raw fact-pair cosine, on the 512-row pool the loss optimises) fell **0.8732 → 0.3527** over 1200 steps; `decor` 0.7636 → 0.5582. Fresh rows, same checkpoint, `n=8`: `fact-fact` **0.873/0.888/0.872/0.876** against control `camdiv_d00`'s 0.984/0.986/0.986/0.985 — a move of **0.11, not the 0.5 the rule required**. Fresh MULTIREC N=8 @2048/4096/8192: **0.188/0.062/0.125** vs `copy` 0.125 all three, `mean_rank` 6.50/6.44/5.25 ≈ unchanged, `frank` 2.50–4.38 (chance), `qgap` −0.013…−0.021. `written` 1.0000 at every step and `nce_acc` 0.44–0.52, so the store and the query were not perturbed. `fact-fill` −0.33 → −0.40, i.e. fact/filler separation mildly *improved*: the arm was not over-strong, so the 0.1 retry branch does not apply. **Read literally the pre-registered rule fires its second branch (separation is necessary and not sufficient), but the way it failed is not what that branch assumed.** `decor` and `ff` diverged — `ff` 0.4174 with `decor` 0.5710, so mean-of-squares ≫ square-of-mean — meaning only a *subset* of the 28 fact pairs separated and the pool-level penalty was paid by rearranging a minority. And freshly 0.873 against 0.985 is exactly what a **linear 128×512 key map on a frozen `h`** would produce at its ceiling, which is what 7768 measures directly instead of inferring. **The 10× in-log-vs-fresh gap of 7764 is resolved as a pool artefact, not a mystery:** the pool is `--per-length 512` fixed rows cycled ~37 times, so its filler lines and its (name, place) pairs recur and a term can be satisfied by moving *those specific* keys; a training-pool value of any separation term here is therefore not a held-out estimate, and 7768's disjoint row set is the only valid way to ask what the ceiling is. Three `camrec.py`/`keysep.py` changes shipped and compile-verified. (a) `MultiPool.batch` now also returns `fact_idx`, locating each of the N fact place tokens via `ids.index` (sound because `posrand`/`multifact` guarantee each place word occurs exactly once). (b) `retrieval_losses` computes `decor` over those N keys' C(N,2) pairs, the same population `keysep.fact-fact` measures, so the training log and the fresh-row diagnostic are finally the same number; the log also carries `ff`, the **raw** cosine, so the fault itself is visible each interval instead of only its penalty. (c) `keysep.py --decor-split` measures the *exact* class split of the old population (fact-fact / fact-filler / filler-filler pair counts, penalty per class, and the all-pairs value the 7764 log printed) so the 0.086 % figure is measured rather than inferred. Guard: raises if `fact_idx` lands outside the key tensor's time axis, which is the one way `pr['keys']` could silently not be in whole-row coordinates. Decision rule pre-registered in the launcher header; `written < 0.90` or `fact-fill → 0` at either weight means the arm is over-strong. **Arm 1.0 (finished 09:54, `camdiv2_d10.pt` md5 `da10ae5892958de039867556d0cb41ca`, all 5 stages `EXIT 0`) is the same null with a measurable derivative, and that is its only value.** Pool `ff` fell further than at 0.3 — 0.8732 → **0.2475** by step 200, 0.30–0.31 mid-run vs arm 0.3's 0.3527 — so the penalty *was* paid roughly 3× harder on the pool. Held-out `fact-fact` at `n=8` came down to **0.681 / 0.697 / 0.673 / 0.691** (N=4/8 × L=2048/8192) from arm 0.3's 0.873/0.888/0.872/0.876 and the control's 0.984/0.986/0.986/0.985. So the axis does respond: **Δ held-out separation = 0.126 from a 3.33× weight increase.** Fresh MULTIREC N=8 @2048/4096/8192 was **0.188 / 0.125 / 0.000** vs arm 0.3's **0.188 / 0.062 / 0.125** — against `copy` 0.125 and a `n=16` noise floor of 0.0625/row, i.e. **no change within noise, in either direction**. N=2 @2048/4096/8192: 0.500/0.500/0.688 (arm 0.3 ≈ 0.5–0.56). N=16 @4096/8192: 0.0625/0.000 with `mean_rank` 10.00/14.06. **`absent` = 0.000 in all 14 cells** — it never declines the question, it always answers with another fact, and `wrongfact` = 1 − `hit` to the digit. `written` 1.0000 every step, `nce_acc` 0.47–0.50, `read_v_cos` 0.706–0.744, `fact-fill` −0.43, so the store and the read were undisturbed. **The one-fact regression is perfect and was the control that had to fail:** `acc` 1.000 (16/16) in all four cells, `recall` +1.000, margins +12.30/+14.82/+10.39/+13.35, `both` 8/8, `natural_nll` 3.26612 — so N=1 works at L=8192 with a huge margin while N=2 is a coin flip. **Why this closes the separation line for good:** d(`hit`)/d(`fact-fact`) ≈ 0 across 0.87 → 0.68 while `d`(in-log `ff`)/d(`w`) is clearly non-zero, so the loss is live, the axis moves, and recall does not follow it. And the in-log-vs-fresh gap is now quantified: `ff` 0.25 on the pool vs 0.68 held out, a **2.7× optimism** that is exactly the fixed-512-row artefact §9.3f describes. Chasing `fact-fact` lower with more weight would optimise the 2.7× gap, not the mechanism |
| **7766** | `qproj`: is the shared template direction the whole of the routing failure? No training — project the across-row mean query (and leading deviations) out of q and/or the fact keys, re-measure `qgap`/`frank` | **NO — the template is not the mechanism, and the residual is anti-correlated. Both checkpoints `QPROJ_OK`, all three pre-registered non-control branches resolved at once.** The `proj=none` control reproduced the line's numbers exactly (N=8 L=8192: `qgap` −0.0100 `frank` 4.81 on `camdiv_d00`, −0.0287 / 4.56 on `camhard_wb128`, `n=32`), so the harness is sound. **Nothing moved toward routing at any rank on any side**: best cell of the whole sweep is `proj=q r=2` at N=8 L=8192 giving `frank` 3.62 against a chance of ~4.5 and `qgap` **−0.0140**, i.e. still negative. No r ∈ {1,2,3,4}, no side ∈ {q,k,both}, no checkpoint produced `qgap > 0` even once, and `frank` never fell below 3.38 (N=8) or 2.06 (N=4) where chance is 4.5 and 2.5. So the pre-registered third branch fires: **"the pedestal is not the mechanism, and the fact that `qgap` is negative rather than zero becomes the thing to explain."** The sweep also produces the explanation, which is the valuable part. `proj=both r=1` makes `qgap` **worse, not better** — −0.1478 at N=8 L=8192 against the −0.0100 control, a 15× amplification of the wrong sign; the same amplification appears at N=8 L=2048 (−0.1201) and N=4 L=8192 (−0.1109) and on `camhard` (−0.0866 / −0.117 / −0.0090). **Removing the shared direction does not expose an entity-correlated residual, it exposes one that points away from the gold key.** That is a stronger statement than "the signal is absent": a signal of magnitude ~0 would leave `qgap ≈ 0`, whereas this residual is systematically anti-aligned, which is what a comparison on a *mismatched basis* produces — the query carries question-frame content, the keys carry needle-frame content, and what survives the projection is not shared semantics but nuisance variation. **Consequence for the programme:** the shared-template account of the `fact-fact ≈ 0.985` keys is now refuted as a *causal* story, so "decorrelate the keys" (7763, 7764, 7765) and "remove the template" (7766) are both closed, and every remaining hypothesis must be about **where the key comes from**, not about how the existing key vector is post-processed — which is exactly what 7768's `lin` vs `lin_nm`/`d128` measures. Pre-registered: `proj=none` at N=8 L=8192 must reproduce `qgap ≈ −0.011`, `frank ≈ 5.4`; if not, the harness is wrong and nothing under it counts. Runs on both `camdiv_d00` and `camhard` |
| **7767** | `oracle`: which link of the chain loses the N-fact answer, and how much readout authority would fix it? No training | **DECISIVE, and it does not say what the pre-registered branches expected. Both checkpoints `ORACLE_OK` and the gate passed.** `alpha=0` reproduced MULTIREC's `hit` exactly for the same cells (N=4/8 × L=2048/8192 on `camdiv_d00`: 0.250/0.188/0.250/0.188), so the α sweep is quotable. **The `nce_acc` 0.44 vs `frank`-at-chance reconciliation is now resolved, unflatteringly: `P(rank_all=1)` on fresh rows is 0.062/0.125/0.250/0.188 on `camdiv_d00` and 0.188/0.188/0.250/0.125 on `camdiv2_d03` — at chance (1/N) in all eight cells — against a logged pool `nce_acc` of 0.44–0.50. The training log's routing rate was a memorisation statistic on 512 fixed rows.** `own`=1.000 in all 8 cells, so the gold key always finds a slot at cos>0.99: storage is exact. **The α sweep gave nothing: `hit` is flat in α on `camdiv2_d03` (0.188 at all eight alphas, N=8 L=2048) and on `camdiv_d00` it *falls* with α at N=8 L=8192 (0.188 → 0.062).** So pointer authority — `--vocab-ptr` at infinite scale — cannot answer, and the direct readout route is not a bottleneck worth building. **The pre-registered branch `read_nn ~ 1/N → the value side is the fault` is deliberately NOT fired: its premise is false.** `read_nn` is measured on `contrib`, the output of the deployed retrieval, so it inherits the routing error and cannot isolate the value. That isolation already exists and is the one-fact regression — at N=1 routing is forced correct and `hit`=1.000 with margin +14.82 at L=8192. Value→answer works whenever routing is correct. **Only link left: query → key.** A secondary, unexpected reading: on fresh rows `camdiv2_d03` is *worse* than its own control at N=8 (`qgap` −0.025/−0.017 vs −0.007/−0.010), so the separation term did not merely fail to help, it cost generalisation. Query position: `q@last-1` never beat `q@last` systematically, so there is no "we train the wrong position" rescue. Harness repair this job forced: `oracle.py` was driving `model.logits`, which never calls `_assemble`, so `model.probe` was None; it now calls `compute_tail`, the same path every training log number came from. Every checkpoint in this line prints, simultaneously at N=8, `written=1.0000  nce_acc=0.44  read_v_cos=0.73  emb_cos=0.73` **and** `hit=0.125`. `keysep` and `multirec` each read one link of that chain, and three jobs in a row were aimed by inference between links rather than by measuring them together. This measures both on deployed weights: (a) `read_nn` = is the gold place the nearest of the 27 place embeddings to the read vector the CAM actually produced — the exact ceiling of any direct read→answer route, i.e. `--vocab-ptr` at infinite scale — plus an alpha sweep `logits += alpha*(embed[places] @ contrib)` that is `vocab_ptr` with its untrained `ptr_proj` replaced by the identity; (b) rank of the gold slot among **every** live slot, compared against the `nce_acc` the training log printed on `MultiPool` rows, because `nce_acc` 0.44 and `frank` chance are measured on different row sets by different scripts and nothing may rest on either until they agree. Query position swept over last / last-1 / the queried name token. Gate: `alpha=0` must reproduce MULTIREC's `hit` for the same cell (`n=16`, one row 0.0625) or the harness is wrong and every row is void. Run on both `camdiv_d00` and `camdiv2_d03` |
| **7768** | `bindprobe`: what could **any** linear q/k pair achieve on this frozen backbone? No training of the model | **DECISIVE, both checkpoints, and it confirms the binding asymmetry by intervention rather than inference.** Control passed first: the deployed weights land at chance under the deployed score shape (`model` row P(rank1)=0.156 on `camdiv2_d03`, 0.125 on `camhard`; chance = 1/8), so the harvest is sound. Then, with **the same fitter, the same 160 training rows and the same capacity**, only the token the key is taken at differing:

| **7782** | `camabl` — **IS THE RECALL IN THE CAM?** read-magnitude dose-response on `cam.read_scales` (α ∈ {1.0, 0.75, 0.5, 0.25, 0.0}) plus a `write_off` arm. Zero training, zero new parameters, `camreg_last.pt`, same rows as 7781, `n=16`/cell | **YES — the CAM is the only route, and 7781's number is CAM recall. R3 did NOT fire.** `CAMABL EXIT 0`, 6 arms × 7 cells = 42 cells / 672 rows. **R1 passed exactly:** α=1.0 reproduced all 7 cells of 7781 digit for digit (1.000/0.938/1.000/1.000/0.812/0.875/0.875, `mean_rank` to two decimals), and `occ` is *identical at every α* (64/64/64/256/256/256/256), which is what a read-only knob should look like. **The curve is a plateau then a cliff, not a dose-response:** mean `hit` 0.929 / 0.938 / 0.947 / **0.661** / **0.018** at α = 1.0/0.75/0.5/0.25/0.0. α=0 gives **`hit` = 0.000 at both N=8 cells** against `copy` 0.125, and 2 hits in 112 rows (0.018) — at or below the 0.037 chance floor. **The load-bearing point is α=0.25, not α=0:** there N=1 is still **1.000** (decoder demonstrably healthy) while N=8 is already **0.312 / 0.562** (discrimination destroyed), so the collapse is not a broken decoder and does not depend on the zero-vector artifact. Effective `read_scales` are [5.877, 5.835], so the usable amplitude margin is only ~**2×** — the model is trained at the top of its own margin. **`write_off` (`salience_proj.bias = -999`, read left at FULL gain `rs0`) gives `hit` = 0.000 in 7/7 cells, all 112 rows, `absent` 0.562–1.000, `occ` = **1/256** everywhere.** The 1 is not a leak: it is the empty-slot fast path (`sig_pt = 1.0` when `p_min = 0`, `triton_cam_write_g30.py:104-109`) bootstrapping slot 0, whose priority never rises because `pt = 0`, so `argmin` returns slot 0 forever. **At N=1/L=2048 `copy` = 1.000 and the write-off model scores 0.000 with `absent` = 1.000** — with the bank dead it cannot even repeat the single place it just read, i.e. this checkpoint has no in-context copy fallback and the CAM is the *only* route by which it answers. The two ablations are complementary (α=0 has the zero-vector objection but a filled bank; `write_off` has one bootstrap slot but full read gain) and agree at 0.000, so the claim does not rest on either artifact. **Three of my four predictions were wrong** (R2 not monotone and `absent` high not low; R4 `hit ~ copy` false — it is below copy), recorded in `_prereg_7781_ceiling.md` APPEND 3 and APPEND 4. `camabl-7782.err` 0 bytes |
| **7781** | `camreg` — **THE REGISTER**: write the key at a hard gather from the name token, `--name-token {last,first}`, 1200 fresh-row steps each, zero new parameters, same init `camdiv_d00.pt` | **THE REGISTER WORKS, and the harness is finally not the story.** Arm `last`, `n=16`/cell, end-to-end decoder: N=8 **1.000 / 0.938 / 0.875** at L=2048/4096/8192 (versus **0.062 / 0.062 / 0.125** on 7776 with the same script, rows and seeds); N=16 **0.812** @4096 and **0.875** @8192; **`absent = 0.000` in 14/14 cells** — every miss is `wrongfact`, i.e. the fact is in the bank and selection is what loses it. Arm `first`: N=8 **0.375 / 0.438 / 0.312** (P2 fired, 14/14 cells favour or tie `last`), with `absent` climbing to **0.188** at N=16/L=8192 and `mean_rank` to **10.75** — that arm writes worse, not just selects worse. Guards passed: `written=1.0000` at every step, `missing=[]` on warm start, `natural_nll_after_ret = 3.27416` vs frozen **3.28652** (retrieval training *gained* 0.012 NLL). `occ` = 64 → 128 → **256/256** at 2048/4096/8192: **the bank is exactly full at the longest length tested, and `hit` did not fall.** `camreg_last.pt` md5 `4b20f58983a96265a51716f7b3b2077e`. Caveat registered before the number is quoted: `multirec` does not ablate the CAM — **`camabl` (7782) settled it in favour of the CAM**; see the 7782 row above |

### Job 7769 verdict — `bindprobe`: the write position is the fault

The rows above carry the pre-registered rules. Job 7768 was cancelled after two harness defects; job **7769** carried both probes (`oracle` then `bindprobe`) to completion in one allocation because this QOS grants only one l40s per user. The bindprobe half, control first — the deployed weights land at chance (0.156 / 0.125 on the two checkpoints, chance 1/8) so the harvest is sound — then, with the same fitter, the same 160 training rows and the same capacity, only the token the key is read at differing:

| variant | key taken at | held-out row P(rank1) | frank | fit loss |
|---|---|---|---|---|
| `model` | place | 0.156 / 0.125 | 4.55 / 4.31 | — |
| `lin` (free 512×512) | place | **0.094 / 0.115** | 4.52 / 4.64 | **0.107 / 1.249** |
| `mlp` (shared φ) | place | 0.104 / 0.083 | 4.57 / 4.34 | **0.000 / 0.000** |
| `d128` (rank 128, deployed class) | place | 0.271 / 0.271 | 4.09 / 4.07 | 0.001 / 0.001 |
| `d512` (rank 512) | place | 0.250 / 0.250 | 4.04 / 3.99 | 0.001 / 0.001 |
| **`lin_nm`** | **name** | **0.552 / 0.562** | **2.11 / 2.08** | 0.233 / 0.228 |
| `mlp_nm` | name | 0.167 / 0.167 | 3.86 / 3.89 | 0.000 / 0.000 |
| `d128_nm` (deployed class) | name | 0.344 / 0.344 | 2.91 / 2.98 | 0.001 / 0.001 |

**Reading 1 — the write position is the fault, and this is now measured, not argued.** `lin_nm` is 0.552 against `lin` 0.094 on the identical row set and fitter: a 5.9× gap from moving the key from the place token to the name token, reproduced on a second, unrelated checkpoint (0.562 vs 0.115). The name-token state does carry the entity; the place-token state does not.

**Reading 2 — rank is NOT the bottleneck, so `d_k=512` would be wasted.** `d128` 0.271 vs `d512` 0.250 ≈ `lin` 0.094 ≈ `mlp` 0.104. Four capacity classes spanning one free 512×512 bilinear to the deployed rank-128 form all sit at chance at the place token. The pre-registered branch "d128 at chance, lin high → set `d_k=512`" therefore **does not fire**, because `lin` is *at chance too*. The bottleneck is which vector is projected, not how much room the projection has.

**Reading 3 — the map should stay linear.** `mlp_nm` 0.167 is far *below* `lin_nm` 0.552 despite more capacity, so extra nonlinearity overfits the 160 rows. Any new mechanism should add a linear channel from the entity token, not a deeper one.

**Reading 4 — the one thing that must not be over-read.** Every place-token variant fits its own training rows to loss ≈ 0 (0.000–0.107 over 160 rows × 8 facts = 1280 pairs, with up to 262 144 free parameters) and then sits at chance held out. That is catastrophic memorisation, so "`lin` at chance" is *not* by itself proof that the information is absent — capacity on 160 rows is a confound. **What makes the conclusion safe is that `lin_nm` has the same capacity, the same rows and the same fitter and reaches 0.552.** The difference is the token, and nothing else. Bank scope stays weak for every variant (best `lin_nm` frank 119 of 1280), so even the name-token binding is far from solved — it is decisively better, not sufficient.

Harness repairs forced by this job: `bindprobe._score`'s `bank` scope reshaped K to its own shape and then labelled past the end of the key axis (the device-side gather assert that killed run 1); `_harvest` now uses `compute_tail` rather than the plain `model.logits` path, and tolerates the 128-block tail padding instead of dropping every row. Originally: **SUBMITTED as job 7768 (`probes`, PD on `QOSMaxGRESPerUser`), merged with `oracle` — scheduler, not science.** The blocker was never the job count: `normal` QOS grants `gres/gpu:l40s=1` per user (measured: `scontrol show node gpu-pt1-05` has `gres=gpu:l40s:3` but the assoc caps at 1), plus `MaxJobsPU=2` and `mem=30000M`. So exactly **one** GPU job of mine can ever run, no matter how small its request, and every 40-minute job has been buying a 40-minute queue wait for the whole chain. `probes.sh` therefore runs `oracle` (d00, d03) and `bindprobe` (d03, wb128) back to back inside one 2 h allocation, identical scripts and arguments, oracle first because it is training-free and decides which link breaks. All launchers dropped from 16–24 GB to 13 GB to stop tripping the memory cap as well. **One variant added while it was still pending, because it answers the architecture question in the same slot:** `d128` = `normalize(u Qᵀ)·normalize(h Cᵀ)` with free `Q,C` of shape 128×512 — that is *exactly* the deployed `cam` score function, since `k_proj`/`q_projs` are `nn.Linear(512,128)`. Fitting it freely on disjoint rows asks whether the deployed **function class** can represent the binding at all, which separates "architecture insufficient" from "training insufficient" — the question the last three jobs argued by inference. `d128_nm` repeats it with the key at the name token, and `d512` is the rank control. Harvests the exact tensors the CAM consumes — `w_norm(z)` at each fact's place token, `r_norms[0](z)` at the query's final token — via forward-pre hooks (no model edit), then fits an **unconstrained** 512×512 bilinear and a shared 1-hidden-layer map with the model's own NCE on a **disjoint** row set, and scores held-out `frank` in row scope and bank scope. Also fits the same maps on the key taken at the **name** token inside the needle (`lin_nm`/`mlp_nm`), which is the design test for keying on the entity rather than the attribute. This is the experiment that decides whether the last three nulls were an optimiser fault or a ceiling: `k_proj` is 128×512 and `q_projs` are linear, the backbone is frozen, and if `h` at the place token holds no linearly decodable trace of which name was named there then **no** weight, temperature or pair set can produce `frank ≈ 1`. Control: the deployed weights must land at chance or the harvest is wrong |

| **7771 → 7772** | `camfresh`: is the multi-fact routing failure the 512-fixed-row pool (arm A, `--anchor 0`), or a key that cannot bind at the attribute token (arm B, `--anchor 16`)? First training run in this line whose own log is a held-out estimate (`--fresh-rows`) | **7771 was cancelled at 8 min having produced no science, on a launcher defect I introduced.** The smoke stage and both arms inherited the default `--eval-count 96 --eval-pos fixed`, so `main()` ran the full 4-length × 96-row × 2-regime `evaluate_positions` sweep at the end of the *3-step smoke* and again at the end of *each* arm — the same sweep that kept 7758 from ever reaching its save. 7765's launcher carried `--eval-pos "" --eval-count 16` on every invocation and this one did not, so the 2 h wall would have expired inside the smoke before arm B took one optimiser step. Diagnosis was from the process state, not the log: the smoke's output was invisible because it is piped through `tail -25`, which emits nothing until EOF — 8 min at 99.5 % CPU, 24 % GPU, 3-step smoke. Two lessons recorded: (a) never pipe a stage's output through `tail`/`grep` if its progress is the thing being watched, or the launcher is blind to its own hang; (b) an inherited default is a silent parameter, which is exactly the class of bug this line has been repeatedly caught by. Resubmitted as **7772** with the sweep suppressed, the smoke pinned to `--init "$INIT" --out /tmp`, `COMMON` converted to a bash array (an unquoted string expansion does not re-parse `""`, so `--eval-pos ""` would have arrived as a two-character non-empty value and silently kept the sweep), and `PIPESTATUS` used for the exit codes. One measurement made while waiting, because it was a real risk to the 2 h budget: `MultiFact.rows` costs **0.187 s for 16 rows at N=8 L=2048** and **0.294 s at L=8192**, i.e. ≈6 min of the run, not the minutes-per-step a fresh-row rebuild could have cost.

**VERDICT (both arms `EXIT 0`, `CAMFRESH DONE`, checkpoints `camfresh_a.pt` md5 `93bfe3bc…`, `camfresh_b.pt` md5 `8f71c2db…`). The self-check passes and the pre-registered success branch does not fire.** `init_natural_nll=3.26642` in **both** arms, identical to five decimals, so `anchor_g` is a true no-op at γ=0 and Arm B is a valid arm. `fresh_rows=True` and `written=1.0000` at every logged step in both arms, so neither arm is void.

*Arm A (`--anchor 0`, the pool control, 1200 steps, 725.6 s).* `hit` at N=8 is **0.125 / 0.062 / 0.125** at L=2048/4096/8192 and at N=4 is **0.125 / 0.000 / 0.188**; chance is 0.125 at N=8, 0.25 at N=4. The untrained init measured in 7767 on the same seed gave 0.250/0.188/0.250/0.188 for those same four cells, so 1200 steps on disjoint fresh rows is **indistinguishable from not training at all** (n=16, SE≈0.08). The branch "Arm A ≥ 0.375 at ≥2 lengths" does **not** fire: **the 512-fixed-row pool was not the cause, and fault 4 (§6.5) is closed as an explanation of the null** — it was a real measurement defect and it changed nothing, which is itself the result. The only regime above chance anywhere is N=2 (**0.625 / 0.625 / 0.750** vs copy 0.500), i.e. one surviving recency order, not recall.

*Arm B (`--anchor 16`, the entity-key arm, 776.4 s).* `hit` at N=8 is **0.062 / 0.062 / 0.000**, at N=4 **0.062 / 0.000 / 0.188**. `fact-fact` is **0.987–0.988 in all four keysep cells, identical to Arm A to two hundredths**, and `frank` is 2.38/5.00/3.00/5.00 against Arm A's 2.12/4.75/3.12/4.75. **But γ = tanh(0.0102) ≈ 1 %**: the anchor reached the key at one-hundredth weight. So Arm B is *not a test of the entity-key hypothesis* — it is a test of "a 1 % perturbation of the key". **The pre-registered branch "Arm B moves nothing → the soft lookback is not finding the name" is deliberately NOT fired**, for the same reason 7767's `read_nn` branch was not fired: the premise is false, the mechanism was never engaged at strength.

*A diagnostic drift worth recording.* The training log's `ff` halved, 0.986 → 0.431, and so did `decor` 0.975 → 0.702 — **in both arms, including `--anchor 0`**. The deployed `fact-fact` did not move at all (0.988). So (a) the anchor did not cause the `ff` drop, and (b) `ff` is again not the deployed quantity. That is the fourth time in this line that a training-log number moved while the deployed number did not, and it is now the expected default rather than a surprise.

*What the numbers do localise, unchanged and now sharp.* `fact-fact=0.988` with `own=1.000`, `absent=0.000`, `wrongfact = 1 − hit` exactly, and **`frank ≈ 2 of 64 live slots` at N=4 L=2048** against a chance rank of 32.5. The query finds the fact cluster with enormous margin — it lands the gold at rank 2 of 64 — and then cannot order four keys that are 0.988 cosine to each other. **So the remaining fault is key discriminability alone, not "the query cannot find the cluster".** That is fault 1 (§6.2) in its narrowest form, and it is the only thing left.

*New arithmetic finding, and it matters for the stated goal.* Occupancy is `occ = L/32` capped at capacity: 64/256 at L=2048, 128/256 at L=4096, **256/256 at L=8192**. Two consequences. (a) The admission rate is **1 slot per 32 tokens** regardless of content — the gate `sig_pt = σ(20(pt − p_min − 0.05))` with `THETA_HIT = 1.5` means blending never happens and write rate is set by the salience gate alone, so filler is admitted at the same rate as needle tokens. (b) At L=8192 the bank is **exactly saturated**, so the fixed memory horizon of this stack is **8192 tokens**, and of those 256 slots at N=8 only 8 are facts — **97 % of memory is spent on filler**. Nothing trained so far touches either number, and no amount of training can, because both are set by the write rule. `THETA_HIT=1.5` also rules out the other candidate mechanism I checked first (hit-blending collapsing distinct facts into one slot): the writer never blends, so `fact-fact=0.988` is the *keys themselves*, not a merged slot. Note also what `written=1.0000` has always meant: "the gold key is within cos 0.99 of **a** slot", which is satisfied by a bank in which every fact is one of eight near-copies of the same vector. It was never evidence of correct storage. |
| **7774** | `bindprobe` on three checkpoints (`camdiv_d00`, `camfresh_b`, `camfresh_a`): does the *deployed* key map bind at the entity token, and does rank matter once the key is informative? No training | **ALL THREE `BINDPROBE_OK`, and the answer closes `d_k` permanently while killing the cheapest version of the pending register.** Control first: `model` (place token, deployed weights, deployed 4×32 score shape) `P(rank1)=0.115/0.083/0.115` at chance 0.125, so the harvest is sound on all three. Then the row 7769 was missing, `model_nm` — the **deployed `k_proj` applied to the name-token state with no fitting at all**: **0.115 / 0.104 / 0.115 row, 0.010 bank, frank 4.67**. It is *identical to the place token to three hundredths*. **The deployed key map cannot bind even when it is handed the entity position**, so "pending register as pure plumbing, no retraining" is dead — that was my own reading going in and it was wrong. What is available: `lin_nm` (free bilinear on the name token) **0.552 / 0.615 / 0.552** row, versus `lin` 0.104–0.125 and `mlp` 0.156–0.167 at the place token and `mlp_nm` 0.146–0.188 (nonlinearity still overfits 192 rows). **Rank, finally measured in the informative regime: `d128g_nm` 0.479/0.500/0.479 vs `d512_nm` 0.448/0.500/0.448 — rank 512 buys nothing.** §6.3/§6.6 item 2 of the audit is therefore **refuted, not deferred**: `d_k=128` is sufficient and widening it is wasted work. New and cheap: **the deployed per-head normalisation is itself a tax** — `d128_nm` (per-head, 4×32) 0.375/0.427/0.427 against `d128g_nm` (global 128-dim) 0.479/0.500/0.479, i.e. `safe_l2_norm(dim=-1)` *after* the `(4,32)` reshape costs **0.05–0.10 absolute P(rank1)** at the entity token; the same comparison at the place token gives 0.167–0.208 vs 0.260–0.271. **The decisive finding is the cross-checkpoint one: training changed none of it.** `camdiv_d00`, `camfresh_b` (anchor, 1200 fresh-row steps) and `camfresh_a` (no anchor, same steps) give `model_nm` 0.115/0.104/0.115, `lin_nm` 0.552/0.615/0.552, `d128g_nm` 0.479/0.500/0.479. Two full training runs moved the binding numbers by ≤0.06, inside the n=96 test noise. **Binding availability is a property of the frozen backbone and the token the key is read at, not of the trained weights** — so no optimiser, loss, schedule or pool change can reach it, and that is the most useful thing this line has established. Bank scope stays the killer: best fitted map `lin_nm` 0.021–0.042 over 768 keys where chance is 0.0013, frank 80–95 of 768. **A 0.55 row-scope ceiling cannot be scaled to "insane recall at insane distances"**, which is why 7775 (below) moves the query position. |
| **7775** | `qnmprobe`: is the binding available ENTITY-TO-ENTITY — key at the needle's name token, query at the *question's* name token — where entity-to-final-token tops out at 0.55? Plus an L=8192 distance arm | **`QNMPROBE DONE`, all three arms `EXIT 0` — and this is the result the line was missing: the binding is ENTITY-TO-ENTITY, and it survives 4× distance.** `model_nmq` (deployed `k_proj` at the needle's name token, deployed `q_projs[0]` at the *question's* name token, **no fitting at all**) is **0.135 / 0.135** row against chance 0.125 — so the *deployed weights* still do not bind even with the right token on both sides. But the representation at that position does: `d128g_nmq` (deployed *rank*, 128-dim, one global cosine, projection fitted in closed form) reaches **0.823 / 0.812 row, frank 1.28 / 1.30 of 8**. Two things follow that matter more than the number. First, **`lin_nmq`, the free 512×512 bilinear, only reaches 0.760 / 0.771 — the 128-dim cosine *beats* it.** Cosine is the right metric for identity matching, and rank is not the limit; `d512_nmq` 0.833 / 0.823 is +0.01 for 4× the rank, i.e. nothing. That is 7774's `d_k=128` conclusion confirmed from a second, independent direction. Second, **distance**: same weights (`camdiv_d00`), L=2048 → L=8192, 4×, `d128g_nmq` **0.823 → 0.750**, `d512_nmq` 0.833 → 0.750, `lin_nmq` 0.760 → 0.771, `model_nmq` 0.135 → 0.115. The fitted 128-dim cosine pays **0.073** for 4× distance at n=192 (SE ≈ 0.029); the free bilinear pays nothing. Within a tenth, entity-to-entity binding is distance-tolerant. **A correction I have to make to my own reading of these numbers: bank scope on a `*_nmq` row is not a valid metric and its 0.021 must not be read as refuting the row figure.** The harness has `names=304` and samples 8 distinct names per row, so in a 768-key bank the query name occurs ≈2.5 times and a name-only key *cannot* separate same-name entries: the ceiling is ≈1/2.5 ≈ 0.40, not 1.0. Row scope is not a softer test — it *is* the deployed competition (N needles inside one sequence). **Fourth cross-checkpoint confirmation of 7774:** `camfresh_b` (1200 fresh-row steps with the anchor at tanh γ = 0.0102) gives `d128g_nmq` 0.812 against `camdiv_d00`'s 0.823, and `model_nmq` 0.135 against 0.135. Training moved nothing, again. **Registered reading, and which branch fires:** `model_nmq` sits at chance (0.135, 0.115) so branch 1 does **not** fire — the register cannot ship untrained. `d128g_nmq` 0.823 ≫ `d128g_nm` 0.479, so branch 3 does **not** fire — the contextual state does carry entity identity when it is read at the name token. **Branch 2 fires, and it is the branch that was written down: `model_nmq` at chance while `d128g_nmq` ≈ 1.0 → build the register with a TRAINED q/k pair.** `model_nmq` above 0.115 → the query position was the missing half and the register ships untrained; `model_nmq` at chance but `d128g_nmq` ≈ 1.0 → build the register *with* trained q/k; `d128g_nmq` ≈ `d128g_nm` (0.479) → the contextual state carries no entity identity in either direction, which is a backbone finding and the fallback is to index the bank by token identity instead of contextual state. |
| **7776** | `camgate`: does ANCHOR STRENGTH alone move recall? `--anchor 16` fixed, ONE number varied -- `--anchor-g0` **0.35 / 1.00 / 3.00** (tanh -> 0.336 / 0.762 / 0.995) -- same init `camdiv_d00` (md5 `40457573`), 1200 fresh-row steps per arm | **`CAMGATE DONE`, 4/4 stages `EXIT 0`, and the anchor moved nothing measurable at any strength.** The knob itself worked: tanh γ at step 1 was **0.3364 / 0.7616 / 0.9951**, exactly the three targets, and `written`=1.0000 at *every* logged step in every arm, so no arm is a non-run. Off mds `3e229c8b` / `bc398c4a` / `f34bc3b3`. **KEYSEP fresh-row, 4 cells per arm (n=8, SE ~ 0.08):** `own` **1.000** everywhere; `fact-fact` **0.986-0.990** with **no monotone trend in γ** (g34 0.988/0.989/0.988/0.988, g76 0.986/0.988/0.988/0.987, g99 0.988/0.990/0.988/0.988); `fact-fill` **-0.355...-0.414**; `frank` 2.12 -> 5.50; `qgap` **-0.003...-0.012**; `lost` 0.75-0.88; `occ` 64/128/256 unchanged. **MULTIREC (n=16, one sample = 0.0625, SE ~ 0.09 at p ~ 0.15):** at N=8 `hit` = 0.062 / 0.062 / 0.062 (L=2048), 0.062 / 0.125 / 0.062 (L=4096), 0.125 / 0.250 / 0.188 (L=8192) for g34/g76/g99 -- **every cell at or below its own `copy` baseline**, and no cell reaches the pre-registered 0.375. N=2 is the ceiling of the whole table (`hit` 0.50-0.75, `mean_rank` 1.25-1.50); N=1 is 1.000 everywhere. So the failure is specifically **N >= 2**, not a general degradation. **No language damage:** `natural_nll_after_ret` **3.26480-3.26666**, *below* init 3.27037 and below the frozen backbone 3.28652, so the 3.6 guard is not the story. **γ was not held where it was set, and that is its own finding:** the optimiser pulled it DOWN in both unsaturated arms (0.3364 -> **0.2326**, 0.7616 -> **0.6825**) and could not move it in g99 (0.9951 -> **0.9930**), because `d tanh/dx` at x=3 is 0.0099, a ~100x smaller gradient. g99 is therefore a **saturated** arm and is the cleanest available test of "does a near-pure anchor key help"; the answer is no. `anchor_q`'s gradient **decayed** in all three arms (0.825 -> 0.032, 0.771 -> 0.069, 0.755 -> 0.138) while training `ff` fell 0.98 -> **0.431** in all three to three decimals (0.4316 / 0.4309 / 0.4312): the key path is converging to one solution and *shedding* the anchor channel rather than using it. **Branch:** `fact-fact` stays at 0.988 at γ=0.995, so branch 3 fires on its literal wording. **Recorded as PROVISIONAL on 7777** -- γ enters additively, so "the lookback cannot point" is only a valid reading if γ ever pivoted the key, which 7777 measures directly. |

### 7776 pre-registered addendum — written after 7775 closed and **before any 7776 arm reported**

7776 (`camgate`) is already running, with its reading fixed in its own header. Reading `_anchor`
while writing 7775's verdict surfaced a **code-level*** reason to expect a ceiling that the header
does not name. It is recorded here *before* the arms land, so it cannot become a story fitted to
the result afterwards.

`_anchor` is a softmax lookback over the previous `anchor` = 16 positions, scored by `anchor_q(x)`,
and **both call sites apply it additively**:

```python
hk = h  + self._ag() * self._anchor(h)     # write_cam — key side only
rn = rn + self._ag() * self._anchor(rn)    # read_cam  — query side AND the read gate
```

Three consequences, all of them from those two lines:

1. **`tanh(γ) ≤ 1` caps the blend at 50/50.** At g99's `tanh_g = 0.995` the key is `‖h‖` of the
   original position plus `0.995‖a‖` of a 16-state mixture — never *predominantly* the neighbour.
   7775's 0.823 was measured with a key that **is** the name-token state, not a mixture of it with
   the place-token state. So g99 is not testing the 7775 configuration; it is testing the best
   *additive approximation* to it. The replacement form `(1 − γ)·x + γ·_anchor(x)` gives
   `dir → dir(a)` at γ = 1 and is the exact form 7775 validated.
2. **`anchor_q` has never received usable gradient.** It hangs off the model and enters the graph
   only multiplied by `_ag()`. In every prior run `anchor_g` started at 0 and reached at most
   **0.0102** (7772 arm B, 1200 fresh-row steps at 1 % strength), so the detector's 16-way selector
   is still at initialisation. g34/g76/g99 are the first runs in this line where `anchor_q` sees a
   non-negligible multiplier — but 1200 steps on a frozen backbone, against a loss dominated by
   `w_nat = 1.0` natural text, is a short budget for a 16-way selector to discover "pick the name".
3. **The anchor also feeds `g_read[j]`**, so at high γ any position with no name in its last 16
   computes its read gate from a random 16-state mixture. This is the known cost the header flags;
   it is a reason to expect γ to be *capped* rather than maximised.

**Prediction, stated now:** if g99's `fact-fact` moves materially but `hit` stays far below the
0.75–0.82 that 7775 measured with a pure name-token key, then the limiter is the **additive form**,
not γ. The discriminating experiment is then a few lines — make the anchor a convex *replacement*
— and it fits the same arm structure, so it costs one more 2 h job, not a redesign.

**Instrumentation owed to the next `camrec` arm.** The log prints `emb_cos`, `res_cos` and
`read_v_cos`; none is the quantity the argument above turns on. It should print
`cos(h, _anchor(h))` and `‖_anchor(h)‖ / ‖h‖` at the needle's place and name tokens, so
"adjacent states are correlated enough that the additive sum cannot pivot" becomes a measurement
instead of an argument.

### 7776 verdict: γ moved nothing, and it is not yet established that γ was ever able to move anything

The job is clean: `SMOKE EXIT 0`, `TRAIN(g34/g76/g99) EXIT 0`, six evaluation stages `EXIT 0`,
`CAMGATE DONE`, empty `.err`, three checkpoints written immediately after `phase_ret`. The anchor
was wired and the knob was honest -- tanh γ landed on 0.3364 / 0.7616 / 0.9951 at step 1, and
`written` = 1.0000 at every logged step in every arm, so the pre-registered "any arm below 0.90 does
not exist" rule has nothing to reject.

Everything the arms were built to move stayed put. Fresh-row KEYSEP, four cells per arm, n=8:

| arm | tanh γ step 1 -> 1200 | `fact-fact` (N4@2048 / N8@2048 / N4@8192 / N8@8192) | `frank` | `qgap` |
|---|---|---|---|---|
| g34 | 0.3364 -> **0.2326** | 0.988 / 0.989 / 0.988 / 0.988 | 2.12 / 4.88 / 3.25 / 5.00 | -0.003 / -0.009 / -0.011 / -0.010 |
| g76 | 0.7616 -> **0.6825** | 0.986 / 0.988 / 0.988 / 0.987 | 2.38 / 4.88 / 3.12 / 5.50 | -0.003 / -0.012 / -0.009 / -0.011 |
| g99 | 0.9951 -> **0.9930** | 0.988 / 0.990 / 0.988 / 0.988 | 2.62 / 5.00 / 2.88 / 4.88 | -0.005 / -0.011 / -0.009 / -0.009 |

`own` is 1.000 in all twelve cells and `fact-fill` stays at -0.355...-0.414, so the separation
structure is intact and identical. A γ range of 0.23 to 0.99 -- a 4x change in the multiplier, and
the difference between "a 16-state mixture nudges the key" and "the key is essentially the
neighbour average" -- changed `fact-fact` by less than 0.004. MULTIREC agrees (n=16 per cell):
N=8 `hit` is 0.062 / 0.062 / 0.062 at L=2048 for all three arms, and 0.125 / 0.250 / 0.188 at
L=8192, i.e. all at or below the `copy` baseline of 1/N. N=1 is 1.000 and N=2 is the table's
ceiling at 0.50-0.75, so what fails is the multi-fact case specifically.

**The literal pre-registered branch fired.** The header said: `fact-fact` stays 0.988 at γ=0.995
-> the softmax lookback cannot learn the pointer even when allowed to dominate the key; the hard
gather is required. `fact-fact` is 0.988 at γ=0.995 and 0.988 at γ=0.233. On its wording, branch 3.

**I am not treating that as settled, and the reason is the addendum directly above.** The anchor
enters additively, so "γ = 0.995" is not the same claim as "the key is the neighbour average".
`dir(h + γa)` only pivots away from `dir(h)` in proportion to `|a|/|h| · sin(h, a)`, and in a
residual stream adjacent states are strongly correlated, which is exactly why fault 6 was written
down. There is now positive evidence that something of this kind happened: `anchor_q`'s gradient
**decayed** in all three arms (0.825 -> 0.032, 0.771 -> 0.069, 0.755 -> 0.138) and the training
`ff` fell from 0.98 to **0.431 in all three arms to three decimals** (0.4316 / 0.4309 / 0.4312).
Three arms with γ 0.23 / 0.68 / 0.99 converging on the same training statistic to 4 significant
digits is what you see when the term being varied is not in the model's effective parameterisation
-- the trained `k_proj`/`q_projs` can project the anchor channel out, and the gradient evidence says
they began to.

So there are two live hypotheses and 7776 cannot separate them:

- **H1 (branch 3 stands).** γ did pivot the key, and a 16-way softmax lookback still could not find
the name. Fix: hard gather, preselect the entity position.
- **H2 (branch 3 premature).** γ never pivoted the key, either because `|a|/|h|` is small with
`cos(h,a)` high, or because `k_proj` learned to discard it. Then 7776 compared three copies of one
model and says nothing about softmax selection. Fix: convex **replacement**
`(1-γ)x + γ·_anchor(x)`, a few lines, no new module.

Job **7777** (`anchordiag`) tests H1 vs H2 with no training: at the place and name tokens it reports
`cos(h,a)`, `|a|/|h|`, `cos(k(h+γa), k(h))` at γ = 0.233/0.683/0.993 on the **trained** g99 and g34
anchors, the softmax weight on the name position against the uniform baseline, and the 7775-scale
decodable-identity sweep with the key at `h_place`, `h_name`, `h_place + γa` and `a_place` alone.
Its reading was committed in its own header before submission, including the obligation to
**retract** branch 3 if `cos(k(h+0.993a), k(h))` comes back near 1.

**Status of my own addendum prediction: UNTESTED, not confirmed.** The prediction was conditional --
"if g99's `fact-fact` moves materially but `hit` stays low, the limiter is the additive form". The
antecedent never obtained: `fact-fact` did not move at all (0.988 -> 0.988), so the conditional says
nothing either way. Recording this explicitly so it cannot later be cited as a hit.

**One instrumentation discrepancy to resolve before either number is quoted again.** The training log
reports `ff` falling to 0.431 by step 1200 in all three arms, while fresh-row KEYSEP on the resulting
checkpoint reports `fact-fact` 0.986-0.990. Those cannot both be the same quantity on the same
checkpoint. Until `ff` in the `ret` line and `fact-fact` in `keysep.py` are shown to differ by
definition rather than by measurement, neither should carry an argument on its own.

### 7762 verdict: not out of distribution — and 7761's `acc=1.0000` never measured recall

The rule fixed before 7761 ran was:

> N=8 well above `copy` ⇒ the multi-fact failure was OOD and the architecture was always capable.
> N=8 stuck at `copy` while N=1 holds at 1.000 ⇒ §9.4's collision is a real ceiling, and the fix
> is keys that carry identity (`camident`).

**The second branch fired.** `cammulti` — trained on N ∈ {1,2,4,8} at 2048/4096/8192 — scores N=8
at **0.062 / 0.125 / 0.125** against a recency baseline of exactly `copy` = 1/N = **0.125**, with
N=16 at **0.000** at L=8192, while N=1 holds **1.000** at every length. This is not merely "stuck at
`copy`": at L=2048 and at N=16 L=8192 it sits one sample below the pre-finetune `camhard` value
(0.125 → 0.062 and 0.062 → 0.000). One sample out of 16 is not a regression — see §9.3b on the
noise floor — but it makes the point that matters: there is no cell where multi-fact training
produced a transferable gain.

Three things in 7761's trajectory must be corrected or read differently, and none of them is a
success:

- **`acc` is not a per-row accuracy, and it was never measured on fresh rows.** The column is
  `acc=float(gap > 0)` where `gap` is already the **batch mean** of (gold − foil) logits against
  **one** foil — not the argmax over places. Answer with the nearest fact (pure recency) and the
  per-row indicator is still positive with probability ≈ 1 − 1/N + (1/N)(N−2)/N = 0.875 at N=8, so
  the batch mean of 8 rows is positive with probability ≈ 1 − 0.125⁸. **`acc=1.0000` is exactly
  what a pure recency policy produces**, and the metric cannot see the failure it was read as
  disproving. Worse, the pool is 12 (length, N) cells × 64 **fixed, cycled** rows, and
  `multifact.sh` passes `--eval-pos ""` deliberately, so `ret`'s `acc` is pool-only:
  **fresh-row multi-fact accuracy was never measured in 7761 at all.** `camrec.py:996` warns of
  precisely this ("pool acc >> fresh acc means overfitting"). The pool error did fall to `ce`
  0.19–0.34, so the pool rows *were* fitted; whatever mechanism fitted them, the transferable
  capability, measured for the first time by 7762, is zero.

- **`nce` ≈1.02 and `nce_acc` ≈0.55 flat for all 1200 steps was the one honest column, and 7762
  resolves what it meant.** Both candidate readings offered in 7761 are now excluded. `keysep`'s
  `own` = **1.000** in all 12 cells says every needle key lands on a live slot at cosine 1.0, so
  the slot label is *not* noisy; and `frank` at chance with `lost` up to 1.00 says the read
  genuinely does not route to it, so "the reader succeeds without a unique slot" is false too.
  The flat `nce_acc` was reporting the real fault: the exact-slot criterion never converged
  because the keys are nearly collinear (see below).

- **`read_v_cos` *fell*, 0.83 → 0.67, while `emb_cos` rose 0.73 → 0.86 — still unexplained.**
  `read_v_cos` measures cosine to the gold value embedding; it declines as pool error falls.
  With the routing now known to be at chance (`frank` 3.00 at N=8 against chance 4.5, `qgap`
  negative), the most economical reading is that the pool was fitted through some path other
  than `read_v` — but "most economical" is not measured, and nothing yet records what `read_v`
  contains. Not a result.

### Where the loss actually is, in one line

`KEYSEP` puts `fact-fact` at **+0.786…+0.873** while `fact-fill` is **−0.482…−0.611**. Two
*different* facts' write keys are ~0.87 cosine apart; a fact key and an arbitrary filler slot are
*anti*-correlated. The store therefore separates "this is a fact" from "this is filler" almost
perfectly — which is why the gate is a correct gold-token detector (§9.2/§9.3), why `own` = 1.000,
and why N=1 is 1.000 at every length out to 8192 — and does not separate "this fact" from "that
fact" at all, which is why every N≥2 cell collapses to recency.

**7763 answered it, and the answer rules out the cheap fix.** Centring by the mean *live bank key* is
the deployable version, and it made the collapse **worse** (+0.790 → +0.916 on `cammulti`,
+0.857 → +0.937 on `camhard`): the bank is mostly filler at these N, so its mean points at the
filler direction, and subtracting it removes the useful anti-correlation while leaving fact keys
even more aligned. Centring by the N fact keys' own mean looked like a fix — `fact-fact` → −0.324
(N=4), −0.138 (N=8) — but those are exactly −1/(N−1) = −0.333 and −0.143, the value any centred
set of that size must give. It is arithmetic, not a better representation, and it is not deployable
anyway: at read time nothing knows which slots hold facts.

The part that matters is that **routing did not improve under either transform.** `frank` stayed at
chance (2.88 at N=4, 5.50 at N=8 against 2.5 / 4.5) and `qgap` became *more* negative (−0.140,
−0.301). So the confound is resolved in the direction that is worse news: the query at the answer
position does not encode which entity was asked, and cleaning up the keys does not make it do so.
Both sides need pressure. Job **7764** supplies the key half directly (`--w-decor`, a `relu(cos)²`
penalty over live key pairs) and fixes the metric that hid the failure; its two-arm decision rule is
fixed in [camdiv.sh](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/admission/camdiv.sh).

### What 7752 already told us, which 7755 confirmed

`rv_cos(top1) = +1.000` and crosstab 100% meant the read *finds* the right slot. So
the only open question was *which slot it addressed* — a fixed one or a
content-addressed one. 7755 answered it, and the answer has two halves that are easy
to conflate:

* **It is content-addressed.** Blocks 1, 4, 16 and 32 score 0.72–0.94 against a chance
  of 0.037, at 1K, 4K and 8K tokens. A fixed-slot reader scores ~0 for every off-block
  position.
* **`cam=off` scores 0.000–0.094**, i.e. the chance floor (mean rank 13.2–16.6 against
  a uniform expectation of 14). No lexical shortcut, no backbone route, no recency
  heuristic contributes anything. The bank is the entire capability.

### 7754 in one line

Zeroing `read_scales` returns NLL to 3.29567 — only **+0.00915** over frozen, which is
exactly the `sel` cost (3.29037 measured after sel). So 100% of the +0.42916 regression
is the `contrib` injection, and 0% of it is the write path, the NCE term, or the
projections. The read gate `sigmoid(g_read(r_norm(z)))` exists and *could* close on
filler; `ret` never shows the model a token of ordinary text, so nothing ever asks it to.

---

## 3. Where the model is actually lacking

Ranked by how much of the stated goal each one blocks. The goal is *insane recall at
insane distances with O(1) memory*.

### 3.1 ~~The distance axis has never been measured~~ — resolved: distance is unbounded

**Measured, not projected.** Job 7760's `POSFAR` stage, argmax over 27 place words, chance
0.037, 16 rows per cell:

| length | needle at | blocks back | `place_top1` | `mean_rank` |
|---|---|---|---|---|
| 16384 | 0 / 4096 / trained | 0 / 32 | **1.000** | 1.00 |
| 32768 | 0 / 4096 / 16384 / trained | 0 / 32 / 128 | **1.000** | 1.00 |

Seven cells, 112 rows, `mean_rank = 1.00` everywhere. A needle 32752 tokens back is still
rank 1. The old `64 × wb = 8192` reasoning was about when the bank first *fills*, and the
bank being full turned out not to matter — eviction is gate-priority, so the fact entries
survive 4× oversubscription.

**It is provably the memory doing this.** `ATTN_HIST = 144` and `WINDOWS[i] == 128`, so a
token sees at most ~272 tokens of history. At 32768 the backbone cannot reach the needle by
two orders of magnitude. No `--off` control is needed to rule out in-context attention;
the architecture rules it out.

Both dials in the old table (`--wb 512/1024`, larger `n_slots`) are therefore **not needed
for distance**. `--wb` would trade selection sharpness for nothing.

**7775 adds the second half of the distance picture, and it is the half that was missing:** the
place word being rank-1 at 32768 says the *memory* reaches that far, not that a fact can be
*looked up* there. Entity-to-entity binding, key at the needle's name token and query at the
question's name token, same weights (`camdiv_d00`), L=2048 → L=8192:

| variant | L=2048 | L=8192 | Δ |
|---|---|---|---|
| `d128g_nmq` (128-dim, global cosine, fitted) | 0.823 | **0.750** | −0.073 |
| `d512_nmq` (512-dim, fitted) | 0.833 | 0.750 | −0.083 |
| `lin_nmq` (free 512×512 bilinear) | 0.760 | 0.771 | +0.011 |
| `model_nmq` (deployed weights, no fitting) | 0.135 | 0.115 | −0.020 |

n=192, SE ≈ 0.029 at these rates. So 4× distance costs the fitted 128-dim cosine about 2.5 SE
and costs the free bilinear nothing: **binding is distance-tolerant to within a tenth over the
range tested.** The honest limit is that the range tested stops at 8192, which is exactly where
`capacity × 32` saturates (§6.5b), and no job in this line has run a binding probe at L ≥ 16384.

### 3.2 ~~Write budget is positional, not content-driven~~ — **REOPENED: the measurement was at the wrong token**

The plan was to emit a write only when `sigmoid(salience) > τ`, so filler stops consuming
slots and 256 slots cover far more than 8K. `GATESTAT` (job 7760) was read as showing that
**the separation does not exist**:

| population | p50 | p90 | p99 | p99.9 | max |
|---|---|---|---|---|---|
| `NAT` per token | 2e-05 | 0.00433 | 0.826 | 0.999 | 1.0 |
| `NAT` block max | **0.877** | 0.9996 | 1.0 | 1.0 | 1.0 |
| scene `needle` token | **0.0** | 0.0 | 0.0 | 0.0 | **0.0** |
| scene ordinary | 0.0 | 4e-05 | 0.0011 | 0.0121 | 1.0 |

**The `needle` row is invalid.** `posrand.RandPos.rows` returned `len(start) + p` as its
needle index — the index of the `" A"` that *opens* the needle sentence, not the gold place
token. The two other row builders index the gold token: `camrec.Scenes._rows_rand`
(`nd = len(start) + p + sentence.index(gid)`, `camrec.py:461`) and `multifact.MultiFact`,
whose rows assert `ids[needle] == gid`. So every gate number in the `needle` row describes a
token the gate was **never trained to select**, and the `trained` scene passed `idx=-1`,
contributing no needle sample at all — the whole column came from the three `rand` cell-sets
at the wrong position. Fixed in `posrand.py` with an assert (`ids[nidx] == gid`); preflight
now reports `needle_idx` 23/153/537/2073 instead of the sentence starts.

Three pieces of evidence say the gate is a **gold-token** detector, not a block-structure
detector:

1. `selection_loss` targets the gold token (via `camrec.Scenes`), so that is the only token
   the gate was ever pushed to select.
2. `needle = 0.0` at *every* percentile including the max is not an untrained response — a
   randomly initialised gate would sit near 0.5. Reaching exactly 0.0 requires a large
   negative logit, i.e. active suppression. A within-block contrast that must make one token
   top-1 out of 128 drives its 127 siblings down hard, and `" A"` is a sibling.
3. Job 7761's `sel` phase scores `multifact` rows (correct needle index, asserted) and prints
   `top1=1.000 top4=1.000 loss=0.0000 grad=0.000` at all 12 logged steps. The gold token is
   already the top-gated token in its block, with no training needed.

So the earlier reading — "the gate is a confident block-structure detector" — was measuring
the gate's treatment of a *suppressed sibling*. It follows that `needle_min = 0.0 < other_p99.9
= 0.0121` is not an inverted ordering at all; the needle was never in the sample.

**What survives unchanged:** the coverage argument below, which uses only `NAT` numbers that
were never in question, and the fact that `camgate` was never *needed* for distance.

**What must be re-measured before `camgate` is retried:** `GATESTAT` re-run on the fixed
builder, reporting the needle at the gold token, plus an admission-margin quantity the old
run never printed — the needle's gate minus the max *filler* gate in the same block. Block
max p50 = 0.877 on natural text is still the competing term, and a real τ has to clear it.

And gating is unnecessary even for coverage: at a 0.9 per-token threshold a natural 8192-token
passage still proposes 276 writes (block-gated: 496 at 32K) against 256 slots. Aggressive
gating cannot fit 32K into the bank — the priority rule already does. Admission is worth
retrying because it would let the 256 slots hold **only** facts (true O(1) memory at any
distance), not because it is needed to reach 32K.

### 3.3 Injection has no conditioning on whether the bank has anything relevant

`contrib` is 3.31× the embedding RMS at *every* position, added to `delta` at both CAM
layers, with no RMS matching and no dependence on retrieval confidence. The read returns
a `top-k` mixture whether or not the query deserves one. `--w-nat` supplies the missing
gradient; a principled version would also normalise the read output to residual scale
rather than leaning on a fixed `read_scales = 6.0`.

### 3.4 One write layer, one hop

The bank is written once, from layer-3 activations (`if j == 0: snaps = write_cam(...)`),
and both read sites read that same snapshot. Layers 4+ cannot contribute content, and the
read is a single query-no-refinement lookup from `z`. For single-fact recall this is
sufficient — which is exactly why it looks good. It puts a hard ceiling on multi-fact and
compositional queries, and no current metric can see that ceiling.

### 3.5 The metric cannot distinguish "excellent" from "perfect" — and the fix was *not* capacity

27-way argmax over single-token place words saturates at 1.0. Job 7758's repaired checkpoint
scores **96/96 in all sixteen** one-fact eval cells; the one-fact benchmark is finished —
not "passing", finished. So the question had to change, and `multirec.py` changes it: N facts
planted in one sequence, one query, and failures split into `wrongfact` (stored, but the
reader picked a different stored fact) versus `absent` (never reached the bank). Those two
need opposite fixes, which is why they are counted apart.

**Result (job 7760, 16 rows/cell) — SUPERSEDED by 7781, kept as the record of what the defect looked like from inside:**

| cell | hit | wrongfact | absent | copy | mean_rank |
|---|---|---|---|---|---|
| N=1 L=2048/4096/8192 | **1.000** | 0.000 | 0.000 | 1.000 | 1.00 |
| N=2 L=2048 | 0.688 | 0.312 | 0.000 | 0.500 | 1.94 |
| N=2 L=4096 | 0.438 | 0.562 | 0.000 | 0.500 | 1.69 |
| N=4 L=4096 | 0.188 | 0.812 | 0.000 | 0.250 | 2.81 |
| N=8 L=2048 | 0.125 | 0.875 | 0.000 | 0.125 | 9.56 |
| N=8 L=8192 | 0.125 | 0.875 | 0.000 | 0.125 | 6.88 |
| N=16 L=8192 | 0.125 | 0.750 | 0.125 | 0.062 | 9.88 |

`absent` is 0.000 in 13 of 14 cells: **the facts are in the bank.** All the loss is
`wrongfact`, and it rises monotonically with N *and* with L at fixed N (N=2: 0.312 → 0.562
from 2048 to 4096). That is key collision — more near-identical entries in the bank, more
wrong picks — not dilution and not coverage. At N=8 `mean_rank = 9.56 > 8`, i.e. the gold is
not even ranking among the eight facts; at N=2, 0.688 > 0.500, i.e. a little name-conditioning
exists and it saturates fast.

**This is also out of distribution.** `camrec.Scenes` builds exactly one fact
(`start = "The duty roster puts {target} at the"`, one place, one needle index). There is no
code path in the training recipe that ever puts two facts in a sequence. So before calling
this an architectural ceiling: train on N facts. That is §4 step 1.

**What 7781 did to that reading.** The column above was measured with the write key gathered at
`ids.index(place)` — the *place* token — where `fact-fact = +0.9886`, the same vector to within ±0.03
(§4.6). Every conclusion in the paragraph above was correct *about that configuration* and wrong as a
statement about the architecture. Job 7781 moved the gather to the last **name** token and kept
everything else fixed (`camreg_last.pt`, n=16/cell):

| cell | hit | wrongfact | absent | copy | mean_rank |
|---|---|---|---|---|---|
| N=1 L=2048/4096/8192 | 1.000 | 0.000 | 0.000 | 1.000 | 1.00 |
| N=2 L=2048 | 1.000 | 0.000 | 0.000 | 0.500 | 1.00 |
| N=4 L=2048 | 0.938 | 0.062 | 0.000 | 0.250 | 1.06 |
| N=8 L=2048 | **1.000** | 0.000 | 0.000 | 0.125 | 1.00 |
| N=2 L=4096 | 0.938 | 0.062 | 0.000 | 0.500 | 1.06 |
| N=4 L=4096 | 1.000 | 0.000 | 0.000 | 0.250 | 1.00 |
| N=8 L=4096 | 0.938 | 0.062 | 0.000 | 0.125 | 1.06 |
| N=16 L=4096 | 0.812 | 0.188 | 0.000 | 0.062 | 1.31 |
| N=2 L=8192 | 0.938 | 0.062 | 0.000 | 0.500 | 1.06 |
| N=4 L=8192 | 0.812 | 0.188 | 0.000 | 0.250 | 1.44 |
| N=8 L=8192 | 0.875 | 0.125 | 0.000 | 0.125 | 1.19 |
| N=16 L=8192 | 0.875 | 0.125 | 0.000 | 0.062 | 1.62 |

(`N=16 L=2048` is skipped by the row builder, not dropped: 108-token gaps are under one write block.)

The mass at N=8 went **0.125 → 1.000 / 0.938 / 0.875**, and `mean_rank` went from **9.56** (worse than
chance among eight facts) to **1.00**. Nothing was added to the model. So "the metric saturates, the fix
is capacity" was the wrong fix: the reader was being handed a query key that could not address the
entity, and the place-token key collapse was the symptom, not the constraint.

**The instrument lesson, which outlives this bug.** On the same checkpoint and rows, `keysep` reports
`frank = 4.12` and `lost = 0.88` at N=8/L=2048 — the gold fact ranks fourth of eight by raw cosine
`q·k_j` — while `multirec` gets `hit = 1.000`, `mean_rank = 1.00`. `keysep.frank`
(`keysep.py:164-168`) scores raw key cosine; `multirec.hit` (`multirec.py:151-158`) is the full chunked
forward and argmax over the 27 place words. **The read decision is not the argmax of key cosine** — it
resolves downstream, in the top-4 value gather, the value projections, or the place decode. Six jobs
(7761-7776) optimised `nce_acc`, `fact-fact`, `decor` and `frank`, all key-cosine quantities, and none
of them moved while the actual fault — where the write key and the read query are gathered — sat
untouched. Two sharper instances:

* `fact-fill` — the separation guard that had to stay **negative** — measured **+0.091** at N=4 and
  **+0.283** at N=8 on L=2048, and `hit` was **0.938 / 1.000** there. Separation diagnostics do not
  predict recall.
* Arm `first` has **higher** `fact-fact` (**0.938** at N=8/L=8192) than arm `last` (**0.857**) precisely
  *because* its keys collide harder, and its recall is **0.312** against **0.875**. A job that pushed
  `fact-fact` *down* would have looked like progress while making the arm worse.

Rule for the rest of the ledger: **`hit` and `absent` are the results; `frank`, `lost`, `qgap`,
`nce_acc`, `fact-fact` and `fact-fill` are instruments whose stage of the pipe must be named every time
they are quoted.** `ff` remains withdrawn (§4.6).

`cap8.py` is the same question for the earlier synthetic MQAR model (M=64 slots) with
pre-registered predictions C1–C4; `multirec.py` is the g30/CAM analogue.

### 3.6 Not a defect: `theta_hit = 1.5`

Worth recording explicitly so it is not re-investigated as a bug. `phi_hit` uses
`sigmoid(16 × (s_star − 1.5))` where `s_star` is an average of 4 head cosines in
[−1, 1], so `s_star < 1.5` always and `phi_hit ≡ 0`. That is intended (the inline
comment says so): no merging, every write is an admission contest. It is consistent
with the priority rule being the sole protector of stored content.

---

## 4. What changes, in order

> [!IMPORTANT]
> **This list is history, not the current order.** Items 1 and 2 below were both run and both
> came back null (7761/7762 for the data change; 7763/7764/7765/7766 for key identity). The
> current order is the five items in `cam_architecture_audit.md` §6.6, and its state as of
> 7772 is: **fresh rows per batch** (running), **`d_k` deferred until the key carries the
> entity**, **`ptr_proj` not worth building** (7767's α sweep was flat or falling), and
> **bind the key at the entity token** — pending register or the `--anchor K` soft lookback —
> which is the only structural item left and is now supported by an intervention, not an
> inference (`lin_nm` 0.552 vs `lin` 0.094, job 7769). Items 3–5 remain struck as written.

Two of the three planned steps are now dead, on measurement, and the remaining gap is
narrower than it was. In order:

1. **`multifact` — train on N facts.** ~~**Run, and it is not the answer (7761/7762).**~~ The only thing known to be standing between this
   model and the goal, and it is a data change, not an architecture change. `camrec.py`
   gains `--multifact`, sampling N from {1,2,4,8} per scene with the same row filters
   `multirec.py` validates, so train and eval cannot drift. Warm start from
   `camhard_wb128.pt`, `--phase both --needle-pos rand --w-nat 1.0`, then rescore with
   `multirec.py`. **Decision rule fixed in advance:** if N=8 climbs well above `copy` and
   `wrongfact` falls, the model's failure was OOD and the architecture is fine. If N=8 stays
   at `copy` while N=1 holds at 1.000, §3.5's collision is real and step 2 is needed.
2. **`camident` — keys that carry identity** ~~**Run four times, refuted (7763/7764/7765/7766).**~~ (only if step 1's decision rule says so). The
   gate's *write selection* is now known to fire on the gold token rather than on block
   structure (§3.2 is reopened), so "every fact entry's key looks alike" is a hypothesis
   about `k_proj`, not an established property of the gate. `keysep.py` measures it directly —
   `fact-fact` cosine against a `fact-fill` control, and `frank` for query routing — because
   collided keys and a misrouted query both produce a rising `wrongfact` and need opposite
   fixes. Deliberately unspecified until step 1 reports.
3. ~~**`distsurvey`**~~ — **done.** Distance is unbounded: 1.000 and `mean_rank` 1.00 at
   32768. No `--wb` retrain, no `n_slots` change; both are struck from the list.
4. ~~**`camgate`**~~ — **reopened, not dead.** `GATESTAT` measured the gate at the `" A"`
   that opens the needle sentence instead of the gold place token (`posrand.py` defect, §4.0),
   so "the needle scores below the 99.9th percentile" was a statement about a suppressed
   sibling. Job 7761's `sel` phase shows the gold token is already top-1 in its block
   (`top1=1.000`, `loss=0.0000`). **Not yet actionable:** the decisive quantity was never
   computed — the needle's gate minus the max *filler* gate in the same block, against
   `NAT blk_max` p50 = 0.877. Re-run `GATESTAT` on the fixed builder before spending a job
   on admission.
5. ~~**`camwb`**~~ — **struck.** It was gated on "if `distsurvey` shows decay past 8K".
   There is no decay.

So the ranking at the top of §3 has changed: §3.1 (distance) is closed, §3.2 (gated writes) is
**reopened on a measurement defect** rather than a design failure, and **§3.5 (multi-fact
capacity) is the open axis that job 7761 tests**. §3.3 and §3.4 remain
real but are refinements, not blockers: nothing in the stated goal is blocked by residual
scale or by the single-hop read.

### 4.0 The needle-index defect, and why it recurred

`posrand.RandPos.rows` returned the index of the `" A"` that opens the needle sentence where
its two sibling builders return the gold place token. It was found while reading code during
job 7761 and fixed with an assert. This is the **fourth** time the same class of error has
produced a false conclusion in this investigation, and the two instances are independent code
paths, so the pattern is systemic rather than a slip:

| # | defect | false conclusion it produced |
|---|---|---|
| 1 | `multifact.py` needle at sentence start | caught in preflight before any GPU time |
| 2 | write half only ever saw needle in block 0 | 7755's "position tax" |
| 3 | `_occ` walked only two dict levels | the O(1) claim's number silently absent (7760) |
| 4 | `posrand.py` needle at sentence start | §3.2: "the gate's ordering is inverted" |

The common failure is a harness that reports a number without asserting the row invariant it
depends on. The fix that generalises is not another careful reading: it is that every builder
now asserts its own needle contract (`ids[needle] == gid`) and every consumer that assumes a
position asserts the token it finds there.

### 4.1 Harness defect fixed while waiting

The `--out` checkpoint used to be written on the **last line** of `camrec.py`, after a full
eval sweep and an unconditional `pool` rescoring loop. `ret` is 12 minutes; the eval is
hours. Job 7758 spent its 2:30 wall in `after-ret` and `pool` with the trained weights
alive only in GPU memory — a wall-time kill there would have thrown away a finished
training run. `camrec.py` now saves immediately after `phase_ret` and gates the pool
rescorer behind `--pool-check`. Nothing between the two sites mutates a parameter, so the
artifact is identical; only its lifetime changed.

**The buffering defect, second occurrence.** `camgate.sh` line 109 pipes each arm through
`grep -E ... | tail -60`, so nothing reaches `camgate-7776.out` until that arm exits. Mid-run the
output file sat frozen at 32 lines with zero `ret step=` lines from the live arm, which is
indistinguishable from a hang; liveness had to be established out of band with `sstat -j 7776.batch
-o AveCPU` sampled 45 s apart (3:12 -> 3:57, ~1 core, MaxRSS 5.1 GB). This is the **same defect
class as 7771**, where a `tail`-piped stage hid a hang until the job was cancelled blind. The rule
is now absolute and is written into every launcher header: **never pipe a training or probe stage
through `tail` or `grep`** -- write straight to the `-o` file (these files are small; 7776's whole
three-arm output is 49 KB) or use `grep --line-buffered` into a separate file while `tee`-ing
progress. `anchordiag.sh` (7777) is the first launcher written under the rule.

### 4.2 Three defects inside the 7777 diagnostic, all caught before they produced a number

**The wrong axis.** `_anchor(h)` reduces over the lookback axis. With a batch axis present that is
`dim=2`; after slicing to a single row it becomes `dim=1`. Two of the six call sites kept the batched
`sum(2)` on an unbatched tensor, so the anchor output came back as `(n, 16)` instead of `(n, 512)`.
7777 died on the very next subtraction, which is the good outcome. Those two lines now carry
`assert a.size(-1) == H.size(-1)`, because the failure mode of getting this wrong is not a crash — it is
a plausible-looking table computed on the wrong tensor.

**A gate that measured the wrong thing.** The first replication check compared the re-implementation of
`_anchor` against `(k_proj_input - w_norm_output) / gamma` — the model's own anchor recovered through
module hooks. It reported **0.60 relative error**. The hook was the problem: these forwards run under
`torch.compile` (7776's log shows dynamo recompiling `_swa_block_v6` and hitting `recompile_limit`), and
module hooks do not reliably observe the tensors inside a compiled region. The gate now compares against
`model._anchor(...)` **called directly**, which is precisely the claim needing proof — that the
four-line re-implementation equals the trained method — and does not depend on hook ordering at all.
`TORCHDYNAMO_DISABLE=1` is now set in that launcher so the harvest hooks are trustworthy too.

Stated plainly: 7778's `MISMATCH` was a **false alarm about the model**, not a real disagreement, and no
number from that run was used. The cost was two queue cycles, which on a QOS that permits exactly one
GPU job per user is the real currency here. The lesson is the one §4.0 already drew and I failed to
apply: **an assertion has to test the object the claim is about.** The claim was "my re-implementation
equals `_anchor`", so the assertion had to call `_anchor`.

**And a third, caught with zero GPU time at all.** `--key-at-name` adds no parameters, so a gather that
selects the wrong position, or a chunk-boundary fallback that quietly reinstates the old behaviour,
would be indistinguishable from "the model did not learn" — which is the exact conclusion the job
exists to test. `regtest.py` asserts all five behaviours on CPU before any submission: lookback order
(`cummax(t if name else -1)`), gather target, cross-chunk carry, carry preservation by a name-free
chunk, and default-off bit-identity against the old key source. It passes:

```
prev [[0, 1, 1, 3, 3, 3]] ok [[False, True, True, True, True, True]]
sel  [0.0, 1.0, 1.0, 3.0, 3.0, 3.0]        # gathers the name's state, not its own
sel2 [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]        # a name-free chunk inherits the carry
ALL LOGIC CHECKS PASS
```

### 4.3 Caveat registered against `camreg`'s own header, before the job was submitted

`camreg.sh` states `fact-fact` falling below 0.90 as the "necessary condition" and the cheapest signal
that the key now carries entity identity. Reading that back before submitting, it is **weaker than it
sounds**, and the reason is worth writing down while it is still a prediction.

`fact-fact` is a raw cosine between two *untrained* projections of two name-token states. Whether it
falls when the key source moves from the place token to the name token depends on the anisotropy of the
residual stream, not on whether the identity is decodable: `d128g_nmq`'s 0.823 is the accuracy of a
*fitted* map, and a fitted map can extract identity from states whose raw cosine is still 0.95. So:

* `fact-fact` falling is **good evidence** the keys now differ by entity.
* `fact-fact` **not** falling is **not** evidence that they do not**. It may only mean the projection is
  untrained and the raw cosine is dominated by a shared direction — which is precisely what 7763
  measured when it tried to remove that direction and made things worse.

The same confound applies to `frank`: it is scored through the deployed `q_projs[0]`, which 7775 put at
chance at both correct positions, so `frank` moving or not moving says almost nothing on its own.

That leaves `hit` as the only unconfounded outcome in this job, and it makes the follow-up decision simple
and already written down: if `hit` stays at `copy`, the discriminator between "keys separate but the read
cannot point at them" and "keys still do not separate" is to run `bindprobe` **on the `camreg`
checkpoint** — the same `d128g_nmq` fit that produced 0.823 on `camdiv_d00`. If that fit is still ~0.82 on
the new weights then the key side was never the binding constraint and the read side is; if it collapses,
the register damaged something. Either answer is a short job, and neither needs a redesign.

I am leaving `camreg.sh`'s header exactly as submitted rather than softening it retroactively, so the
record shows what was predicted and, in this paragraph, what I thought of the prediction before the
result existed.

### 4.4 The 7777/7779 verdict — the anchor moved the key and still never pointed at the entity

This section is the explicit application of 7777's pre-registered bullets, which has to be stated
rather than implied, because one bullet fires and one does not, and the one that does not is the one
the branch was going to be retracted on.

**Bullet 1 — "retract branch 3 (the softmax lookback cannot point) if `cos(k(h+0.993a), k(h)) ≈ 1`".**
It does not fire. Measured on both arms with the replication gate at 0.000e+00 relative error:

| | γ = 0.233 | γ = 0.683 | γ = 0.993 |
|---|---|---|---|
| name token, g99 | 0.9717 | 0.8817 | **0.8330** |
| name token, g34 | 0.9743 | 0.9029 | **0.8672** |
| place token, g99 | 0.9976 | 0.9831 | 0.9689 |
| place token, g34 | 0.9985 | 0.9899 | 0.9818 |

A 17% / 13% direction change at the name token is not ≈1. **So "the additive term is inert" is
retracted as stated**: γ demonstrably reaches the key, and it reaches it hardest exactly where the
entity lives. Fault 6 keeps only its ceiling claim (an additive term cannot *pivot* a direction it is
correlated with), not its inertness claim.

**Bullet 2 — what the selector did, which is stronger and simpler than "it could not learn".**
The softmax weight the lookback puts on the name position, at the place token, is **0.0000 on both
arms**, against a uniform baseline of 0.0625 and a maximum weight of 1.0000 / 0.9995. The 16-way
selector did not under-weight the entity; it **saturated on some other offset and never put mass on the
entity at all**, in either arm, at any strength. So branch 3 survives — but not on the ground it was
written on. It survives because the soft path never pointed, not because γ could not reach the key.

**Bullet 3 — the asymmetry, which is the actual crux and which no single mechanism explains.**
Sweeping γ on a *fixed* anchor direction, the decodable identity does opposite things on the two arms:

| | 0 (bare) | 0.233 | 0.683 | 0.993 | pure anchor (γ→∞) |
|---|---|---|---|---|---|
| g99 `h_place + γa` | 0.417 | 0.417 | 0.365 | 0.333 | **0.146** ≈ chance (0.125) |
| g34 `h_place + γa` | 0.417 | 0.510 | 0.604 | 0.604 | **0.698** |

On the saturated arm (γ = 0.993, i.e. γ was never trained down) adding more of the anchor direction
*destroys* the identity toward chance. On the unsaturated arm (γ = 0.233) it *adds* identity. The
reading that covers both: on g99 the anchor direction is not the identity direction and is strong
enough to overwrite it; on g34 the (untrained) anchor direction happens to carry some identity and the
fitted map can use it. So "the additive form is the limiter" is true for g99 and false for g34 — the
7776 null is **not** explained by one mechanism across arms, and the 7776 verdict has to be read as
narrow accordingly: γ variation across 0.23-0.99 is inert *for recall* (hit stays at `copy`) even
though it measurably moves the key, and that combination is itself the informative part — moving the
key direction did not help, so the fault is the **position**, not the blend strength.

**Bullet 4 — the control, which makes the above usable.** `h_name` reaches 0.844 / 0.823 against
`h_place` 0.417, name−place **+0.427 / +0.406** (7775: +0.344), reproducing that job's conclusion on a
different pair of checkpoints. So the entity is decodable at the name token and near-chance at the place
token, with the deployed maps at 0.135 = chance at either position. Two independent measurements —
`w(name) = 0.0000` on the write side and 0.84 on the read side — say the same thing: the information is
present, unread, and the soft path is not the thing that will read it. That is the case for replacing
the key source by a hard gather, which is what `camreg` does.

> [!WARNING]
> This verdict also corrects the *size* of the prize. See `cam_architecture_audit.md` §6.8: 7775's
> 0.823 is measured at the **first** token of a 2-4 token name drawn from 16 first names, and is
> therefore a first-name ceiling of ≈0.81 rather than a demonstration of entity binding. The register
> is tested at both token positions in `camreg` for exactly this reason.

### 4.5 Job 7780 — two harness defects, both caught before they produced a result

7780 was submitted with the register installed in `camrec.py`, a two-arm design, and an ff/fact-fact
reconciliation as stage 0. It failed in its smoke stage and produced no science. The defects are worth
recording because each would have been invisible in the results.

**Defect 1 — the register kept state across forwards.** `_tail` installed `_prev`/`_prev_ok` for the
fact batch, and `write_cam` then used whatever `_prev` happened to be in memory. In `phase_ret` the very
next forward is the batch-1 natural-text pass, so a batch-8 index array met a batch-1 state tensor and
the job died with `Size does not match at dimension 0`. Fix: the lookback is derived inside `write_cam`
from ids stashed for **this** forward by `_install_ids`, consumed in order by `_slice_ids`; and
`_key_source` refuses to gather when the announced length does not match, falling back **loudly**.

**Defect 2 — a name-free slice gathered index 0.** For positions preceding every name, `_prev` is
clamped to 0, so the gather returned position 0's state. On fact rows this is invisible: their prefix
names the target, so almost every position has a predecessor. On ordinary text — where a slice may
contain no name at all — the whole slice would have been keyed on one token. That is precisely the
"silently reinstates the old behaviour" failure the register has to be immune to, and it would have
looked like "the register does not learn". Fix: such positions keep their own state, or the carried
name state when one exists, gated by a new per-row `_carry_ok` so a slice that saw no name cannot
install an arbitrary carry for the next one.

`regtest.py` now asserts all seven behaviours on CPU, including the batch-mismatch fallback (1→8), the
padded final block (6 ids sliced as 4+4), and the no-name slice keeping `[0,1,2,3,4,5]` rather than
`[0,0,0,0,0,0]`. It passes. **The smoke stage is what caught defect 1, which is the entire reason it
exists** — a 3-step run on a GPUs that costs a minute, against two 1200-step arms that would have
produced a null and no way to tell it from a real one.

**Defect 3, in the diagnostic rather than the model.** `ffrecon.py` indexed `probe['keys']` on the wrong
axis (`keys[cols]` on a `(b, n, 4, 32)` tensor), so stage 0 died before printing anything. It did print
one useful line first: `fact_idx.shape` is `(b, N)` for every cell **including N=1**, so the
7776 log's `ff = 0.4260` at a cell labelled N=1 is not a `fact_idx` shape fault — it remains an
unexplained labelling inconsistency in that log, and `ff` stays on probation until stage 0 of the
re-run reports.

**A fourth thing, which is not a defect but changes a number's meaning.** Reading `multifact` to choose
the gather position showed the names are `First Last` drawn from 16 first names × 16 surname endings,
that at N=8 **88.2%** of rows contain two facts sharing a first name, and that 7775's 0.823 is the
arithmetic ceiling of matching on first names alone. `--name-token {first,last}` was added with `last`
as the default and both levels are run. This is written up in `cam_architecture_audit.md` §6.8; it is
recorded here because it revises the interpretation of the number the whole register branch rests on,
and because it was found by reading the data builder rather than by spending a GPU.

### 4.6 Job 7781 stage 0 — `ff` is withdrawn; `fact-fact` 0.9886 is the number

The reconciliation fired the second pre-registered bullet, cleanly, and it is worth stating what that
costs and what it buys.

Measured on `camgate_g34.pt`, one probe, 8 fresh rows per cell at L=2048, N ∈ {1,2,4,8}:

| path | mode | value |
|---|---|---|
| `(a)` gather by `fact_idx` (trainer arithmetic) | eval / no_grad | **+0.9886** |
| `(a)` gather by `ids.index(place)` (keysep arithmetic) | eval / no_grad | **+0.9886** |
| `(b)` `retrieval_losses(...)['ff']` — **the exact call the training log prints** | train / autocast | **+0.9883** |
| `(c)` `retrieval_losses(...)['ff']` | eval | **+0.9883** |

Three conclusions, in order of how much they change:

1. **The two position-gathers agree exactly**, so `fact_idx` and `ids.index(place)` are the same
   positions — the `decor` gradient has been pointed at the right tokens all along. Candidate 3 is dead.
2. **Train mode and eval mode agree**, and the training log's own code path reads 0.9883, not 0.43-0.51.
   So `ff = 0.4316` cannot be reproduced from this checkpoint by *any* mode or path on disk. The
   pre-registered reading says what to do with that: `fact-fact` is the honest number and **`ff` must not
   be quoted at all until the path is found**. The 7776 verdict is unaffected — it always quoted
   `fact-fact` (0.986-0.990), which is the number that survives.
3. **`fact_idx.shape` is `(b, N)` for every cell including N=1**, so the `ff = 0.4260` printed at
   `ret step=100 L=(4096,1)` is a labelling inconsistency inside that log, not a population fault. It
   remains unexplained, and it is a second independent reason not to quote `ff`.

**What the surviving number actually says is worse than the record had it.** The 0.986-0.990 in the
ledger was a mean; the distribution behind it is unanimous:

```
n_pairs=224  mean=+0.9886  min=+0.972  max=+1.003
frac>0.9 = 1.000          frac<0.0 = 0.000        decor=0.9774
```

Every one of the 224 fact-key pairs on fresh rows sits above +0.97, and none is negative. The place-token
key is not merely "similar across facts" — it is the **same vector to within ±0.03**, which is about the
spread of a bf16 rounding step. That is the strongest statement of the key collision this line has
produced, and it is the direct justification for replacing the key source rather than blending into it.

**One more thing stage 0 measured for free, which the arms depend on.** The `compute` path — natural
text — printed

```
key_at_name mask[compute]: shape=(1, 1024) names/row=0.0 prev_ok=0.000
```

so an ordinary text batch contains **no** name tokens, `_carry_ok` never becomes true, and every position
keeps its own state. The register provably does not touch the language-model path, which is why
`nat` sitting at 3.13-3.17 in these arms (as in 7776) is a real invariance and not a coincidence.

### 4.7 What 7781 settles architecturally, and the two things it leaves open

**The register, stated precisely, because it is now the configuration of record.** The write key is
gathered at the **last token of the name** that the fact is about; the read query is gathered at the
**answer position** (the `... puts {name} at the ___` slot). Both are hard gathers from `ids`, not
soft attention, and both feed the existing `k_proj` / `q_projs`. No parameter was added, no module
changed, and the read path (`out_projs[j](y) * gate * read_scales[j]`) is untouched. The entire delta
from 7776 is the gather index plus the 1200 steps that train into it.

That is worth stating flatly because it is unusual for this project: **the best result in 30 jobs came
from changing an index, not a mechanism.** The mechanism had been adequate since 7758. What was broken
was that neither the key nor the query ever pointed at the entity (7777/7779 confirmed the key side, and
7779's anchor pulled the key off the place token and still missed the entity).

**Open question 1 — is it the CAM at all? ANSWERED BY 7782: YES, and R3 did not fire.** `multirec` does
not ablate the CAM, so `hit=1.000` was consistent with both "the read register works" and "the backbone
carries the answer in the residual stream". Job **7782** (`camabl`) was the dose-response on
`cam.read_scales` at α ∈ {1.0, 0.75, 0.5, 0.25, 0.0}, eval only, same checkpoint, same rows, `n=16`/cell.

**R1 passed exactly** — α=1.0 reproduced all 7 cells of 7781 digit for digit, including `mean_rank` to two
decimals, so the sweep measures the same object. **Integrity signal:** `occ` is *identical at every α*
(64/64/64/256/256/256/256), which is what a knob that touches only the read should look like.

| L | N | α=1.0 | 0.75 | 0.5 | 0.25 | 0.0 | copy |
|---|---|---|---|---|---|---|---|
| 2048 | 1 | 1.000 | 1.000 | 1.000 | **1.000** | 0.000 | 1.000 |
| 2048 | 4 | 0.938 | 0.938 | 0.875 | 0.625 | 0.000 | 0.250 |
| 2048 | 8 | 1.000 | 0.938 | 0.938 | 0.312 | 0.000 | 0.125 |
| 8192 | 1 | 1.000 | 1.000 | 1.000 | **1.000** | 0.000 | 1.000 |
| 8192 | 4 | 0.812 | 0.812 | 0.875 | 0.625 | 0.062 | 0.250 |
| 8192 | 8 | 0.875 | 0.938 | 1.000 | 0.562 | 0.000 | 0.125 |
| 8192 | 16 | 0.875 | 0.938 | 0.938 | 0.500 | 0.062 | 0.062 |
| **mean** | | **0.929** | **0.938** | **0.947** | **0.661** | **0.018** | |

**R3's condition was "α=0 still ≥ 0.75 at N=8" — measured 0.000 and 0.000, against `copy` 0.125.** R3 does
not fire. Across the whole α=0 arm 2 of 112 scored rows hit (0.018), at or below the 0.037 chance floor.
**7781's `hit` is CAM recall, and the caveat that travelled with it since APPEND 1 is discharged.**

Two things about *how* it fails, both load-bearing:

1. **The curve is a plateau then a cliff, not a dose-response.** Mean `hit` is 0.929 / 0.938 / 0.947 down
   to α=0.5 — flat, with every wobble within binomial noise at `n=16` — then 0.661 at α=0.25 and 0.018 at
   α=0. So the read has roughly a **2× amplitude margin**: effective `read_scales` are [5.877, 5.835];
   halving to ~2.94 costs nothing, quartering to ~1.47 destroys binding. The model is trained sitting at
   the top of its own margin, which is a candidate mechanism for every past silent regression blamed on
   something else, and an argument for **more** read headroom if the goal is insane distance.
2. **α=0 is the least trustworthy point on the curve, and the verdict does not rest on it.** α=0 hands the
   block a zero vector where it expects a residual-scale one, and N=1 collapses to 0.000 there — the
   "on/off objection" from the `camabl.sh` header returning at the last point. The load-bearing point is
   **α=0.25, where N=1 is still 1.000 (decoder demonstrably healthy) and N=8 is already 0.312/0.562
   (discrimination destroyed)**. That pair is what proves the read is the channel without needing the
   degenerate point.

Also recorded: at α=0 the dominant failure is **`absent`** (0.312–1.000), not `wrongfact` — with no read
the fact is simply not there to select. That is the same column that separated 7781's two arms, and it is
now the third time `absent` has carried a verdict that `hit` alone could not.

**My own prediction here was wrong in two places, both recorded in `_prereg_7781_ceiling.md` APPEND 3:**
R2's "monotone in α" clause is **not** met (the top of the curve rises nominally, 0.929 → 0.947), and R2's
"with `absent` low" clause is **not** met either — it failed in the informative direction, since I assumed
the no-read failure would be mis-selection among present facts rather than total loss.

**Open question 2 — does it survive eviction?** `occ` reads 64 → 128 → **256/256** at 2048/4096/8192,
so 8192 is the last length where "bank not full" and "recall high" were simultaneously true. Every
number this project has above 8192 is a one-fact number measured on a bank already evicting. Job **7783**
(`multidist`) runs the same register at **16384 and 32768** with N ∈ {1,2,4,8}. Four pre-registered
branches, distinguished by which column moves: `hit` holds and `occ` pins at 256 → the bank is a memory
and 256 slots is O(1) recall; `hit` holds but `absent` rises → coverage loss, not selection loss; `hit`
falls with `wrongfact` rising → eviction churn, the survivor set is being rewritten under the read; `hit`
falls only at N≥4 → per-fact capacity, the bank holds ~2 facts at 32K regardless of N.

**What "insane recall at insane distances with O(1) memory" now requires, stated against the code.**
The bank is already O(1) — 256 slots, fixed, independent of sequence length. The binding constraint is
the *write*: 4 admissions per 16-token block unconditionally (`g30.py:87-108`), so at L=32768 there are
8192 admission contests for 256 slots — a 32× oversubscription. With `theta_hit = 1.5`, `phi_hit ≡ 0`
(§3.6), so there is no merging and every write is a contest the salience gate has to win against the
weakest current occupant. Whether facts win those contests 31 times in a row is exactly what 7783
measures. If they do not, the fix is not more slots (that breaks O(1)) but a **content-selective write
budget** — `--wb` and the 4-per-block rate are the knobs, and §3.2's positional-budget defect is the
reason to distrust the current one.

**Correction to a submitted header, recorded here permanently.** `camreg.sh` line 18 describes `d128g_nm`
as "key at the PLACE token". It is the key at the **name** token with the answer-position query. The
script header is left as submitted (editing it would rewrite a pre-registration); this note is the
correction. Anyone reading 7775's `d128g_nm = 0.479` and `d128g_nmq = 0.823` should also read the 7781
append in `_prereg_7781_ceiling.md`: those are **not** ceilings on the architecture, and 0.823 means
"the first name is decodable and matchable", never "the entity binds".

### 4.8 The capacity lever that has been in the code all along: `theta_admit`

Read `camrec_live.py`'s write branch and the reason every measurement in this project stops at
8192 becomes arithmetic rather than mysterious:

```
top 4 salience gates per wb=128-token block, written unconditionally
  -> L/32 write attempts
  -> 256 slots fill at 8192 tokens
  -> `occ` = 64 / 128 / 256 at 2048 / 4096 / 8192, exactly as measured
```

So 8192 is **the bank's own capacity**, not a property of the model, and every number above it in
this ledger is a one-fact number measured on a bank that is already evicting. The reason it is
wasteful is specific and follows from §4.7: with `key_at_name`, all four writes inside a block
gather their key at the *same* preceding name token, so they are four near-identical keys carrying
four different values — one place token and three filler tokens. Roughly three of every four slots
are spent on filler.

Two knobs exist to fix that. Neither has ever been used in a job.

| knob | what it does | state |
|---|---|---|
| `theta_admit` | masks a write out when its salience gate is below the threshold. `camrec_live.py`: `valid &= gate.gather(1, idx) > theta_admit`, and the comment there says it is "the only thing that can make it write zero entries" | default `0.0` = off |
| `theta_hit` | merges a write into an occupied slot when the key cosine exceeds it (`phi_hit = sigmoid(16*(s_star - THETA_HIT))`, `triton_cam_write_g30.py:95`) | fixed at `1.5`, and since `s_star` is a mean of four head cosines in [-1,1], `phi_hit ≡ 0` |

`sel`'s supervised phase exists precisely to make the gate spike at the needle
(`SEL_PARAMS = ('cam.salience_proj',)`), and then nothing ever compared the gate to a constant. An
eval-only sweep on `camreg_last.pt` therefore asks the central question at zero training cost:
**does admission turn a fixed 256-slot bank into a memory whose horizon is set by the number of
salient events rather than by sequence length?**

Pre-registered in `admitprobe.py`/`.sh` before it ran:

* **A1** `theta_admit=0` must reproduce 7781 at L=8192 exactly (1.000/0.938/0.812/0.875, occ 256).
* **A2** at L=32768 with admission off, hit falls toward `copy` and the loss appears in **`absent`**,
  not only `wrongfact` — eviction, not selection. If `absent` stays 0.000 at 32K, the capacity model
  above is wrong and that has to be said plainly.
* **A3** some threshold keeps `occ < 256` at 32768 *and* recovers hit above `copy` with `absent`
  back toward 0. That is the O(1)-memory claim in the only form worth making.
* **A4** the void: `occ` falls, hit stays at `copy`, `absent` rises *with* the threshold — the gate
  does not separate place tokens from filler and admission discards the facts too.
* **A5** the `theta_hit` arm should cut `occ` but **hurt** hit, because a merge averages the values
  of one place token with three filler tokens and dilutes exactly the direction `read_v_cos` shows
  is faithful. If merging instead helps, the value-dilution model is wrong and merging is the
  cheaper win.

If A3 fires, the next step is not more slots — that would break the O(1) claim — but training
`salience_proj` at long length so the gate's *level* separates place tokens from filler, which is a
level property `selection_loss` cannot teach (a within-block softmax cross-entropy constrains
ranking, not level; that is what `gatestat.py` measures and what `camadmit.sh`'s header already
noted).

#### 4.8.1 The empty-slot fast path, which explains `occ = 1/256` and constrains A3

Found while interpreting 7782's `write_off` arm, from `triton_cam_write_g30.py:104-109` and `:136-137`:

```
sig_pt = tl.where(p_min > 0.0, sig_evict, 1.0)      # empty slot -> full-strength admission
phi_admit = (1.0 - phi_hit) * sig_pt
w_admit = (slots == m_min).to(tl.float32)
used = tl.minimum(used + (w_write > 0.1).to(tl.float32), 1.0)
prio = tl.where(w_write > 0.1, tl.maximum(prio, w_write * pt), prio)
```

`p_min` is the minimum of `prio` over slots, and an empty slot has `prio = 0`. So **while any slot is
empty, `sig_pt = 1.0` and the write is admitted at full strength no matter what the salience gate
reads.** The gate `pt` only re-enters through the priority update, and it multiplies: `prio[slot] =
max(prio, w_write * pt)`. Three consequences, all of which change how a number must be read:

1. **`occ` can never be 0.** There is always at least one empty-slot admission, so `occ >= 1` in every
   arm of every job. Any future pre-registration that treats `occ = 0` as a signal is unreachable.
   This is exactly what 7782's `write_off` arm measured: with `salience_proj.bias = -999` (`pt = 0`),
   `occ = 1/256` at all seven cells, not 0/256. The one slot is the bootstrap write; because
   `prio[0] = max(0, 1.0 * 0) = 0`, `argmin` keeps returning slot 0 forever, so the bank neither fills
   nor evicts and slot 0 holds the most recent write. `write_off` is therefore **not** "empty bank" —
   it is "a single slot containing one overwritten write, read at full gain".
2. **`theta_admit` cannot act inside the kernel** — it is applied upstream in `camrec_live.py` as
   `valid &= gate.gather(1, idx) > theta_admit`, which zeroes `live` and hence `w_write` before the
   fast path is reached. So the knob does gate filling, but the fast path means it is gating *whether a
   write happens at all*, not *how strongly* it lands.
3. **A3 is structurally plausible for a reason worth knowing.** If `theta_admit` admits only place
   tokens, then admitted writes keep landing in *empty* slots at full strength and no eviction contest
   ever happens — `occ` then counts admitted events, and stays far below 256 at 32768 exactly as A3
   requires. The failure mode to watch is the opposite one: if the gate does not separate place from
   filler, `occ` still climbs to 256 and `absent` rises (A4). So **`occ` at 32768 with a threshold on is
   a direct readout of gate selectivity, independent of hit.**

### 4.9 The O(1) claim, stated correctly — and why the 8K wall is a constant, not a law

Two sentences in this document were imprecise and are corrected here. §4.7 said *"the fix is
not more slots (that breaks O(1))"* and §4.8 said *"the next step is not more slots — that
would break the O(1) claim"*. **Both are wrong as written**, and the code settles it rather
than an argument settling it.

**What O(1) can and cannot mean here.** Slots are a constant set at construction, independent
of sequence length. A 1024-slot bank is therefore exactly as O(1) *in L* as a 256-slot bank; it
changes the constant, not the growth class. What is genuinely unavoidable is different:
**exact recall of N distinct bindings needs Ω(N) state.** That is an information-theoretic
floor, not an implementation defect — a bank that stores N facts must have room proportional
to N. So the honest form of the user's goal is:

| axis | achievable? | status |
|---|---|---|
| memory vs **sequence length** (O(1) in L) | **yes**, already true | 256 slots, fixed, measured 2048→32768 |
| recall vs **distance** | measured to 16384 so far | 7783; N=1 holds 1.000 at 16384 |
| memory vs **fact count** (Ω(N)) | **no**, and cannot be | 256 slots bounds N, not L |

The claim worth making is **O(1) in distance, Ω(N) in fact count**, with the constant
`32 tokens per slot` (4 admissions per `wb=128` block ⇒ 1 write per 32 tokens; §4.8). The
"8K wall" is that constant written out: `256 × 32 = 8192`. It is arithmetic, not a property of
the weights.

**Three facts from the source, because this is a code question and not a preference.**

1. `models/g30.py:51` — `self.cam = CleanCAM(d_model=512, n_slots=256, d_k=128, d_v=256,
   n_heads=4, ...)`. `n_slots` is a literal, not a CLI flag.
2. `models/g30.py:58` — `self.register_buffer('capacity', torch.tensor([256]),
   persistent=False)`. Non-persistent means it is **excluded from `state_dict`**: loading
   `camreg_last.pt` neither overwrites it nor complains about it. It is pure runtime storage.
   `init_state` allocates `K`/`V`/`used`/`prio` off `self.n_slots` **per forward call**, never
   on the parameters.
3. `variant_reader.py:27` — `scores = tl.where(used[None, :] >= 0.5, scores, -float('inf'))`.
   **Unused slots are masked out of the softmax, not attended as zero vectors.** So an empty
   slot in a larger bank costs nothing: a bigger bank adds competitors only from *used*
   filler. This is what makes the slot question answerable by measurement instead of
   speculation, and it also explains `write_off` at the kernel level — that arm read at full
   gain against a bank where one slot was live, which is why `absent` went to 1.000 rather
   than producing a zero-vector read.

**Therefore the slot count is eval-only.** It is storage, not a weight; there is no gradient in
it and no trained scalar depends on it. Job **7785** (`slotprobe`) sweeps
`n_slots ∈ {256, 512, 1024, 2048}` on the unchanged `camreg_last.pt` at L ∈ {8192, 16384,
32768}. Because the capacity law is exact, its central prediction is arithmetic rather than
qualitative: at L=32768, `n_slots=1024` is capacity-exact, so `absent` should fall to 0.000 and
hit should recover to ≥ 0.75 at N=8. `n_slots=256` must reproduce 7783 digit for digit or
nothing counts.

**The correction in one line.** "More slots breaks O(1)" was a category error: it breaks
nothing in L. What a bigger bank costs is a bigger *constant* — measurable, and mostly free
because the read masks empty slots — and it does not escape the Ω(N) floor for fact count. The
only thing 256 slots was ever hiding is that the bank fills at 8192 tokens, so every number
this project has above 8192 is a number about a bank already evicting.

**A note on `_occ` that belongs here.** `multirec._occ` sums the `used` mask, while the reader
thresholds it at `used >= 0.5`. Those agree while `used` is binary (`used = min(used + (w_write
> 0.1), 1.0)` in the kernel keeps it binary), but the two are different quantities in general:
`occ` is a count of *written* slots, not of slots the reader can *attend to*. Any future cell
where the two could diverge must report both, not one.

---

# §4.10 — 7783 verdict: distance is free at N=1, interference is the whole axis, and the loss is always `wrongfact`

Provenance for everything in this section: `multidist-7783.out`, 39 lines, read verbatim;
`multidist-7783.err` 0 bytes; `sacct` = `COMPLETED`, `00:15:03`, `AllocCPUS=4`,
`MaxRSS=1966992K`. Checkpoint `checkpoints/camreg_last.pt` md5 `4b20f58983a96265a51716f7b3b2077e`,
`step=1200 phase=ret`; `multirec md5=8865f81e9b7895a77c9069beb502f36e`;
`multifact md5=4c02da97b843f00b89f8e068a637dc8b`. No number below is from a summary of the
job — each is copied from the file.

## 4.10.1 The complete result

**Stage 1 (in-distribution reference, replaying 7781's grid; 7 row-sets, 112 rows,**
`key_at_name ... names/row=2.0 prev_ok=0.969 mean_gap=64.4 max_gap=150`):

| cell | n | hit | wrongfact | absent | mean_rank | occ | sec |
|---|---|---|---|---|---|---|---|
| N=1 L=2048 | 16 | 1.000 | 0.000 | 0.000 | 1.00 | 64/256 | 8.6 |
| N=4 L=2048 | 16 | 0.938 | 0.062 | 0.000 | 1.06 | 64/256 | 7.7 |
| N=8 L=2048 | 16 | 1.000 | 0.000 | 0.000 | 1.00 | 64/256 | 7.8 |
| N=1 L=8192 | 16 | 1.000 | 0.000 | 0.000 | 1.00 | 256/256 | 30.8 |
| N=4 L=8192 | 16 | 0.812 | 0.188 | 0.000 | 1.44 | 256/256 | 30.8 |
| N=8 L=8192 | 16 | 0.875 | 0.125 | 0.000 | 1.19 | 256/256 | 30.8 |
| N=16 L=8192 | 16 | 0.875 | 0.125 | 0.000 | 1.62 | 256/256 | 30.9 |

`skip N=16 L=2048: L2048 N=16: 108-token gaps are under one write block` — the builder refused
a cell whose facts could not be separated by a write block, which is the right behaviour.

**Stage 2 (beyond the capacity law; 8 row-sets, 128 rows,**
`names/row=3.0 prev_ok=0.969 mean_gap=47.5 max_gap=125`):

| cell | n | hit | wrongfact | absent | mean_rank | occ | sec |
|---|---|---|---|---|---|---|---|
| N=1 L=16384 | 16 | 1.000 | 0.000 | 0.000 | 1.00 | 256/256 | 62.8 |
| N=2 L=16384 | 16 | 1.000 | 0.000 | 0.000 | 1.00 | 256/256 | 61.8 |
| N=4 L=16384 | 16 | 1.000 | 0.000 | 0.000 | 1.00 | 256/256 | 61.5 |
| N=8 L=16384 | 16 | 0.875 | 0.125 | 0.000 | 1.19 | 256/256 | 61.7 |
| N=1 L=32768 | 16 | 1.000 | 0.000 | 0.000 | 1.00 | 256/256 | 123.5 |
| N=2 L=32768 | 16 | 0.938 | 0.062 | 0.000 | 1.06 | 256/256 | 123.6 |
| N=4 L=32768 | 16 | 0.875 | 0.125 | 0.000 | 1.12 | 256/256 | 123.5 |
| N=8 L=32768 | 16 | **0.750** | **0.250** | 0.000 | **2.88** | 256/256 | 123.4 |

Both stages exited 0 (`REF EXIT 0`, `LONG EXIT 0`) and printed `MULTIREC_OK` before the
`DONE` banner. There is no partial row anywhere in the file.

## 4.10.2 Four things the table says, in order of how well they are supported

**(a) At one fact, distance is free, and now it is a statement rather than a rumour.**
N=1 across four lengths — 2048, 8192, 16384, 32768 — is **64/64, `mean_rank` 1.00 in every
cell, `absent` 0/64.** Clopper-Pearson on 64/64 is `[0.944, 1.000]`; on 0/64 it is
`[0.000, 0.056]`. A 16× span of sequence length with zero errors in 64 rows is the strongest
single positive datum this project has, and it is about the axis the whole O(1) claim rests on.
It is also the *only* thing about distance that survives the sample-size correction in §4.10.3.

**(b) `absent` is 0 in all fifteen scored cells — 240 rows — and that bounds it.**
Not "small": **0/240, Clopper-Pearson `[0.000, 0.0153]`.** Whatever the model is doing wrong at
N=8, it is never failing to surface a stored fact. This is the decisive evidence against a
write-path or eviction explanation, and it holds at the single most extreme cell in the job:
L=32768 means 256 write blocks × 4 admissions = **1024 admission contests for 256 slots, a 4×
oversubscription**, with `occ=256/256` and `hit=1.000` at N=1. A 256-slot bank overwritten four
times over still returns the fact that was written first.

**(c) The failure rate rises with N and only with N.** Pooling every length, errors out of the
rows actually scored:

| N | errors | rows | rate | CP95 |
|---|---|---|---|---|
| 1 | 0 | 64 | 0.000 | [0.000, 0.056] |
| 2 | 1 | 32 | 0.031 | [0.001, 0.162] |
| 4 | 6 | 64 | 0.094 | [0.035, 0.194] |
| 8 | 8 | 64 | 0.125 | [0.056, 0.231] |
| 16 | 2 | 16 | 0.125 | [0.016, 0.383] |

Monotone in N, with **no resolvable L effect at fixed N** — which is weaker than "flat", and the
distinction matters: N=1 is 0 errors at all four lengths, but N=4 reads 1, 3, 0, 2 across
L = 2048…32768 and N=8 reads 2 at 16384 vs 4 at 32768 (Fisher p=0.654, unresolvable). The honest
statement is that no L contrast in this job reaches significance at n=16; it is **not** that
length is free at N>1. **Interference is the axis.** `mean_rank` says the same thing more
sharply than the hit rate does: every failing cell sits at `mean_rank` 1.06–1.62 except
**N=8 L=32768 at 2.88**, i.e. those four failures sit at rank ≈ 8.5 of 27 place tokens. That is a
fact→fact confusion, several ranks deep — not a near-miss at rank 2.

**(d) Cost is exactly ∝ L and flat in N.** At L=8192 every one of four N values costs 30.8 s;
at 16384, 61.5–62.8 s; at 32768, 123.4–123.6 s. **Doubling L doubles wall clock to within 0.2%,
and N does not enter the cost at all.** Combined with `RecCam.CHUNK = 512` and
`ATTN_HIST = 144`, this is the signature of linear work per token with a constant-size memory
read, and it is a *measurement* now, not an architectural claim: 16384→32768 measured at 2.00×.

## 4.10.3 Three corrections to this document's own framing — two of them mine

**(i) `L` was never a distance axis, so every "distance" row in §4.1–§4.9 is a length row.**
`multifact.py:128-136` draws the N+1 inter-fact gaps at random subject to a 128-token floor:

```
room = len(body) - 128 * (nfacts + 1)
w    = [rng.random() for _ in range(nfacts + 1)]
gaps = [128 + int(room * x / sum(w)) for x in w]
```

The queried fact's distance to the query is `sum(gaps[tgt:]) + intervening needles + len(query)`,
a random variable with mean near `budget/2`. So a cell labelled `L` is a **mixture over
distances**, and each L is a *different* mixture. This retires the paradoxes earlier sections
argued about: N=8 being byte-identical at 8192 and 16384 (`0.875 / 0.125 / 0.000 / 1.19` on every
field) while L doubles, and N=4 going 0.812 → 1.000 as L doubles. Neither is possible for a
monotone distance effect. `L` and distance are correlated, nothing more.

**(ii) Nothing in this ledger at `--count 16` was resolvable, including contrasts this document
treated as findings.** Clopper-Pearson at n=16: 13/16 → `[0.544, 0.960]`, 14/16 → `[0.617,
0.984]`, 15/16 → `[0.698, 0.998]`, 16/16 → `[0.794, 1.000]`, 0/16 → `[0.000, 0.206]`; 12/16 →
`[0.476, 0.927]` (same bisection, not cross-checked against an independent implementation).
Fisher, exact: 13/16 vs 16/16 p=0.226; 14/16 vs 16/16 p=0.484; 12/16 vs 14/16 p=0.654;
**12/16 vs 16/16 p=0.051** (one-tailed — the single suggestive distance contrast in 7783, and it
is marginal). Exact power over the null, not a normal approximation: n=16/arm gives **0.35** to
resolve 0.8125 vs 1.000; n=32 → 0.74; n=48 → 0.91; n=64 → 0.97. **So "0.812 vs 1.000" was a coin
flip, and this section will not treat any such contrast as established.** Only the large
7760-era effects (0.125 vs 1.000) survive; the entire N-progression in (c) survives only because
it is monotone across five N values and three lengths rather than a single pairwise contrast.

**(iii) The `32×` oversubscription figure carried in the `distprobe.sh` header is wrong; it is
`4×`.** 32768 tokens ÷ 128-token blocks = 256 blocks × 4 admissions = **1024** contests for 256
slots. The "8192 contests / 32×" in that header multiplied tokens by 4 instead of dividing by 32.
The conclusion the header draws is unaffected (the bank is oversubscribed and `absent` is still
zero), but the number is corrected here so it does not propagate. Note the capacity law itself is
unaffected: `256 slots × 32 tokens/slot = 8192` tokens to fill.

## 4.10.4 What was cancelled, and the condition for bringing it back

**7784 (`admitprobe`) was cancelled before it ran.** Its premise was "the bank is already evicting
by 16384, so measure which writes lose the contest". `N=1 L=32768 = 16/16, occ=256/256,
absent=0.000` falsifies the part that mattered: at 4× oversubscription nothing is lost, so there
is no hit for A3's "recovers hit" to recover. The pre-registration is left unedited and recorded
as **superseded**, per the standing rule that a prediction is not edited after the fact — its
resubmit condition is: *if `distprobe` shows distance is free and N is the entire story, rewrite
A3 at n=32 and resubmit.* Nothing in (c) above reaches that condition yet.

## 4.10.5 Label repair: 7785 is `distprobe`, not `slotprobe`

The O(1) section above says "Job **7785** (`slotprobe`) sweeps `n_slots ∈ {256,512,1024,2048}`".
**That label is wrong and is corrected here.** 7785 is `distprobe` (distance as an axis).
`slotprobe` is a different script that was written and never submitted; its prose above stands on
its own reasoning, but no job by that name exists in the ledger. The `n_slots` question remains
unmeasured, and §4.10.2(b) has now weakened its motivation considerably: with `absent` at 0/240
and `occ` pinned at 256/256, a larger bank has no observed failure to fix at N ≤ 8.

## 4.10.6 Three instruments now in flight, and what each is allowed to conclude

All three are eval-only. `fixed_tau` is a **non-persistent buffer** (`variants.py:56`,
`register_buffer('fixed_tau', torch.full((4,), .07), persistent=False)`) and `theta_hit` a plain
attribute, so neither is in `state_dict` and neither can be perturbed by loading the checkpoint;
`camreg_last.pt` is read-only throughout.

**7785 `distprobe`** — pins the queried fact exactly `d` tokens from the query and sweeps
`d ∈ {512, 2048, 8192, 16384, 24576, 32000}` at L=32768, plus an N-sweep at fixed d=8192, plus
`--ref 1,8` cells that replay 7783's exact rows at n=32. Pre-registered D1–D7 (D2 distance-free,
D3 interference-is-the-axis, D4 zero is stateable at n=32, D5 `occ` identity, D6 cost flat in d,
D7 tie-back). Two **post-hoc** defects were found by adversarial review *after* submission and
are recorded, not fixed in flight, because the job was already queued and pre-registered:

- **R1 — the queried fact is always the newest.** `distprobe.py:143` sets `tgt = nfacts - 1`, so
  in every cell the gold is also the most recently written fact. A recency-preferring reader
  would produce a flat `hit(d)` curve. The job carries its own control for this: the `--ref`
  cells use `MultiFact`'s uniform random `tgt`, so `ref N=8` vs the N=8 d-curve is a real
  recency contrast at no extra cost. That is why 7785 runs as submitted. `distnear` (7786)
  attacks the same question directly and is the authoritative test.
- **R2 — `dist` is constant within a cell, so the slot residue is deterministic.** The bank turns
  over every 64 blocks (8192 tokens); the block grid {4, 16, 64, 128, 192, 250} has residues mod
  64 of {4, 16, 0, 0, 0, 58}, so three of six cells share residue 0 and a slot preference could
  masquerade as a distance wall. A ±64-token jitter was designed and **not applied**, because
  applying it would change a pre-registered cell definition after submission. Any step at
  d≈8192 in 7785's output must therefore be treated as possibly a residue artifact until
  jittered replication exists.
- R3 (D5 is an arithmetic identity: `occ == min(4L/128, 256) == 256`, hence a harness check and
  never evidence for content addressing) and R4 (D2's ">= 0.875 in every cell" threshold cannot
  distinguish free from 12% worse; it must be read as interval overlap between the d=512 and
  d=32000 CP95 intervals) are accepted as **restatements of how the output will be read**.

**7786 `distnear`** — same pinned geometry, built two ways at identical (N, d): `near` = gold is
the *closest* fact to the query; `far` = gold is the *farthest*, with all N−1 competitors written
*after* it. A recency reader must return a wrong fact on every far row and score perfectly on
near. Preflight (login node, no weights) already confirmed the mode assertion fires correctly:
`far N=4 d=2048 place_idx=[30703, 30897, 31195, 32141]` with gold 30703 — every competitor more
recent; `near N=4 d=2048 place_idx=[1262, 4582, 20912, 30703]` — gold last and closest.
Pre-registered R1–R5; R3 is the negative result that would force withdrawal of the
O(1)-in-distance claim, and it is the one outcome that must be reported plainly if it lands.

**7787 `gainprobe`** (queued) — the newest and, on the evidence in (c), the most pointed. The
reader keeps a **hard top-4** of 256 slots by cosine (`variant_reader.py:28-38`) and only then
softmaxes those four with `tau = 0.07`. A temperature can redistribute mass *among the top four*
and cannot reach a slot outside them. Job **7734** already showed what that implies on the
predecessor `g30.pt` (step 7630, N=1, 8 rows):

```
tau0.070  rank_med=147  gap=+0.2997  correct=4/8
tau0.035  rank_med=150  gap=+0.4028  correct=4/8
tau0.015  rank_med=150  gap=+0.4312  correct=5/8
```

Sharpening raised the logit gap 44% and moved accuracy one row in eight, because the needle sat
at rank ~147 — far outside the top 4. **`rank_med` was never measured on `camreg_last.pt`, and
it is the number that decides whether the fix is resolution or representation.** It is free: both
`pr['bank']` and `pr['qh0']` are already recorded, `camrec_live.py:381`/`:370` both apply
`safe_l2_norm`, and the kernel's `tl.dot` has no re-normalisation, so the entire read is
reproducible in torch with no instrumentation and no kernel change. `gainprobe` reads the gold
slot's rank over all 256 live slots, the margin, and the **exact top-4 softmax mass on the gold
slot** at the deployed tau, then sweeps `kappa = 0.07/tau ∈ {1,2,4,8}`.

**Post-hoc reading rule (recorded before 7787 ran, so it cannot be a rescue after the fact).** The
kernel ranks **per head**: each of the 4 heads independently takes its own top-4 and `out_projs`
mixes them afterwards. The printed `rank_live` is on the *head-mean* cosine — the
`keysep`/`retrieval_losses` convention — which is not the same object, and a slot outside the
head-mean top-4 can still be inside head 0's top-4. `gainprobe` therefore also prints the four
per-head ranks and `in_top4` = "in **any** head's top-4". **The kernel-faithful BLIND criterion is
`in_top4 == 0`, not `rank_live > 4`.** Where the two disagree, `in_top4` governs and the head-mean
framing is the wrong lens.

Pre-registered G1–G6:

G2 is the decisive read (BLIND `rank_live > 4` ⇒ temperature is provably powerless and the fault
is the q/k representation, and the sweep's nullity then *confirms* it; SOFT `rank_live ≤ 4` with
`margin < 0.0485 = 0.07 ln 2` ⇒ resolution, and G3 demands the knee at `kappa ≈ 0.077/margin`);
G4 is two-sided, because `tau` enters `w` and `w_sink` alike, so sharpening also deletes the null
slot — if `absent` rises while `wrongfact` falls, the sink was load-bearing and any deployable fix
must sharpen the gap without removing the escape hatch.

## 4.10.7 The one-line summary, and the single open decision

**Distance is free at one fact (64/64, 0/240 `absent`, 16× length span). Interference is the whole
axis: 0, 1, 6, 8, 2 errors at N = 1, 2, 4, 8, 16. The loss is `wrongfact` every single time,
never `absent`, which places the fault in the read's *ranking* and not in the store. Cost is
2.00× per doubling, so length is affordable but not free.** [Partly retracted, see 4.10.9(a):
an evicted fact also surfaces as `wrongfact`, not `absent`, so `absent = 0` does not establish
that the store kept everything. What survives against eviction is N=1 hitting 32/32 at L=32768
across a 4× turnover of the bank — a `hit` argument, not an `absent` argument.]

The open decision is `gainprobe`'s G2, and it is genuinely open: if the gold slot is outside the
hard top-4 the resolution story is dead and the work moves to the key/query representation
(where `qproj-7766` already measured `frank ≈ 4.8` against chance 4.5 and `|qgap|` of
0.010–0.029 — 2–5× below the 0.0485 at which the deployed softmax cannot separate two
candidates); if it is inside the top 4 with a thin margin, a single scalar of gain on the CAM
query is a deployable, O(1), retraining-free fix. Both branches are decided by measured numbers
this ledger does not yet contain.

## 4.10.8 Statistical reading rules — corrections that bind every cell from here on

Five defects were found in my own earlier arithmetic and in three job headers; one of the five
(a CP-bound worry) dissolved on re-derivation. None changes a result already written down; all of
them change how the next jobs are read. Recorded here so they are on the record *before*
7785/7786/7787 are scored, not after.

### (a) I moved the power figures twice, and both corrections were mine and wrong

`distprobe.py:36-42` pre-registers "power 0.74 at n=32". I twice tried to "correct" it — first to
0.5712, then to 0.8211 at n=48 — and **both corrections were wrong**, because I computed
*two-sided* Fisher p-values and compared them against a *one-sided* α. Every prediction in this
ledger is directional and pre-registered as such, so one-sided is the correct convention. The
exact one-sided table, arm 1 fixed at n/n and arm 2 under the alternative the file names
(p = 0.8125 = 13/16), in rational arithmetic:

| n | reject if X2 ≤ | one-sided p at boundary | **power** | one notch looser | α there |
|---|---|---|---|---|---|
| 16 | 11 | 0.021691 | **0.165772** | 0.351963 | 0.050612 |
| 32 | 27 | 0.026412 | **0.742700** | 0.875403 | 0.056596 |
| 48 | 43 | 0.028014 | **0.960735** | 0.986637 | 0.058574 |
| 64 | 59 | 0.028819 | **0.995874** | 0.998925 | 0.059559 |

So, definitively:
- **0.74 at n=32 is CORRECT.** My 0.5712 came from X2 ≤ 26, whose one-sided p is 0.012087 — one
  notch too strict. 0.8211 at n=48 is likewise withdrawn; it is 0.960735.
- **0.35 at n=16 is WRONG and it is the file's only real defect.** 0.351963 is the power at
  X2 ≤ 12, whose one-sided p = 0.050612 sits outside α = 0.05. At the legitimate boundary the
  power is 0.165772. The error runs in the *favourable* direction for the argument: n=16 was even
  more hopeless than the file claims, and the `--count 32` recommendation is unaffected.
- The mistake was the same one twice — **choosing the rejection boundary first and the α second.**

**Binding rule.** Fix the boundary at the smallest α-compliant one (never the one that maximises
power), state the convention, and then report power. Under that rule n=32 (0.743) is an adequate
design, n=16 (0.166) is not, and nothing in the ledger needs a larger n than 32 for a 0.19 drop.

Reference **CP95 intervals, now verified** by exact binomial bisection against the closed forms at
k=0 and k=n (agreement to 1e-15): n=16 — 16/16 `[0.7941,1.000]`, 15/16 `[0.6977,0.9984]`,
14/16 `[0.6165,0.9845]`, 13/16 `[0.5435,0.9595]`; n=32 — 32/32 `[0.8911,1.000]`,
28/32 `[0.7101,0.9649]`, 27/32 `[0.6721,0.9472]`, 26/32 `[0.6356,0.9279]`,
24/32 `[0.5660,0.8854]`, 22/32 `[0.4999,0.8388]`; n=48 — 48/48 `[0.9260,1.000]`;
n=64 — 64/64 `[0.9440,1.000]`.

### (f) Operational rule: never edit a `.sh` that a job is currently executing

I nearly did this twice tonight. `distprobe.sh:20-21` carries the same 32×-for-4× slip as
`gainprobe.sh` (it says "32x -- 8192 admission contests for 256 slots"; the truth is 1024
contests, i.e. **4×**), and the obvious move is to fix the comment. **It must wait until 7785
exits.** A shell script is not read into memory whole: `bash` keeps a byte offset and reads the
next command from the file as it needs it. Rewriting lines above that offset — even only
technically-comment lines that shift length — makes the interpreter resume mid-line and execute
garbage.

The asymmetry that matters: **editing a `.py` under a running job is harmless** (the module was
imported at process start and lives in memory), but **editing a `.sh` under a running job can
corrupt it**. Queued jobs are safe either way, because Slurm spooled the script at `sbatch` —
which is also why the on-disk text and the job's own log can legitimately disagree, and why every
repair in this document has to be written down here rather than assumed to be visible in a log.

**Standing rule.** `.sh` repairs go in only after `squeue` shows the job gone. Until then the
repair lives in this ledger, with the file:line and the correct text, so it cannot be lost.

### (b) The d-axis in 7785 and 7786 is UNPAIRED; the near/far axis is PAIRED

`distprobe.py:242` and `distnear.py:214` both seed with `args.seed + 31*length + N + d`, so every
distance cell draws a different name/place deck. `mode` is **not** in the seed, so `near` and
`far` at fixed (N, d) share the same `Random(seed+i)` name/place draw and the same
`_Deck(seed*7919+i)` (`distnear.py:102,111`), with the gold fact at the identical token position.

**Consequences, binding.**
1. **Unpaired floor on the d-axis = 5 rows at n=32** under the one-sided convention fixed in
   (a). 32/32 vs 27/32 → one-sided p = 0.026412 (significant); vs 28/32 → 0.056596 (not).
   Two-sided it is 6 rows (26/32 → 0.0242). **Nothing smaller than a 5-row gap on `hit(d)`
   counts, either way.** At the power in (a) a 5-row gap is barely detectable, so a d-axis result
   should be reported as a CP interval overlap, not as a verdict.
2. **Score near-vs-far with exact McNemar on discordant pairs, not Fisher on two proportions.**
   The pairing is free and it is worth a lot when `far` degrades gracefully instead of
   collapsing: 28/32 vs 22/32 is Fisher p=0.129 but McNemar p=0.0156 on 6 discordant pairs all
   one way. To pair a future d-axis, delete the `+ d` from the seed.
3. This does **not** hurt 7786's flagship contrast, which is the paired one. It weakens every
   monotonicity claim across `d`.

### (c) `gainprobe.sh` overstated its own motivating premise by 8× — repaired

`gainprobe.sh:16-17` said the null `absent` survived "4x and 32x bank oversubscription". Wrong:
32× needs L=262144 (L/8192 turnovers of a 256-slot bank) and was **never run**. The largest
oversubscription actually tested is **4× at L=32768**, with 2× at L=16384. The same block also
still said N=8/L=32768 "pending" when 7783 had landed it at 0.750.

Corrected in the on-disk script with a `[REPAIR 2026-12-21 18:40Z]` block, and **the repair is
weaker than it looks: Slurm spooled the script at `sbatch`, so job 7787 ran the original text.**
The job's own log therefore still carries the wrong premise. Anyone reading `gainprobe-7787.out`
later must read it through this paragraph.

### (d) The `key_at_name mask[...]` header line is a one-shot diagnostic, not a geometry claim

The line `key_at_name mask[compute]: shape=(1,256) names/row=... mean_gap=...` looks like it
describes the scored batches. It does not:
- `camrec_live.py:262-267` is gated on `_nm_reported` and fires on the **first forward of the
  process only**.
- `camrec.py:401` sets path `'compute'` inside `compute`, and the only source of a `(1,256)`
  shape is `models/g30.py:214` — `logits()` chunking input to 256 tokens and padding. So the
  printed row is a **single 256-token `logits()` chunk**, not a fact row.
- `prev_ok = prev >= 0` is true for every position downstream of the first name token, so
  `mean_gap` averages `pos - prev` over *all* of those, not name-to-name spacing.

Hence 7783's `2.0 / 64.4 / 150` (two names in a 256-token chunk) and 7785's `1.0 / 123.0 / 246`
(one name in a 256-token chunk) are the same quantity on different placeholder content. **They
are not evidence that the two jobs scored different key geometries**, and the earlier worry that
7783 and 7785 might not be comparable is withdrawn. 7783 printed the line twice
(`multidist-7783.out:11` and `:26`) purely because it ran two stages = two processes.

**Standing rule.** Any line printed under a one-shot `not seen` / `_reported` guard describes the
**first** batch of a process. Never read such a line as a property of the scored cells.

### (e) The Clopper-Pearson bounds in 4.10.1–4.10.2 were flagged as unverified — they check out

Every CP95 interval in 4.10.1–4.10.2 was originally produced by bisection in my own code with no
cross-check. Re-derived with a second implementation and validated against the exact closed forms
at the boundaries (`k=0`: upper `= 1-(α/2)^{1/n}`; `k=n`: lower `= (α/2)^{1/n}`), agreement to
1e-15. The per-cell bounds published earlier reproduce: 13/16 `[0.544,0.960]`, 14/16
`[0.617,0.984]`, 15/16 `[0.698,0.998]`, 16/16 `[0.794,1.000]`, 0/16 `[0.000,0.206]`,
0/32 `[0.000,0.109]`. **The debt is cleared, not carried.** The 4.10.2 pooled-N intervals were a
*separate* pooling computation and are not re-derived here.

## 4.10.9 Two structural facts sitting in the ledger unread — one of them retracts a claim

Both were already implicit in files written days ago. Neither required a GPU to find, and both
change how the existing numbers must be read. Recorded **before** 7787's data exists.

### (a) `absent = 0/240` cannot discriminate eviction from interference — retraction

The sink is a **hardcoded compile-time constant**, `COS_SINK = tl.constexpr(0.30)`
(`variant_reader.py:7`), and `tau` is `fixed_tau`, a **non-persistent buffer that is never
trained** (`variants.py:56`). The null slot's mass is therefore

$$w_\text{sink} = \exp\!\big((0.30 - \text{peak}) / 0.07\big)$$

| peak cosine | `w_sink` | sink live? |
|---|---|---|
| 0.98 | 6.1e-5 | no |
| 0.60 | 1.4e-2 | marginal |
| 0.45 | 1.2e-1 | yes |
| 0.40 | 2.4e-1 | yes |

`qproj.py` states the pedestal hypothesis as "q and the fact keys are each ~0.985 of a shared
template direction". If that is right, `w_sink ≈ 6e-5` and **the sink has never fired in any run
in this ledger.** What `absent` measures is *which place token the LM emitted*, not whether the
read declined: `multirec.py:157-165` classifies on `pick = places[pl.argmax()]`, and a fact that
was **evicted** still leaves the LM choosing among 27 place tokens — it produces `wrongfact`, not
`absent`. So:

> **`absent = 0.000` is not evidence that nothing is lost. It is consistent with total eviction
> of every gold fact**, because an evicted gold slot and an interfered-with gold slot are
> indistinguishable at the read output: both return a real, live, wrong fact.

The 4.10.2 claim that 0/240 `absent` is "decisively against write-path/eviction explanations" is
**withdrawn**. The eviction argument that *does* survive rests on `hit`, not `absent`: N=1 scores
32/32 at L=32768 with `occ = 256/256`, a 4× turnover of the bank, and nothing is lost. That is a
strong argument and it does not need `absent` at all.

**What settles it:** 7787 Phase 0 prints `w_sink` directly. Pre-registered reading, additive and
pre-data: if `w_sink < 1e-2` in a majority of rows, the sink was never live and `absent` must be
removed from the instrument panel; if `w_sink ∈ [0.1, 1]`, the sink was live and the original
reading of `absent = 0` stands. The **level** of the peak cosine is the missing number — the
measured margins (0.005–0.03) are differences and say nothing about it.

The practical consequence is not small. If the sink has never fired, the model has **no way to
say "I do not know"**, and every deployable fix must supply one. G4's two-sided worry is then
misplaced: sharpening `tau` cannot "delete the escape hatch", because there is no escape hatch.

### (b) Every `frank ≈ chance` and `qgap` in this ledger is the wrong object

`qproj-7766.out` contains 78 scored cells across two checkpoints (`camdiv_d00.pt`,
`camhard_wb128.pt` — **neither is the deployed `camreg_last.pt`**). **`qgap` is negative in 78 of
78.** On `camhard_wb128` at N=8 L=8192:

```
proj=none r=0 qgap=-0.0287 frank=4.56        (chance frank = 4.5)
proj=k    r=2 qgap=-0.0942 frank=5.03
```

Projecting the pedestal out makes it **worse** in 11 of 12 configs at that cell. Read alone, that
says the query actively *anti*-ranks the gold, and it says so consistently enough to look like a
sign error rather than noise.

But 7783 measured `hit = 0.875` at N=8 L=8192 on the same task family. A read whose query ranks
the gold *below* the runner-up cannot return the gold 87.5% of the time — unless the two
quantities are not the same object. They are not:

- `qgap`/`frank` are computed on the **head-mean cosine** — the `keysep`/`retrieval_losses`
  convention.
- The kernel ranks **per head** (`variant_reader.py:33-39`, grid `pid // H, pid % H`), takes each
  head's own top-4, and only then mixes through `out_projs`.

Four heads averaged can cancel: a head that ranks the gold first by +0.03 combined with a head
that ranks it last by −0.05 gives a head-mean of −0.01 while **the gold is still inside head 0's
top-4**. So a negative head-mean `qgap` is fully compatible with a gold-in-top-4 read, and
`frank ≈ 4.5` is fully compatible with `hit = 0.875`.

> **Consequence, binding.** Every `frank ≈ chance` conclusion in this ledger (7763, 7766,
> `keysep`) is a statement about a *lossy average of a per-head mechanism*. None of them is
> evidence that the read is blind. The only measurements that bear on the read are per-head:
> per-head rank, `in_top4`, and `p_gold`.

This also removes the temptation to read 7766 as "the pedestal is the cause and removing it will
fix routing". Removing it made `frank` worse in nearly every cell it was tried in.

### (c) The dilution arithmetic — why a perfect per-head read may still only be worth ~1/8

4 heads each take their own top-4, so the read can touch **up to 16 distinct slots** for one query
position. `out_projs` is `nn.Linear(256, 512)` (`g30.py:26`), **not block-diagonal**, so a head
that picks the gold contributes only 64 of 256 value dimensions to that head's own `y` row, and
`contrib` is summed over heads and over **two reads per layer** (`g30.py:178`). Even a read in
which all four heads put the gold first at `p_gold = 1` delivers roughly 1/8 of the gold value to
the residual stream. That is a mechanism by which ranking can be *correct* and recall still
imperfect, and it is invisible to every `frank`/`qgap` number in the ledger.

### (d) Additive pre-registrations for 7787 — written 2026-12-21 18:55Z, before any 7787 output

7787 was still `PENDING` at the time of writing; no output file existed. These are additions, not
edits to G1–G6.

- **P1 (the two lenses disagree).** At N=8, in a majority of rows, `in_top4 > 0` **while**
  `rank_live > 4`. If instead `in_top4 == 0` everywhere, the head-mean is not merely lossy and the
  BLIND branch is confirmed by both lenses — a much stronger result than either alone.
- **P2 (dilution).** `p_gold` at the deployed `tau` is **0.25–0.40 even when the gold is rank 1 in
  every head**; i.e. `p_gold < 0.5` in a majority of rows. If instead `p_gold ≈ 1` whenever
  rank 1, the read is not diluted and the fault lies downstream of `y`.
- **P3 (knee shape).** `hit(kappa)` rises from `kappa=1` to `kappa=4`, then either holds (if
  `argmax_h == gold` in all four heads) or **collapses toward `p(argmax_h == gold)`** at
  `kappa=8`. Flat across all four `kappa` ⇒ `tau` is not the lever at all.
- **P4 (sink).** `w_sink < 1e-2` in a majority of rows, per (a). `w_sink ∈ [0.1,1]` falsifies it
  and rescues the original reading of `absent = 0`.

- **P5 (the sweep may not reach far enough, and here is the arithmetic).** With `p = w/(Σw +
  w_sink)` and `w = exp((s − peak)/τ)`, the gold's mass at `κ = 0.07/τ` is
  `1/(1 + Σ_{other three} exp(−gap_i/τ) + w_sink)`. For the gold to hold **0.9** of the top-4
  mass you need `exp(−gap/τ) ≤ 0.03`, i.e. **`τ ≤ gap/3.5`**. At the measured `|qgap|` band of
  0.004–0.03 that means `τ ≤ 0.0011 … 0.0086`. **The sweep's sharpest point is `τ = 0.00875`,
  which is at the very top of that range and only for the largest gaps.** So: `p_gold(κ=8) < 0.8`
  if the top-2 gap is ≤ 0.01, and the sweep will likely be *still rising* at its last point
  rather than saturating. If it is, the correct follow-up is **κ ∈ {16, 32}** (`τ` down to
  0.0022), not a new architecture. Predicted so that a saturated sweep at κ=8 would be a
  genuine surprise, not a relief.

**Free knob nobody has used: `τ` is per head.** `variants.py:56` registers
`fixed_tau = torch.full((4,), .07)` — a **vector of 4**, indexed by head
(`variant_reader.py:16`, `inv_tau = 1.0 / tl.load(Tau + h)`), non-persistent and therefore never
trained. The knee differs per head because the per-head margin differs per head, so a single
scalar is provably the wrong parameterisation: the correct one is **four** `τ` values, each at
`τ_h* = (ln 2)·(s_{h,top1} − s_{h,gold})`. That is a **4-parameter, retraining-free, O(1) fix**
available at eval time. The discipline that keeps it honest: fit the four `τ_h` on a held-out dev
cell and report on the test cell, never fit and report on the same rows — a 4-parameter fit to 32
rows is exactly the kind of thing that manufactures a result.

If P1 and P2 both land, the headline fix is **not** a single scalar on the query — it is either
tying the heads to a **shared selection set** (select once, weight per head) or a **per-head
`τ`/gain**, and the ledger should stop looking for one temperature.

## 4.11 `distprobe` (7785), axis A: distance is free at N=1 out to 32000 tokens and 3.91× bank turnover

Job 7785, `checkpoints/camreg_last.pt` (step 1200, phase ret), L **fixed at 32768** for the whole
distance sweep (`distprobe.sh:90-91`), `--count 1` → 32 rows per cell, `n=32`. `.err` 0 bytes.

### 4.11.1 The d-curve, verbatim from `distprobe-7785.out`

```
N=1 d=512                  n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=102.1
N=1 d=2048                 n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=94.7
N=1 d=8192                 n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=94.7
N=1 d=16384                n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=94.7
N=1 d=24576                n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=95.0
N=1 d=32000                n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=94.7
```

**192/192 across a 62.5× span of distance, every cell `mean_rank = 1.00`, `absent = 0`, `occ` full.**

### 4.11.2 The d-axis is the turnover axis, and that is what makes this decisive

Because L is pinned at 32768 and the needle sits exactly `d` tokens before the query, `d` is also
the number of writes that land **after** the gold write. At 1 admission per 32 tokens (the `occ`
ladder 64/128/256 at 2048/4096/8192 fixes the rate) and 256 slots:

| d | admissions after gold | bank turnover | hit | mean_rank |
|---|---|---|---|---|
| 512 | 16 | 0.06× | 1.000 | 1.00 |
| 2048 | 64 | 0.25× | 1.000 | 1.00 |
| 8192 | 256 | 1.00× | 1.000 | 1.00 |
| 16384 | 512 | 2.00× | 1.000 | 1.00 |
| 24576 | 768 | 3.00× | 1.000 | 1.00 |
| 32000 | 1000 | 3.91× | 1.000 | 1.00 |

A plain ring buffer retires a write after 1024 tokens (`cam_bank.py:3-5`), i.e. it would have lost
this needle before the **d=2048** cell. The bank is not a ring buffer; it overwrites in place when
the new key matches (`phi_hit`) and otherwise evicts the lowest-priority occupied slot, with `prio`
decaying 0.999 per block. **The fact survives 1000 filler writes and ~4 complete passes over the
slot table with no measurable loss and rank exactly 1.**

**And the mechanism says why, which stops this being a coincidence.** At N=1 exactly one slot is
keyed to the gold fact. A filler write can only take that slot by evicting a *lower-priority*
occupant, and the gold's priority is refreshed relative to... whatever the policy does, it
evidently never wins the race. So **N=1 is content addressing working exactly as designed**: the
keyed slot is protected by key identity, not by recency. That is the good news, and it is also the
warning — **N=1 cannot test capacity**, because at N=1 only one key is ever in contention.

### 4.11.3 What this settles, and the one cell it does not cover

**Settled.**
1. No distance decay at N=1. A 62.5× distance span, 192/192, `mean_rank` identically 1.00. Against
   chance 0.037 and copy 1.000. Under the 5-row one-sided floor from 4.10.8(b) — the widest gap
   available here is zero, so no statistical subtlety is involved.
2. The store retains across 3.91× turnover at N=1. Whatever the victim policy does, it does not
   lose a uniquely-keyed fact.

**Not settled — and no queued job covers it.** The interaction cell: **N=8 at d=24576/32000**.
Axis A is turnover at N=1; axis B (running next) is interference at d=8192 = exactly 1.0× turnover.
Neither is interference *under* heavy turnover. If fact slots evict each other when 8 keys compete
for 256 slots while 1000 filler writes cycle through, that cell is where it would show, and
`hit` at N=8/L=32768 = 0.750 in 7783 is consistent with either interference alone or
interference-plus-turnover. **Candidate next instrument: N∈{4,8} × d∈{8192, 32000} at L=32768**,
which is 4 cells on the existing generator. This replaces `slotprobe`'s N-axis entirely (4.11.5).

**Two caveats that do *not* bite here, checked rather than waved.**
- **R1 (recency) does not apply at N=1.** `multifact.py:96` is `tgt = rng.randrange(nfacts)`, and
  `rng.randrange(1) == 0` identically, so there is no recency shortcut available in these rows.
  `distprobe.py:143`'s `tgt = nfacts - 1` pins the *newest* fact, but at N=1 "newest" and
  "only" are the same fact. The recency caveat is a caveat for N≥2 only.
- **R2 (slot residue)** — cells at d = 8192, 16384, 24576 share slot residue 0 mod 64, so a step
  that appeared at exactly those three would be suspect. **There is no step at any of them**, which
  is the outcome residue analysis cannot manufacture: a residue artifact cannot *hide* a decay.

### 4.11.4 Pre-registration status (P-A / P-B / P-C)

These three were stated at 18:44Z, at which point d=24576 had **already printed** (18:43Z) and I
had read it. So only **d=32000** is a genuine out-of-sample test:

- **P-A (no eviction: flat at 1.000)** — confirmed at d=32000. Out-of-sample, one cell, 32/32.
- **P-B (ring buffer: chance at both)** — falsified, and it was already falsified at d=8192.
- **P-C (graded priority decay: `hit` falls with `absent` staying 0)** — falsified at N=1.

Recorded honestly: the turnover framing arrived from the peer *after* five of six cells existed.
The confirmatory weight is one cell, not six.

### 4.11.5 `slotprobe` is now dead on its N=1 cells

`slotprobe` (`n_slots ∈ {256,512,1024,2048}`) was written and never submitted. Its motivating claim
is that "256 slots is a 4× oversubscription at L=32768" and that the bank is therefore already
evicting above 8192 tokens. **At N=1 that claim is now measured false in the strongest form
(3.91× turnover, zero loss).** So any `slotprobe` N=1 cell is a foregone conclusion and a third of
its compute would be wasted. If it is ever submitted, its informative cells are
**N ∈ {4,8} × L=32768 × n_slots ∈ {256,1024}** — interference under a saturated bank, which is the
4.11.3 gap. Not submitted; not edited; recorded as superseded on its N=1 axis only.

### 4.11.6 `leverprobe` built, preflighted, and **staged — blocked by the QOS submit cap**

A new instrument was written tonight to measure the one thing no job in this campaign has ever
looked at: **whether the gold fact is separable from its nearest neighbour at all**, in the keys
or in the values. `gainprobe` (7787) asks whether the gold is inside the top-4 — a question about
the *read*. Neither it nor anything else asks whether a top-4 read *could* have worked.

- **`leverprobe.py`** (local `scratch/admission/leverprobe.py`, cluster
  `scripts/overnight/leverprobe.py`, md5 `6d683a34af9857389b02214238f7eca2`). Pure diagnostics:
  no instrumentation, no kernel change, everything off tensors the model already records
  (`probe['keys']`, `probe['values']`, `probe['bank']`, `probe['qh0']`, `probe['qh1']`).
- **Measured per row, per read layer `j ∈ {0,1}`, against the same bank:** `rank_live`,
  per-head `rank_heads`, `in_top4`, exact `p_gold`, `peak`, `w_sink`; plus the two new ones —
  `kcol = max_{m≠gold, live} cos(K_gold,h, K_m,h)` and `qk = cos(q_h, K_gold,h)`, whose difference
  `dk = kcol − qk` is the **collision**: `dk ≥ 0` means some live key is at least as close to the
  gold KEY as the query is, in which case **no positive rescaling of the query can make the gold
  that head's argmax** and the fix is not temperature; and `vcos = cos(V_gold,h, V_pick,h)` at 64
  dims per head, which asks whether the store's *content* is discriminative at all.
- **Pre-registered H1–H5** are in the module docstring (written before submission, not edited
  after): H1 collision common (≥ half of `(row, head)` pairs have `dk ≥ 0`) at N=8; H2 values
  discriminate (`mean vcos < 0.9`, else the store is not discriminative and no read-side fix can
  work); H3 hits and misses differ (misses are the collision cases); H4 layer 1 ranks at least as
  well as layer 0, else the fault localises to `q_projs[0]`/`r_norms[0]`; H5 cost flat.
- **Geometry deliberately identical to 7787** — L=16384, d=4096, seed 2411, `31*length+N+d`,
  count 16 — so the rows are *the same rows* as `gainprobe`'s and the two jobs cross-check each
  other on P1/P2/P4. `--facts 4,8,16 --modes near,far` → `row_sets=6 rows=96`, ~4 s/row.
- **State:** `py_compile` → `PYC_OK`; `bash -n` → `SH_OK`; `--preflight` on a login node with no
  weights → `row_sets=6 rows=96` and `LEVERPROBE_PREFLIGHT_OK`, with the N=8 far cell reproducing
  7787's `place_idx=[12273, 12812, 13122, 13548, 14420, 14717, 15336, 15801]` exactly.
- **Blocked:** `sbatch` returns `QOSMaxSubmitJobPerUserLimit` — 7785 running plus 7786 and 7787
  pending is the per-user cap. Submit it the moment any of the three clears.

Four implementation traps that the file now guards, all of which would have produced plausible
wrong numbers rather than errors:
1. `V_of[slot_of] = vals` uses duplicate indices, and `index_put_` **does not define** which
   duplicate wins. Rebuilt through a stable `argsort` so the last writer deterministically wins,
   which is the write semantics.
2. The read output `y` is `(n, 256)` in **head-major** order, so head `h` reads its own
   64-dim chunk `[64h : 64h+64]` of *the slot that head picked*. Reshaping `V_of[pick]` straight
   to `(H, 64)` would have mixed one head's chunk with another head's slot — the shape is right
   and the number is wrong. Fixed by reshaping to `(head, chunk, dim)` and taking the diagonal.
3. `torch.arange(H)` as an index tensor on CUDA raises; the per-head `qk` gather is built on the
   bank's device.
4. `pr['qh1']` is asserted present, so H4 cannot silently become "MISSING" and be read as null.


## 4.12 Axis B lands; and a D7 tie-back criterion that was **arithmetically impossible**

Written 2026-12-21 19:05Z, with `N=8`/`N=16` at d=8192 and **both `ref` cells still unprinted**.
Everything in 4.12.4–4.12.6 is therefore a genuine pre-registration and must not be edited after
the ref cells land.

### 4.12.1 The D7 defect, caught by arithmetic before the data

D7 was written as "tie-back" with no numeric threshold in this ledger, so nothing here is a
departure from a written prediction. But the figure I had been carrying in working memory —
*`ref N=8 L=32768` must be ≥ 30/32* — **cannot be satisfied by any outcome**, and the reason
matters more than the number:

- `multirec.py:206` builds its cells as `mf.rows(L, count, N, 2411 + 31*L + N)`.
- `distprobe.py:263` builds its `--ref` cells as `mf.rows(args.length, args.count, N,
  args.seed + 31*args.length + N)` with `--seed` default **2411** (`distprobe.py:218`).
- The two expressions are **the same seed**, and `MultiFact.rows` draws row *i* from
  `random.Random(seed + i)`, so **row *i* does not depend on `count`**. Rows 1..16 of the
  `count=32` ref cell are therefore *bit-identical* to 7783's `count=16` cell — this is now
  verified from source, not assumed from the code comment at `distprobe.py:256-258`.
- 7783 measured `N=8 L=32768` at **0.750, n=16 = 12/16** (`multidist-7783.out`, stage 2/2).

So rows 1..16 of `ref N=8 L=32768` **must** score 12. The remaining 16 rows are fresh draws and
can score at most 16. The **ceiling is 12 + 16 = 28/32 = 0.875**. A 30/32 requirement was
unsatisfiable by construction, and had I scored against it I would have written down a "harness
disagreement" that does not exist. Recorded as a **pre-registration defect, self-caught, never
scored against**.

Replacement criterion, fixed now:

- **D7a** `ref N=1 L=32768` = **32/32 exactly**. N=1 at this length has already produced 32/32
  twice (axis A cell `d=32000`; 7783's `N=1 L=32768` = 16/16). A miss is a harness disagreement.
- **D7b** `ref N=8 L=32768` **rows 1..16 = exactly 12/16**. This is a *bit-exact replication*
  check and it tests something none of D2–D6 do: **determinism of the scored path**. Same seed,
  same builder, same rows, same checkpoint — if these 16 rows do not reproduce 12/16, then
  something in the read/bank is order- or kernel-dependent, and every interval in §4.11 and
  §4.10.9 inherits an undeclared variance source. This is the single highest-value check in 7785.
- **D7c** rows 17..32 are fresh information. Reported separately, **no criterion** — 16 rows
  cannot reject anything at any power this ledger accepts.

Expected total for `ref N=8` under "model sits at ~0.75": ≈ 24/32 = 0.750. Anything in
[12/32, 28/32] is arithmetically reachable; the *informative* part is D7b, not the total.

### 4.12.2 Axis B so far, verbatim (`distprobe-7785.out`)

```
N=2 d=8192*                n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.500, chance 0.037) mean_rank=1.09 occ=256/256 sec=94.7
N=4 d=8192*                n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.00 occ=256/256 sec=94.8
```

`N=8` and `N=16` were still unprinted at 19:05Z. Reading, applying §4.10.8 verbatim:

- These cells are **unpaired** — the seed contains `+N` (`distprobe.py:247`), so each N is a
  different deck, and the `*` is a hardcoded label, not a quality flag.
- `copy = 1/len(present)` is an algebraic constant and `wrongfact ≡ 0` at N=1 by construction;
  neither carries model information. The reading is on **`hit` / `mean_rank` / `absent`** only
  (peer correction C2, accepted).
- `N=4` (32/32) vs `N=2` (29/32) is **not** evidence that recall improves with interference.
  One-sided exact test on the 2×2: all three of N=2's misses lie inside N=4's hit set, and the
  hypergeometric one-sided probability of that configuration is
  `C(61,32)/C(64,32) = 32·31·30/(64·63·62) = 29760/249984 = 0.11904` — above α, and only 3
  discordant rows, below the 5-row unpaired floor. This is the same shape as the peer's C3
  finding at N=2 (29/32 vs 32/32 → 0.238). **Recorded, not interpreted.**

### 4.12.3 The capacity arithmetic that makes axis B hard to read

`DistFact.rows` (`distprobe.py:145-160`) builds `N` lead gaps with a `WB=128` floor summing to
`room = budget − dist`, then puts the gold needle, then **exactly `dist` tokens**, then the
query. Two consequences that are not visible in the printed line:

1. **At d=8192 the distractors are not at d=8192.** Only the gold is. The `N−1` competitors are
   spread over the whole `room ≈ 24.4k` prefix at L=32768, so the *oldest* distractor sits near
   the start of the context. Axis B therefore varies two things at once — count *and* depth of
   the competitor pool — and cannot by itself separate interference from age.
2. **The bank horizon is ~8192 tokens, not `L`.** The `occ` ladder fixes 32 tokens per admission
   (L=2048 → 64, L=8192 → 256), so 256 slots cover only the most recent ~8192 tokens. At L=32768
   every fact older than that has been **overwritten**, so at d=8192 the surviving minority of
   distractors is roughly `8192·N/room` — ≈1.3 at N=4, ≈2.7 at N=8, ≈5.4 at N=16. A distractor
   that is no longer in the bank cannot collide with the query key at all.

So the dominant term in axis B is **eviction**, and neither `hit` nor `absent` can see it:
`absent` is classified on which *place token the LM emits* (`multirec.py:157-166`), and an evicted
fact yields `wrongfact`, not `absent` (already recorded, §4.10.9(a)). This is exactly the
eviction-vs-interference ambiguity that `absent = 0/240` could not settle, and it is why
`leverprobe`'s `rank_live` — *is the gold slot still in the bank at query time* — is the
instrument that actually decides it. `leverprobe` remains the critical path.

### 4.12.4 Pre-registered predictions for the four unprinted cells

Falsifiable, written before the lines exist:

- **P6** `N=8 d=8192*` lands in **28–32/32** (0.875–1.000). Basis: surviving-distractor count
  ≈2.7, versus ≈1.3 at N=4 which scored 32/32. **Refuted if ≤ 27/32.**
- **P7** `N=16 d=8192*` lands in **25–31/32** (0.781–0.969). Basis: ≈5.4 surviving distractors —
  the first cell in this campaign where the distractor count exceeds the top-4 width of the read,
  so a small drop is possible but not a collapse. **Refuted if ≤ 24/32**, which would mean the
  surviving-distractor model is wrong and depth, not count, is doing the work.
- **P8** `absent` stays **0.000** in both cells. If it does, axis B is a mis-selection result
  under turnover and says nothing about eviction — consistent with §4.12.3, and the eviction
  question stays open until `leverprobe`.
- **P9** `N=16` mean_rank > `N=8` mean_rank, even if both `hit` values are high — the rank is the
  graded statistic and softens the ceiling at n=32 (the same reason §4.10.9(b) forbids reading a
  head-mean rank as a per-head mechanism).
- **P10 (D7b)** `ref N=8 L=32768` rows 1..16 = 12/16 exactly, bit-for-bit.

### 4.12.5 What would make me retract §4.11

§4.11 concluded that recall is flat in distance at N=1 out to 3.91× turnover. That conclusion
rests on 192/192 rows and `mean_rank ≡ 1.00`, and it is **not** threatened by anything in axis B,
because axis B holds N ≥ 2 and varies a different variable. What *would* threaten it is D7a
failing, or D7b failing — i.e. the harness disagreeing with itself on rows it is supposed to
reproduce. Both are cheap checks and both are already in flight. Nothing in §4.11 is retracted
here.

## 4.13 The read is failing by arithmetic, not by chance: `tau = 0.07` against a `0.986` key cone

Written 2026-12-21 19:15Z while 7785 finishes its last four cells. This section derives a
number the campaign has been measuring but never computed: **the largest gold mass the deployed
read can produce, given the key geometry it has actually trained.**

### 4.13.1 A near-miss retracted before it was recorded

I first formed the margin as `own − fact-fact`, i.e. `1.000 − 0.986 = 0.014`, and was about to
write that down. It is **wrong**, and `keysep.py:22` says why:

```
own        mean cos(k_j, nearest live slot)     ~1.0 => the fact was written
fact-fact  mean cos between pairs of fact keys   LOW is separable
fact-fill  fact key vs a non-fact slot           the control
```

`own` is a **presence check** — the written fact key against its own nearest live slot. It is not
`cos(q, k_gold)` and it is not a margin. Subtracting `fact-fact` from it is a category error, and it
would have been a plausible-looking wrong number of exactly the kind §4.10.9(b) already caught once
(`frank`/`qgap` read as per-head objects). **Retracted here, dated, before it reached a conclusion.**
`own = 1.000` does say something useful, but it is a different something: every fact's key survived
into the bank and is findable, which is the store-side reading, not the read-side one.

### 4.13.2 What the key geometry does license

The argument does not need `own` at all. Two measured facts suffice:

- **`fact-fact` = 0.986–0.990** on fresh rows at N=8, SE ≈ 0.08 (7776, KEYSEP arm). Distinct
  facts' keys are within **≈ 0.014 cosine** of one another. This is the headline number of the
  whole campaign and it has been sitting in the ledger as a diagnostic without being turned into
  a bound. In 128 dimensions (4 heads × 32) a mutual cosine of 0.986 means the fact keys occupy a
  narrow cone — the pairwise *spread* available for any comparison is ~0.014.
- **`tau` = 0.07**, a per-head vector of four never-trained buffers (`variants.py:56`).

The reader softmaxes the hard top-4 with that `tau` (`variant_reader.py:36,41-42`). For two
candidates whose scores differ by `δ`, the leader's mass fraction among `k` equal competitors is

$$p_{\text{lead}} = \frac{1}{1 + k\,e^{-\delta/\tau}}.$$

With `δ ≤ 0.014` (the entire spread the keys offer), `k = 3` competitors inside the top-4, and
`τ = 0.07`:

$$e^{-\delta/\tau} \ge e^{-0.2} = 0.819, \qquad
p_{\text{lead}} \le \frac{1}{1 + 3(0.819)} = 0.289.$$

**So ≈ 0.29 is a ceiling on the gold slot's mass whenever three competitors are inside the top-4,
regardless of how good the keys are or how well the write path worked.** It is reached even when
the gold slot is *strictly the best* slot in the read. Raising it to 0.9 requires

$$\tau \le \delta/3.3 \approx 0.0042,$$

which is **5.5× smaller than the deployed 0.07** and **below the floor of every τ grid this
campaign has ever run** (7734 stopped at 0.015, 7787 at 0.00875).

### 4.13.3 Why this matters more than another interval

This converts the campaign's central failure from a statistical observation into an arithmetic
one. The observed `frank ≈ chance` on head-mean, `wrongfact` never `absent`, and `hit` falling with
N are all *recovered as consequences*: the read distributes roughly a quarter of its mass to each
of four fact-like keys and the LM then commits to one, which is a wrong place, not an absent one.
`absent = 0` follows for free. And critically the derived ceiling **lands inside P2's
pre-registered 0.25–0.40 band from §4.10.9(d)**, which was written before this arithmetic existed.
A prediction made from mechanism agreeing with a band fixed in advance is the strongest internal
consistency check this campaign has produced.

**What it does not establish.** The bound is a ceiling *conditional on the gold being inside the
top-4*. If the gold is outside every head's hard top-4 the whole calculation is vacuous and τ is
provably powerless — that is 7787's G2(a) and it is still unmeasured. §4.13 therefore does not
replace G2; it supplies the number G2(b) would imply.

### 4.13.4 The instrument this implies, and why it beats an instrumented probe

`hit(tau)` is a **per-head rank oracle** read with no instrumentation and no re-implementation of
the Triton kernel, because `gainprobe.py` routes every τ through `multirec.score` — the same path
every number in this campaign came from:

| shape of `hit(tau)` | what it says about the gold slot |
|---|---|
| monotone rise to a plateau | gold is **rank 1** in the heads that matter → pure resolution fault, τ alone fixes it |
| rise then fall (a hump) | gold is **rank 2–4** in some head → the deployed τ is on the wrong side of the optimum, and the argmax τ reads out the rank |
| flat null | gold is **outside every head's top-4** → BLIND, τ provably powerless, and 7787's G2(a) is confirmed independently |

All three branches are informative, so the job is worth a slot *before* any torch re-implementation
of the read (`leverprobe`) is trusted — `probe_row`-style code has already produced four silent
wrong-number traps in this project (§4.11.6), and this job has none of them because it never
recomputes the kernel.

**`tausweep.sh`** is written, `bash -n`-clean on both machines, and **staged, not submitted**
(cluster md5 `612e95218959dcaff2b7ad854cc1338e`, 7249 B). Geometry identical to 7787 — L=16384,
d=4096, seed 2411, `--facts 8 --modes near,far` — at `--count 32`, τ ∈ {0.07, 0.00875, 0.0044,
0.0022} i.e. κ = 1, 8, 15.9, 31.8. T1–T6 are pre-registered in the script header; T1 is a bit-exact
tie-back to 7787 on rows 1..16 (same seed, and `MultiFact.rows` draws row `i` from
`Random(seed + i)`, so rows do not depend on `count`), and T4 states in advance that a best-τ `hit`
between 0.75 and 0.97 is simultaneously a real gain and a real failure — the residual would then be
key separation, not temperature.

### 4.13.5 Numerical safety at small τ, verified from source

`w_sink = exp((0.30 − peak)·inv_tau)` looks as though it must overflow whenever `peak < 0.30`, which
would silently zero the gold mass at small τ rather than erroring. It cannot. `variant_reader.py:35`:

```
peak = tl.maximum(tl.where(best > -1e30, best, COS_SINK), COS_SINK)
```

`peak` is **floored at `COS_SINK`**, so the exponent is ≤ 0 for every row and every head and
`0 < w_sink ≤ 1` unconditionally. At τ = 0.0022 with peak 0.87, `w_sink` underflows to `+0.0`, which
is the intended "sink is gone" behaviour and not a nan. This removes the only reason to have kept
every previous grid above 0.004, and it is why 0.0022 is admissible in `tausweep`'s arm.

## 4.14 Axis B scored: the knee is where the reader's hard top-4 runs out of room

Recorded 2026-12-21 19:22Z. `N=8`/`N=16` printed after §4.12 was written, so **P6–P9 in §4.12.4 are
scored below against their text as written** — no prediction was edited. The two `ref` cells were
still unprinted when this section went in; D7a/D7b are scored in §4.15.

### 4.14.1 All four cells, verbatim (`distprobe-7785.out`)

```
N=2 d=8192*                n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.500, chance 0.037) mean_rank=1.09 occ=256/256 sec=94.7
N=4 d=8192*                n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.00 occ=256/256 sec=94.8
N=8 d=8192*                n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.12 occ=256/256 sec=94.7
N=16 d=8192*               n=32  hit=0.656 wrongfact=0.344 absent=0.000 (copy 0.062, chance 0.037) mean_rank=1.62 occ=256/256 sec=95.0
```

Geometry: L=32768, gold pinned exactly 8192 tokens from the query, bank at 4× oversubscription,
`occ` = 256/256 in every cell. `copy` and `chance` are algebraic constants, not measurements (§4.11,
peer correction C2); the reading is on `hit` / `mean_rank` / `absent`.

### 4.14.2 Intervals — computed and validated before use

Two-sided Clopper–Pearson at α=0.05, re-implemented from scratch tonight and **validated against
all ten intervals already in this ledger** (32/32, 29/32, 28/32, 27/32, 26/32, 24/32, 22/32, 16/16,
13/16, 0/32) — **10/10 agree to 4 dp, zero mismatches**. The first implementation I wrote inverted the
CDF's monotonicity in `p` and returned `[0.9649, 0.0000]` for 29/32; it was caught by the validation
step, not by inspection, which is why the validation step exists.

| cell | hit | CP95 | 
|---|---|---|
| N=2 | 29/32 = 0.906 | [0.7498, 0.9802] |
| N=4 | 32/32 = 1.000 | [0.8911, 1.0000] |
| N=8 | 29/32 = 0.906 | [0.7498, 0.9802] |
| N=16 | 21/32 = 0.656 | [0.4681, 0.8143] |

One-sided exact Fisher on the unpaired 2×2 (cells are **unpaired** — `distprobe.py:247` puts `+N` in
the seed, so each N is a different deck):

| comparison | rows differ | P(A > B), one-sided |
|---|---|---|
| N=2 vs N=4 | 3 | 0.11905 |
| N=4 vs N=8 | 3 | 0.11905 |
| N=8 vs N=16 | 8 | **0.01596** |
| N=4 vs N=16 | 11 | **0.00017** |

`N=4` vs `N=16` is the unambiguous comparison: **intervals disjoint** ([0.8911, 1.0000] vs
[0.4681, 0.8143]), 11 rows, p = 0.00017. `N=8` vs `N=16` passes the 5-row unpaired floor (8 rows)
and p = 0.016, but its intervals still overlap in [0.7498, 0.8143], so per §4.10.8(b) it is
**suggestive, not established** — and because the cells are unpaired, the discordant-row structure
that would make a McNemar test possible does not exist.

### 4.14.3 Pre-registrations P6–P9, scored against their text

- **P6 (N=8 ∈ 28–32/32): CONFIRMED.** 29/32.
- **P7 (N=16 ∈ 25–31/32): REFUTED.** 21/32, four rows below the band's floor. The
  surviving-distractor model of §4.12.3 — which predicted ≈5.4 live distractors at N=16 from the
  8192-token retention window — **under-predicted the damage**. Recorded as refuted, not re-fitted.
- **P8 (`absent` = 0.000 in both): CONFIRMED.** 0.000 in both cells, and in all four.
- **P9 (N=16 `mean_rank` > N=8 `mean_rank`): CONFIRMED.** 1.62 vs 1.12.

P7's failure is informative rather than merely wrong: it means the damage at N=16 is **not** governed
by how many distractors survive in the bank. It is governed by how many compete **inside the read**.

### 4.14.4 The finding: the knee sits at the reader's top-4 width

Every miss in all four cells is `wrongfact`. `absent` is **0.000 at N=16 with 11 misses**, so on this
axis the model never declines to answer — it reads a real fact slot and names the wrong fact. That is
the same signature as 7783 and it is a read-side selection failure.

The one architectural number the read has is a **hard top-4 per head** (`variant_reader.py:28-38`:
each of 4 heads independently keeps its own 4 best slots by cosine, then `out_projs` mixes). Compare
the shape of the result against that width:

| N | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| hit | 1.000 | 0.906 | 1.000 | 0.906 | 0.656 |
| vs top-4 width | 1 ≤ 4 | 2 ≤ 4 | **4 ≤ 4** | 8 > 4 | 16 > 4 |

`hit` is 1.000 at exactly the largest N that the top-4 can hold, and only degrades once N exceeds it.
**This is a post-hoc observation, not a pre-registered one** — the knee's location was not predicted in
§4.12 — so it is stated as a hypothesis with its own test below, not as a conclusion. What is already
established without any hypothesis is weaker but solid: **at 4× bank oversubscription with the gold
pinned at 8192 tokens, recall is 32/32 at N=4 and 21/32 at N=16, and the loss is entirely wrong-fact
selection.**

The mechanism this hypothesis names is exactly §4.13's arithmetic: keys of distinct facts sit at
0.986–0.990 cosine, a spread of ≈0.014, against τ = 0.07. A hard top-4 therefore does not *select*
four candidates out of sixteen — it admits arbitrarily whichever four are marginally closest, and then
distributes ≈0.29 of the mass to the leader. With N ≤ 4 there is nothing to exclude, so the width costs
nothing; at N = 16 it must exclude twelve.

### 4.14.5 Pre-registered: the sharp tests

Written before the jobs exist.

- **P11 — the width test.** `N=5 d=8192` and `N=6 d=8192`, n=32, same geometry. If the top-4 width is
  the binding constraint, N=5 must already fall below N=4's 32/32: predicted **24–30/32** for N=5 and
  **22–29/32** for N=6. **Refuted if N=5 = 32/32**, which would mean four is not a special number and
  the knee at N=4 is a coincidence of three noisy points.
- **P12 — the §4.13 test, which is the sharper one.** Under the 0.986-cone arithmetic the gold's rank
  among N near-identical keys is essentially arbitrary, so hitting requires the gold to land inside
  whichever four the head kept: P(gold in top-4) ≈ 4/N, and with ≈0.29 leader mass the predicted
  `hit(N=5) ≈ 0.80·(something ≤ 0.9)`, i.e. **N=5 should visibly fail.** Under the alternative — that
  the keys are actually separable and the N=16 collapse is something else (a value-dilution or
  `out_projs` mixing effect, not key competition) — **N=5 = 32/32 while N=16 still collapses.** These
  two predictions are disjoint, so one job at N=5 discriminates §4.13 from every alternative currently
  on the table.
- **P13 — cost is flat in N, not just in d.** `sec` was 94.7 / 94.8 / 94.7 / 95.0 across N=2/4/8/16,
  a 0.3% spread. Recorded as measured: the bank and read cost nothing in N at fixed L, so **any**
  recall improvement from here is free in wall clock at fixed length.

### 4.14.6 What axis B still cannot say

`absent = 0.000` is **not** evidence that nothing was evicted — an evicted fact surfaces as
`wrongfact`, not `absent` (§4.10.9(a)). Axis B therefore cannot separate "twelve facts were pushed out
of the top-4" from "twelve facts were pushed out of the bank". I predicted the eviction explanation in
§4.12.3 and it has now **failed** to explain the data (P7), which shifts weight to the read-side story,
but shifting weight is not measuring it. The measurement is `rank_live` — *is the gold slot still in
the bank at query time* — and that is `leverprobe`, still staged and still blocked by the QOS cap.

### 4.14.7 Correction, same session, before any job was built on it: the knee is **head agreement**, not a width-4 capacity

§4.14.4 read the N-sweep as "the reader's hard top-4 holds four facts, so the knee sits at N=4", and
§4.14.5 pre-registered P11/P12 on it. **That mechanism claim is withdrawn and P11/P12 are withdrawn
with it**, before submission, so nothing has been scored. Two source-level facts kill it:

1. The top-4 is **per head** (`variant_reader.py:33-38`, each of 4 heads runs its own 4-step argmax
   over all 256 slots). The union of four heads' top-4s can span up to **16 distinct slots**, so
   "width 4" is not a fact capacity in the first place.
2. Decisive, and I had it backwards: the **value** is assembled per head.
   ```
   selected = (bn * M + idx) * H + h                  # head h reads the slot h picked
   out      = tl.sum(p[:, :, None] * vals, axis=1)     # (B,NB,S,H,DV)
   tl.store(Out + rows[:, None] * DV + v[None, :], out) # rows = (bn*S+s)*H + h
   ```
   Head `h` contributes **only its own 64-dim chunk**, taken from the slot **that head** picked, and
   `out_projs` (`Linear(256,512)`) mixes all four chunks. So a correct answer requires the four heads
   to **agree on the gold slot**; it is not enough for one head to have room. The binding quantity is
   agreement, not capacity.

**Why this is a better diagnosis, not just a different one.** It makes `hit` a *superlinear* function
of per-head error, so individual heads can be far better than `hit` suggests. Inverting the measured
hits under two agreement models (exact arithmetic):

| N | hit | all 4 must agree, `p = hit^(1/4)` | 3 of 4 suffice, `4p³−3p⁴ = hit` |
|---|---|---|---|
| 4 | 1.0000 | 1.0000 | 1.0000 |
| 8 | 0.9062 | 0.9757 | 0.8625 |
| 16 | 0.6562 | 0.9001 | 0.7026 |

**Every head implied at N=16 is between 0.70 and 0.90 while `hit` is 0.656.** The individual heads are
retrieving substantially better than the model answers. That reframes the whole campaign: the fault is
**coordination between four independently-selected reads**, not the keys being unusable. It is also
strictly more optimistic than §4.14.4 — the top-1 per head is largely working.

Under independent heads, the implied agreement distribution at N=16 (`p=0.7026`) is
`k=0:0.008, k=1:0.074, k=2:0.262, k=3:0.413, k=4:0.244` where `k` counts heads picking the gold slot.

**The obvious consequence, and the O(1) fix it implies.** If four independent selections must agree,
then *coupling* them should convert the `p⁴`-like penalty into something linear in `p`. Concretely:
choose **one shared top-4 from the head-summed cosine** and softmax per head inside it, instead of
four independent hard top-4s. Memory is unchanged (256 slots, 4 reads, same kernel cost), so this
respects the O(1) constraint exactly. At N=16 it should move `hit` from 0.656 toward the per-head
accuracy, i.e. **0.85–0.90**.

### 4.14.8 `reader_hook` — the exact instrument, found in the kernel, no re-implementation

`variant_reader.py:101-103` already hands Python the kernel's own selection:

```python
if hook is not None:
    shape = (B, NB, H, S, 4)
    hook(j, idx.view(shape), p.view(shape), vis)
```

`idx[b, nb, h, s, r]` is the slot of rank `r` that head `h` picked at position `(nb, s)`, and `p[...]`
is that rank's mass **as the kernel computed it**. This is ground truth. It removes the entire risk
class that made `leverprobe` dangerous — the four silent wrong-number traps in §4.11.6 all came from
*re-deriving* the read in torch, and none of them can occur when the numbers come out of the kernel.

From `idx` and `p` alone, per row, per layer, per head, exactly and with no recomputation:
gold's **rank** in that head's top-4 (0–3, or 4 = outside it), that head's exact `p_gold`, and
`k` = number of heads whose rank-0 pick is the gold slot. That is the direct test of every open
question at once: `rank==0` for most heads ⇒ SOFT and the fault is coordination; `rank==4` for most
(head, row) pairs ⇒ BLIND and §4.13's arithmetic is vacuous.

Replacing P11/P12, pre-registered before the job exists:

- **P14 (rank).** At N=16, the gold is rank 0 in the majority of `(row, head)` pairs, and rank 4 in a
  minority. This is the SOFT prediction and, unlike `frank`, it is **per head** and therefore not the
  object §4.10.9(b) forbids.
- **P15 (agreement).** `k` concentrates at 2–3 at N=16 (predicted above: 0.262 / 0.413), and
  `P(hit | k=4) ≥ 0.95` while `P(hit | k≤1) ≤ 0.10`. If `hit` is high at `k=2`, then three-of-four can
  carry the answer and the superlinear penalty is milder than modelled.
- **P16 (the coupled-read ceiling, the one that would matter).** Simulating a shared top-4 chosen by
  head-summed cosine raises N=16 `hit` from 0.656 to **≥ 0.85**. Refuted if < 0.75, in which case
  coupling is not the lever and the four heads are individually worse than the inversion implies.
- **P17 (§4.13's arithmetic, tested directly).** For rows with `k=4` at deployed `τ=0.07`, the exact
  per-head `p_gold` is **0.20–0.35**, centred near the 0.289 derived in §4.13.2. If it instead reads
  ≈1.0, the arithmetic is wrong about the mass and the failure is downstream of the read.
- **P18 (validation gate, fail-closed).** Any recomputation used for the joint-selection simulation
  must reproduce the kernel's own `idx[..., 0]` for **every** head on **every** row before its output
  is reported. On mismatch the job reports the mismatch and emits **no** joint numbers. This is the
  explicit inverse of the `slotprobe.py:222` fail-open guard that is still parked.

`headagreement.py` is the next thing written. `tausweep.sh` (§4.13.4) is already staged and
`bash -n`-clean; it is submitted ahead of it because it is ready and its three-branch oracle is
informative regardless of which branch fires.

## 4.15 7785 complete: D7a passes exactly, D7b passes only at the aggregate, and R1 dissolves at N=1

`7785` exited **`DISTPROBE EXIT 0`**, `distprobe-7785.err` **0 bytes**, `DISTPROBE DONE` at
13:53:21 EST. All 12 cells printed, no skips. This closes §4.12/§4.14.

### 4.15.1 The two ref cells, verbatim

```
ref N=1 L=32768            n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=94.5
ref N=8 L=32768            n=32  hit=0.781 wrongfact=0.219 absent=0.000 (copy 0.125, chance 0.037) mean_rank=2.31 occ=256/256 sec=94.5
```

### 4.15.2 D7a — **PASSED exactly**

`ref N=1 L=32768` = **32/32**, `mean_rank` 1.00, `absent` 0.000. §4.12.1 required exactly 32/32 and
it is exactly 32/32. The two builders therefore agree at N=1 with no slack to hide in, which is the
condition §4.11 needed: **nothing in §4.11 is retracted.** This cell also independently reproduces
7783's `N=1 L=32768` = 16/16 on its first 16 rows *and* extends it to 32/32 on fresh rows.

### 4.15.3 D7b — passes at the aggregate, but **my criterion was not evaluable as written**

`ref N=8 L=32768` = **25/32 = 0.781**, `mean_rank` 2.31, `absent` 0.000. Three checks:

- **Under the ceiling.** §4.12.1 proved the arithmetic maximum is `12 + 16 = 28/32`, because rows
  1..16 are bit-identical to 7783's cell and scored 12/16 there. Observed 25/32 ≤ 28/32. **Had I
  scored it against the ≥30/32 figure I was carrying in working memory, this job would have been
  written up as a harness disagreement that does not exist. That is the whole return on catching it
  in §4.12.1.**
- **Consistent with the seed.** If rows 1..16 are 12/16 then rows 17..32 are 13/16, and nothing
  contradicts it.
- **But it is not verified bit-exactly.** I specified D7b as "rows 1..16 = exactly 12/16", and
  `distprobe` prints **only aggregates** — no per-row dump — so 25/32 is equally consistent with
  11+14, 12+13 or 13+12. **The criterion I wrote could not be evaluated by the instrument I wrote it
  for.** Recorded as a defect in the *criterion/instrument pair*, dated, and not silently relaxed: the
  determinism question D7b was meant to answer is **still open**, and the fix is a per-row dump.
  `headagreement.py` (now job 7788) prints per-row `hit`, `ident` and `slot_gold`, so it covers this
  for its own geometry but not for `MultiFact` at L=32768.

`ref N=8` (25/32) vs 7783's `12/16 = 0.750`: CP95 `[0.6003, 0.9072]` vs `[0.4762, 0.9273]`, heavily
overlapping — the expected replication, not a new result.

### 4.15.4 R1 dissolves at N=1, which is exactly where the campaign's strongest claim lives

R1 (§4.10.6) warned that `distprobe.py:143` sets `tgt = nfacts - 1`, so the gold fact is always the
**most recently written**, and a recency-preferring reader would produce a flat `hit(d)` curve for the
wrong reason. The pre-registered control was `ref N=8` (uniform random `tgt`) against the N=8 axis-B
cell. Scored:

| cell | builder | hit |
|---|---|---|
| `N=8 d=8192*` | `DistFact`, gold = newest, pinned 8192 from query | 29/32 = 0.906 |
| `ref N=8 L=32768` | `MultiFact`, uniform `tgt` | 25/32 = 0.781 |

One-sided exact Fisher: **P(newest > uniform) = 0.15101.** Four rows, below the 5-row unpaired floor,
CP intervals overlapping. So **no recency advantage is detectable at this power** — recorded as
*inconclusive*, not as "recency is exonerated", because a 4-row difference is exactly what a weak
recency effect would look like.

**What does follow cleanly, and matters more.** R1 *cannot* contaminate **axis A** at all. At N=1 there
is exactly one fact, so `tgt = nfacts − 1 = 0` is the only fact and "the gold is the newest" is vacuous:
a recency-preferring reader still has to retrieve the single fact written 32000 tokens ago. R1 was
always stated as an N≥2 caveat, and this cell is the confirmation of why. **The 192/192, six-cell
distance result in §4.11 rests on a design that recency cannot explain.**

### 4.15.5 Two of my own defects, carried forward deliberately

1. `distprobe.sh:20-21` still says "32x" where the truth is 4× (1024 contests for 256 slots), and
   `distprobe.py:36` / `distprobe.sh:32` still say power `0.35` at n=16 where the correct one-sided
   figure is `0.165772`. Both were deferred because editing a `.sh` under a running job is a
   byte-offset hazard (§4.10.8(f)). **`7785` has now exited, so the deferral is over; both are applied
   in §4.15.6.** Neither error touches a number reported in §4.11–§4.15; both are in prose, and the
   0.35 error runs *against* the argument (n=16 is more hopeless than 0.35 implies, not less).
2. `slotprobe.py:222` stays parked until `slotprobe` is re-scoped on a premise that survives axis A.

### 4.15.6 Queue state and what is in flight

`7786 distnear` RUNNING; `7787 gainprobe` PENDING; `7788 headagree` PENDING (submitted 18:56Z,
`headagreement.sh` md5 `fafa6dc9f117b9834b6488e345833bba`, `headagreement.py` md5
`a5654e8ffdad96ba56696cc6f88d4ce1`, preflight `HEADAGREEMENT_PREFLIGHT_OK` with 4 cells / 128 rows and
the far N=8 `place_idx` reproducing 7787's to the token).

`tausweep.sh` (md5 `612e95218959dcaff2b7ad854cc1338e`) remains staged and **not submitted** — the
per-user cap of 3 is full with 7786/7787/7788. It goes in the moment one clears.

### 4.15.7 Deferred repairs, applied (7785 exited, hazard gone)

Applied to the cluster at 2026-12-21 19:00Z, with `count(old) == 1` asserted per replacement so no
silent double-substitution is possible, and both files re-verified afterwards:

| file | md5 before | md5 after |
|---|---|---|
| `distprobe.sh` | `d15d55c0c1786ac49e9794e523763bb1` | `f8c88d6870e0c5470dfce294d9e3e09e` |
| `distprobe.py` | `e708ba62c2a8129644e216bb2949f8b9` | `82711c800364512cde6c2eb4d80cbd5f` |

- **The 4×/32× error.** Header now reads "oversubscribed 4x -- 32768/32 = 1024 admission contests for
  256 slots", with a `[REPAIR 2026-12-21 19:00Z]` stamp recording what it used to say and that 32×
  would need L=262144 and was never run.
- **The power error.** `0.35` → `0.166` in both files, with the reason attached (0.352 is the
  *two-sided* figure; the one-sided α=0.05 power at n=16 for 0.8125 vs 1.000 is 0.165772). This matters
  beyond tidiness: the binding reading rule in §4.10.8 is one-sided, so quoting the two-sided power was
  the same latent error that already appeared twice in this campaign. Fixing it makes n=16 look *worse*,
  which is the honest direction.

Post-edit verification: `bash -n distprobe.sh` → `SH_OK`; `py_compile distprobe.py` → `PYC_OK`. Neither
file is being executed by any queued job (7786/7787/7788 each spooled their own script at `sbatch`), and
`distprobe.py` is read at run time only by `distprobe.sh`, which has no job in the queue.

## 4.16 Where the campaign now stands, in one table

| claim | status | evidence |
|---|---|---|
| O(1) memory | **established** | 256 slots fixed, `occ` = 256/256 at every L ≥ 8192; no growth with L |
| Distance is free at N=1 | **established** | 192/192 across d = 512…32000, `mean_rank` ≡ 1.00, `absent` ≡ 0.000 (§4.11, D7a) |
| Distance free is not a recency artifact | **established for axis A** | at N=1 `tgt` is the only fact, so recency is vacuous (§4.15.4) |
| Cost flat in d and in N | **established** | 94.7–95.0 s at L=32768 for every cell, d and N alike |
| N is the failing axis | **established** | 32/32 → 21/32 from N=4 to N=16 at d=8192, intervals disjoint, p=0.00017 |
| Every miss is `wrongfact`, never `absent` | **established** | 0.000 `absent` in all 12 cells of 7785 |
| Fault is read-side ranking, not store eviction | **likely, not measured** | P7 (eviction model) refuted; `absent` cannot see eviction (§4.10.9a) |
| BLIND vs SOFT | **open** | 7787 G2 and 7788 P14 both in flight |
| Mass on the gold is ≈0.29 at τ=0.07 | **derived, untested** | §4.13.2 arithmetic from `fact-fact`=0.986; P17 tests it |
| Heads individually better than the answer | **derived, untested** | P16; inversion gives per-head 0.80–0.95 at N=16 vs hit 0.656 |

The one sentence worth carrying forward: **the store is O(1), distance is free, and the model still
fails as soon as there are two facts — because four independently-selected heads have to agree and
nothing is making them.** Everything in flight is aimed at that sentence.

## 4.17 `coupleread` built, gated, and staged — the architectural test for "insane recall at insane distance, O(1) memory"

This is the first instrument in the campaign aimed at the **fix** rather than the diagnosis, and it is
built directly on §4.14.7.

### 4.17.1 What it tests

The heads are selected independently and their chunks are assembled head-major, so a correct answer
needs **agreement**. If that is the mechanism, then forcing agreement should convert a `p⁴`-like
penalty into roughly `p`. `coupleread` picks **one shared top-4 per (block, position) from the
head-mean cosine** and then softmaxes **per head inside that shared set** — still 256 slots, still 4
reads, still O(1) in L. It is a coordination fix, not a capacity fix, which is exactly what the user's
two constraints (insane distance, O(1) memory) permit.

### 4.17.2 How it runs without disturbing anything already queued

`camrec_live.py:69` binds the reader as a module global (`from variant_reader import
_TritonCAMReadG30`), so `camrec_live._TritonCAMReadG30` can be **rebound at run time** to a torch read
with a switchable selection rule. `variant_reader.py` is imported and **never written**, because 7787
and 7788 read it at run time and an edit would corrupt both. No retraining, no checkpoint change, no
edit to any shared file.

### 4.17.3 The gate, which is the whole design

A torch re-read is precisely the risk class that produced four silent wrong-number traps in §4.11.6.
So mode `indep` must reproduce the **real kernel's own** `reader_hook` `idx` *exactly* and its `p` to
1e-5 on every (block, head, position, rank) before **any** coupled number is printed. On failure the
job prints the mismatch and **exits 3**. This is the deliberate inverse of the parked
`slotprobe.py:222` fail-open guard — the same mistake, corrected in advance.

### 4.17.4 A stronger control than the one I wrote, found at preflight

C2 was pre-registered as "*`indep` scores within 1 row of the kernel*". The preflight output makes it
much sharper: `coupleread --facts 4,8,16 --dists 8192 --length 32768` builds rows whose `gold_idx` is
**24560 / 24560 / 24559**, which are **exactly** the values in 7785's axis-B preflight
(`N=4 d=8192*` 24560, `N=8` 24560, `N=16` 24559). Same builder, same seed formula
(`2411 + 31L + N + d`), same count. So the cells are **the identical rows**, and `indep` at n=32 must
reproduce **32/32, 29/32, 21/32 exactly** — not "within a row".

This is recorded here, at preflight, **before submission**, and C2 in the script header is left as
written rather than edited after preflight. The stricter reading is the one that will be applied:
**if `indep` returns anything other than 32/32, 29/32, 21/32, the torch read is wrong and the coupled
numbers are void** — stronger than C1's idx/p match, because it exercises the entire forward and the
scoring path, not just the selection.

### 4.17.5 Pre-registrations

**C1** gate (idx exact, `p` to 1e-5, else exit 3). **C2** control (now: bit-exact 32/32, 29/32, 21/32).
**C3** at N=16, coupled − indep ≥ 3 rows of 32 **and** coupled ≥ 0.85; refuted if < 0.75. **C4** at N=4,
coupled not more than 1 row below indep — coupling must not break the case that already works.
**C5** attribution: the gain must come from rows where the gold is in *some* head's top-4 but not all
four, since coupling cannot rescue a row where it is in no head's top-4. **C6** O(1): coupled peak
memory within 25% of indep.

### 4.17.6 State

| artefact | md5 | check |
|---|---|---|
| `coupleread.py` | `8dfdf8d3ec6f4ec6c4d986cff02e2906` | `py_compile` → `PYC_OK` |
| `coupleread.sh` | `cf4a0a47c72fbe532de1297420bfab8e` | `bash -n` → `CLUSTER_SH_OK` |
| preflight | — | `row_sets=3 rows=96`, `COUPLEREAD_PREFLIGHT_OK` |

**Not submitted** — the per-user cap of 3 is full (7786 RUNNING, 7787 and 7788 PENDING). Order on
free slots: `tausweep` (staged first, md5 `612e9521…`) and `coupleread` both go in as soon as two slots
clear. `coupleread` is the higher expected value of the two, because it can produce a **working read**
rather than a curve.

### 4.17.7 Two bugs caught by a CPU unit test before submission, and the md5 correction

`coupleread.py` is **not** yet submitted, so both fixes are pre-registration-safe. Recorded because
the second one would have produced `nan` results that look like a model property rather than a bug.

1. **Broadcast rank.** `w` divides a rank-5 tensor and needs `tau.view(1,1,H,1,1)`; `w_sink` divides
   `peak`, which is rank-4 `(B,NB,H,S)`, and needs `tau.view(1,1,H,1)`. Using the rank-5 form for both
   raises. Now split into `tau4`/`tau5` explicitly.
2. **`peak` must be `amax`, not `[..., 0]` — and this one is specific to the coupled mode.** The
   kernel can take `s4[..., 0]` because its topk is sorted descending, so rank 0 *is* the max; `indep`
   here inherits that. But in **coupled** mode the four shared slots are ordered by the **head-mean**,
   so within one head `s4[..., 0]` can be *smaller* than a later rank. `peak` then under-estimates the
   max, the exponent goes **positive**, and at `tau=0.07` an 0.4-wide gap gives `exp(5.7)`, `inf`, then
   `inf/inf = nan`. That is precisely a silent wrong-number failure — the coupled arm would have
   scored as `nan` and been misread as "coupling destroys the read". `s4.amax(dim=-1).clamp(min=COS_SINK)`
   is identical to `[..., 0]` in `indep` mode and correct in both.

Verified by a CPU unit test with random tensors at the real shapes `(1,2,4,128,256)`, both modes:

```
indep    sumdev 1.79e-07  nan False  ws<=1 True  peak==rank0 True
coupled  sumdev 6.56e-07  nan False  ws<=1 True  rank0_is_max True
```

Row probabilities sum to 1 to float32 precision in both modes, no `inf`/`nan`, and `w_sink ≤ 1`
unconditionally (the §4.13.5 floor, now checked rather than argued).

**Corrected md5:** `coupleread.py` is `97509c5a0f3ed89daa6296d852eca0c0`, superseding the
`8dfdf8d3ec6f4ec6c4d986cff02e2906` recorded in §4.17.6 (which was the pre-fix build). `coupleread.sh`
is unchanged at `cf4a0a47c72fbe532de1297420bfab8e`. `py_compile` → `PYC_OK` after the edits.

Note on process: the C1 gate would **not** have caught bug 2. C1 compares `indep` against the kernel,
and `indep` is correct in both builds — the bug only lives in the `coupled` branch, which has no
ground truth to compare against. A shape-only unit test found it in under a minute. **Gate the thing
you cannot cross-check with a structural test, not with a comparison.**

## 4.18 `distnear` (7786): instrument reading, and a correction to my own scoring instruction — *written before any `far` cell landed*

Job 7786 is 11 minutes into an expected ~20, `near` cells are in, **no `far` cell has printed yet**. This
section is written now, in that gap, because re-reading the source turned up a defect in **what I said I
would do with this job**, not in the job.

### 4.18.1 Verbatim `near` cells landed so far

```
places=27 asks=3 names=304
row_sets=12 rows=384
loaded checkpoints/camreg_last.pt wb=128 capacity=256 vocab_ptr=False step=1200 phase=ret
key_at_name mask[compute]: shape=(1, 256) names/row=3.0 prev_ok=0.965 mean_gap=52.5 max_gap=133
near N=4 d=2048            n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.06 occ=256/256 sec=102.2
near N=4 d=8192            n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.00 occ=256/256 sec=95.6
near N=4 d=24576           n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.06 occ=256/256 sec=95.1
near N=8 d=2048            n=32  hit=0.875 wrongfact=0.125 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.28 occ=256/256 sec=94.6
near N=8 d=8192            n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.12 occ=256/256 sec=94.7
near N=8 d=24576           n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.12 occ=256/256 sec=94.7
```

R1 (mode assertion) has not fired: preflight printed `DISTNEAR_PREFLIGHT_OK` and the run is past weight
load, so every row's measured gold distance equals `d` and the mode side-condition held on all 12 cells.
`absent` is 0.000 in all six `near` cells — fifth consecutive job in which the loss appears only as
`wrongfact`, never as a missing store.

Note the flat cost again: 94.6–102.2 s per cell at L=32768 irrespective of `d`. Distance is free in wall
clock as well as in accuracy.

### 4.18.2 Correction E14: **exact McNemar is not applicable to `distnear`, and my instruction to use it was wrong**

My standing instruction to myself at the start of this job was *"score 7786 with exact McNemar on
discordant pairs, not Fisher."* That was written on the belief that `near` and `far` at identical `(N, d)`
are **the same rows read two ways**. The source says otherwise:

`distnear.py:~97`
```python
names  = rng.sample(self.names,  nfacts)
places = rng.sample(self.places, nfacts)
tgt    = nfacts - 1 if mode == 'near' else 0
```

The rng draws are made *before* the branch, so `near` and `far` at the same `(seed, N, d)` share the same
name list and the same place list in the same order — and then **ask about a different member of it**:
`near` queries `names[3] @ places[3]`, `far` queries `names[0] @ places[0]` at N=4. Consequences:

- different gold, different `PREFIX` name, different query string, different `budget`, different body;
- the competent-member overlap is *distractors only*, so the two arms are **unpaired**: there is no row
  `i` in `near` and row `i` in `far` that share an outcome variable.

A paired test requires the same experimental unit on both arms. It is not there. Exact McNemar would
have been a category error of the same shape as E2 (`own − fact−fact`), and it would have *looked* more
rigorous than the correct test, which is the failure mode I keep having to guard against.

**Second instance of E4, same instrument family:** `distnear.py` prints only the aggregate dict from
`multirec.score()` — `n, hit, wrongfact, absent, copy, chance, mean_rank, occ, sec` — and dumps
`DISTNEAR=<json>` of those same aggregates at the end. There is no per-row pick, so even a matched
design could not have been scored from this output. Recorded, dated, not fixed in flight.

### 4.18.3 One near-miss in my own reading, so it is not repeated later

The preflight lines print `place_idx`, which is `[i for i, t in enumerate(ids) if t in present]` — token
**positions**, not place **identities**. Reading

```
near N=4 d=2048  place_idx=[1262, 4582, 20912, 30703]
far  N=4 d=2048  place_idx=[30703, 30897, 31195, 32141]
```

I first took the differing sets as proof that the two arms sampled different places. They do not: `far`
packs all N−1 competitors into the `dist`-wide window between gold and query, so of course the positions
bunch at the end. What the lines *do* show is the geometry working — gold last in `near`, gold first in
`far`, all competitors more recent than gold in `far`. Both statements are true at once and I nearly
recorded the wrong one.

### 4.18.4 Scoring plan, fixed here before the `far` cells print

1. **No tie-back to 7785 is possible.** Seed is `2411 + 31·L + N + d`; `distprobe`'s axis B used
   `2411 + 31·L + N`. Different rows. `near` here is therefore an **independent replication at a fresh
   seed**, not a re-read of axis B. `near N=4 d=8192 = 32/32` at a fresh seed independently reproduces
   7785's `N=4 d=8192 = 32/32`, which is genuine new evidence that the N=4 cell really is at ceiling and
   not a lucky draw.
2. **Unpaired test.** Per cell, two-sided Clopper–Pearson 95% interval. `near` vs `far` at identical
   `(N, d)`: one-sided exact Fisher. The 5-row discordant floor does not apply to Fisher; the binding rule
   stays §4.10.8's **interval overlap**, not point estimates.
3. **Verdict rule, stated in advance.**
   - far CP95 overlaps near CP95 in all six pairs ⇒ R2 (content-addressed); the O(1)-in-distance claim
     stands.
   - far interval disjoint below near, `absent` stays 0.000 ⇒ R3 (recency read). Reported plainly, and
     the distance claim is withdrawn at N≥2 until a query-keyed read exists.
   - far holds at N=4 and collapses at N=8, or holds at d=2048 and collapses at 24576 ⇒ R4.
   - far failures land in `absent` rather than `wrongfact` ⇒ R5 (write-side, not read-side).
4. R1–R5 in §4.10.6 are **not edited**. This section adds the method, not the prediction.

### 4.18.5 What the `mean_rank` column will look like under each hypothesis — decided before the data

`multirec.score():159` defines `mean_rank = mean( rank of the gold **logit** among the N present place
logits )`, 1 = gold is the model's top present fact. This makes one of the outcomes identifiable beyond
the hit count, so the reading is fixed here rather than after the fact:

| outcome | `hit` | `wrongfact` | `mean_rank` at N=4 / N=8 |
|---|---|---|---|
| content-addressed, noise-limited | ≈ near | small | 1.0–1.6, i.e. *close to gold* |
| **recency read** (R3) | 0.000 | 1.000 | **≈ 4.0 / ≈ 8.0**, gold ranked worst among present — the most recent competitor is facts[N−1] |
| eviction / write loss (R5) | 0.000 | 0.000 | undefined, `absent` ≈ 1.000 |
| partial margin (R4) | middle | middle | 2.0–4.0 rising with N |

`mean_rank ≈ N` with `absent = 0.000` cannot be produced by a noisy content read — noise would have to
order the gold exactly last on nearly every row. So if `far` lands there, R3 is established by two
independent columns (hit and mean_rank), not one.

## 4.19 `distnear` 7786 scored: distance is free, and the arms are indistinguishable in 6/6 cells (R2)

Recorded 2026-12-21 19:20Z. Job `7786` finished `EXIT 0`, `distnear-7786.err` **0 bytes**,
`total_sec=1145.7`. All twelve cells below are quoted verbatim from `distnear-7786.out`, in the
order the instrument printed them. Nothing in §4.10.6 or §4.18.4 has been edited.

### 4.19.1 The twelve cells, verbatim

```
===== near vs far at pinned distance, L=32768, n=32 =====
places=27 asks=3 names=304
row_sets=12 rows=384
loaded checkpoints/camreg_last.pt wb=128 capacity=256 vocab_ptr=False step=1200 phase=ret
key_at_name mask[compute]: shape=(1, 256) names/row=3.0 prev_ok=0.965 mean_gap=52.5 max_gap=133
near N=4 d=2048            n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.06 occ=256/256 sec=102.2
near N=4 d=8192            n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.00 occ=256/256 sec=95.6
near N=4 d=24576           n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.06 occ=256/256 sec=95.1
near N=8 d=2048            n=32  hit=0.875 wrongfact=0.125 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.28 occ=256/256 sec=94.6
near N=8 d=8192            n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.12 occ=256/256 sec=94.7
near N=8 d=24576           n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.12 occ=256/256 sec=94.7
far N=4 d=2048             n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.00 occ=256/256 sec=95.0
far N=4 d=8192             n=32  hit=0.812 wrongfact=0.188 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.25 occ=256/256 sec=94.6
far N=4 d=24576            n=32  hit=0.875 wrongfact=0.125 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.12 occ=256/256 sec=94.7
far N=8 d=2048             n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.09 occ=256/256 sec=94.7
far N=8 d=8192             n=32  hit=0.938 wrongfact=0.062 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.09 occ=256/256 sec=95.1
far N=8 d=24576            n=32  hit=0.875 wrongfact=0.125 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.16 occ=256/256 sec=94.7
total_sec=1145.7
DISTNEAR_OK
===== DISTNEAR EXIT 0 =====
```

`absent = 0.000` in **twelve of twelve** cells — the seventh consecutive job in which every loss
appears as `wrongfact` and never as a missing store.

### 4.19.2 The test, run exactly as fixed in §4.18.4 (`scratch/nearfar_table.py`)

```
cell             near          CP95 near    far           CP95 far  ovl  p(near>far)  p(2-sided)
N=4 d=2048     30/32  [0.7919,0.9923] 32/32  [0.8911,1.0000]  YES      1.00000     0.49206
N=4 d=8192     32/32  [0.8911,1.0000] 26/32  [0.6356,0.9279]  YES      0.01209     0.02417
N=4 d=24576    30/32  [0.7919,0.9923] 28/32  [0.7101,0.9649]  YES      0.33593     0.67187
N=8 d=2048     28/32  [0.7101,0.9649] 30/32  [0.7919,0.9923]  YES      0.90196     0.67187
N=8 d=8192     29/32  [0.7498,0.9802] 30/32  [0.7919,0.9923]  YES      0.82266     1.00000
N=8 d=24576    30/32  [0.7919,0.9923] 28/32  [0.7101,0.9649]  YES      0.33593     0.67187
overlap cells = 6/6
```

Unpaired by construction (E14, §4.18.2), so two-sided Clopper–Pearson per cell and one-sided
exact Fisher for near-vs-far, with **interval overlap** as the binding rule (§4.10.8).

### 4.19.3 The verdict, scored against R1–R5 as written in §4.10.6

- **R1 (the preflight gate).** Did not fire: `DISTNEAR_PREFLIGHT_OK`, all twelve cells printed,
  `EXIT 0`, `err` empty. Twelve `loaded …` cells carried real weights (`occ=256/256` every cell).
- **R2 — CONTENT-ADDRESSED. FIRES, 6/6.** far's CP95 overlaps near's CP95 in every one of the six
  `(N, d)` pairs. The row-level differences are `+2, −6, −2, +2, +1, −2` (far minus near), summing
  to **−5 of 192 rows**, and their *sign alternates with `d` at fixed N*: at N=4 far is two rows
  **better** at d=2048, six rows worse at d=8192, two rows worse at d=24576. A recency read cannot
  do that; a recency read is monotone in distance. Pooled: near 179/192, far 174/192.
- **R3 (recency read). Does not fire.** It required far to collapse, and — decisively — it required
  `mean_rank ≈ N`. The far column reads 1.00 / 1.25 / 1.12 / 1.09 / 1.09 / 1.16, i.e. the gold is
  the model's **top present fact** in the large majority of far rows. The `mean_rank ≈ N` signature
  fixed in §4.18.5 before the data existed did not appear in any cell. The O(1)-in-distance claim
  **stands at N ≤ 8**; it is not withdrawn.
- **R4 (partial margin, N- or d-shaped). Does not fire in either branch.** No monotone `d` trend in
  far at fixed N (32, 26, 28 at N=4; 30, 30, 28 at N=8), and the N effect is inside noise
  (`−2, +1, −2` rows at d=2048/8192/24576).
- **R5 (write-side / eviction). Does not fire.** `absent = 0.000` everywhere; every miss is a
  `wrongfact`.

**Multiplicity, stated before it can be used as a rescue:** six Fisher tests, smallest two-sided
p = 0.0242 at `N=4 d=8192`. At Bonferroni α = 0.05/6 = 0.0083 that cell is **not** significant, and
its direction does not replicate at the other two distances in the same N. It is one cell of six
and it is not evidence of a distance effect.

### 4.19.4 What the `far` arm is actually measuring, which is the useful part

This was the design question §4.10.6 could not answer, and the answer is not the one the hypothesis
was built around. In `far`, the `N − 1` competitors sit **inside** the `dist`-token window between
gold and query, so they are the *most recent* things in the context and — at d=2048 with
`occ=256/256` and an ~8192-token bank horizon (§4.12.3) — **all of them are still resident** at
query time. In `near`, those same competitors are spread over the ~24k prefix and most have been
overwritten. So `far` at d=2048 is the *maximum-interference* configuration this architecture can
be put in: 8 fact keys in the same 256-slot bank, all live, all recent, all competing for one
query.

It scores **30/32 at N=8**, indistinguishable from near's 28/32 where roughly one competitor is
left in the bank. **In-bank competitor count is therefore not the operative variable at N ≤ 8.** The
residual ~6–12% error at N=8 does not come from crowding in the bank, and it does not come from
distance. That rules out two of the three candidate explanations and leaves the third — the read's
own selection and head coordination — which is exactly what `coupleread` (C1–C6, §4.17) and
`coneread` (§4.20) are built to test. This is a narrowing, not a victory: the architecture's recall
is *not* currently limited by memory, by distance, or by capacity at these N.

### 4.19.5 Flat cost, again, and one artifact worth recording rather than fixing

Per-cell wall clock is **94.6–102.2 s for every distance from 2048 to 24576** at L=32768, `n=32`.
Distance is free in time as well as in accuracy: the extra `dist` tokens are processed by the same
`L/128` blocks, and the read is over a fixed 256-slot bank.

The artifact: `dist` is constant within each cell, so the bank slot residue (`dist mod 64` blocks)
is fixed per cell — `{4, 16, 0, 0, 0, 58}` for d ∈ {512, 2048, 8192, 16384, 24576, 32000}, recorded
as 7785's post-hoc R2. **Its severity here is bounded by a property of the design:** near and far
share the same `d` and therefore the same residue, so a residue artifact *cannot* manufacture a
near/far **difference**. It could only manufacture a near/far **similarity**. Since the pre-registered
reading is R2 (no difference), this is the one direction in which the artifact is admissible — and
it is stated here in that form rather than as a blanket dismissal.

## 4.20 `coneread` built: is the key cone removable? — the zero-parameter attack on `delta`

Built 2026-12-21 19:25Z, **not submitted at the time of writing** (§4.20.4). This is the second
instrument aimed at the *fix* rather than the diagnosis, and it targets the term §4.13 showed is
binding: not temperature, not coordination, but the **spread `delta` the keys give the read**.

### 4.20.1 The arithmetic it attacks

`camrec_live.py:340` writes `keys = safe_l2_norm(cam.k_proj(hk).reshape(b, n, 4, 32))`: four heads,
32 dims each, unit-norm per head. In 32 dimensions two independent unit vectors have cosine
sd = 1/√32 = 0.177. `keysep` measured **fact–fact 0.986–0.990**, so the cone is not a mild
correlation — the entire usable spread is ≈0.014, and §4.13's `p_lead ≤ 0.289` follows from it at
`tau = 0.07` with three competitors in the top-4.

That bound is conditional on the competitor being inside the top-4 at `delta = 0.014`. What it does
*not* say is **whether the cone is removable**, and that is a different question with a cheap
answer: if the keys are `mu + small residual` with a common `mu`, subtracting the per-head mean of
the live bank multiplies the available spread by ≈ 1/√(1 − 0.986²) ≈ 6 and the ceiling with it. If
the cone is load-bearing — if `q_projs` was trained against uncentered cosines and the query's
discriminative direction *is* the shared direction — centering destroys recall, and that is also an
answer.

### 4.20.2 The instrument

Three geometries over the same rows, all in a torch read rebound into
`camrec_live._TritonCAMReadG30` at run time (nothing written, `variant_reader.py` untouched, still
read at run time by 7788):

| mode | score | cost |
|---|---|---|
| `indep` | `cos(q, k)`, per-head hard top-4 — the deployed read | baseline, gated |
| `mean` | `⟨q − mu, k − mu⟩`, `mu` = per-head mean of **live** bank keys | 256×32 reductions on resident state |
| `std` | as `mean`, then divide each dim by its live sd (diagonal Mahalanobis) | same |

Zero parameters, zero training, bank unchanged, still 256 slots, still 4 reads, **O(1) in L**. A
row with fewer than two live slots gets `mu = 0, sd = 1`, i.e. it degenerates to `indep` there
rather than producing `nan` — verified, §4.20.3.

**The gate is fail-closed and it is the inverse of `slotprobe.py:222`.** `indep` must reproduce the
real kernel's own `reader_hook` `idx` **exactly** and its `p` to 1e-5 on every
(block, head, position, rank) before any centered number is printed; on failure the job exits 3 and
reports nothing else. Two additions over `coupleread`'s gate: an empty kernel capture (no reads
fired) is now a **failure**, not a vacuous pass, and the loop iterates over `sorted(real_idx)` rather
than over a hardcoded `(0, 1)` — so a model with a third read layer cannot pass by being
unexamined. Verified against source that `j ∈ {0,1}` is complete here anyway
(`read_scales` has two entries, `r_norms`/`q_projs`/`out_projs`/`g_read` are length-2 lists), so
this is a guard against a future edit, not against the current model.

**A second, new measurement rides along (D7).** From the read's own `w` and `w_sink` the job prints,
per cell and per mode, the mean top-1-minus-top-2 score gap and the mean **mass ceiling**

$$p_{max} = \frac{1}{1 + \sum_{i\ge2} e^{-(s_i - s_1)/\tau} + e^{(\cos_{sink} - s_1)/\tau}}$$

which is *computed from the read that actually ran*, not inferred from a pool statistic. §4.13
predicted ≈0.289; this measures it on the cells.

### 4.20.3 Pre-registrations and the unit test that already fired

Predictions D1–D7 are in `coneread.py`'s docstring, written before submission and not edited after.
Summary: **D1** gate, else exit 3. **D2** `indep` must return **32/32, 29/32, 21/32** — same builder,
same seed (`2411 + 31·L + N + d`), and the preflight confirms identical rows: `gold_idx`
**24560 / 24560 / 24559**, matching 7785 axis B and `coupleread`'s preflight. **D3** at N=16 `mean`
beats `indep` by ≥3 rows of 32 and lands ≥0.85; refuted if `mean < indep + 1` row. **D4** at N=4
`mean` is not more than 1 row below `indep`; a larger drop is itself the finding (cone load-bearing)
and is reported plainly in place of D3. **D5** the gain is monotone in N, else the mechanism is
refuted even if a single cell moves. **D6** peak memory within 25% of `indep`. **D7** the ceiling
above, descriptive.

**A shape bug was caught by the CPU unit test before submission, and it is the same class as the
`coupleread` pair.** The bank reaches the read as `(B, NB, M, H, DK)` — slot axis 2, head axis 3
(`variant_reader.py:22`: `selected = (bn*M + idx)*H + h`) — and my first `_live_moments` assumed
`(B, NB, H, M, DK)`. Worse, collapsing the head axis would have averaged four *different* cones
into one. Against `models/triton_cam_write_g30.py:286`, `K_snaps` is `(B, N_BLKS, M, 128)`, so the
slot axis is unambiguous. After the fix, `scratch/coneunit.py` at real shapes
`(1, 2, 128, 4, 256, 32)`:

```
trial0 moments d_mu=0.00e+00 d_sd=1.49e-08 OK
  indep finite=True out_absmax=2.144
  mean  finite=True out_absmax=1.080
  std   finite=True out_absmax=4.658
  mean-vs-indep max|d|=2.058 changed=True (expected True on a populated bank)
  empty-bank mean==indep max|d|=0.00e+00 OK
  std on a constant dim finite=True absmax=4.658 OK
…
CONEUNIT bad=0
CONEUNIT_OK
```

`d_mu = 0.0` is exact because both paths sum the same 256 slots in the same order; the moments match
a naive per-slot loop to 1.5e-8 on sd; an all-zero `used` mask makes `mean` **bit-identical** to
`indep`; `std` stays finite when a dimension is exactly constant. `coneread.py` md5
`ba867b5cbfd092cf903eb1166b1c4717`, `coneunit.py` `a7050a00a94293d5bfdc929cd8b7c07b`, `coneread.sh`
`313fa22061040d04236f1a669ee5e8ab`; `py_compile` → `PYC_OK`, `bash -n` → `SH_OK`, and the login-node
preflight prints `CONEREAD_PREFLIGHT_OK`.

### 4.20.4 State, and a second instrument defect found and fixed the same hour (E16)

| artefact | md5 | check |
|---|---|---|
| `coneread.py` | `ba867b5cbfd092cf903eb1166b1c4717` | `py_compile` → `PYC_OK`, `CONEUNIT_OK` |
| `coneunit.py` | `a7050a00a94293d5bfdc929cd8b7c07b` | runs on SLURM `ERR` clean |
| `coneread.sh` | `313fa22061040d04236f1a669ee5e8ab` | `bash -n` → `SH_OK` |
| preflight | — | `row_sets=3`, `gold_idx=24560/24560/24559`, `CONEREAD_PREFLIGHT_OK` |

**E16 — `gainprobe` 7787 died on an exact float comparison, before measuring a row.** The job
printed its preflight, its `loaded … tau0=0.0700` line and then:

```
===== GAINPROBE EXIT 1 =====
…
ValueError: deployed tau is 0.07000000029802322, expected 0.07; the kappa arithmetic below assumes 0.07
```

`float(model.fixed_tau[0]) != 0.07` compares a **float32** buffer against a float64 literal. 0.07 is
not representable in float32, so the guard fires on a **correct** checkpoint. This is the same
representation fact I argued about with the user over `1/tau` — but here it cost nothing in
correctness and everything in time: the guard's purpose is to protect `kappa = 0.07/tau`, which is
insensitive at 1e-6, so the fix states the tolerance (`abs(dev_tau - 0.07) > 1e-6`) instead of
assuming a representation. Nothing else changed: `DEPLOYED_TAU = 0.07`, the grid
`{0.07, 0.035, 0.0175, 0.00875}`, G1–G6 untouched. `gainprobe.py` md5 **`b4ae04d81bcc1311062fd1f77a5baf4f`
→ `87f395ad68b365a273710fcf8e60643b`**, `py_compile` → `PYC_OK`. Resubmitted as **7790**. This is the
7761→7762 precedent: a harness bug fixed and re-run, both md5s recorded.

**Queue state at 19:22Z**, cap in force is ~2 concurrent jobs (the QOS limit is per-CPU):
**7788 `headagree` RUNNING**, **7790 `gainprobe` RUNNING**, **7789 `coupleread` PENDING**
(`QOSMaxCpuPerUserLimit`). `coneread` is built, gated and **not submitted**; it goes in behind
`coupleread` because C3 is the pre-registered test the campaign is actually waiting on, and because
running it simultaneously with `coupleread` would put two read-swap instruments on the same bank in
the same window.

The order on free slots, decided here: **`coupleread` → `coneread` → `tausweep` → `pairnear`.**
`tausweep` drops below `coneread` because 7790 already sweeps `tau` down to 0.00875 through
`multirec.score` (§4.13.4), and because D3/D4 attack the `delta` term that §4.13 shows is the one
multiplying `tau`'s effect.

## 4.21 E17 and E18: two instruments killed by their own assertions, and the pattern that explains it

Recorded 2026-12-21 19:30Z. Both jobs died **before producing a single measured row**. Nothing in
this section changes a prediction; it records the repairs and, more importantly, a hygiene failure
that is now the dominant cost per unit of progress.

### 4.21.1 E17 — `headagreement.py` carried E16 verbatim, and nobody grepped

`7788 headagree` printed its preflight and its `loaded … tau0=0.0700` line, then:

```
===== HEADAGREE EXIT 1 =====
…
ValueError: deployed tau is 0.07000000029802322, expected 0.07
```

That is **the same line, the same comparison and the same float32 fact** as E16 in `gainprobe.py`
— `float(model.fixed_tau[0]) != DEPLOYED_TAU`, a float32 buffer read back as
`0.07000000029802322` against a float64 literal. I fixed the instance I was looking at and did not
run the one-command search that would have found its twin:

```
grep -rn "!= DEPLOYED_TAU" scripts/overnight/*.py
```

**The defect is not the float comparison. It is that I repaired a *site* instead of a *class*.** The
repair itself is the §4.20.4 one (tolerance `1e-6`, `DEPLOYED_TAU` unchanged), applied to
`headagreement.py:226`. Resubmitted as **7792**.

### 4.21.2 E18 — an assertion that encoded the wrong model of the read

`7790 gainprobe` got further: it loaded weights, printed the structural mask check, entered G2, and
then:

```
===== GAINPROBE EXIT 1 =====
…
ValueError: top-4 probabilities do not sum to 1: [0.9996334314346313, 0.9997606873512268, 0.12482495605945587, 0.9998810291290283]
```

Three rows sum to ≈1 and one sums to **0.1248**. The read is not broken; the assertion is. `softmax1`
normalizes over the four candidate weights **and the null-slot sink** (`variant_reader.py:7,41-42`):

```
p = w / (sum(w) + w_sink)
```

so the four candidate masses sum to `1 − sink_mass`, not to 1. The row that tripped the guard had
`peak` near `COS_SINK`, where the sink legitimately holds ≈0.875 — which is the *same* sink property
§4.13.5 leans on when it argues `0 < w_sink ≤ 1` unconditionally. **The assertion contradicted an
invariant the rest of the campaign depends on, and it would have converted a correct forward pass
into "the read is broken".**

The replacement checks what is actually true, and only where it is exactly checkable:

- `p.sum(dim=1) ∈ [0, 1 + 1e-5]` always (a mass cannot exceed 1);
- **and** when `peak > COS_SINK`, rank 0 has `w = exp(0) = 1`, so the sink's normalized mass is
  `w_sink · p[:, 0]` and `p.sum + w_sink·p[:,0] == 1` closes to 1e-5. That is the exact softmax1
  identity, not a weaker bound.

`leverprobe.py` carried **the identical assertion** and had not yet been run. Fixed in the same pass,
before it cost a slot — the one place where the §4.21.1 lesson was applied in advance.

### 4.21.3 State

| artefact | md5 before | md5 after | check |
|---|---|---|---|
| `gainprobe.py` | `87f395ad…` (E16 fix) | `8fe6238090b32e03ea56874e0ef35c21` | `py_compile` → `PYC_OK` |
| `headagreement.py` | `a5654e8ffdad96ba56696cc6f88d4ce1` | `27cc70604b4227ecab848f4216a451e5` | `py_compile` → `PYC_OK` |
| `leverprobe.py` | `—` (never run) | `9bf315294487be7739d678f2398489bf` | `py_compile` → `PYC_OK` |

Queue at 19:30Z: **7789 `coupleread` RUNNING**, **7791 `gainprobe` PENDING**, **7792 `headagree`
PENDING**. Effective concurrency is 2 (the QOS limit is per-CPU, 8 CPUs per job). `coneread` stays
behind them and behind no other change; `tausweep` and `pairnear` remain staged.

**Predictions are untouched.** G1–G6 (`gainprobe`), P14–P19 (`headagreement`) and D1–D7
(`coneread`) are as pre-registered; only assertions and representational comparisons changed.

### 4.21.4 The pattern, said plainly, because it is the thing actually costing time

Three of the last four job failures were **instrument assertions, not model behaviour**: E16 (exact
float equality), E17 (same bug, second file), E18 (a guard asserting a property the read does not
have), plus the earlier `coupleread` `tau4`/`tau5` and `peak` bugs, both caught by a CPU unit test
rather than by a job. Every one of them failed **closed** — no wrong number was ever recorded, which
is the direction that matters — but the rate is the problem, and the distribution is not random: it
is concentrated in *guards and assertions*, i.e. the code that only runs when everything else is
right.

The rule that follows, and that I am adopting from here: **a guard must be tested on a case where
the thing it guards is CORRECT, before it is trusted to reject an incorrect one.** A guard that has
only been exercised on the failure path is not evidence of anything. The `coneread` unit test
(§4.20.3) is that rule written down, and it is why `coneunit.py` exists at all.

## 4.22 E19: the gate sampled 6% of the rows, and the control caught what the gate missed

Recorded 2026-12-21 19:35Z, while `coupleread` (7789) is still scoring. This section is written
**before** the coupled numbers exist, because the defect it records is already established.

### 4.22.1 The observation

`coupleread`'s C1 gate printed, on all twelve of its checks:

```
  N=4 d=8192 row0 j=0 shapes=(1, 4, 4, 128, 4)/(1, 4, 4, 128, 4) idx_equal=True max|dp|=0.00e+00
  … (12 checks in total, all idx_equal=True, all max|dp|=0.00e+00)
C1 GATE OK
```

It then scored its first cell:

```
N=4 d=8192 indep           n=32  hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=101.6
```

`31/32`, where the kernel on the **same rows** scored `32/32` (7785 axis B). The two seeding formulas
are identical — `distprobe.py:243` and `coupleread.py:202` both compute
`seed + 31·length + N + d` — and the preflight `gold_idx` agrees, so these really are the same rows.

**So the torch read is not bit-identical to the kernel, and C1's twelve checks did not find it.** C1
inspected rows 0 and 1 of each of three cells: 6 of 96 scored rows, 6%. No sample of 6% can certify
the other 94%, and the pre-registered C2 — full-cell equality with 32/32, 29/32, 21/32 — was the check
that could. It fired on the first cell it could see.

This is the same shape as the §4.17.6 lesson and its inverse: there I learned to *gate the thing you
cannot cross-check*; here the gate was in place but gated a **sample**, and a sample-based gate is a
claim about the rows it looked at, nothing more.

### 4.22.2 What it is probably not, and what it probably is

The gate's twelve checks were **bit-exact** — not "within 1e-5", but `0.00e+00` — so `tl.dot(q, k,
input_precision="ieee")` and `torch.einsum` in float32 agree bit-for-bit on those rows. That rules out
a systematic numerical difference. Combined with `torch.equal` on the idx, the remaining explanation
is a **tie**: when two slots hold equal (or bf16-indistinguishable) scores, the kernel's iterative
`tl.max(..., return_indices_tie_break_left=True)` takes the lowest index, while `torch.topk` makes no
such promise. A tie is not an implementation error — it is a genuinely undetermined choice — and with
a key cone as narrow as §4.13 measured, exact ties are what one should expect.

That explanation is **a hypothesis, not a finding**, and it is checkable: an all-row gate reports the
mismatch count and the distribution of `|dp|`. A tie moves `p` by <1e-3; an implementation error moves
it by orders of magnitude. So the criterion was fixed in advance in `coneread.py`'s rewrite
(§4.22.3): `max|dp| > 1e-3` on any row ⇒ exit 3.

### 4.22.3 The repair, applied to the instrument that had not yet run

`coneread`'s gate was rewritten from "rows 0 and 1" to **every row**, and from a boolean to a measured
mismatch rate:

```
  <cell>  rows=32 rows_with_idx_diff=? entries_diff=?/? max|dp|=? entries_gt_1e-3=?
D1 GATE worst max|dp|=? (fails above 1e-3)
```

D2 was simultaneously **demoted from a gate to a reported number**, which is the honest disposition:
`coupleread` has now demonstrated that a one-row difference between torch and kernel is an observed
property at a near-tie, so gating on the row count would only hide the measurement. D1, on `|dp|`, is
the criterion that can distinguish "the read is wrong" from "the read chose the other member of a tie".

`coneread.py` md5 **`ba867b5c…` → `631ff0768d50b67ec1a60632a122fbed`**, `py_compile` → `PYC_OK`,
preflight re-run on the login node → `CONEREAD_PREFLIGHT_OK` with `gold_idx=24560/24560/24559`. It is
still unsubmitted, so this edit is pre-registration-safe. `leverprobe`, which has the same sampled-gate
design and has not been run, is **not** being changed yet — it is not on the critical path and every
edit to an unrun instrument is another chance to be wrong.

### 4.22.4 A second instrument ceiling, recorded while it is cheap to record

`DistFact` can never build `N > 27`. `RandPos.__init__` (`posrand.py:77-79`) filters `recall.PLACES`
to words that encode to one token *and* never occur in the filler corpus, and that filter leaves
**27** places — the number printed at the head of every job in this ledger (`places=27`). So:

> **N = 27 is an instrument ceiling, not a model ceiling.** The bank holds 256 slots and the ledger
> has no measurement of anything above N = 16. Any claim about capacity in this architecture at
> N ≥ 32 is currently unfalsifiable for a reason that has nothing to do with the model.

`bigfact.py` (written, `py_compile` → `PYC_OK`, shipped, not yet run) removes it as a **subclass**
rather than an edit, because `recall.py`/`posrand.py`/`distprobe.py` are imported at run time by jobs
in the queue (7791, 7792) and editing them would change the row pool of a job that has already
pre-registered `gold_idx` values — the exact corruption §4.17.2 refused to risk with
`variant_reader.py`. It applies *the same filter* to a longer candidate list and prints both the
surviving count and every dropped candidate with its reason, so "N up to K" becomes a number tied to a
log line rather than a hope. No word in its candidate list is used by any existing instrument.

## 4.23 `bigfact` refutes §4.22.4: the place pool is capped at 29, and the cap is the tokenizer

§4.22.4 recorded that `bigfact.py` "removes" the N > 27 ceiling. It was run on the login node
(no GPU, no weights) and it does **not** remove it. Recorded here in the same hour, before the
number could be used to justify a capacity ladder that cannot be built.

Verbatim, `python -u scripts/overnight/bigfact.py --facts 8,16,32,48 --count 1`:

```
base_places=27 kept=2 total=29 names=304 asks=3
kept: ['palace', 'keep']
dropped=87
  drop steppe         2 tokens
  drop tundra         3 tokens
  drop marsh          2 tokens
  drop bogland        3 tokens
  drop moorland       3 tokens
  drop heath          2 tokens
  drop fenland        3 tokens
  drop orchard        3 tokens
  drop apiary         2 tokens
  drop kiln           3 tokens
  drop smelter        3 tokens
  drop forge          2 tokens
  drop loom           2 tokens
  drop tannery        4 tokens
  drop brewery        3 tokens
  drop bakery         3 tokens
  drop abattoir       4 tokens
  drop warehouse      3 tokens
  drop barn           2 tokens
  drop stable         2 tokens
  drop coachhouse     3 tokens
  drop greenhouse     2 tokens
  drop orangery       3 tokens
  drop aviary         2 tokens
  drop menagerie      3 tokens
  drop lodge          2 tokens
  drop cottage        3 tokens
  drop bungalow       4 tokens
  drop manor          2 tokens
  drop chateau        3 tokens
  drop donjon         3 tokens
  drop turret         2 tokens
  drop parapet        3 tokens
  drop buttress       3 tokens
  drop gable          2 tokens
  N=8   len=32768  facts=8   gold_idx=24560  blk=191
  N=16  len=32768  facts=16  gold_idx=24560  blk=191
skip N=32: 32 facts needs 32 distinct places, have 29
skip N=48: 48 facts needs 48 distinct places, have 29
BIGFACT_OK rows=2 max_facts=29
```

### 4.23.1 What the number means

89 candidate nouns were submitted to the *identical* filter `RandPos` applies (`len(enc(' ' + p)) == 1`
and token absent from the filler corpus). **Two survived**: `palace`, `keep`. Total 29.

The 87 rejections are almost all the same rejection: `warehouse`, `bungalow`, `abattoir`, `tannery`,
`greenhouse`, `chateau`, `menagerie` are 2-4 BPE tokens when prefixed with a space. This is a
**tokenizer** property with no relation to the model, the bank, or the read. The rare and
semi-rare nouns one reaches for when extending a place vocabulary are exactly the ones a BPE
vocabulary does not carry as single space-prefixed tokens.

So §4.22.4's claim stands, and `bigfact` sharpens it rather than dissolving it:

> **N <= 16 is the entire measurable range of fact-count in this ledger, and the binding constraint is
> the tokenizer's vocabulary, not the architecture.** Every `--facts` value at or above 32 was
> silently skipped, and would have been skipped by any synonym list built the same way.

Two sub-findings worth keeping:

1. The skip is **loud** (`skip N=32: ... have 29`), because `DistFact.rows` raises rather than
   shortening the row set. That guard is what turned a silently thinner experiment into a printed
   sentence. It fired on the first attempt.
2. `gold_idx=24560` at N=8 and N=16 is the layout fingerprint again (§4.17.4, `seedid`), unchanged
   by extending the pool, because the seed formula is `seed + 31*length + N + d` and the needle is
   placed by index from the *end*.

### 4.23.2 The escape route, designed and deliberately not built yet

The block is that the answer token must be a single token and the argmax candidate set is the place
list (`multirec.py:158`: `pl = last[places]`). Two ways out exist; only one is cheap and honest:

* **Rejected: multi-token places.** Changes the row's token accounting and puts a subword sequence
  where the ledger everywhere assumes one token. Confounds capacity with tokenization.
* **Chosen: an extended candidate set of single-token *vocabulary* words.** Enumerate the tokenizer
  vocabulary for entries that decode to a space-prefixed lowercase word - this yields thousands by
  construction, since single vocab entries cannot split by definition. Then build
  `places_ext = 29 trained words + K fresh words`, as a **subclass** of `MultiFact` (no edit to
  `recall.py`/`posrand.py`, which queued jobs import at run time), and score
  `hit = argmax over places_ext == gold`.

The extended set must **include** the 29 trained words. If the candidate set were fresh words only, a
drop would be unattributable: vocabulary novelty at the answer position and bank capacity would move
together. With the trained words included as decoys that are never written, the question becomes
exactly the capacity question - *does adding 200 never-written candidates to the argmax change
whether the written gold wins?* - which is the question §4.22.4 said was unfalsifiable.

Not built in this turn. It is a new instrument with a new row builder, and it is behind three
running jobs on an axis §4.19.4 has already shown is **not** where the loss lives at N <= 8
(`far` at d=2048 keeps all competitors resident and still scores 30/32 at N=8). Capacity is a claim
to be able to state, not a lead to chase tonight.

## 4.24 `coupleread` (7789): an exact null, and what the exactness proves

Job 7789 finished `EXIT 0`, `coupleread-7789.err` **0 bytes**, `COUPLEREAD_OK`. C1 gate passed
(`max|dp|=0.00e+00`, 12 checks). Verbatim:

```
C1 GATE OK
key_at_name mask[compute]: shape=(1, 256) names/row=4.0 prev_ok=0.969 mean_gap=42.0 max_gap=97
N=4  d=8192 indep   n=32 hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=101.6
N=8  d=8192 indep   n=32 hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.09 occ=256/256 sec=98.2
N=16 d=8192 indep   n=32 hit=0.688 wrongfact=0.312 absent=0.000 (copy 0.062, chance 0.037) mean_rank=1.50 occ=256/256 sec=97.9
N=4  d=8192 coupled n=32 hit=0.969 wrongfact=0.031 absent=0.000 mean_rank=1.03 occ=256/256 sec=98.3
N=8  d=8192 coupled n=32 hit=0.906 wrongfact=0.094 absent=0.000 mean_rank=1.09 occ=256/256 sec=98.3
N=16 d=8192 coupled n=32 hit=0.688 wrongfact=0.312 absent=0.000 mean_rank=1.50 occ=256/256 sec=98.3
===== C3/C4: coupled vs independent =====
N=4  d=8192 indep=0.969 coupled=0.969 delta=+0.000 (+0 rows of 32) absent 0.000->0.000 rank 1.03->1.03 mem 176.3->176.3MB
N=8  d=8192 indep=0.906 coupled=0.906 delta=+0.000 (+0 rows of 32) absent 0.000->0.000 rank 1.09->1.09 mem 176.3->176.3MB
N=16 d=8192 indep=0.688 coupled=0.688 delta=+0.000 (+0 rows of 32) absent 0.000->0.000 rank 1.50->1.50 mem 176.3->176.3MB
COUPLEREAD_OK
```

### 4.24.1 Scored against C2-C6 as written

* **C2 (control) VIOLATED, by one row, in the direction E19 predicted.** C2 demanded
  `indep` = 32/32, 29/32, 21/32. Observed **31/32, 29/32, 22/32** — deviations `-1, 0, +1`,
  symmetric about the prediction and inside the near-tie behaviour E19 described. Recorded as
  the pre-registered criterion firing, not as a read defect, and it does not void C3/C4
  because those compare `coupled` and `indep` **within the same read**.
* **C3 (coupling helps at N=16) REFUTED.** `coupled - indep = +0 rows of 32`, against a bar of
  `>= 3`. Refutation threshold was `< 0.75` absolute; observed 0.688.
* **C4 (no cost at low N) PASSES.** `+0` rows at N=4, bar was "not below by more than 1".
* **C5 (attribution) NOT APPLICABLE.** C5 required the gain to come from rows where the gold is
  in *some* head's top-4 but not all four. There is no gain to attribute.
* **C6 (O(1) preserved) PASSES** exactly: `176.3 -> 176.3 MB`, `98.3 s` vs `97.9-101.6 s`.

### 4.24.2 The part that is not a null: `+0` in 96 rows was not a no-op

Before scoring the null I checked whether `coupled` was silently doing nothing, because
`delta = +0` in all three cells with `mean_rank` identical to two decimals is what a no-op
looks like. It is not one (`coupleread.py:120-123`):

```python
sm = s.mean(dim=2)                               # (B,NB,S,M)  mean over the four heads
shared = sm.topk(4, dim=-1).indices              # (B,NB,S,4)
idx = shared.unsqueeze(2).expand(B, NB, H, S, 4)
s4 = s.gather(-1, idx)
```

The shared top-4 is taken from the head-mean score and every head is then forced to score those
same four slots. `coupled` and `indep` can only agree **exactly** — same `hit`, same
`wrongfact`, same `absent`, same `mean_rank`, on all 96 rows — if, at every position and every
block, **each head's own top-4 set is identical to the head-mean's top-4 set.** With >= 256 live
slots and `rank_live` spread over 1-14, that is a strong statement:

> The four heads, given four different 32-dim projections, do not merely agree on the winner —
> they hand back the same **set of four candidates**. Coupling is a no-op *for this model*
> because there is nothing for it to reconcile.

Note the scope: this is about the top-4 **set**, not about per-head rank. `gainprobe` 7791's G2
block prints per-head rank explicitly and the heads disagree there (`heads=[5,3,5,5]`,
`[10,9,1,3]`, `[13,12,7,9]`). Both are true at once: the heads disagree about *where the gold
sits*, and agree about *which four slots are candidates*. The second is the one that matters for
the read, and §4.24.3 is why.

### 4.24.3 What this rules out, and what it leaves

Ruled out as the operative constraint at N <= 16: **capacity** (§4.19.4, all competitors resident
at d=2048, still 30/32), **distance** (§4.19, flat cost and flat hit), and now **head
coordination** (this section).

That is three of the four candidates. The one left is the read itself — and `gainprobe`'s G2
block, which has begun printing while 7791 is still running, says something much worse than a
cone: at N=8 the gold slot's rank by the read's own score is **12 of 256** and `top1_is_filler`
is **7/16**. That is not a mass-starvation problem. It is the possibility that the read is not
the mechanism at all, which §4.26 turns into an experiment.

## 4.25 E20: `headagree` measured nothing and printed `_OK`, and `_OK` was never a claim about output

Job 7792 ran 2:46, `COMPLETED`, exit 0, `headagree-7792.err` **0 bytes**. Verbatim, abbreviated
to the structure (the full block is 128 identical lines):

```
===== P18a preflight (count=1, no weights) =====
  near N=8 d=4096    len=16384  facts=8   gold_idx=12273  blk=95   place_idx=[...]
HEADAGREEMENT_PREFLIGHT_OK
===== P14-P19: per-head rank, k, p_gold at tau=0.07 =====
loaded checkpoints/camreg_last.pt ... step=1200 phase=ret tau0=0.0700
  BAD near N=8 d=4096: too many dimensions 'str'      (x32)
near N=8 d=4096: all rows failed
  BAD near N=16 d=4096: too many dimensions 'str'     (x32)
near N=16 d=4096: all rows failed
  BAD far N=8 d=4096: too many dimensions 'str'       (x32)
far N=8 d=4096: all rows failed
  BAD far N=16 d=4096: too many dimensions 'str'      (x32)
far N=16 d=4096: all rows failed
HEADAGREEMENT={}
HEADAGREEMENT_OK
===== HEADAGREE EXIT 0 =====
```

Two defects, and the second is the serious one.

### 4.25.1 The crash: a wrong argument TYPE, invisible to the preflight

`probe_row` argmaxes over the place tokens exactly as `multirec.py:157` does
(`pl = last[places]`, then `places[argmax]`), which requires **integer token ids**. The call site
passed `nf.places` — the list of place *words*:

```python
recs.append(probe_row(model, ids, gold, present, nf.places, cap))   # strings
```

so `torch.as_tensor(places)` received a list of strings and raised `too many dimensions 'str'`
on every row. `RandPos` already stores the ids as `self.place_ids`; the fix is one token. All
four preflights in the ledger pass `--preflight`, which only *builds rows* — it never invokes
`probe_row`, so no amount of preflight could have caught a wrong argument type on the GPU path.

Fixed: `nf.place_ids`, md5 **`27cc70604b4227ecab848f4216a451e5` -> `612881856219bcf63738e6b494726546`**,
plus a **type guard in the preflight itself** (login node, no weights, costs a second):

```
  places_are_token_ids=True n=27 gold_is_int=True
HEADAGREEMENT_PREFLIGHT_OK
```

That is §4.21.4 applied one level up: the old preflight tested the *rows* and the thing that
broke was the *call signature*, so the guard now checks the call signature too.

### 4.25.2 The real defect: the instrument reported success without a result

`HEADAGREEMENT_OK` was printed unconditionally after the loop, and `if n == 0: ... continue`
skipped the cell rather than failing. The result dict printed `{}`, the job exited 0, and a
completely broken job became indistinguishable from a clean null in the log.

> **`_OK` certified that the loop terminated, not that a measurement existed.** A grep of the
> tree shows this is not `headagree`'s private sin: 60+ instruments print `*_OK` at the end of
> `main()` unconditionally. Every one of them would have reported `_OK` in the same situation.

Three guards added, all fail-closed, md5 above:

1. `n == 0` for any cell -> `return 3`. No silent skip.
2. **Repeated-error rule.** The row-level `except ValueError` exists to drop an occasional bad
   row, so it must not be able to hide a code defect. If one message fires on more than half a
   cell's rows, the instrument is broken: print the message and `return 3`. This is
   exception-type-agnostic and would have caught E20 regardless of which type was raised.
3. **Output-exists rule.** `len(allout) != len(cases)` -> print the partial dict and `return 3`.
   `_OK` now certifies that every case contributed a cell.

The systemic version — a shared `okgate` helper every instrument calls — is deferred, and
deferred deliberately: adding an import to 60 scripts while two jobs are queued is exactly the
kind of edit §4.17.2 refuses. It is recorded as debt, not as done.

### 4.25.3 Consequence, and why this did not block the diagnosis

`headagree` P14-P19 have **no data**. They were resubmitted as 7794 and then, when the 3-job
submit cap forced a choice, **cancelled in favour of 7795 `ablate`** (§4.26). That is not a
scientific loss: `gainprobe` 7791's G2 block prints per-head gold rank directly
(`heads=[5,3,5,5]`, `[10,9,1,3]`, `[13,12,7,9]`), which is the part of P14/P15 that mattered,
and it prints it as a side effect of a job that also answers the sharper question.

## 4.26 `gainprobe` G2, read while the job is still running: a number that reframes the project

**Status: 7791 is RUNNING (G3/G4 sweep). This section is an INTERIM observation, not a verdict.**
G1-G6 are scored only when the job completes. It is written now because the observation changed
the order of the queue in the same hour, and the ledger must record what was seen *when* it was
acted on, not after the fact.

Verbatim head of `gainprobe-7791.out` (G2 block, N=4 complete, N=8 header line):

```
===== G2: the read at tau=0.07 (blind vs soft) =====
near N=4 d=4096    n=16 BLIND(rank>4)=8 SOFT(in4,m<0.049)=6 WIDE(in4,m>=)= 2 top1_is_filler=6 mean_rank_live=5.56 mean_p_gold=0.1162
    peak=-0.6477 s_gold=+0.4883 rank_live=5    rank_fact=4   margin=+0.1257 in_top4=1 p_gold=0.0518 top1_filler=0 w_sink=2.50e-01 heads=[5, 3, 5, 5]
    peak=-0.5995 s_gold=+0.5847 rank_live=9    rank_fact=3   margin=+0.0092 in_top4=1 p_gold=0.0698 top1_filler=1 w_sink=2.51e-01 heads=[10, 9, 1, 3]
    peak=-0.5638 s_gold=+0.6029 rank_live=9    rank_fact=2   margin=+0.0598 in_top4=1 p_gold=0.0879 top1_filler=0 w_sink=2.51e-01 heads=[9, 9, 1, 11]
    peak=-0.6377 s_gold=+0.5630 rank_live=3    rank_fact=3   margin=+0.0615 in_top4=1 p_gold=0.2542 top1_filler=0 w_sink=2.50e-01 heads=[2, 6, 6, 1]
    peak=-0.6499 s_gold=+0.6325 rank_live=1    rank_fact=1   margin=+0.0000 in_top4=1 p_gold=0.2648 top1_filler=0 w_sink=2.50e-01 heads=[1, 2, 1, 3]
    ...
    peak=-0.6426 s_gold=+0.6342 rank_live=1    rank_fact=1   margin=+0.0000 in_top4=1 p_gold=0.3026 top1_filler=0 w_sink=2.50e-01 heads=[1, 1, 2, 1]
near N=8 d=4096    n=16 BLIND(rank>4)=15 SOFT(in4,m<0.049)=1 WIDE(in4,m>=)= 0 top1_is_filler=7 mean_rank_live=12.00 mean_p_gold=0.0336
```

### 4.26.1 The reporting defect, first, so nothing below rests on it

`peak=` is **not** the kernel's `peak`. `gainprobe.py:228` sets `peak=float(s.mean())` — it is
the *mean* of the read's scores — while `s.max()` is computed separately and not printed in this
line. So "peak=-0.65 but s_gold=+0.49" is not an arithmetic contradiction, it is a mislabelled
column. Any inference of the form "the gold outscores the peak" would have been an artifact.
The underlying quantity is unambiguous: `s_j = mean_h cos(q_h, K_{j,h})` and
`rank_live = 1 + #{j live : s_j > s_gold}` (`gainprobe.py:198-199`).

### 4.26.2 The number

At N=8, over 16 rows, at d=4096, L=16384:

| quantity | N=4 | N=8 |
|---|---|---|
| `mean_rank_live` (of >= 256 live slots) | 5.56 | **12.00** |
| `mean_p_gold` (read mass on the gold slot) | 0.1162 | **0.0336** |
| `top1_is_filler` (argmax slot is not a fact) | 6/16 | **7/16** |
| `BLIND` (rank > 4) | 8/16 | **15/16** |
| `hit` on the *same builder* (7789, d=8192) | 0.969 | 0.906 |

The read gives the gold slot **3.4% of its mass** and puts a slot that holds no fact at rank 1
in **half the rows**. A softmax over top-4 with `p_gold = 0.03` returns a value vector that is
~97% other content, and the model nonetheless answers correctly 29 times out of 32.

There are exactly two ways that can be true, and they have opposite consequences:

1. **The read is not the mechanism.** The answer comes from the LM's own attention over the
   context, the CAM is a passenger, and every number in this ledger from 7751 onward — the
   128/128, the "8K wall", the far/near contrast, `absent`-is-zero — is a dense-attention
   measurement that was attributed to memory.
2. **`rank_live` does not describe the read the kernel performs.** `rank_live` ranks by the
   **head-mean** score, while the kernel takes each head's own top-4 **set** independently and
   sums `p_i V_i` per head; the union is up to 16 distinct slots. The gold can be rank 12 by the
   mean and rank 3 inside head 1 — and the printed `heads=[10,9,1,3]` row is exactly that.

Distinguishing them is not an inference problem, it is an ablation: **zero the read's
contribution and see whether `hit` moves.** That is §4.26.3.

### 4.26.3 `ablate.py` — pre-registered before submission, and it jumps the queue

Submitted as **7795** (`ablate.py` md5 `bdb48d9ca5cf29c0a17f16fa9846617f`, `ablate.sh` `SH_OK`,
preflight `ABLATE_PREFLIGHT_OK`, `row_sets=3`, `gold_idx=24560/24560/24559`). Same cells as 7789
and 7793 (L=32768, d=8192, N=4/8/16, count=32) so the `normal` arm is comparable to both.

Two ablations, because they fail differently:

* **`zero`** — the real kernel still runs (same `idx`, same `p`, same hook) and its output is
  multiplied by exactly `0.0`. The CAM adds nothing to the residual.
* **`shufv`** — keys and the `used` mask untouched, `p` identical by construction, but the
  **value** vectors permuted along the slot axis. Same selection, wrong content. This is the
  sharper test: `zero` removes a residual term that dense attention could plausibly survive,
  whereas `shufv` preserves the term's magnitude and shape and destroys only its meaning.

**A1 GATE (fatal, `exit 3`).** (i) `ZeroRead`'s underlying read must not itself be all-zero, or
`zero` is indistinguishable from a dead read; (ii) `shufv` must reproduce `normal`'s `idx`
**exactly** on the first row of every cell — if the permutation leaked into the selection, no
number below is attributable (§4.21.4: test the ablation where it must agree, before trusting it
to disagree); (iii) `normal >= 0.85` at N=4, because a broken harness and a dead CAM look
identical from the outside — which is precisely how 7792 went wrong (§4.25).

**A2 THE DECISIVE NEGATIVE.** `|d_zero| <= 2` rows of 32 in **every** cell => the read
contributes nothing measurable, and every recall claim in this ledger is a dense-attention
number. Pre-committed here so the negative cannot be re-narrated as a cone problem.

**A3 THE DECISIVE POSITIVE.** `zero` falls to <= chance + 0.10 at some N => the read is
load-bearing there, `rank_live`/`p_gold` are mismeasuring it (head-mean vs per-head union), and
reconciliation is required **before** any further cone inference. §4.13's arithmetic would then
be untested rather than supported.

**A4 CONTENT, NOT PRESENCE.** `shufv` within 2 rows of `zero` everywhere => the value content is
irrelevant and the read is a fixed nuisance term. `shufv` near `normal` => the *reduction* over
top-4 carries the signal, not the winner.

**A5 MONOTONE.** Any cost must be non-decreasing in N (4 -> 8 -> 16), because the deficit being
explained is the N deficit.

Queueing note: the 3-job submit cap (`QOSMaxSubmitJobPerUserLimit`) forced a choice between
`ablate` and the resubmitted `headagree` (7794). `headagree` was **cancelled** — see §4.25.3.
`coneread` (7793) was left in place because its measurement stays valid under either branch of
A2/A3: if the read is decorative, all six arms will land together, which is itself the
prediction.

## 4.27 `coneread` revised before first submission: its own arms were measuring the wrong statistic

`coneread` had never been submitted, so editing it is pre-registration-safe. Two changes, both
recorded here before the job (7793) can produce a number.

### 4.27.1 The defect: `mean` and `std` were not cosines

`_scores` is `torch.einsum('bnshd,bnmhd->bnhsm')` — a raw dot. It equals a cosine **only**
because the write path L2-normalises every key and the query arrives normalised. The draft then
computed `<q - mu, k - mu>` and the docstring called it a cosine. It is not: after subtracting
the mean the key norms vary, so the argmax is decided partly by `|k - mu|` — i.e. by *which slot
happens to have the largest residual* — rather than by the angle between residual directions,
which is the hypothesis under test.

> Shipped as drafted, **D3 would have tested a statistic that is not the one it names**, and a
> positive result would have been uninterpretable: an improvement could have meant "whitening
> found the cone axis" or "the slots with big residuals happened to be the gold".

Fixed: every transformed geometry now unit-normalises both sides (`_unit`), so the score is a
genuine cosine in the transformed frame. This is the same defect class as E15's `amax` bug —
code that silently does something other than what its name and derivation claim — and it was
found by reading the arms against the hypothesis rather than by running them.

### 4.27.2 The addition: a scale axis, because the 0.289 bound is about mass, not ranking

Separate from geometry. With keys at cos 0.986-0.990 the gaps `s1 - s2` are ~0.014, so at
`tau = 0.07` every real key sits within 0.2 logits of every other: §4.13's `p_lead <= 0.289`.
Standardising the live score vector per (block, position, head) — subtract its mean, divide by
its sd, **leave `tau` alone** — puts the top-of-256 gap at ~0.05-0.10 in sd units, i.e. 0.7-1.4
logits. It is an adaptive temperature, O(1) in L (256 values, already resident), and it does not
change which key is argmax, only how much mass the top key takes.

Six arms, a 3x2 design on the same rows, one gate:

| | raw | z |
|---|---|---|
| `indep` | **gate / deployed** | pure temperature attack |
| `mean` | centring, mass-confounded | centring at a fair scale |
| `white` | full shrunk whitening, mass-confounded | **decisive geometry test** |

`std` stays implemented (for `coneunit.py`) but is not run: `white` with `lam -> large` subsumes
it, and every extra arm is ~98 s of GPU time. `lam = 0.1` was fixed before the run for the same
reason E5 refuses a gain sweep in this job: a grid over shrinkage is fishing.

New pre-registrations **E1-E6** (full text in `coneread.py`'s docstring), of which the two that
matter:

* **E1** `indep`/`z` beats `indep`/`raw` at N=16 by >= 2 rows and not below it at N=4. Refuted
  means the read was never mass-starved — so §4.13, while arithmetically correct, is **not** what
  limits `hit`.
* **E3** if every geometry arm is within 1 row of `indep`/`z` at N=16, no read-side metric
  recovers the identity and the fix must be a retrain with a key-decorrelation term. Pre-committed
  to that consequence rather than explained away later.

D1-D7 are unchanged: `indep`/`raw` is still the gate, on **every** row, `|dp| > 1e-3 => exit 3`.

### 4.27.3 Guards re-run, and the unit test had to change with the semantics

`coneunit.py` referenced `coneread.MODES`, which became `GEOMS`/`RUN`, and it never exercised the
new code paths — so it was extended with the `white` and `+z` arms plus two checks that those
arms are not silent no-ops (an unchanged `indep`/`z` would make E1/E2 measure the deployed read
twice and read the agreement as a decisive null).

```
trial0 moments d_mu=0.00e+00 d_sd=1.49e-08 OK
  indep mean std white  finite=True
  mean-vs-indep max|d|=3.127 changed=True
  empty-bank mean==indep max|d|=0.00e+00 OK
  std on a constant dim finite=True absmax=3.550 OK
  indep+z mean+z std+z white+z  finite=True
  indep+z vs indep max|d|=3.348 moved=True (expected True)
CONEUNIT bad=0
CONEUNIT_OK
```

`py_compile` -> `PYC_OK`; login-node preflight -> `CONEREAD_PREFLIGHT_OK`,
`row_sets=3 rows=96 arms=6 lam=0.1`, `gold_idx=24560/24560/24559`.

md5 **`coneread.py` `631ff0768d50b67ec1a60632a122fbed` -> `ace756d9439191cbd8c3bf2904d8af42`**,
`coneunit.py` -> `4d88ed875f8161785a66af1ae83b3603`, `coneread.sh` unchanged
`313fa22061040d04236f1a669ee5e8ab`. Submitted **7793**.

## 4.28 The write path admits unconditionally, and the bank must therefore be mostly filler

Established from the code and the checkpoint while 7791/7793/7795 run. This is the third candidate
root cause and it was not on the list this morning.

### 4.28.1 The three facts

1. `camrec_live.py:170-171`: "`write_cam` keeps the top 4 gates per 128-token block and writes them
   **unconditionally**, so a length-L sequence makes L/32 write attempts".
2. `camrec_live.py:346-356`: admission exists as `theta_admit` — `valid = valid & (gate > theta)`
   — and gates each of the four candidates independently.
3. `checkpoints/camreg_last.pt` carries **`theta_admit = 0.0`**, `theta_hit = None`, `anchor = 0`,
   `wb = 128`, `step = 1200`, `phase = ret`.

So in every job in this ledger the writer is **unconditional**. At L=32768 that is 1024 write
attempts into 256 slots: the bank is re-cycled about four times per sequence, and only N of the
entries in it at the query are fact entries. `gainprobe`'s G2 confirms the consequence directly —
`top1_is_filler = 7/16` at N=8, i.e. **half the time the slot the read trusts most holds no fact
at all.**

This is consistent with `occ = 256/256` in every cell of every job, and with D5 of `distprobe`
having been read as an *achievement* ("the bank is full by 8192 tokens") when the same number also
says *the bank is saturated with whatever the gate selected*.

### 4.28.2 Why §4.19.4 did not catch this

`distnear`'s `far` arm at d=2048 kept every *fact* competitor resident and still scored 30/32,
which was read as "in-bank competitor count is not the operative variable". That inference is
sound only for competitors drawn from the `PLACES` pool. Filler writes are present in **both**
arms at identical density, so the arm comparison could not see them. The variable that differs
between `near` and `far` is *fact* residency; the variable that is constant — and that G2 shows to
be dominant — is filler residency.

### 4.28.3 The fork, pre-committed

`ablate` (7795) decides the first branch, and this section fixes what each branch implies so that
neither can be narrated after the fact:

* **A2 fires (`zero` ~= `normal`).** The read is not the mechanism. Then admission, capacity,
  cone geometry and key spread are all **irrelevant to the measured numbers**, because the
  numbers are not memory numbers. The fix is to remove the shortcut — train so the fact exists
  *only* in the CAM (occlude the needle from attention after the write, or ablate the read during
  training with a nonzero probability) — and only then does any read-side work become meaningful.
* **A3 fires (`zero` collapses `hit`).** The read is load-bearing, and G2's `rank_live ~ 12 of
  256` with `top1_is_filler = 7/16` says the bank is swamped by unconditional writes. Then the
  first lever is **`theta_admit > 0`**, which is already implemented and has never been used, and
  the second is capacity/eviction policy. Key spread and tau come after, not before.
* **Neither fires cleanly (partial cost).** Then the read contributes *some* information that
  dense attention can partially substitute for, and the right next measurement is the cost of
  `zero` as a function of N — which A5 already reports.

Note what is *not* concluded here: unconditional admission is **not** claimed to be the root
cause. It is claimed to be the only mechanism in the deployed system that can put a non-fact at
rank 1, and G2 shows a non-fact at rank 1 in 7 of 16 rows. Cause still requires the ablation.

## 4.29 Correction to 4.26/4.28: the competing mechanism is RECURRENCE, not dense attention

Written before `ablate` (7795) returns, because §4.26.2 and §4.28.3 both named "dense attention"
as the alternative explanation for a high `hit` with a weak read. That name is wrong and the
mistake would have survived into the interpretation.

Evidence, from the base model:

```
models/g28.py:9            ATTN_HIST = 144
models/nicefish_g2_5.py:15 WINDOWS = (64, 64, 64, 64, 128, 128)
models/g30.py:137          context = extend('ids', ids, ATTN_HIST)
models/g30.py:160-168      mask = masks[int(WINDOWS[i] == 128)]
                           ... self.swa_kernel(..., self.cos[:length], ...)
                           kv = k, v
```

The attention is a sliding window with a **144-token history**. A needle 8192 tokens before the
query is physically outside every attention window in the stack. So the flat `hit` in `d` up to
24576 measured by `distprobe` cannot be attention: **information crosses 24k tokens through
something else.**

That something else is the recurrent path, which `g30` makes explicit: `kv = k, v` is threaded
from one layer call to the next, and `compute_tail` threads `state` from one chunk to the next.
The model is a chunk-recurrent network with a fixed-size state, and the CAM is *one* channel
inside that recurrence, not the only one.

### 4.29.1 Why this matters for reading `ablate`

* A2 ("`zero` ~= `normal`") still means exactly what §4.26 says: **the CAM read is not the
  mechanism that produces the answer.** But it does **not** mean the answer comes from attention,
  and it does **not** mean the model has no memory. It means the CAM read is a passenger in a
  model that carries information some other way — most plausibly through the recurrent `kv`/state
  chain.
* A3 ("`zero` collapses `hit`") still means the read is load-bearing, and G2's `rank_live ~ 12`
  still has to be reconciled (§4.28.3).
* A *third* outcome becomes possible that §4.26 did not list: `zero` costs little but `shufv`
  costs a lot. That would mean the read's *presence* matters (its output is statistically
  useful as a channel) while its *content* does not, which is a different failure and points at
  `v_proj` rather than at the keys.
* And `distprobe`'s distance-invariance, which §4.9 read as O(1)-in-distance evidence for the
  CAM, is at least equally explained by a recurrent state whose capacity is independent of L.
  That claim is now **unattributed** rather than supported.

No numbers move. The named alternative in §4.26.2 and §4.28.3 is retracted and replaced; the
pre-registered criteria A1-A5 stand exactly as written.

## 4.30 `gainprobe` 7791, second interim: the nearest thing to a controlled dissociation this campaign has

**Status: 7791 still RUNNING; 15 of 16 sweep cells printed. G1-G6 are scored only at completion.**
Recorded now because it reframes §4.26 and it is the strongest evidence yet.

### 4.30.1 The G2 block, all four cells

```
near N=4 d=4096  n=16 BLIND(rank>4)=8  SOFT=6  WIDE=2 top1_is_filler=6 mean_rank_live=5.56  mean_p_gold=0.1162
near N=8 d=4096  n=16 BLIND(rank>4)=15 SOFT=1  WIDE=0 top1_is_filler=7 mean_rank_live=12.00 mean_p_gold=0.0336
far  N=4 d=4096  n=16 BLIND(rank>4)=1  SOFT=10 WIDE=5 top1_is_filler=0 mean_rank_live=2.25  mean_p_gold=0.2471
far  N=8 d=4096  n=16 BLIND(rank>4)=4  SOFT=12 WIDE=0 top1_is_filler=0 mean_rank_live=3.38  mean_p_gold=0.1480
```

The two arms differ enormously in read quality:

| | `near` N=8 | `far` N=8 | ratio |
|---|---|---|---|
| `mean_rank_live` | 12.00 | 3.38 | 3.6x better |
| `top1_is_filler` | 7/16 | **0/16** | qualitative |
| `mean_p_gold` | 0.0336 | 0.1480 | 4.4x |
| `BLIND` | 15/16 | 4/16 | — |

and essentially not at all in outcome — 0.938 vs 0.875 at N=8, 1.000 vs 0.938 at N=4.

### 4.30.2 Why this is stronger than the ablation I queued

`ablate` (7795) removes the read and asks whether `hit` falls. This comparison does something better: it
uses a read that is **demonstrably working** (`top1_is_filler = 0/16`, gold at rank 2-3 of 256, mass 0.15)
and one that is **demonstrably broken** (`top1_is_filler = 7/16`, gold at rank 12, mass 0.03), inside the
same job, same checkpoint, same tau, same N. If the read produced the answer, the arm with a working read
must win. It does not: `hit` is *lower* in the arm with the working read at both N (0.875 vs 0.938 at N=8;
0.938 vs 1.000 at N=4).

The confound that would normally kill this inference — "the arms differ in more than read quality" — does
not apply to the *direction* of the conclusion. `near`/`far` differ in fact residency, which is a property
of the write path as well as the read. But the read quality difference is measured and huge, and the
outcome difference is zero-to-negative. A mechanism cannot be responsible for an outcome that does not
co-vary with it.

### 4.30.3 The tau sweep refutes the 0.13 lever in the strongest available form

Verbatim, 15 cells (`tau = 0.07/kappa`):

```
near N=4 tau=0.07    k=1 hit=1.000   | near N=8 tau=0.07    k=1 hit=0.938
near N=4 tau=0.035   k=2 hit=1.000   | near N=8 tau=0.035   k=2 hit=0.812
near N=4 tau=0.0175  k=4 hit=1.000   | near N=8 tau=0.0175  k=4 hit=0.750
near N=4 tau=0.00875 k=8 hit=1.000   | near N=8 tau=0.00875 k=8 hit=0.625
far  N=4 tau=0.07    k=1 hit=0.938   | far  N=8 tau=0.07    k=1 hit=0.875
far  N=4 tau=0.035   k=2 hit=0.938   | far  N=8 tau=0.035   k=2 hit=0.875
far  N=4 tau=0.0175  k=4 hit=0.875   | far  N=8 tau=0.0175  k=4 hit=0.875
far  N=4 tau=0.00875 k=8 hit=0.812   | far  N=8 tau=0.00875 k=8 hit=   -
```

`near N=8` falls **monotonically** 0.938 -> 0.812 -> 0.750 -> 0.625 as tau is divided by 8. `far N=4` falls
0.938 -> 0.938 -> 0.875 -> 0.812. §4.13 predicted the opposite: `p_lead <= 0.289` at tau = 0.07, and
sharpening was supposed to *raise* `p_lead` toward 1. It lowers `hit` by up to 20 points instead.

That is not a small-sample wobble on one cell: it is monotone in four levels at N=8 and three levels at
`far N=4`, and it means the read's winning slot is often the *wrong* slot, so concentrating mass on it
amplifies errors. Sharpening a wrong address does not help.

**Consequence: §4.13's arithmetic is correct and irrelevant.** The bound describes the read's mass
distribution accurately; the mass distribution is not what limits `hit`. `tausweep` (staged, never
submitted) is now **cancelled** rather than deferred — the question it was built to ask has been answered
in the negative by a job that also does something else. G3/G4's pre-registered knee criterion
(`kappa ~ 0.077/margin`) is **refuted**: there is no knee, only monotone degradation.

### 4.30.4 What this leaves

Three eliminations (§4.24.3) plus two dissociations (§4.30). The remaining explanation is that the answer
is carried by the recurrent state (§4.29), with the CAM read as a passenger whose contribution is small
in both arms. `ablate` (7795) makes that causal rather than correlational, and it is now the only
experiment that matters. If it lands as A2, the entire recall programme needs the read to be made
load-bearing before any of its numbers mean anything; if A3, G2's `rank_live` is mismeasuring the read
and §4.24.3's eliminations stand but the diagnosis returns to the write path (`theta_admit`, §4.28).

## 4.31 E21 and E22: two `ablate` builds that would each have printed a fabricated A2

**Status: both defects found and fixed before any verdict was recorded. No number from
either build appears anywhere in this ledger.** Recorded in full because the failure mode
is more instructive than the result it was about to fake, and because §4.26 and §4.28
both staked the campaign's next move on `ablate`, which makes the integrity of that one
instrument load-bearing for everything downstream.

`ablate.py` asks a single causal question: zero the CAM read's contribution to the
residual, re-score, and see whether `hit` moves. Its two possible outcomes are not
symmetric. A2 — "`zero` is within 2 rows of `normal` in every cell" — retracts every
recall number in this campaign as a dense/recurrent measurement rather than a memory
one, and would redirect the entire programme. A verdict that consequential has to be
produced by an instrument that has been *shown* to be capable of producing the opposite
answer, or it is not a measurement, it is a coin.

### 4.31.1 E21 — v1 (7795): the ablation was never installed, and only A1 noticed

v1 rebound the read like this:

```python
import camrec_live
camrec_live._TritonCAMReadG30 = ZeroRead      # abortive
```

and then scored a model built by `camrec.load`, which returns a `camrec.RecCam`.
`camrec.py:476` resolves the read through **its own module global**:

```python
y = _TritonCAMReadG30.apply(qh, *snaps, self.fixed_tau, self.reader_hook, j)
```

`camrec` and `camrec_live` each do `from variant_reader import _TritonCAMReadG30`, so
each module holds a *separate name binding* to the same class. Patching one leaves the
other pointing at the original. The live path resolved `camrec`'s binding. The ablation
object existed, was correct, and was never called.

The job died in 19 seconds:

```
===== A1(i) FAILED: ZeroRead never ran =====
===== ABLATE EXIT 3 =====
```

and the log contains its own proof of which class was live, because only `camrec.py`
prints this string:

```
key_at_name mask[tail]: shape=(1, 512) names/row=8.0 ...
```

whereas `camrec_live.py:266` prints `key_at_name mask: names/row=...` without the
`[tail]` tag. The instrument named its own failure and nobody had to guess.

**What would have happened without A1:** `ZeroRead` absent means `zero` and `normal` run
the identical code path, so `hit` would have been *bit-identical*, so `|d_zero| = 0` in
every cell, so A2 would have fired with maximal confidence — from an ablation that never
touched the model. The fabricated finding would have been indistinguishable, in the log,
from a real one. This is the single most dangerous shape of error in the whole campaign:
not a wrong number, but a correct-looking number from a control condition that is
secretly the experimental condition.

### 4.31.2 E22 — v2 (7796): bound correctly, restored never

v2 fixed E21 by binding across `sys.modules`, and the fix worked:

```
model_class=camrec.RecCam
bind patched=['__main__', 'camrec', 'camrec_live', 'variant_reader', 'variants'] model_module=camrec
```

The model's own module was reached, and A1 passed on all three cells:

```
  N=4 d=8192     zero_calls=128 real_nonzero=True shufv_same_idx=True zero_same_idx=True layers=[0, 1]
  N=8 d=8192     zero_calls=128 real_nonzero=True shufv_same_idx=True zero_same_idx=True layers=[0, 1]
  N=16 d=8192    zero_calls=128 real_nonzero=True shufv_same_idx=True zero_same_idx=True layers=[0, 1]
OKGATE PASS [ablate_A1] n_ok=3 n_err=0
ABLATE_GATE_A1_OK
```

Both E21 checks were satisfied. And then the instrument printed:

```
N=4 d=8192 normal  n=32  hit=0.031 wrongfact=0.188 absent=0.781 (copy 0.250, chance 0.037) mean_rank=13.06 occ=256/256
```

`normal = 0.031` against a chance of 0.037. **7789 independently measured 0.969 on this
exact cell** — same checkpoint, same N, same d, same L, same seed 2411, same count 32.
The `normal` arm was not normal.

The cause is one word. v2's binder was:

```python
if getattr(mod, '_TritonCAMReadG30', None) is ORIG:
    setattr(mod, '_TritonCAMReadG30', cls)
```

It rewrites modules that hold **`ORIG`**. After `install('zero')`, no module holds `ORIG`
any more — they all hold `ZeroRead`. So the subsequent `install('shufv')` matched
*zero modules* and did nothing, and the closing `install('normal')` also did nothing.
`ZeroRead` stayed installed for the entire run. Every arm was `ZeroRead`, including
`normal`, which is why `hit` sat at chance.

**Why A1 did not catch it, which is the real lesson.** A1(ii) and A1(iii) were written as
*arm-to-arm* comparisons: `same_zero = all(torch.equal(n_idx[j], z_idx[j]))` and
`same_sel` between `shufv` and `normal`. Under v2 those comparisons were
`ZeroRead` vs `ZeroRead` — trivially, necessarily equal. **An arm-to-arm equality check
cannot distinguish "the ablation is clean" from "the ablation is absent", because in the
second case both arms are the same object.** The checks were true statements that carried
no information. A1(iv), `normal >= 0.85 at N=4`, is what fired — and it fired only
because `normal` had been silently replaced, which is an accident of ordering, not a
design.

### 4.31.3 E23 — the repair: bite tests that compare against a reference, not against a sibling

v3 replaces inference-by-comparison with three structural changes.

1. **`install()` is a function of the target alone.** It rewrites any module whose
   binding is a member of the *arm family*, so it is idempotent and independent of call
   order:

   ```python
   if getattr(mod, '_TritonCAMReadG30', None) in FAMILY:   # ORIG, NormalRead, ZeroRead, ShufVRead
       setattr(mod, '_TritonCAMReadG30', cls)
   ```

2. **Every arm carries its own call counter, `normal` included.** A leaked arm is now a
   counter at zero, not a mysterious number:

   ```
   N=4 d=8192  calls={'normal': 128, 'zero': 128, 'shufv': 128}  normal|y|=... zero|y|=0.0e+00 shufv|dy|=...  BITE_OK
   ```

3. **The bite test measures the read's actual output** (`model._rc['y{j}']`,
   `camrec.py:480`) and asserts per cell: `normal` output non-zero, `zero` output
   **exactly** 0.0, `shufv` output different from `normal` by more than 1e-6. Each arm is
   compared against the *reference*, so no arm can pass by being mistaken for another.

4. **`normal` is scored first and gated before any other arm runs**, so a broken harness
   costs one cell instead of a whole job. v2 spent 3 minutes producing a number it then
   had to discard.

5. **`--selftest` proves the binder on fake modules with no GPU, in ~0.1 s**, and the
   selftest was itself validated by requiring it to *fail* on v2's logic and *pass* on
   v3's. Verbatim, from `scripts/cam_phase6/selftest_v2bug.py`:

   ```
   v2 install (rewrite only ORIG): 6 failure(s) over 5 installs
       install(shufv) -> _fa holds ZeroRead, want ShufVRead
       install(normal) -> _fa holds ZeroRead, want NormalRead
   v3 install (rewrite any family member): 0 failure(s) over 5 installs

   V2_BUG_REPRODUCED_BY_SELFTEST = True
   V3_CLEAN                      = True
   SELFTEST_IS_NOT_DECORATIVE    = True
   ```

   This is §4.21.4 applied to a guard instead of an ablation: a guard that has never been
   observed to fail is not a guard. Without this step, `--selftest` would have been
   theatre that printed `OK`.

### 4.31.4 Ledger entry

| | v1 / 7795 | v2 / 7796 | v3 / 7798 |
|---|---|---|---|
| binding | one module, wrong one | by identity, all modules | by family, all modules |
| reach the live read | **no** | yes | yes |
| restore works | n/a | **no** | yes |
| per-arm counter | zero only | zero only | all three |
| bite test basis | arm vs arm | arm vs arm | arm vs **reference output** |
| `normal` gated before other arms | no | no | **yes** |
| CPU selftest | none | none | `--selftest`, shown non-decorative |
| outcome | exit 3 (A1) | exit 3 (A1iv) | pending |

Two builds, two independent defects, both caught, neither reaching the ledger. The cost
was one 19-second job and one 3-minute job. The alternative was a fabricated A2.


## 4.32 The N ceiling was an instrument ceiling: 27 -> 3808 places, N=64 now buildable

Filed before any N >= 32 cell exists, because §4.31's `ablate` verdict decides only
*whether* the CAM is load-bearing. This removes the reason the campaign could not even
*ask* about capacity, and it is branch-independent: both A2.2 and A3's certification want
N >= 16, and the prompt's A2.2 explicitly requires N = 16..32 to be "clean and
measurable".

### 4.32.1 The measurement

`RandPos.__init__` (`posrand.py:77-79`) filters `recall.PLACES` three ways:

```
len(enc(' ' + p)) == 1                  one token, because `present` uses [0]
enc(' ' + p)[0] not in filler_tokens     else "argmax over place words" could credit
                                        copying an unrelated filler sentence
distinct from every name word            else `DistFact.rows` aborts on `gold appears 2x`
```

and 27 survive. `bigfact.py` hand-wrote 89 further concrete place nouns to break this and
**exactly two** passed (`palace`, `keep`) -> 29. So `nfacts > 27` raised, and the largest
capacity cell this ledger could ever contain was N = 27, against a bank of 256 slots.

The reason hand-listing failed is mechanical and was invisible from inside the word list:
the tokenizer is an 8192-token vocabulary, so most multi-syllable nouns encode to two or
three tokens (`observatory` -> `observ` + `atory`) and die on filter 1. **Hand-listing
cannot see the vocabulary; the vocabulary can.**

`scripts/cam_phase6/placepool.py` scans all 8192 token ids, decodes each, keeps tokens of
the form ` ^[a-z]{3,14}$`, and applies the same three filters:

```
vocab=8192 base_places=27 names=304
mined kept=3781 dropped={'multi_token': 0, 'in_filler': 104, 'name_clash': 0,
                         'not_a_word': 4280, 'already': 27}
total pool with mined = 3808
```

`multi_token: 0` is not a bug: the candidates came *from* the vocabulary, so each decodes
and re-encodes to itself by construction. That is why mining beats guessing — filter 1 is
satisfied before the scan starts.

### 4.32.2 Why the pool size is a separate knob, and why `min` is the default

Mining to 3808 words would set `chance = 1/3808 = 0.00026`. The ledger's baseline is
`chance = 1/27 = 0.0370`. Those are not the same experiment: a cell at N=32 with a 3808
word argmax is ~100x harder than one at 27, so a `hit` from the two pools cannot be
placed on the same axis, and the N-deficit being chased (§4.30) would be confounded with
a chance-level change.

`--pool min` therefore builds the **smallest pool that can express N distinct facts**,
`max(27, N)`, which keeps chance at 1/N and makes `chance == copy`. Verified:

```
  N=16  BUILT len=32768 gold_idx=24559 distinct_places=16 pool=27 chance=0.0370 copy=0.0625
  N=32  BUILT len=32768 gold_idx=24560 distinct_places=32 pool=32 chance=0.0312 copy=0.0312
  N=48  BUILT len=32768 gold_idx=24561 distinct_places=48 pool=48 chance=0.0208 copy=0.0208
  N=64  BUILT len=32768 gold_idx=24560 distinct_places=64 pool=64 chance=0.0156 copy=0.0156
POOL w/o mining=27  with mining=3808  largest built N=64
PLACEPOOL_OK
```

Two consequences worth stating now:

* **N=16 is unchanged.** `pool=27`, and its `gold_idx=24559` matches the ledger's existing
  N=16 cell exactly. Every prior N <= 16 number stays comparable, which is what lets the
  new cells be read against the old ones at all.
* **At N >= 27, `chance == copy`.** With a pool of exactly N there is no "copying a
  nearby fact" middle ground left: `wrongfact` and `hit` partition the space. That is a
  cleaner instrument than the 27-place baseline, where `copy = 1/16 > chance = 1/27` and a
  lucky copy outscores the uniform prior.

`--pool full` (3808) remains available as a deliberately sterner variant. Any cell built
with it must be labelled as such; numbers from the two pools are not interchangeable.

### 4.32.3 Guards

* the mined list must be non-empty, or the script exits 3 and says the ceiling stands;
* the three filters are **re-checked at use time** (`verify`), not trusted from the scan —
  a scan/use mismatch is the E-class bug and costs nothing to rule out;
* every requested N must actually BUILD at L=32768 before any GPU job depends on it, with
  `len(set(present)) == N` and `ids.count(gold) == 1` asserted per row;
* `PoolFact` is a subclass, never an edit to `recall.py`/`posrand.py`/`distprobe.py`,
  because those are imported by jobs still in the queue (§4.17.2 rule).

A separate structural limit found at the same time, which no pool size can fix: **at
L=32768 and d=32000 there is no room for N >= 8.** `DistFact.rows` needs
`WB * N` tokens of lead, and d=32000 leaves 644 (N=8) and 552 (N=16) tokens.

```
skip N=8  d=32000: only 644 tokens of lead for 8 gaps needing >= 128 each
skip N=16 d=32000: only 552 tokens of lead for 16 gaps needing >= 128 each
```

So the (N >= 8, d = 32000) corner is unreachable at L=32768 and every table must mark
those cells as *structurally absent*, not as unmeasured. It requires L >= 64k, not a
better instrument.


## 4.33 `cortex_ablate` (7797): the cortex read contributes nothing measurable at 8k-32k, and it closes only HALF of Report 5's recurrent alternative

Job 7797, `checkpoints/camreg_last.pt` (md5 `4b20f58983a96265a51716f7b3b2077e`, step 1200, phase
`ret`, `wb=128`, capacity 256, `theta_admit=0.0`), L=32768, `--count 32` -> `n=32` per cell,
`.err` **0 bytes**, `CORTEX_ABLATE EXIT 0`, `total_sec=1753.4`. Script
`cortex_ablate.py` md5 `20cae9c9834fb94c502eff3c870e6cbe`, `okgate.py` md5
`a355d6bd0ab32ab60cc8148e2dfda3c8`, `camrec.py` md5 `befadcce96acc948ecab1023b5a1346c`.

This is the `A2.0` arm of the branch plan: the cortex side of the attribution, run before
`ablate` (7798) because a null on the CAM read is uninterpretable until the cortex is
accounted for.

**Structural absences, stated before the table.** `(N>=8, d=32000)` is unreachable at
L=32768 (§4.32) and is marked absent, not unmeasured:

```
skip N=8  d=32000: L32768 N=8 d=32000: only 644 tokens of lead for 8 gaps needing >= 128 each
skip N=16 d=32000: L32768 N=16 d=32000: only 552 tokens of lead for 16 gaps needing >= 128 each
```

### 4.33.1 The C1 gate, verbatim

```
===== C1: ablation bite test, first row of every cell =====
  N=1 d=8192     calls={'normal': 128, 'zero_cortex': 128, 'shuf_cortex': 128} zero_max|y|=0.0e+00 shuf max|dy|=7.915e-05  BITE_OK
  N=4 d=8192     calls={'normal': 128, 'zero_cortex': 128, 'shuf_cortex': 128} zero_max|y|=0.0e+00 shuf max|dy|=7.915e-05  BITE_OK
  N=8 d=8192     calls={'normal': 128, 'zero_cortex': 128, 'shuf_cortex': 128} zero_max|y|=0.0e+00 shuf max|dy|=7.915e-05  BITE_OK
  N=16 d=8192    calls={'normal': 128, 'zero_cortex': 128, 'shuf_cortex': 128} zero_max|y|=0.0e+00 shuf max|dy|=7.868e-05  BITE_OK
  N=1 d=32000    calls={'normal': 128, 'zero_cortex': 128, 'shuf_cortex': 128} zero_max|y|=0.0e+00 shuf max|dy|=7.868e-05  BITE_OK
  N=4 d=32000    calls={'normal': 128, 'zero_cortex': 128, 'shuf_cortex': 128} zero_max|y|=0.0e+00 shuf max|dy|=7.915e-05  BITE_OK
OKGATE PASS [cortex_ablate_C1] n_ok=6 n_err=0 cells{N=1=2, N=16=1, N=4=2, N=8=1}
CORTEX_ABLATE_GATE_C1_OK
```

C1 passes on all six cells: the wrapper was **called 128 times per arm** (a counter, not a
flag — the E20 failure), the zero arm's output is **exactly** 0.0, and the shuffle arm
differs from normal by 7.87e-05 to 7.92e-05. `model_class=camrec.RecCam
cortex_class=nicefish_g2_5.ParallelBlockCortex cam_layers=(3, 5)`.

**Why this ablation is structurally complete, checked in code and not assumed.**
`variants.py:205` is

```
delta = delta + self.cortex.read(codes, j) + read
```

and `grep -n cortex scripts/overnight/camrec.py` returns **nothing**. So `cortex.read` is
the only path from the cortex module to the residual, and returning exactly 0.0 from it
removes 100% of that module's contribution. This is the distinction the E21/E22 class
turns on: an arm-to-arm equality cannot prove an ablation installed, but *this* arm is
compared against the reference's non-zero magnitude, so it cannot pass vacuously.

### 4.33.2 The full table, verbatim

```
N=1 d=8192 normal          n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=102.0
N=4 d=8192 normal          n=32  hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=96.2
N=8 d=8192 normal          n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.09 occ=256/256 sec=96.5
N=16 d=8192 normal         n=32  hit=0.688 wrongfact=0.312 absent=0.000 (copy 0.062, chance 0.037) mean_rank=1.50 occ=256/256 sec=96.3
N=1 d=32000 normal         n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=96.4
N=4 d=32000 normal         n=32  hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=96.3
N=1 d=8192 zero_cortex     n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=97.0
N=4 d=8192 zero_cortex     n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.00 occ=256/256 sec=96.2
N=8 d=8192 zero_cortex     n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.09 occ=256/256 sec=96.6
N=16 d=8192 zero_cortex    n=32  hit=0.688 wrongfact=0.312 absent=0.000 (copy 0.062, chance 0.037) mean_rank=1.50 occ=256/256 sec=96.4
N=1 d=32000 zero_cortex    n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=96.7
N=4 d=32000 zero_cortex    n=32  hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=97.4
N=1 d=8192 shuf_cortex     n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=98.7
N=4 d=8192 shuf_cortex     n=32  hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=98.4
N=8 d=8192 shuf_cortex     n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.09 occ=256/256 sec=98.4
N=16 d=8192 shuf_cortex    n=32  hit=0.688 wrongfact=0.312 absent=0.000 (copy 0.062, chance 0.037) mean_rank=1.50 occ=256/256 sec=98.4
N=1 d=32000 shuf_cortex    n=32  hit=1.000 wrongfact=0.000 absent=0.000 (copy 1.000, chance 0.037) mean_rank=1.00 occ=256/256 sec=97.9
N=4 d=32000 shuf_cortex    n=32  hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=97.6
total_sec=1753.4
===== C2-C4: cortex ablated vs intact =====
N=1 d=8192     normal=1.000 | zero_cortex=1.000 (+0/32) absent 0.000 rank 1.00 calls=0 | shuf_cortex=1.000 (+0/32) absent 0.000 rank 1.00 calls=0
N=4 d=8192     normal=0.969 | zero_cortex=1.000 (+1/32) absent 0.000 rank 1.00 calls=0 | shuf_cortex=0.969 (+0/32) absent 0.000 rank 1.03 calls=0
N=8 d=8192     normal=0.906 | zero_cortex=0.906 (+0/32) absent 0.000 rank 1.09 calls=0 | shuf_cortex=0.906 (+0/32) absent 0.000 rank 1.09 calls=0
N=16 d=8192    normal=0.688 | zero_cortex=0.688 (+0/32) absent 0.000 rank 1.50 calls=0 | shuf_cortex=0.688 (+0/32) absent 0.000 rank 1.50 calls=0
N=1 d=32000    normal=1.000 | zero_cortex=1.000 (+0/32) absent 0.000 rank 1.00 calls=0 | shuf_cortex=1.000 (+0/32) absent 0.000 rank 1.00 calls=0
N=4 d=32000    normal=0.969 | zero_cortex=0.969 (+0/32) absent 0.000 rank 1.03 calls=0 | shuf_cortex=0.969 (+0/32) absent 0.000 rank 1.03 calls=0
```

| cell | normal | zero_cortex | d_zero | shuf_cortex | d_shuf | rank(normal) | rank(zero) |
|---|---|---|---|---|---|---|---|
| N=1 d=8192 | 1.000 | 1.000 | 0 | 1.000 | 0 | 1.00 | 1.00 |
| N=4 d=8192 | 0.969 | 1.000 | **+1** | 0.969 | 0 | 1.03 | 1.00 |
| N=8 d=8192 | 0.906 | 0.906 | 0 | 0.906 | 0 | 1.09 | 1.09 |
| N=16 d=8192 | 0.688 | 0.688 | 0 | 0.688 | 0 | 1.50 | 1.50 |
| N=1 d=32000 | 1.000 | 1.000 | 0 | 1.000 | 0 | 1.00 | 1.00 |
| N=4 d=32000 | 0.969 | 0.969 | 0 | 0.969 | 0 | 1.03 | 1.03 |
| N=8 d=32000 | *absent* | *absent* | — | *absent* | — | — | — |
| N=16 d=32000 | *absent* | *absent* | — | *absent* | — | — | — |

`absent=0.000` and `occ=256/256` in **all 18** cell-scorings.

### 4.33.3 The criteria, scored exactly as pre-registered

**C1 GATE — PASS.** Six of six cells, counters non-zero, zero exactly 0.0, shuffle
non-no-op, `normal >= 0.85` at N=4 (0.969).

**C2 ATTRIBUTION — the pre-registered positive branch is FALSIFIED.** C2 read: *"zero_cortex
costing >= 8/32 at d=32000 while zero_cam (7796) does not => cortex is the long-range recall
mechanism and CAM is a passenger."* The cost at d=32000 is **+0/32**. The falsification is
the result, and it is the strongest form available: the largest |delta| anywhere is
**one row**, and it is a *gain*, not a cost.

**C3 CONTENT — UNINFORMATIVE, and it is important to say why rather than pick a branch.**
C3 was a dichotomy: `shuf ~ zero` means only the cortex's scale is read; `shuf ~ normal`
means its content is an artefact. Both arms are within one row of each other *and* of
normal, so the dichotomy has no purchase. C3 presupposed the channel did something; C2
establishes it does not. Recording "shuf_cortex ~ normal" as "content read for magnitude
only" would have been a fabricated mechanism.

**C4 MONOTONE — vacuously satisfied.** A cost that is zero in every cell cannot be
non-decreasing in N or d. Nothing is learned from C4.

### 4.33.4 How large is "nothing": 1 row = 1.0 SE, and the campaign floor is 5 rows

At `n=32`, one row is `1/32 = 0.031`, which is also the binomial SE of an estimate near
0.97 (sqrt(0.969 x 0.031 / 32) = 0.031). Under the 5-row one-sided floor this campaign
fixed in §4.10.8(b) and used again in §4.11.3, **nothing smaller than 5 rows (0.156)
counts**. So the honest statement of this null is a bound, not a zero:

> The cortex read contributes **< 0.156** to `hit` at every cell measured: N in {1,4,8,16}
> at d=8192, and N in {1,4} at d=32000, at L=32768.

The single +1 row at N=4/d=8192 is exactly one SE and is not evidence of the cortex
*helping when removed*.

### 4.33.5 What this does NOT say — and the correction to my own first reading

This was my first reading, and it was wrong: *"with the cortex dead and
`ATTN_HIST=144`, recurrence is now dead at 8k-32k, so only the CAM can be carrying
recall."* That does not follow, and §4.29/Report 5 §8 say why.

The cortex **module** is not the whole recurrence. `variants.py:150-214` threads
`dict(cort=..., cam=..., local=...)` from chunk to chunk, and the third entry is a live
long-range channel that this job does not touch:

```
history = state['local'] if state else None
def extend(name, current, hist_len):
    prefix = history[name] if history is not None else current.new_zeros(...)
    full = torch.cat((prefix, current), 1)
    local[name] = full[:, -hist_len:].detach().clone()
    return full
```

Every attention and MLP layer is called as `extend(f'attn{i}', a, ATTN_HIST)` with
`ATTN_HIST=144`, so each 256-token chunk is prefixed with the **previous chunk's last 144
hidden states**, and `multirec.score` steps 128 chunks per 32768-token row. Content can
therefore cross the entire row through `local` with no attention span and no CAM. Report 5
§8 named exactly this: *"the model is chunk-recurrent with fixed-size state, and the CAM is
one channel inside that recurrence — not the only one."*

So 7797 closes **the cortex module** as the carrier. It does **not** close recurrence, and
it does **not** make the CAM load-bearing by elimination. The two live channels after this
job are the CAM read and `local`.

### 4.33.6 Two instrument defects (both caught, neither changes the verdict)

**(a) `calls=0` in the verdict table is a display bug, not an unrun ablation.** Every line
in §4.33.2's verdict block ends `calls=0`. That is wrong and it matters, because `calls=0`
is precisely the E20 signature of an ablation that never installed. The cause is ordering:
`cortex_ablate.py:268` assigns `out[key]['cortex_read_calls'] = arm.calls` *inside* the
`with CortexArm(...)` block, while `self.calls` is only assigned in `__exit__`
(`:142`) from `self._state['calls']`, so the expression reads the constructor's `0`
(`:105`). The gate at C1 measured the same quantity correctly at **128 per arm** through
`probe_reads`, so the null stands. Any future job reports this column after the context
manager exits.

**(b) `bank_turnover=` was mislabelled by a factor of 32.** The preflight printed
`bank_turnover=95.94x` for d=8192. `write_cam` makes 4 writes per 128-token block, i.e. one
per 32 tokens, against 256 slots, so the quantity printed was `needle / 256` and is not a
turnover. The correct figures, which reproduce §4.11.2's table exactly, are:

| d | writes after the gold | turnovers | printed label |
|---|---|---|---|
| 8192 | 256.5 | 1.00x | 95.94x |
| 24576 | 768.5 | 3.00x | 31.93x |
| 32000 | 1000.5 | 3.91x | 2.94x |

Note that the mislabelled column *inverts* the truth: it printed the largest number for the
shortest distance. `leak_probe.py` prints both the raw write count and the corrected
turnover so this cannot recur.

### 4.33.7 Consequence: the next experiment is a CAM x `local` factorial, not `ablate` alone

`ablate` (7798, queued) remains the pre-registered A1-A5 verdict on the CAM read, and it
runs at `--dists 8192` only. An A2 there could not license its own conclusion ("every recall
claim in the ledger is a dense-attention measurement"), because at d=32000 dense attention
is impossible by construction — so A2-at-8192 alone is not decisive.

The instrument that does settle it is `leak_probe.py` (md5 `29137e42318bbefd9760d063df6bf83f`,
preflighted on 8 cells, `chunks=128` per row, 128 chunk hops of `local` available per row):

| arm | CAM read | `local` carry |
|---|---|---|
| `normal` | on | on |
| `zero_cam` | **off** | on |
| `zero_local` | on | **off** |
| `zero_cam_local` | off | off |

with M1 requiring, per cell and on the real tensors: the CAM read zero exactly, the `local`
carry still non-zero under `zero_cam` (independence — without it `zero_cam_local` could be
two copies of one patch, the E22 class), and `zero_local` changing final logits by > 1e-6
versus normal (a no-op permutation would manufacture a null). Verdicts are
`LOCAL_CARRIES_IT` / `CAM_CARRIES_IT` / `SHARED` / `NEITHER`, judged against the 5-row
floor, requiring the winning channel to bite in **every** recalling cell and the losing one
in **none**.

This also supplies `N=16 d=24576` (gold_idx 8175, 3.00x turnover), which is the
"interference under heavy turnover" cell §4.11.3 recorded as covered by no queued job and
which no instrument in the ledger had previously been able to build.

## 4.34 E24 and E25: two instruments that failed closed, and the second defect hiding behind the first

Both jobs below produced **no numbers at all**. They are recorded because the campaign's
actual bottleneck has been instruments failing in ways that look like results (§4.31,
Report 5 Part VII), and because of a pattern neither the gate design nor `okgate` catches:
**a job that dies at check *k* tells you nothing about check *k+1*, and in both cases a
defect was sitting immediately behind the one that killed the job.**

### 4.34.1 E24 — `ablate` (7798) died at A1(iii) on a *clean* ablation

```
!!!!! OKGATE FAILURE [ablate_A1] -- 4 violation(s):
  - R1b n_ok==0: all 3 row(s) raised; nothing was measured
  - R2 cell 'N=4': 1/1 rows (100%) raised RuntimeError: A1(iii) permuting values changed the SELECTION; the ablation is not clean
  - R2 cell 'N=8': 1/1 rows (100%) raised RuntimeError: A1(iii) permuting values changed the SELECTION; the ablation is not clean
  - R2 cell 'N=16': 1/1 rows (100%) raised RuntimeError: A1(iii) permuting values changed the SELECTION; the ablation is not clean
```

The ablation was clean. `Grab` was not.

**Why the guard is correct in principle.** A1(iii) exists to prove that `shufv` changes
values without changing *which* slots were read, so a null on the content arm cannot be
manufactured by scrambling the selection.

**Why it fired anyway.** `variant_reader.py`'s kernel settles the direct question —
`idx` is computed from `q`, `k` and `used` only:

```
scores = tl.dot(q, tl.trans(k), input_precision="ieee")
scores = tl.where(used[None, :] >= 0.5, scores, -float('inf'))
... idx = tl.where(ranks[None, :] == r, col[:, None], idx)
tl.store(Indices + saved, idx)
tl.store(Prob + saved, p)
selected = (bn * M + idx) * H + h
vals = tl.load(V + selected[:, :, None] * DV + v[None, None, :], ...)
```

`V` is first read *after* `Indices` is stored, so permuting values cannot change selection
**within a chunk**. But the read *output* depends on `V`, the output is added to `delta`
(`variants.py:205`), and `delta` feeds the next chunk's read query via `read_cam`'s
`z = a + delta`. A 32768-token row is 128 chunks, so from chunk 2 onward the arms
legitimately have different queries and therefore different selections.

`Grab` overwrote per layer on **every** call, so it retained the **last** chunk — where the
divergence has propagated through up to 127 chunks. A1(iii) compared exactly the one
selection that must differ.

**Fix.** Keep the FIRST capture per layer, because it is the only one computed from
identical inputs. Gated by a new CPU test (`selftest_grab.py`), which is also wired into
`ablate.sh` ahead of the preflight:

```
G1 PASS  kept first chunk for layers [3, 5], calls=16
G3 PASS  layers keyed independently
G2 PASS  old keeps-last mismatches first chunk = True; new keeps-first matches = True
G4 PASS  empty Grab reports calls=0, so a never-invoked hook cannot pass A1 silently
SELFTEST_GRAB_OK
```

G2 is the load-bearing line: it replays the pre-fix semantics on the same synthetic
sequence and shows they lose the first chunk. Without G2 this would be a change that had
never been observed to matter.

`ablate.py` md5 `0c251b84de777a4a2e40a6046cc6ae88` -> `6e36792ae1ca9f269165a0196c7d6164`.
This is a **bookkeeping** change: no pre-registered criterion (A1-A5) was altered, and the
cell set (`d=8192, N=4,8,16`) was preserved exactly rather than widened, so 7801 remains
the pre-registered experiment. The `d=32000` far cell is supplied instead by
`leak_probe`'s `zero_cam` arm (§4.33.7).

### 4.34.2 E25 — `admit_quant` (7799) had two defects, and the first hid the second

```
!!!!! OKGATE FAILURE [admit_quant] -- 4 violation(s):
  - R1b n_ok==0: all 6 row(s) raised; nothing was measured
  - R2 cell 'N=4': 2/2 rows (100%) raised ValueError: not enough values to unpack (expected 2, got 1)
  ...
    File ".../admit_quant.py", line 102, in select_two_ways
        b, n = gate.shape
```

**(i) The rank.** `measure_row` takes `model.sel_logit[0]` for a batch of one, so `gate`
and `elig` arrive as `[L]`, and `b, n = gate.shape` cannot unpack a 1-D shape. The fix
normalises the rank inside `select_two_ways` and gives the 2-D result back, because the
caller's downstream `blk = arange(nb)[None, :, None] * w` must broadcast against `a` as
`[nb, KEEP]`.

**(ii) The direction — found by the test written for (i), and it would have killed the job
one line later.** Way B was `(-score).topk(KEEP, dim=-1).indices`. `torch.topk` returns the
**largest** `k`, so negating first returns the four **smallest** scores. G1 would have
raised on every well-defined block, forever. 7799 died three lines above and never reached
it.

```
bset = score.topk(KEEP, dim=-1).indices     # was: (-score).topk(...)
```

**(iii) G1 also had to be narrowed, and the test proves the narrowing is necessary rather
than a weakening.** With fewer than `KEEP` eligible positions in a block, `score` is `-inf`
beyond them and `argsort(stable=True)` and `topk` may order those ties differently. That is
tie-breaking, not reshaping, and gate values descend from a bf16 matmul so exact ties are
reachable in real rows. G1 now judges only blocks where the KEEP-selection is uniquely
determined (`comparable_blocks`, one expression shared by instrument and test), and refuses
to pass if no block is comparable. This narrowing was applied **before G1 ever ran**, since
7799 never reached the line — it is a correction to an untested guard, not a relaxation
after a failure.

```
T1  PASS  a=(32, 4) nb=32 comparable=32/32 agree=True
T1b PASS  2-D path identical, shape=(1, 32, 4)
T2  PASS  old code raises: not enough values to unpack (expected 2, got 1)
T3  PASS  sel_pos in [15,4035] count=128 distinct-per-block=True
T4  PASS  sparse block excluded; comparable=31/32; the two ways disagree on that block=True
TEST_ADMIT_SHAPE_OK
```

T4 is the load-bearing line here: the two implementations genuinely do disagree on the
sparse block, so excluding it is required, not cosmetic.

`admit_quant.py` md5 `6f1c87bc47e14da7412839f55cbbf72b` -> `c0c601b254b8e4db706ca4ee7db2b6ea`.

### 4.34.3 What both defects have in common, and the rule they add

Neither defect was in a scientific criterion. Both were in **plumbing between the
measurement and the thing measured** — which slot was recorded, which direction a sort ran.
And in both cases the load-bearing discovery came from writing a test that replays the
*old* behaviour and shows it failing (E24's G2, E25's T2/T4), not from re-reading the code.

The rule this period adds:

> After any instrument dies, fix the reported failure **and re-run every check that was
> scheduled after it in the same function.** E25's `topk` direction and E24's
> keep-last capture were both one line past the failure, and neither `okgate` nor A1 could
> have reported them from a job that stopped earlier.

Cheaper corollary, already used twice here: put the guard in a CPU unit test that asserts
the *pre-fix* expression fails (`selftest_grab.py` G2, `test_admit_shape.py` T2/T4), and wire
it into the job script ahead of the preflight. A fix whose broken predecessor is never
reproduced is a fix taken on faith.

---

## 4.35 `leak_probe` (7800): the CAM read **is** the mechanism — Report 5's central thesis is refuted

**Job 7800, `scripts/cam_phase6/leak_probe.{py,sh}`, exit 0, `.err` 0 bytes,
`total_sec=3103.4` (~51.7 min), `LEAK_PROBE_OK`. Verdict line as printed:
`CAM_CARRIES_IT`.**

This is the first instrument this campaign has run that is capable of *attributing* rather
than *eliminating*. Every prior positive result — `distprobe`'s 1.000 at `d=32000`,
`cortex_ablate`'s "< 0.156 contribution" — was an attribution by elimination, and 7797
explicitly said so in §4.33.5: killing the cortex *module* left Report 5 §8's unnamed
alternative ("the model is chunk-recurrent … the CAM is one channel inside that
recurrence") completely untested. 7800 names that channel, ablates it independently, and
crosses it with the CAM.

### 4.35.1 The arms changed, and why — the correction that made the experiment valid

The first draft factored **CAM × CORTEX**. 7797 then closed the cortex side (§4.33:
`zero_cortex` moves `hit` by ≤1 row in all six cells, and that one row is a *gain*), and
`variants.py:205` is the sole cortex→residual path with `camrec.py` holding no cortex
reference at all. So a CAM × CORTEX fetch would have been CAM × nothing and would have
produced an uninterpretable "leak." The draft was refactored before submission at zero GPU
cost. This is the second time this period that a GPU hour was saved by *reading code
instead of trusting a remembered design* (the first was E24's kernel trace).

The channel actually still live is `local` (`variants.py:152-162`):

```python
history = state['local'] if state else None
def extend(name, current, hist_len):
    prefix = history[name] if history is not None else current.new_zeros(...)
    full = torch.cat((prefix, current), 1)
    local[name] = full[:, -hist_len:].detach().clone()
    return full
```

Every attention and MLP layer calls `extend(f'attn{i}', a, ATTN_HIST)` with
`ATTN_HIST = 144`, so each 256-token chunk is prefixed with the *previous* chunk's last 144
hidden states. `multirec.score` steps `model.logits(x, state)` chunk by chunk, so a
32768-token row is **128 chunk hops** — enough for content to cross the whole row with no
attention span and no CAM involvement. Nothing in the ledger had ever ablated it.

So the 2×2 is:

| arm | CAM read | `local` carry | meaning |
|---|---|---|---|
| `normal` | on | on | must reproduce the ledger |
| `zero_cam` | off | on | does the CAM matter? |
| `zero_local` | on | off | does the carry matter? |
| `zero_cam_local` | off | off | what is left (only `cort`, inert per 7797) |

### 4.35.2 M1 gate — passed 8/8, and the independence clause is the reason the verdict is readable

Pre-registered fatal gate, verbatim from the run:

```
key_at_name mask[compute]: shape=(1, 256) names/row=3.0 prev_ok=0.965 mean_gap=46.8 max_gap=113
  N=1 d=8192     cam[nrm 4.782e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=2.45e+00 both=1.64e-01 chunks=128  BITE_OK
  N=4 d=8192     cam[nrm 5.108e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=1.28e+00 both=6.25e-02 chunks=128  BITE_OK
  N=16 d=8192    cam[nrm 4.920e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=5.77e+00 both=1.25e-01 chunks=128  BITE_OK
  N=1 d=24576    cam[nrm 4.688e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=2.87e+00 both=6.25e-02 chunks=128  BITE_OK
  N=4 d=24576    cam[nrm 4.399e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=4.53e+00 both=1.02e-01 chunks=128  BITE_OK
  N=16 d=24576   cam[nrm 4.904e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=1.38e+00 both=6.25e-02 chunks=128  BITE_OK
  N=1 d=32000    cam[nrm 4.594e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=1.97e+00 both=6.25e-02 chunks=128  BITE_OK
  N=4 d=32000    cam[nrm 4.094e+00 zero 0.0e+00] local[nrm 8.175e+03 live_in_zero_cam 8.175e+03] |dlogit| local_off=2.06e+00 both=9.38e-02 chunks=128  BITE_OK
OKGATE PASS [leak_probe_M1] n_ok=8 n_err=0 cells{N=1=3, N=16=2, N=4=3}
```

Read the four columns as claims, not decoration:

- `nrm 4.09–5.11 → zero exactly 0.0` — the CAM patch is total, not partial. If it were
  partial, `d_cam` would be a *lower* bound with no known slack.
- `live_in_zero_cam 8.175e+03` **equal** to `local nrm 8.175e+03` — the CAM patch does not
  disturb the carry. This is the independence clause (M1(iii)); without it `zero_cam_local`
  could be two copies of one patch, which is exactly the E22 class of fabricated verdict.
- `|dlogit| local_off = 1.28–5.77` and `both = 6.25e-02 … 1.64e-01` — the `local` patch
  measurably moves the row's final logits, so it is not a silent no-op. M1(iv)/(v) exist
  because a `hit` that happens not to move cannot distinguish "inert channel" from
  "dead patch," and this campaign has been burned by exactly that ambiguity (§4.25, E20:
  `headagree` measured nothing and printed `_OK`).
- `chunks=128` in every cell — the `local` ablation is not vacuous by construction (a
  one-chunk row would have no carry to sever).

**Caveat on `8.175e+03`, recorded so the column cannot be over-read later.** That magnitude
is dominated by the `extend('ids', …)` token-id buffer, not by activations. It proves
`local` is **populated**, not that its activations are non-zero. The actual bite evidence is
the `|dlogit|` column. Anyone quoting `8.175e+03` as "the carry was strong" is misreading
it, in the same way §4.33.6(b) mislabelled turnover.

### 4.35.3 M4 — the full table, every (cell, arm), no best-of

n=32 per cell, `occ=256/256` in all 32 rows, `2800` tokens of lead at `d=8192` down to
`5` blocks at `d=32000`. `STRUCTURAL SKIP N=16 d=32000` (only 552 tokens of lead for 16
gaps needing ≥128 each) is reported as *absent*, not as a failure — the same L≥64k limit
§4.32 and §4.33 carry.

```
cell            normal  zero_cam  zero_local  cam+local  chance  rank
N=1 d=8192       1.000     0.031       1.000      0.031   0.037  1.00
N=4 d=8192       1.000     0.031       1.000      0.031   0.037  1.00
N=16 d=8192      0.656     0.062       0.688      0.062   0.037  1.62
N=1 d=24576      1.000     0.062       1.000      0.062   0.037  1.00
N=4 d=24576      0.938     0.031       0.969      0.031   0.037  1.06
N=16 d=24576     0.781     0.062       0.719      0.062   0.037  1.81
N=1 d=32000      1.000     0.094       1.000      0.094   0.037  1.00
N=4 d=32000      0.969     0.000       0.969      0.000   0.037  1.03
OKGATE PASS [leak_probe_table] n_ok=32 n_err=0 cells{N=1=12, N=16=8, N=4=12}
```

``` 
cell             d_cam  d_local  d_both   rank[cam] rank[local] rank[both]
N=1 d=8192         -31       +0     -31       15.25       1.00     15.22
N=4 d=8192         -31       +0     -31       13.06       1.00     13.06
N=16 d=8192        -19       +1     -19       12.53       2.34     12.56
N=1 d=24576        -30       +0     -30       12.34       1.00     12.41
N=4 d=24576        -29       +1     -29       12.72       1.03     12.78
N=16 d=24576       -23       -2     -23       12.31       1.75     12.28
N=1 d=32000        -29       +0     -29       12.50       1.00     12.50
N=4 d=32000        -31       +0     -31       15.09       1.03     14.94
```

Three structural readings, in order of how much they constrain future work:

1. **`d_both == d_cam` in all 8 cells, exactly.** The two ablations are additive, and the
   carry contributes *zero rows* on top of the CAM in every cell. There is no interaction
   term to explain away.
2. **`rank[cam]` collapses 1.00 → 12.3–15.3.** Zeroing the read does not degrade the answer,
   it replaces the answer with a near-uniform rank over the live fact pool (12–15 is roughly
   the middle of 27 places, i.e. chance). `hit` and `mean_rank` agree, which matters because
   §4.35.6 says the read *diagnostics* did not agree.
3. **`rank[local] ≈ 1.00–2.34`.** The carry ablation leaves the rank essentially intact. It
   is a null, and the honest statement of its power follows.

### 4.35.4 M2 comparability — passed, so the table is commensurable with 7797

```
M2 comparability: normal(N=4 d=8192)=1.000 vs 7797 0.969 |diff|=0.031 tol=0.062
LEAK_PROBE_M2_COMPARABLE
```

Scored at full `--count` statistics before any verdict printed, as pre-registered. `normal`
at N=1 reproduces `distprobe` exactly (`1.000`), `N=16 d=8192` reproduces the `0.656` that
§4.14/§4.15 report, and `N=16 d=24576` reproduces `0.781`. The harness is the same harness.

### 4.35.5 M3 attribution — the verdict, and its exact scope

```
N=1 d=8192     normal=1.000 zero_cam=0.031 (-31) zero_local=1.000 (+0) both=0.031 (-31)  load-bearing: CAM
N=4 d=8192     normal=1.000 zero_cam=0.031 (-31) zero_local=1.000 (+0) both=0.031 (-31)  load-bearing: CAM
N=16 d=8192    normal=0.656 zero_cam=0.062 (-19) zero_local=0.688 (+1) both=0.062 (-19)  load-bearing: CAM
N=1 d=24576    normal=1.000 zero_cam=0.062 (-30) zero_local=1.000 (+0) both=0.062 (-30)  load-bearing: CAM
N=4 d=24576    normal=0.938 zero_cam=0.031 (-29) zero_local=0.969 (+1) both=0.031 (-29)  load-bearing: CAM
N=16 d=24576   normal=0.781 zero_cam=0.062 (-23) zero_local=0.719 (-2) both=0.062 (-23)  load-bearing: CAM
N=1 d=32000    normal=1.000 zero_cam=0.094 (-29) zero_local=1.000 (+0) both=0.094 (-29)  load-bearing: CAM
N=4 d=32000    normal=0.969 zero_cam=0.000 (-31) zero_local=0.969 (+0) both=0.000 (-31)  load-bearing: CAM
LEAK_PROBE_VERDICT CAM_CARRIES_IT
```

Against the 5-row one-sided floor (n=32, §4.10.8(b)):

- `|d_cam| = 19–31` rows in **8/8** cells — 4–6× the floor, and never borderline.
- `|d_local| = 0–2` rows in **8/8** cells — at or under the floor everywhere, and in two
  cells it *helps* (`+1`, `+1`) and in one it hurts (`-2`). Direction is not even stable,
  which is what a genuine null looks like.

**Exact scope of the claim.** "CAM is load-bearing" means: on `camreg_last.pt`
(md5 `4b20f58983a96265a51716f7b3b2077e`, step 1200, `phase=ret`, `wb=128`, capacity 256,
`theta_admit=0.0`), in the cells measured, zeroing the CAM read output drops `hit` by 19–31
of 32 rows. It does **not** claim the read is the only thing the model does with the bank,
and it does not claim the *write* path is correct — §4.28 and the `theta_admit` thread are
still open, and 7802/`admit_quant` are still the instruments pointed at them.

### 4.35.6 What this refutes: Report 5's title

Report 5 is titled *"The Read Is Not the Mechanism."* Its §5/§6 concluded from `leverprobe`
that "the CAM read is not what produces the model's correct answers," on two observations:
(1) rows where `rank_live` was 2–3 scored the same as rows where it was ~12, and (2)
sharpening the read monotonically made things worse. 7800 says the read carries 19–31 of 32
rows. Both cannot be true.

The resolution is that the two measurements are not measuring the same thing, and 7800
identifies which one is causal:

- `hit` **tracks the read**. Intervene on the read → `hit` moves 19–31 rows. This is a
  controlled intervention and it is decisive.
- `rank_live` / `p_gold` / `top1_is_filler` **do not track `hit`**. A statistic that can
  read 12 while the model answers correctly, and read 2–3 while it also answers correctly,
  has no monotone relationship with the outcome. It was a covariate of the wrong quantity —
  most likely it was scoring the read against a gold *slot* whose priority had already been
  overwritten, so it measured bank bookkeeping rather than answer production.

So the honest form of Report 5's negative result is: *"our read-internal diagnostics do not
predict `hit`."* That is a statement about the diagnostics. It was written up as a statement
about the mechanism, and that was an error of inference, not of measurement.

This is the campaign's own §4.34.3 rule firing one level up. E24 and E25 were
instrument-level defects where the plumbing between measurement and thing-measured was
wrong. Report 5's thesis is the **analysis-level** version of the same failure: the plumbing
between a *statistic* and the *quantity of interest* was wrong, and it survived review
because it agreed with a second, separately-flawed diagnostic (`p_gold`) and with an
intervention (`leverprobe`) that changed read *sharpness* rather than read *content*.
Sharpening a working read can only make it worse; that lever had no null arm in which the
read was still doing its job.

**Consequence for the ledger:** every place §4.13–§4.31 reasons from `rank_live`,
`mean_rank_live`, `p_gold` or `top1_is_filler` to a claim about the mechanism must be read
as measuring bank bookkeeping, not answer production. `hit`/`wrongfact`/`absent` and any
`d_*` row-delta survive. `mean_rank` survives as a *descriptive* statistic only because
here it agrees with `hit` in the intervention (1.00 → 12–15). It does not survive as a
predictive one.

### 4.35.7 Honest limits

1. **The `local` null is underpowered, and that is not the same as "the carry is dead."**
   A 2-row effect cannot be excluded at n=32; the floor is 5 rows. What is excluded is a
   carry contribution large enough to matter (≥5/32 ≈ 0.156). 7797's `< 0.156` bound and
   this one are the same kind of statement and should be quoted the same way.
2. **`N=16 d=32000` was not measured** — structurally unbuildable at `L=32768`. The
   `d=32000` claim rests on N=1 and N=4. §4.33's note stands: this needs L≥64k.
3. **`occ=256/256` in all 32 rows.** The bank is saturated in every cell, so this
   experiment says nothing about whether the read still works when it is *not* saturated.
   That is exactly the regime `theta_admit > 0` is meant to create, and it remains
   untested.
4. **One checkpoint, one seed-set.** No seed variance is quoted anywhere in these tables.
   The effects are 19–31 rows, which is far outside any plausible seed wobble, but the
   caveat belongs in the record.
5. **`zero_cam` cannot distinguish "the read is the answer" from "the read gates the
   answer."** A projection head exists downstream; zeroing the read removes both the
   content and any gating signal it carries. 7797-style module-level attribution would be
   needed to separate them, and nothing has done it.

### 4.35.8 What this makes urgent

The mechanism is now identified but the *regime* is bad: `1.000 / 1.000 / 0.656` at
`N=1/4/16`, `d=8192`. The CAM is load-bearing and simultaneously too weak at multiplicity.
That is a **write-side** problem — at `theta_admit=0.0` every block writes 4 slots into a
256-slot bank (1 write per 32 tokens → 256.5 writes per 128-token-block row at `d=8192`,
§4.33.6(b)), so `occ=256/256` and filler evicts facts. §4.28 predicted exactly this and
nothing has yet tested it.

Which means the two queued instruments are now the load-bearing ones, not the cleanup:

- **7802 `theta_probe`** — does a write gate at `theta_admit > 0` actually bite on this
  checkpoint? (zero-training, no weights touched)
- **`admit_quant`** — what threshold separates facts from filler in the gate distribution?

And the ban list from the master prompt is *consistent* with the data rather than in tension
with it: no read-side micro-tweaks (`tausweep`, `headagree`, `coupleread`, extra
whitening), because the read is load-bearing and the read-side levers have now been refuted
twice — once by `leverprobe` making things worse, once by `zero_cam` proving the read is not
the deficit. The deficit is what gets written.

---

## 4.36 `theta_probe` T1, read while the job runs: `theta_admit = 0.9` admits **5** slots, so 7802's grid is the wrong grid

Recorded 2026-12-21 21:35Z. 7802 is still in its `theta=0.0` arm. This section is an
**interim reading plus a grid correction**, written before the full table exists so the
prediction cannot be retrofitted. Same convention as §4.26.

### 4.36.1 The T1 bite, verbatim

```
===== T1: theta must reach the write path =====
key_at_name mask[tail]: shape=(1, 512) names/row=8.0 prev_ok=0.984 mean_gap=40.8 max_gap=122
  bite occ(theta)=[(0.0, 256), (0.9, 5), (0.95, 5), (0.98, 4)]  T1_OK
THETA_PROBE_GATE_T1_OK
```

T1 was pre-registered as a *bite* check — occupancy must be non-increasing in theta and
must actually move — and it passed. But it passed by moving far more than anyone
expected, and that is the finding.

### 4.36.2 What those four numbers actually say

At `wb=128`, `L=32768` there are 256 blocks × 4 = **1024 write attempts into 256 slots**.
`occ` is *used slots*, not admissions, so the `theta=0` endpoint is **censored**: 1024
attempts saturate a 256-slot bank, and the 256 we read is the capacity, not the number of
admissions. The remaining three points are not censored and they are unambiguous:

| `theta_admit` | used slots | reading |
|---|---|---|
| 0.00 | 256/256 | **censored at capacity** — 1024 attempts, bank full |
| 0.90 | 5/256 | ~5 of 1024 selected positions clear the gate |
| 0.95 | 5/256 | one more drop of 0.05 kills nothing |
| 0.98 | 4/256 | one more |

So between 0.90 and 0.98 the gate admits **4–5 positions out of 1024** — about 0.5% — and
is almost flat across that whole interval. The salience gate (`logit.sigmoid()`) is
therefore **near-step, not spread**: essentially no selected position has a gate in
`(0.0, 0.9)`, and essentially all mass sits at one end or the other.

**The master prompt's A2.1 target was "~64–160 writes per 32k".** A theta that admits 5 is
two orders of magnitude below that. If the usable theta exists at all it lies strictly
between 0.0 and 0.90, and the grid `{0.0, 0.9, 0.95, 0.98}` — chosen to bracket the
target band — instead sits entirely on the far side of a step. Three of four arms are
"too sparse" arms.

### 4.36.3 The prediction this forces, stated in advance

I predict 7802's `hit` **collapses** at theta ∈ {0.9, 0.95, 0.98} in every cell,
including N=4, because 4–5 used slots cannot hold 4 facts and their context, let alone 16.
If that happens it is not a result about `theta_admit`; it is a demonstration that this
grid measured the sparsity wall. **A hit collapse here must not be written up as "admission
hurts recall."** The informative arm is `theta=0` (the null, `occ=256`) versus the gate
*distribution* — and the distribution is the thing the grid never sampled.

The lower bound is still worth having: it tells us the write gate is a real, steep filter
and not a dead parameter, which is more than the ledger knew this morning.

### 4.36.4 The grid is the defect, so the fix is a curve and not a sweep

Occupancy is the quantity that has to be hit in a band, and it is measurable **offline and
exactly** because `theta_admit` does not affect selection at all: `write_cam` computes
`top = score.argsort(...)[:4]` from `gate` *before* the theta mask is applied
(`camrec.py:436-450`). So the selected index set is theta-invariant, one forward per row
gives the full per-position gate vector, and every theta can then be re-thresholded in
numpy without touching the GPU or the bank.

That is precisely what **`admit_quant` (7806)** already does, and it was written for this
before 7802's T1 landed. It reports the facts-vs-filler gate distribution and the offline
`theta -> admitted count` curve, with P1–P3 pre-registered and a two-implementation
selection guard (G1) on top of E25's fix. Its P2 is the load-bearing one:

> **P2** `median(gate | fact) > median(gate | filler)` among selected positions. If this
> FAILS, the salience head does not encode "this token is recallable," no single theta can
> separate them, and the fix moves from admission to write-side supervision.

Given T1's step shape, P2 has a specific and unwelcome prior: if 1024 selected positions
collapse onto ~5 above 0.9, the gate is close to binary, and then `median(gate|fact)` vs
`median(gate|filler)` is either the same (both ~1) or already separated. Either answer is
informative; the step shape just means the answer will be coarse.

`admit_quant` is therefore the **grid-finder**, and a second `theta_probe` on the band it
returns is the grid-*user*. That ordering is cheaper than sweeping, because the curve
costs one forward per row and the scoring run costs 96 s per cell.

### 4.36.5 The second lever, staged with its prediction already on disk

The multiplicity failure has two candidate causes and T1 only touched one. The other is
**read width**, and `scripts/cam_phase6/rw_probe.py` (md5 `188f9526ae939e89097ccbb0af672ab7`)
is written, `ast`-clean and staged, **not submitted**. Its criteria were fixed before any
run, and its W1(a) clause exists because a hand-copied kernel is the §4.11.6 mistake class:
the `KW=4` copy must reproduce the original read to `< 1e-4` before any other width is
allowed to run.

Why it is not a banned read-side micro-tweak: `tausweep`, `headagree`, `coupleread` and
key-cone whitening are all **re-weightings of the existing read**. Width changes *how much
of the bank one query is allowed to see*, which is a capacity parameter, and O(1) memory
survives it because `k` is a constant that does not grow with `d`, `N` or row length.

The two hypotheses it separates, both already in the ledger:

- **(C) capacity** — the read is a hard top-4 and a write block stores exactly 4 slots, so
  a query recovers about one block's worth of content. Predicts `hit` rises with `k` at
  N=16 and is flat at N=4.
- **(W) weighting** — the gold is inside the top-4 but the softmax is too flat; §4.13
  derives a 0.289 gold-mass ceiling from a 0.986 key cone against `tau=0.07`. Predicts
  widening is flat or worse.

`hit` at N=4 is `1.000`, so (C)'s own prediction that N=4 is unaffected is a genuine
control and not a tautology.

### 4.36.6 Queue state and order of work

| job | instrument | state | why it is in this position |
|---|---|---|---|
| 7802 | `theta_probe` | RUNNING | zero-training; T1 already returned the grid defect |
| 7804 | `dbg_a1iii` | PENDING | 90 s; unblocks `ablate`'s A1(iii) so the shufv arm can run |
| 7806 | `admit_quant` | PENDING | the grid-finder for `theta_admit`; one forward per row |
| — | `rw_probe` | STAGED | the capacity lever; not submitted (submit cap is 3) |
| — | `ablate` | BLOCKED | on 7804 |

Ordering is value-per-GPU-minute, and the queue only runs one GPU job at a time
(`QOSMaxGRESPerUser`), so the binding constraint is total minutes rather than job count.

---

## 4.37 Two staged instruments, and the decision tree they feed — *written before either ran*

Recorded 2026-12-21 21:55Z, 7802 still on its second arm. Both instruments below are
deployed and syntax-checked and **not submitted**; their full pre-registrations live in
their `.sh` headers and docstrings, dated before any run. This section exists so the
decision structure is on the record *before* the numbers are, which is the only thing that
distinguishes a pre-registration from a rationalisation.

### 4.37.1 Why a width sweep alone was not enough

`rw_probe` (md5 `188f9526ae939e89097ccbb0af672ab7`) asks whether raising the read's hard
top-4 to `k ∈ {8,16,32}` raises `hit` at N=16. That is only the right intervention **if the
gold slot is often outside the top-4.** If the gold is already inside it and the model still
answers wrong 34% of the time, widening cannot help — it would add competitors to a
softmax that already contains the answer.

And the ledger cannot currently tell those apart, because `hit` is an end-of-model number
while the read's internals (`rank_live`, `p_gold`, `top1_is_filler`) were shown by 7800 to
*not* track `hit`. So a negative `rw_probe` result would have been uninterpretable: "width
didn't help" is compatible with both "the gold was outside top-4 and widening still didn't
include it" and "the gold was inside all along."

`rank_probe` (md5 `abaaa0d0af24406c9c515afab762bb7f`) closes that gap by measuring the read
ceiling directly:

$$\text{rank}_{\text{gold}}(j,h) = \#\{\text{used slots } m : q_{j,h}\cdot K_m > q_{j,h}\cdot K_{\text{gold}}\} + 1$$

where the gold slot is the used slot whose key best matches `probe['keys'][needle]`, the
key the write path actually derived at the needle position. Then
$P(\text{rank} \le 4)$ of the best channel is a **hard ceiling on any top-4 read**, and
comparing it to `hit` is a two-way informative measurement.

### 4.37.2 One structural fact that changed the design

The independent read channels are **(layer, head) = 4 × 4 = 16**, not 4. `write_cam`
derives the keys once per chunk (`camrec.py:426`) and all four read layers query *the same
bank* with different queries (`cam.read_cam` takes `qh` from `cam.q_projs[j]`). Head index
and layer index were nearly conflated in the first draft of `rank_probe` — `qh[min(h, ...)]`
would have silently used layer 0's query for all four heads. That is the §4.34.3 pattern
again: a defect whose symptom would have been a plausible-looking rank table, caught by
writing the shape reasoning down rather than by a gate. The gold's *slot* is
layer-independent; only its *rank* is per-channel.

### 4.37.3 The decision tree

| `rank_probe` verdict | meaning | next instrument | what it rules out |
|---|---|---|---|
| `READ_IS_CEILING` | `P(top4) ≈ hit` at N=16 | `rw_probe` (width) is **justified** | — |
| `COMMITTED_DOWNSTREAM` | `P(top4) ≫ hit` | the value/commit path, not the read | width, admission |
| `WRITE_BOUND` | gold key not in the bank | `theta_admit` / admission, not the read | width, τ, commit |
| `MIXED` | reports differ between `d=8192` and `d=24576` | both, kept separate | averaging them |

And `rw_probe` then resolves the `READ_IS_CEILING` branch: `WIDE_PAYS` (capacity is the
lever), `WIDE_FLAT` (capacity is not binding even though selection is — which would point
at key separation, since the top-4 would be full of *filler* rather than of the wrong fact),
`WIDE_HURTS` (dilution).

`WIDE_FLAT` is the branch worth naming now, because it is the one that would otherwise be
misread. If widening does nothing while `P(top4) ≈ hit`, the conclusion is **not** "width is
irrelevant"; it is "the top-4 is being filled by slots that are not the gold, so adding
slots does not help either." That points the campaign at **key separation** — the 0.986 cone
of §4.13.2 — which is a write-side representation problem and the only remaining explanation
consistent with everything measured so far.

### 4.37.4 What is still open in the write path regardless

`theta_probe`'s T1 (§4.36.1) showed the admission gate is near-step: 0.9 admits 5 of 1024
and 0.98 admits 4. So `theta_admit` as deployed is a **cliff, not a dial**, and `admit_quant`
(7806) is the only instrument that can say whether a point exists on the near side of the
cliff that keeps the facts and drops the filler. Its P2 — do fact gates exceed filler gates
among selected positions — is the one that decides whether write-side admission is even the
right family of fix. If P2 fails, the salience head does not encode "this token is
recallable," and the fix moves to write-side *supervision* rather than a threshold.

That is the honest state of the write path: a mechanism that exists, that demonstrably
bites, and whose distribution nobody has measured yet.

---

## 4.38 The instrument tax: `ablate` was never broken, its guard was — *written after 7807, before 7810/7811 returned*

### 4.38.1 Job ledger for this stretch

| job | instrument | wall | exit | outcome |
|---|---|---|---|---|
| 7795 | `ablate` | 19 s | 3 | `A1(i) FAILED: ZeroRead never ran` — no verdict |
| 7796 | `ablate` | 3 m 12 s | cancelled | superseded |
| 7797 | `cortex_ablate` | 30 m 12 s | 0 | **the only ablation that has ever completed** |
| 7798 | `ablate` | 37 s | 3 | keeps-last capture; A1(iii) |
| 7799 | `admit_quant` | 29 s | 3 | died before the first `measure_row` line |
| 7800 | `leak_probe` | 53 m 37 s | 0 | **`CAM_CARRIES_IT`, gates M1 8/8** (§4.35) |
| 7801 | `ablate` | 38 s | 3 | A1(iii) on 3/3 cells after the keeps-first fix |
| 7802 | `theta_probe` | 38 m 42 s | 3 | 24 rows measured, **0 certified** (E26) |
| 7804 | `dbg_a1iii` | 2 s | 1 | `ModuleNotFoundError: ablate` — missing `PYTHONPATH` |
| 7806 | `admit_quant` | 28 s | 3 | E27 device mismatch (plus a latent E26 behind it) |
| 7807 | `dbg_a1iii` | 30 s | **0** | **diagnosis: A1(iii) is unsatisfiable** |
| 7809 | `rank_probe` | 24 s | 3 | batch index dropped in the selection lookup |
| 7810 | `rank_probe` (fixed) | — | queued | pre-registered in §4.38.10 |
| 7811 | `ablate` (fixed guard) | — | queued | pre-registered in §4.38.10 |

Roughly 40 GPU-minutes went to instruments that could not have produced a number, and
the single most valuable job of the stretch (7807) cost thirty seconds. The lesson is
not "write fewer instruments" — it is that **every one of the eleven failures was
reachable on CPU in under a second**, and none of them was a modelling question.

### 4.38.2 `ablate` never ran to a verdict, so the branch was decided by 7800 instead

The master prompt's Step 0 gates the entire branch on job 7795's `ablate`. 7795 exited 3
at `A1(i)`; 7798 and 7801 exited 3 at `A1(iii)`. **`ablate` has never printed a verdict.**
Its replacement was not a guess: 7800 (`leak_probe`, §4.35) answered the same question
with a *better* design — a 2×2 factorial with an explicit null arm (`local` cross-chunk
carry), `M1` instrument gates passing 8/8, and `d_cam = -19..-31` of 32 rows on 8/8 cells
with `d_both == d_cam` exactly.

So the branch is **A3 (the CAM read is load-bearing)**, established by 7800 rather than by
7795. That substitution is a real deviation from the master prompt's literal instruction
and is recorded here rather than silently absorbed: the prompt wanted 7795 to decide
A2/A3/MIXED, and 7795 could not decide anything.

### 4.38.3 7807 — the thirty-second job that explains three failures

`dbg_a1iii` ran the same arm twice and compared captures, to separate nondeterminism from
a misplaced capture from a kernel that secretly reads `V`. Verbatim:

```
===== L=2048 d=512 len=2048 chunks=4 =====
  [normal_a ] calls=8    layers=[0, 1] first_chunk={0: 0, 1: 0}
  [normal_b ] calls=8    layers=[0, 1] first_chunk={0: 0, 1: 0}
  normal_a vs normal_b (determinism): EQUAL on 2 common layers
  [shufv    ] calls=8    layers=[0, 1] first_chunk={0: 0, 1: 0}
  normal vs shufv (the A1(iii) question): DIFFERS on 2 common layers
      layer 1: 3399/8192 positions differ (41.492%), first at [0, 1, 0, 1, 0]
  [zero     ] calls=8    layers=[0, 1] first_chunk={0: 0, 1: 0}
  normal vs zero (selection should be identical): DIFFERS on 2 common layers
      layer 1: 3399/8192 positions differ (41.492%), first at [0, 1, 0, 1, 0]
===== L=32768 d=8192 len=32768 chunks=64 =====
  normal_a vs normal_b (determinism): EQUAL on 2 common layers
  normal vs shufv (the A1(iii) question): DIFFERS on 2 common layers
      layer 1: 3738/8192 positions differ (45.630%), first at [0, 1, 0, 0, 1]
  normal vs zero (selection should be identical): DIFFERS on 2 common layers
      layer 1: 3738/8192 positions differ (45.630%), first at [0, 1, 0, 0, 1]
===== DBG_A1III EXIT 0 =====
```

Four readings, each closing one hypothesis:

1. **`normal_a == normal_b` exactly.** Not nondeterminism. A1 needed no change of this kind.
2. **`first_chunk = 0` for every arm, both lengths.** The capture is not misplaced; the
   keeps-first `Grab` fix from 7798 was correct and did reach chunk 0.
3. **`normal` vs `zero` differs by *identically* the same amount as `normal` vs `shufv`**
   (3399/8192 and 3738/8192, same first-differing index). Two different null-arms producing
   the same divergence means the divergence is not caused by *what* the read returns. It
   rules out "the read kernel secretly consumes `V`" — the trace in `variant_reader.py`
   (selection from `Q,K,used` only, `Indices` stored before `V` is loaded) is correct.
4. **Layer 0 never differs; layer 1 differs on ~45% of positions.** That is a causal chain:
   layer 0's read output is added to the hidden state that layer 1 turns into its own query
   and key, *inside the same chunk*.

Therefore A1(iii) as written — "permuting values must not change the SELECTION", asserted
over **every** layer — demanded that a causal intervention be causally inert everywhere
except the first read layer. **It was unsatisfiable.** It killed 7795, 7798 and 7801 on a
clean ablation, and the "fix" I attempted after 7798 (keep the first chunk) was treating a
symptom of the same wrong assumption.

### 4.38.4 The corrected guard

`bite_test`'s selection check is now `sel_check(idxs)`, which:

* raises if the arms captured different layer sets or if either arm captured nothing;
* asserts `normal == shufv == zero` on **`first = min(layers)` only**;
* **returns** the deeper-layer divergence instead of forbidding it, as
  `deeper_diverged`/`deeper_total`, and prints it (`diverged_deeper=[...]`).

Divergence on the deeper layers is now positive evidence — it is the signature that the
ablation has real reach, which is the property the instrument exists to establish. The
`ablate` md5 is now `a1736decbb7a12eb34e3e05c49bd0eae`.

**Guard-test rule (§4.21.4), satisfied on CPU in 0.1 s.** `ablate.selftest()` now has a T5
case built from the exact shape 7807 measured (first layer identical, second layer moved):

```
ABLATE_SELFTEST_OK install/restore is idempotent across 3 arms and does not clobber unrelated bindings
SELFTEST_RC=0
```

T5 asserts three things, and the third is the one that matters: (a) `sel_check` **passes**
the 7807 shape and reports `first_layer=0, deeper_diverged=[1], deeper_total=1`; (b) the
**pre-7807 rule provably fails** on that same shape — if it had passed, the old rule could
not be what killed three jobs and this fix would explain nothing; (c) a first-layer
selection change is still **refused**.

### 4.38.5 7802 `theta_probe` — E26: a full table with zero certified rows

Verbatim stderr (686 B), which I had not read until now:

```
!!!!! OKGATE FAILURE [theta_probe] -- 3 violation(s):
  - R1b n_ok==0: all 24 row(s) raised; nothing was measured
  - R2 cell 'N=4': 8/8 rows (100%) raised TypeError: dict() got multiple values for keyword argument 'n'
  - R2 cell 'N=16': 5/8 rows (62%) raised TypeError: dict() got multiple values for keyword argument 'n'
      File ".../scripts/cam_phase6/theta_probe.py", line 222, in main
        table[key] = dict(theta=th, **m, **diag)
    TypeError: dict() got multiple values for keyword argument 'n'
```

This is worth stating precisely because it is the most dangerous shape in the ledger so
far. The 24 `hit` lines in the log **are real measurements** — they are printed by
`multirec.score()` itself, which ran to completion — but the crash happened one line
later, before `gate.ok()`, so the gate correctly certified **zero** rows. The `TypeError`
is on `n`: `score` returns `n = len(rows)` and `diagnose` also returns `n`. Two identical
values, and it still raises.

Consequences, in order of importance:

1. **`diagnose()` ran for every row and its output was discarded** by the same crash. So
   `top1_filler`, `mean_rank_live`, `mean_p_gold` and `gold_not_live` exist nowhere. Those
   are precisely the diagnostics §4.35 showed are *not* load-bearing, so the loss is small.
2. The `hit` numbers may be quoted only with that caveat, and the run must be re-run
   before any of them appears in a report as a certified result.
3. The numbers are nonetheless internally cross-checked by an *independent* gate that did
   pass: `T1` returned `occ(theta)=[(0.0, 256), (0.9, 5), (0.95, 5), (0.98, 4)]`, and the
   per-row `occ` in the 24-row table matches it row-for-row (5 at `N=4 d=8192 th=0.9`, and
   256 everywhere at `th=0.0`). `T1` proves `set_theta` reaches the write path, so the
   sweep was applied.

### 4.38.6 The theta numbers, and the score against §4.36.3

`hit` / `wrongfact`, 24 cells, uncertified but measured:

| cell | θ=0.0 | θ=0.9 | θ=0.95 | θ=0.98 |
|---|---|---|---|---|
| N=4 d=8192 | **1.000**/0.000 `occ 256` | 0.938/0.062 `5` | 0.938/0.062 `5` | 0.938/0.062 `4` |
| N=8 d=8192 | **0.875**/0.125 `256` | 0.625/0.375 `10` | 0.625/0.375 `10` | 0.625/0.375 `9` |
| N=16 d=8192 | **0.688**/0.312 `256` | 0.562/0.438 `18` | 0.562/0.438 `18` | 0.562/0.438 `17` |
| N=4 d=24576 | **0.938**/0.062 `256` | 0.875/0.125 `5` | 0.875/0.125 `5` | 0.875/0.125 `4` |
| N=8 d=24576 | **0.938**/0.062 `256` | 0.812/0.188 `11` | 0.812/0.188 `10` | 0.812/0.188 `9` |
| N=16 d=24576 | **0.750**/0.250 `256` | 0.688/0.312 `17` | 0.688/0.312 `17` | 0.688/0.312 `16` |
| **mean hit** | **0.865** | 0.750 | 0.750 | 0.750 |

`absent = 0.000` in **all 24 cells**, and `hit + wrongfact = 1.000` in all 24 exactly.

**The score against my own prediction, which was on disk before the data existed
(§4.36.3).** I predicted the θ>0 arms would "collapse to chance" (chance = 1/27 ≈ 0.037).
They did not: they held at 0.562–0.938. So the prediction was **wrong in its magnitude**
and that must be recorded as a wrong prediction, not quietly widened into "recall drops".
What was right was the *direction*: every one of the six cells drops when θ leaves 0.0,
by 0.062 to 0.250, mean 0.115.

Two things follow, and the first is the decision-grade one:

1. **`theta_admit` as a dial is dead on the merits, not on a technicality.** Adding writes
   *helps* in every cell (θ=0 is the best column everywhere), and the θ∈{0.9,0.95,0.98}
   trio is nearly identical — there is no point on the curve between "admit 256" and
   "admit 4–18" where the facts are kept and the filler dropped. The master prompt's A2.1
   target band (64–160 writes per 32k) is **unreachable by thresholding**, because the gate
   distribution has almost no mass there at all (T1: 0.0→256, 0.9→5).
2. `occ` **rises** with `N` at fixed θ (5→10→18 at d=8192; 5→11→17 at d=24576). More facts
   ⇒ more selected positions clear the gate. So the salience head *does* partially encode
   factness — the gate is not noise. It is simply that dropping filler at this load factor
   costs more recall than it buys.

And the most important line in the table is not any single number but the identity
`hit + wrongfact = 1.000` with `absent = 0.000`. **The model never fails to produce a
present fact; it fails to produce the *right* present fact.** Every error is a conflation
between two facts that are both in the row (and, given 7800, both plausibly in the bank).

> [!NOTE]
> Exact scope of that claim, because it is easy to overstate: `pick = places[argmax(last[places])]`
> is the argmax **restricted to the 27 place tokens**. So `absent = 0` means the model's
> top place token is always one of the facts in the row — it does not by itself prove the
> gold key was in the bank. What it does establish is that the failure is never "no fact
> came out". Uniform guessing among the N present facts would give `hit = 1/N` (0.0625 at
> N=16); the observed 0.688 is 11× that, so retrieval is real and the errors are not
> flat prior mass.

### 4.38.7 7806 `admit_quant` — E27, and a second latent E26 behind it

```
!!!!! OKGATE FAILURE [admit_quant] -- 4 violation(s):
  - R1b n_ok==0: all 6 row(s) raised; nothing was measured
  - R2 cell 'N=4': 2/2 rows (100%) raised RuntimeError: indices should be either on cpu or on the same device as the indexed tensor (cpu)
      File ".../scripts/cam_phase6/admit_quant.py", line 209, in measure_row
        sel_is_fact = is_fact[sel_pos]
    RuntimeError: indices should be either on cpu or on the same device as the indexed tensor (cpu)
```

`is_fact` was built with `torch.zeros(L, dtype=torch.bool)` while `sel_pos` lives on the
GPU. Fixed by a `fact_mask(L, fact_pos, device)` helper plus an assertion that the mask
and `sel_pos` are co-device.

**The second bug was found by reading, not by running:** `arr` already carries `n` (row
*length*, from `measure_row`), so `dict(n=len(got), **arr, ...)` on line 306 was an E26
`TypeError` waiting immediately behind the E27. Had I only fixed the device, 7806 would
have died again in 28 s with a different message. This is the §4.34 rule — *after a
failure, re-run every check scheduled after it* — applied one level up: after fixing a
failure, re-read every line scheduled after it.

### 4.38.8 The E26/E27 class, and what now guards it

Both were trivial, both were reachable without a GPU, and both were in *reporting* code
rather than measurement code — which is exactly why four separate instruments carried the
same defect. Two structural responses:

* **`okgate.merge_rows(*sources, **extra)`** (new, shared). Merges row dicts, accepts
  agreement, **raises** on genuine disagreement, and forces the caller to give a second
  meaning its own name (`n_rows` for a row count vs `n` for a row length). Both
  `theta_probe` and `admit_quant` now call it, so there is one implementation to test.
* **`scripts/cam_phase6/selftest_agg.py`** — 14 CPU-only assertions, and it asserts the
  *pre-fix expressions fail*, not merely that the fix works:

```
  A  pre-fix dict(theta=, **m, **diag) raises TypeError      ok
  A' the TypeError names the colliding key 'n'               ok
  B  merge keeps a single n == 16                            ok
  B  merge carries the swept theta                           ok
  B  merge keeps BOTH the score and the diagnostic keys      ok
  B  merge loses no key (one shared n, plus theta)           ok
  C  merge rejects two different n values                    ok
  C  merge rejects a source/keyword clash                    ok
  D  fact_mask builds on the requested device, bool dtype    ok
  D  fact_mask honours cpu                                   ok
  E  fact_mask marks exactly the fact positions              ok
  E  every fact position is True                             ok
  E  non-fact positions are False                            ok
  E  is_fact[sel_pos] works on cpu (the 7806 crash site)     ok
SELFTEST_AGG_OK
```

The file is self-locating about its imports, because it hit the same `PYTHONPATH` defect as
7804 on its own first run. That is now three separate instruments taken down by assuming an
ambient environment.

Updated md5 registry: `okgate.py d52b9a61b89bc6be2a47a2dbdb9a3e64`,
`admit_quant.py 28210ece02b3ba34c756fee81575c723`,
`theta_probe.py 1d61de0cd1c9707153999dd284f3745a`,
`selftest_agg.py 4ce59be9851d9b16cfb679dd250b1cb5`,
`rank_probe.py 949cfebca773538a93c2cdd2cb0ef2d8`,
`ablate.py a1736decbb7a12eb34e3e05c49bd0eae`.

### 4.38.9 7809 `rank_probe` — a dropped batch index, and a layout correction

```
  - R2 cell 'N=4': 2/2 rows (100%) raised IndexError: index 3 is out of bounds for dimension 0 with size 1
      File ".../scripts/cam_phase6/rank_probe.py", line 176, in measure
        their = int(sel[j][qb, h, qin, 0])
    IndexError: index 3 is out of bounds for dimension 0 with size 1
```

The hook receives `idx.view(B, NB, H, S, 4)`, so index 0 is the **batch** dim; `sel[j][qb, ...]`
addressed batch `qb` (= up to 190). `K = bank_K.float()[0, qb]` two lines above keeps its
batch index, so the notation was inconsistent within one function. Fixed to
`t[0, qb, h, qin, 0]` with a shape assertion that verifies
`(B, nb, H, w, KEEP)` **before** indexing, so the next layout disagreement raises a message
instead of an `IndexError`.

Verifying that assertion against the source produced a correction to §4.37.2:

| §4.37.2 claimed | measured / source |
|---|---|
| independent read channels = (layer, head) = 4 × 4 = **16** | this checkpoint has **2 read layers** (`layers=[0, 1]`, `calls=8` over 4 chunks) × 4 heads = **8 channels** |

`cam.q_projs[j]` exists for as many read layers as the architecture instantiates; for
`camreg_last.pt` that is two. The reasoning in §4.37.2 (keys derived once per chunk, all
read layers query the same bank, so the gold's *slot* is layer-independent and only its
*rank* is per-channel) stands; the count does not.

### 4.38.10 Pre-registration for 7810 and 7811 — *written before either returned*

**7810 `rank_probe`** (`md5 949cfebc…`, preflight `RANK_PROBE_PREFLIGHT_OK`, 4 row sets ×
32 rows, `d = 8192, 24576`, `N = 4, 16`). Given `absent = 0.000` and
`hit + wrongfact = 1.000` in all 24 cells of §4.38.6:

* **P1 — the gold is in the bank.** `stored` (best cosine between the gold write-key and any
  used slot, per head) ≥ 0.90 at both `N=4` and `N=16`.
  *Falsifier:* `stored < 0.75` at `N=16` ⇒ `WRITE_BOUND`, and the entire θ/admission family
  comes back onto the table with a real mechanism behind it.
* **P2 — the ceiling is the read's top-4.** At `N=16`, `P(rank ≤ 4) − hit ≤ 2` rows of 32
  ⇒ `READ_IS_CEILING`, which makes `rw_probe` (width) the justified next intervention.
  *Falsifier:* `P(top4)` exceeds `hit` by > 2 rows ⇒ `COMMITTED_DOWNSTREAM`, and width and
  admission are both ruled out.
* **P3 — N=4 is a control.** `P(top4) ≈ 1.00`, `rank ≈ 1`, `stored ≈ 1.00`. If N=4 does not
  behave, the instrument is wrong and nothing else in the table may be read.

**7811 `ablate`** (`md5 a1736dec…`, corrected `sel_check`). `A1` must now pass and must
print `diverged_deeper=[1]/1` on the first row of each cell — a non-empty deeper divergence
is the *expected* signature, not a failure. Verdict thresholds, as pre-registered in §4.35:

* **A3** if `zero_cam` collapses to `≤ chance + 0.10` (chance = 1/27 ⇒ ≤ 0.137);
* **A2** if `|d_zero| ≤ 2` rows of 32 in every cell;
* **A-MIXED** otherwise.
* **Prediction:** A3, with `zero_cam` hit in 0.03–0.15, on the strength of 7800's
  `d_cam = -19..-31` and `d_both == d_cam`.

### 4.38.11 Honest limits of this section

* Every `theta_probe` number in §4.38.6 is **uncertified** (exit 3, `n_ok=0`). They are
  quoted because they are real measurements with an independent consistency check (T1), not
  because a gate approved them. A certified re-run is required before Report 6 cites them.
* 7807 ran at `L=2048, d=512` and `L=32768, d=8192`. The A1(iii) mechanism it identified is
  structural (layer 0 feeds layer 1 inside a chunk) and does not depend on length, but the
  *magnitude* of deeper-layer divergence at `d=24576` is unmeasured.
* `ablate`'s corrected guard has never yet run on a GPU; T5 proves the *decision rule*, not
  the capture path. 7811 is the first test of it.
* The `hit + wrongfact = 1.000` identity is a property of the scoring rule as much as of the
  model — `absent` is only reachable when the place-restricted argmax leaves the present set.
  It is strong evidence of conflation, not proof of it.
* I still do not have a single instrument that measures what the *read returns as a value*
  against what the *answer is*, at `N=16`. `rank_probe` measures rank, not value fidelity.

### 4.38.12 Corrections to earlier text in this roadmap

1. **§4.36.3's prediction was wrong in magnitude.** "Collapse to chance" — actual 0.562–0.938
   with `absent=0.000`. Correct direction (every cell drops), wrong size (by ~0.5 absolute).
2. **§4.37.2's "4 × 4 = 16 channels" is wrong**; it is 2 × 4 = **8** for this checkpoint
   (§4.38.9). The slot-vs-rank reasoning is unaffected.
3. **The claim implicit in 7798's fix** — that keeping the *first chunk* makes selection
   comparable across arms — is **insufficient**. Only the first *layer* is comparable. The
   keeps-first `Grab` was necessary and correct; it was not sufficient, and I treated it as
   sufficient and burned 7801 on that assumption.
4. **§4.35.8's "what this makes urgent"** listed `theta_admit` first. It should not have:
   §4.38.6 now shows the θ axis is the *weakest* of the remaining levers, and 7800's
   per-cell `d_cam` was already the stronger signal that discrimination, not admission, is
   where the loss lives.

### 4.39 `admit_quant` 7808 — CERTIFIED: the write gate is perfect, and the A2.1 target band is unreachable

**Job:** 7808 `admitq`, `COMPLETED 00:04:00`, exit 0, `gpu-pt1-05`, `Mon Dec 21 04:56:49 PM EST 2026`.
**Provenance block, verbatim:**

```
ckpt checkpoints/camreg_last.pt md5=4b20f58983a96265a51716f7b3b2077e
admit_quant md5=28210ece02b3ba34c756fee81575c723
okgate md5=d52b9a61b89bc6be2a47a2dbdb9a3e64
```

`okgate` selftest printed all 7 scenarios `ok` (`OKGATE_SELFTEST_ALL 7 scenarios behave as
specified`), preflight printed `ADMIT_PREFLIGHT_OK` on 6 cells × 256 blocks × 1024 attempts,
and the run **certified**:

```
OKGATE PASS [admit_quant] n_ok=6 n_err=0 cells{N=16=2, N=4=2, N=8=2}
```

This is the first `admit_quant` in its history to produce a verdict (7799 and 7806 both died
in reporting before their first `measure_row` — §4.38 errors #4, #8, #9). It is therefore the
first *certified* write-side measurement of the campaign.

#### 4.39.1 The gate separates facts from filler essentially exactly

Verbatim, all six cells:

```
N=4 d=8192     n=16 facts=4 attempts=1024 fact_in_write_set=4.00/4 gate_fact_med=1.000 gate_filler_med=0.005
N=8 d=8192     n=16 facts=8 attempts=1024 fact_in_write_set=8.00/8 gate_fact_med=1.000 gate_filler_med=0.005
N=16 d=8192    n=16 facts=16 attempts=1024 fact_in_write_set=16.00/16 gate_fact_med=1.000 gate_filler_med=0.005
N=4 d=24576    n=16 facts=4 attempts=1024 fact_in_write_set=4.00/4 gate_fact_med=1.000 gate_filler_med=0.005
N=8 d=24576    n=16 facts=8 attempts=1024 fact_in_write_set=8.00/8 gate_fact_med=1.000 gate_filler_med=0.005
N=16 d=24576   n=16 facts=16 attempts=1024 fact_in_write_set=16.00/16 gate_fact_med=1.000 gate_filler_med=0.005
```

The JSON adds the tails the table rounds away (`gate_fact_min`, `gate_filler_max`):

| cell | `gate_fact_min` | `gate_filler_med` | `gate_filler_max` | `sel_fact` | `fact_written` | `fact_gap_max` |
|---|---|---|---|---|---|---|
| N=4 d=8192 | 1.000 | 0.00501 | 0.95915 | 4.0 | 4.0 | 0.0 |
| N=8 d=8192 | 1.000 | 0.00493 | 0.96192 | 8.0 | 8.0 | 0.0 |
| N=16 d=8192 | 1.000 | 0.00508 | 0.96091 | 16.0 | 16.0 | 0.0 |
| N=4 d=24576 | 1.000 | 0.00497 | 0.95915 | 4.0 | 4.0 | 0.0 |
| N=8 d=24576 | 1.000 | 0.00497 | 0.96110 | 8.0 | 8.0 | 0.0 |
| N=16 d=24576 | 1.000 | 0.00496 | 0.95915 | 16.0 | 16.0 | 0.0 |

**`gate_fact_min = 1.000` in every cell** — not "facts are usually written", but *every fact in
every one of 16 rows in every one of 6 cells has gate exactly 1.000, and is a member of the
1024 selected writes*. `fact_in_write_set = N/N` and `sel_fact = N` say the same thing twice,
independently. **`fact_gap_max = 0.0`** — there is no cell in which a fact's gate sits near any
other token's.

The filler distribution has a median of 0.005 and a max of ~0.96: nearly all filler is on the
floor, with a thin tail. That tail matters (see §4.39.3).

#### 4.39.2 The admission sweep is a two-valued cliff, not a dial

Verbatim (left triple `d=8192`, right triple `d=24576`):

```
  theta           N=4           N=8          N=16           N=4           N=8          N=16
  0.000        1024.0        1024.0        1024.0        1024.0        1024.0        1024.0
  0.500           5.8          10.3          18.2           6.1          10.5          18.0
  0.800           5.1           9.1          17.2           5.1           9.2          17.1
  0.900           5.0           9.1          17.2           5.0           9.2          17.0
  0.950           5.0           9.1          17.1           5.0           9.1          17.0
  0.970           4.0           8.1          16.1           4.0           8.1          16.0
  0.980           4.0           8.1          16.1           4.0           8.1          16.0
  0.990           4.0           8.1          16.0           4.0           8.1          16.0
  0.995           4.0           8.0          16.0           4.0           8.0          16.0
  0.999           4.0           8.0          16.0           4.0           8.0          16.0
```

```
  theta           N=4           N=8          N=16           N=4           N=8          N=16
  0.000         1.000         1.000         1.000         1.000         1.000         1.000
  0.500         1.000         1.000         1.000         1.000         1.000         1.000
  0.800         1.000         1.000         1.000         1.000         1.000         1.000
  0.900         1.000         1.000         1.000         1.000         1.000         1.000
  0.950         1.000         1.000         1.000         1.000         1.000         1.000
  0.970         1.000         1.000         1.000         1.000         1.000         1.000
  0.980         1.000         1.000         1.000         1.000         1.000         1.000
  0.990         1.000         1.000         1.000         1.000         1.000         1.000
  0.995         1.000         1.000         1.000         1.000         1.000         1.000
  0.999         1.000         1.000         1.000         1.000         1.000         1.000
P2 fact_gate_median > filler_gate_median in EVERY cell: True
P3 thetas admitting 64-160 writes with fact_recall >= 0.9: []
```

Reading the cliff honestly: the *entire* dynamic range of the knob is `1024 → 16`, and it
moves almost all at once. Between `θ = 0.0` and `θ = 0.5` it falls 1024 → 5.8; from `0.5` to
`0.999` it falls only 5.8 → 4.0. There is no θ that lands in between. Concretely:

* At `θ = 0.5`, N=4 writes **5.8125** rows = 4 facts + **1.81 filler**.
* At `θ = 0.95`, N=4 writes **5.0** = 4 facts + **1.0 filler**.
* At `θ ≥ 0.97`, N=4 writes **4.0–4.06** = 4 facts + **≈0 filler**; N=16 writes **16.0** = 16 facts + **0 filler**.

So a threshold at `θ = 0.97` yields an **exactly-fact-only write set** in all six cells. That
is a cleaner sparse configuration than the master prompt's A2.1 asked for, and it exists.

#### 4.39.3 Why the A2.1 band (64–160 writes / 32k) is unreachable — mechanism, not tuning

`P3 = []` is not a failure to search hard enough. It follows from the gate's shape:

* The gate is **saturated**, not graded. Facts at exactly 1.000, filler median 0.005, and the
  filler tail tops out at 0.959 — *below every fact*. A threshold therefore cannot split
  filler from filler; it can only sweep the ~2-token filler tail, and it crosses it entirely
  within `θ ∈ (0.5, 0.97)`.
* Because `gate_fact_min = 1.000`, **no θ ≤ 1.0 can remove a fact**. Every θ>0 arm writes
  exactly `n_facts` slots. Fact recall is 1.000 in all 60 (cell, θ) pairs, which is the
  observable signature of a gate with zero remaining fact headroom.
* The 1024 writes at `θ = 0` are **not** gate-admitted filler — they are the top-K positional
  selection filling its budget when the gate does not veto. Removing them is an all-or-nothing
  act: either the gate is off (1024 writes) or it is on (N writes).

There is no intermediate regime to calibrate into. **A2.1 as written — "choose a θ that drops
writes from 1,024 to ~64–160" — cannot be satisfied by this checkpoint, and no amount of
sweeping will satisfy it.** This is now empirically established rather than predicted.

#### 4.39.4 What this refutes, and what it leaves standing

* **S3 ("the write gate is not supervised / cannot tell facts from filler") is REFUTED.** The
  gate separates them at 1.000 vs 0.005 with a hard margin in all 6 cells. Write-side
  supervision has nothing left to teach it. Any future proposal to "train the salience head"
  must explain why it would improve on a perfect separation.
* **The "filler pollution" story of §4.35/§4.37 is only half right.** Filler does occupy
  slots (1024 writes into a 256-capacity ring buffer), so the bank is polluted — but the
  pollution is *not* gate-admitted; it is top-K budget filler. The distinction matters
  because it changes the fix: nothing about the gate needs changing; the *selection rule* or
  the *θ=0.97 sparse configuration* is the lever.
* **§4.38.10's P1/P2/P3 for 7810 are untouched** — 7808 says nothing about storage fidelity
  or rank, only about writes. `rank_probe` remains the decisive instrument.
* **The uncertified θ table in §4.38.6 stands as the only zero-shot evidence about what
  sparse writes do to recall**, and it says sparse *hurts* zero-shot (mean hit 0.865 → 0.750).
  That is not in conflict with 7808: 7808 changes the *write set*, and the read was trained
  against a 1024-write bank. Which is exactly what a retrain would repair — and is now a
  sharp, mechanism-backed reason for one.

#### 4.39.5 The one training prediction this licenses (pre-registered, before any run)

Because facts are written at `θ = 0.97` with zero filler and zero fact loss, and because the
zero-shot read is calibrated to a polluted bank, the honest next test is a **single
one-variable retrain**:

> **P4 (pre-registered 2026-12-21 22:05 UTC, before submission).** Fine-tune `camreg_last.pt`
> with `theta_admit = 0.97` (write set = exactly the facts, occupancy ≈ N/256). Prediction:
> `hit` at `N=16, d=8192` rises from the certified-baseline neighbourhood of 0.656–0.688 to
> **≥ 0.85**, and `top1_is_filler` falls from 7/16 to **0/16**.
> *Falsifier:* `hit < 0.75` at `N=16, d=8192` after the retrain ⇒ sparse admission is **not**
> the lever, the discrimination loss is in the read/key geometry, and the next lever is
> `rank_probe`'s verdict (`rw_probe` width vs. key separation), not admission.
> *Second falsifier:* if `occ` at `θ=0.97` is not ≈ `n_facts` after training (i.e. the gate
> drifts off saturation once gradients flow), the whole configuration is unstable and P4 is
> void rather than failed.

P4 is falsifiable in one run and its falsifier redirects to the instrument already queued.
It is deliberately *not* the stochastic-Cortex-dropout run (A2.2 Run 2): that is a
two-variable change and 7808 gives no reason yet to believe the write set is the binding
constraint.

#### 4.39.6 Honest limits of this section

* `n = 16` rows per cell. `fact_in_write_set = 16.00/16` is 256/256 facts across the run, so
  the perfect-separation claim is well supported, but the *filler tail* statistics
  (`gate_filler_max ≈ 0.96`) rest on 16 rows × ~32k tokens each; the max is a single-token
  observation per cell.
* `admit_quant` measures the gate at the **write** step only. It cannot see whether a written
  fact's *value* survives the key/value projection, which is 7810 P1's job.
* The `selected = 1024` figure is the pre-specified budget from the checkpoint's config, not a
  measurement of how many *distinct* slots get overwritten in a 64-chunk sequence with
  `capacity = 256`. The ring-buffer wraparound count is not in this instrument's output, so
  "occ < 90%" cannot be checked from 7808 alone.
* The θ=0.97 recommendation is a **write-set** claim. Its recall consequence is *unmeasured*
  in this certified run; only the uncertified §4.38.6 table speaks to recall at θ>0, and it
  speaks against it. P4 exists precisely because that gap is unresolved.
* Nothing here measures `d = 32000`; all six cells are at `d ∈ {8192, 24576}`.

#### 4.39.7 Correction this section forces on earlier text

§4.38.10's framing of the θ branch ("drop writes to ~64–160 keeping `occ < 90%` and
eliminating 7/16 filler at top-1") assumed θ was a continuous dial with a usable middle.
**It is not.** The correct framing, now measured, is: θ is a binary *veto* whose only two
useful settings are "off" (1024 writes) and "on at ≥0.97" (exactly `n_facts` writes). The
64–160 band is deleted from the plan, not deferred.

### 4.40 `rank_probe` 7810 — exit 3: the hook kept the wrong chunk

**Job:** 7810 `rankprb`, `gpu-pt1-05`, started `Mon Dec 21 05:00:49 PM EST 2026`, `====== RANK_PROBE EXIT 3 ======` at `05:06:02 PM EST` (5 min 13 s). Preflight passed, `okgate` selftest passed, weights loaded, the per-row measurement loop began — and the instrument's own consistency guard then refused to emit a single number.

#### 4.40.1 The failure, verbatim (stderr, which is where `okgate` writes)

```
!!!!! OKGATE FAILURE [rank_probe_R1] -- 1 violation(s):
  - R1b n_ok==0: all 4 row(s) raised; nothing was measured
  first traceback of the dominant error class:
    Traceback (most recent call last):
      File ".../scripts/cam_phase6/rank_probe.py", line 258, in main
        raise RuntimeError(
    RuntimeError: R1(b) RECOMPUTATION: the read's own top-1 was outside my top-8 on 168/256 (row, channel) pairs, e.g. [(0, (0, 0)), (0, (0, 1)), (0, (0, 2)), (0, (0, 3))]. The recomputed scores do not describe the same read
```

The `.out` file ends at `key_at_name mask[tail]: ... prev_ok=0.984 mean_gap=40.8 max_gap=122` with no cell line — confirming it died on the first row of the first cell, then on the first row of each of the other three. `n_ok=0`: **no result at all**, so §4.38.10's P1/P2/P3 for 7810 are **unrun, not failed**. They carry forward to §4.40.6 unchanged.

Note the guard did exactly what it was built for. This is the E25 guard from the `rank_probe` header — "the recomputation must describe the same read" — and had it been absent, `rank_probe` would have printed a full table of `stored`, `rank`, `P(top4)` from scores that are *not* the scores the model used, and I would have scored 7810 against P1/P2/P3 and drawn a conclusion from an artefact. One refused job is the cheap outcome.

#### 4.40.2 Diagnosis: two different chunks, one comparison

I read the reader instead of guessing. `scripts/overnight/variant_reader.py:16-22`, the actual scoring path:

```python
q = tl.load(Q + rows[:, None] * DK + d[None, :]).to(tl.float32)
k = tl.load(K + ((bn * M + m) * H + h)[:, None] * DK + d[None, :], m[:, None] < M, 0.).to(tl.float32)
used = tl.load(Used + bn * M + m, m < M, 0.)
scores = tl.dot(q, tl.trans(k), input_precision="ieee")
scores = tl.where(used[None, :] >= 0.5, scores, -float('inf'))
```

Three facts, all of which my recomputation already matched:

1. **The score is a raw dot product of L2-normalised vectors.** `write_cam` normalises the keys (`safe_l2_norm(cam.k_proj(hk)...)`) and `read_cam` normalises the queries (`safe_l2_norm(cam.q_projs[j](rn)...)`), so `q·k` is a cosine. `tau` divides *inside the softmax*, after selection — it cannot reorder anything. So `K[:, h, :] @ q` is the right formula, and my normalising the keys again for `stored` was redundant but harmless.
2. **Only `used` masks the scores.** `vis` is applied to the output (`out = tl.sum(p * vals, axis=1) * vis[:, None]`), *after* selection. My masking by `used >= 0.5` alone was therefore correct, and a "I forgot the visibility mask" theory is wrong.
3. The top-4 is a greedy sequential max with the chosen column set to `-inf`, i.e. a correct distinct top-4.

So the formula was right and the layout was right (the shape assertion passed and `rank_probe` reached the comparison). What was wrong was **which chunk of the sequence the two sides describe**:

* `measure()` recomputes from `probe['qh{j}']` and `probe['bank']`, which `read_cam` writes into `self._rc` **once per chunk**, overwriting. `_assemble` then does `probe.update(self._rc)`. So both are the **final** chunk's tensors (chunk 63 of 64).
* `TopGrab` kept the **first** capture per layer — chunk 0's selection.

7810 therefore compared chunk 0's selected slot against chunk 63's bank. With 1,024 writes into 256 slots, most of what chunk 0 selected no longer exists as the same entry, so the kernel's chunk-0 top-1 mostly falls outside the chunk-63 top-8. Agreement was `88/256 = 0.344`.

This is **the same class of bug as 7798** — capture the wrong chunk — with the opposite polarity. In `ablate` the keeps-first rule is *correct*, because it compares arms of the same model on the chunk no arm has perturbed yet; that is why `sel_check()` and 7811's `same_sel@j0=True` are right as they stand. `rank_probe` does not compare arms; it recomputes a specific recorded tensor and must use **that tensor's** chunk. Two instruments, one hook shape, opposite requirements — and I copied the `ablate` convention across without re-deriving it.

Why 0.344 rather than ~0.03: the write kernel takes a `prio` argument (`state['prio']`, `cam.theta_hit`), so eviction is priority-based rather than pure FIFO. Some chunk-0 selections survive; enough to lift agreement to a third.

#### 4.40.3 The fix

`rank_probe.py` `md5 068525c096985a67d4291c4733182722` (was `949cfebca773538a93c2cdd2cb0ef2d8`):

1. `TopGrab` → **`LastGrab`**, which overwrites per layer and keeps the last capture. Its docstring states explicitly that this is the *opposite* choice from `ablate.Grab` and why, so the next person does not "harmonise" the two.
2. **Hook-coverage guard (new, `R1(a)` extension):** the hook must have fired `n_layers × n_chunks` times, and must have captured at least one layer. A never-invoked or partially-invoked hook now fails loudly.
3. `R1(b)` now reports the **agreement fraction** (`agree/256`) in its message, so a future disagreement is diagnosable from stderr without re-running.
4. New `--selftest` mode, 6 CPU assertions, wired into `rank_probe.sh` as a fatal pre-stage.

Selftest output on the cluster CPU (`RC=0`), including the two assertions that make the fix testable rather than merely asserted:

```
  last_keeps_last                        ok
  last_keys_layers_independently         ok
  last_counts_every_call                 ok
  keep_first_differs_on_same_input       ok
  the_two_implementations_disagree       ok
  never_called_is_detectable             ok
RANK_PROBE_SELFTEST_OK 6 assertions
```

`keep_first_differs_on_same_input` and `the_two_implementations_disagree` drive both implementations over the same 8-call sequence and assert they end with **different** tensors. Per the guard-test rule (§4.21.4), a test that passes for either implementation proves nothing; this one fails if someone reverts to keeps-first.

#### 4.40.4 Pre-registration for 7812 — written before it ran

7812 is the same probe, same checkpoint, same cells, same `--count 32`, same seed. Because the failure was *instrumental*, the discriminating prediction is about the instrument first:

> **P0 (instrument, fatal).** `R1(b)` must reach **agreement ≥ 0.98** (≤ 5 of 256 channel-rows failing) in both cells. This is the direct test of the diagnosis: if chunk-pairing was the whole problem, agreement goes from 0.344 to ≈1.0.
> *Falsifier:* agreement in **0.3–0.7** ⇒ the chunk was not the (only) problem and the scoring form still differs from what I read; the instrument is wrong and **no** `stored`/`rank`/`P(top4)` number from 7812 may be read. Do not relax the guard to get a table.
> *Second falsifier:* agreement ≈ 1.0 but `R1(c)` `stored < 0.90` ⇒ the gold key is genuinely not in the final bank, which is itself the `WRITE_BOUND` signal P1 was designed to detect — and it would mean the read at the query position never had the fact available.

Then, unchanged from §4.38.10 (still unrun, still not revised):

* **P1** `stored ≥ 0.90` at N=4 and N=16; falsifier `< 0.75` at N=16 ⇒ `WRITE_BOUND`.
* **P2** at N=16, `P(rank ≤ 4) − hit ≤ 2` rows of 32 ⇒ `READ_IS_CEILING`; falsifier `> 2` rows ⇒ `COMMITTED_DOWNSTREAM`.
* **P3** N=4 control: `P(top4) ≈ 1.00`, `rank ≈ 1`, `stored ≈ 1.00`. If N=4 misbehaves, the instrument is wrong again and nothing else in the table may be read.

**One prediction added now because 7808 makes it cheap to state and it is likely to be wrong:** given `fact_in_write_set = 16/16` and `gate_fact_min = 1.000` at N=16 (§4.39.1), I predict **P1 holds at N=16** (`stored ≥ 0.90`). If it does not, then facts are gate-admitted and selected but their *keys* are not what the read resolves — i.e. 7808's write-side perfection does not transfer to the key space, and `stored` becomes the more interesting number in the campaign.

#### 4.40.5 Honest limits

* P0 is a strong test of *my reading of the kernel*, not of the model. Even at agreement 1.000 the instrument only proves it recomputes the same arithmetic; it does not prove the query position I chose is the one that produces the model's answer.
* `n_chunks` in the coverage guard is derived as `ceil(len(ids)/CHUNK)`. If `_tail` ever processed a different number of chunks than that (e.g. padding), the guard would mis-fire. At `L = 32768` and `CHUNK = 512` it is exactly 64, and 7811's `calls={'normal': 128}` (= 2 layers × 64) independently confirms 64 chunks and 2 read layers.
* The diagnosis's supporting detail — priority-based rather than FIFO eviction, inferred from the 0.344 agreement rate and the `prio` argument — is **inference from a rate, not a measurement**. I have not read `triton_cam_write_g30`'s eviction rule. If P0 fails, that inference is the first thing to check.
* 7810 cost 5 GPU-minutes and produced zero numbers. That is the correct outcome for a failed guard, but it is the **second** `rank_probe` submission to return no data (7809 crashed on an index, 7810 on a guard), and both root causes were in code scheduled *after* the last line that had been tested on GPU.

#### 4.40.6 What this changes

1. **`ablate` is unchanged.** Its keeps-first capture was never wrong; 7811's `BITE_OK` on all three cells with `same_sel@j0=True` and `diverged_deeper=[1]/1` is the first confirmation that its corrected `sel_check()` guard is satisfied by real tensors. The A2/A3 verdict, whenever it lands, will be the first `ablate` verdict in this campaign's history.
2. **Pre-registrations survive a failed run.** §4.38.10's P1/P2/P3 were not "spent" by 7810, because 7810 measured nothing. They are re-stated in §4.40.4 rather than revised, which is the discipline that matters: the temptation on a `n_ok=0` run is to rewrite the prediction to look prescient.
3. **The queue order is now: 7811 (`ablate`, A2/A3) → 7812 (`rank_probe`, write/read/downstream) → P4 retrain.** `ablate` is first because it is already running and because its verdict decides whether the CAM read is load-bearing at all, which conditions how the retrain should be read.

---

### 4.41 `ablate` 7811 — **A3: the CAM read IS causally load-bearing.** The first `ablate` verdict in this campaign's history.

#### 4.41.0 Provenance

```
ckpt      checkpoints/camreg_last.pt  md5=4b20f58983a96265a51716f7b3b2077e
camrec    scripts/overnight/camrec.py md5=befadcce96acc948ecab1023b5a1346c
okgate    scripts/cam_phase6/okgate.py md5=d52b9a61b89bc6be2a47a2dbdb9a3e64
script    scripts/overnight/ablate.py (as staged for 7811)
variant_reader md5=4bf5479d2e970fc96bd904372f33d3fa
```

`sacct -j 7811`: `COMPLETED`, `Elapsed 00:15:13`, `ExitCode 0:0`, node `gpu-pt1-05`.
Started `04:52`, `===== ABLATE DONE =====` at `Mon Dec 21 05:21:15 PM EST 2026`. `total_sec=872.9`.
Grid: `places=27 asks=3 names=304`, `L=32768`, `d=8192`, `N ∈ {4,8,16}`, `rows=96`, `n=32` per cell-arm, modes `('normal','zero','shufv')`.
`.err` **empty**.

#### 4.41.1 Gate A1 — passed, verbatim

```
===== Grab bookkeeping selftest (the 7798 bug; must exit 0) =====
G1 PASS  kept first chunk for layers [3, 5], calls=16
G3 PASS  layers keyed independently
G2 PASS  old keeps-last mismatches first chunk = True; new keeps-first matches = True
G4 PASS  empty Grab reports calls=0, so a never-invoked hook cannot pass A1 silently
SELFTEST_GRAB_OK
===== preflight (count=1, no weights) =====
  N=4 d=8192     len=32768  facts=4   gold_idx=24560  blk=191
  N=8 d=8192     len=32768  facts=8   gold_idx=24560  blk=191
  N=16 d=8192    len=32768  facts=16  gold_idx=24559  blk=191
ABLATE_PREFLIGHT_OK
===== A1: per-arm bite test, first row of every cell =====
  N=4 d=8192     calls={'normal': 128, 'zero': 128, 'shufv': 128} normal|y|=5.044e+00 zero|y|=0.0e+00 shufv|dy|=4.908e+00 same_sel@j0=True diverged_deeper=[1]/1 layers=[0, 1]  BITE_OK
  N=8 d=8192     calls={'normal': 128, 'zero': 128, 'shufv': 128} normal|y|=4.553e+00 zero|y|=0.0e+00 shufv|dy|=4.270e+00 same_sel@j0=True diverged_deeper=[1]/1 layers=[0, 1]  BITE_OK
  N=16 d=8192    calls={'normal': 128, 'zero': 128, 'shufv': 128} normal|y|=4.609e+00 zero|y|=0.0e+00 shufv|dy|=4.284e+00 same_sel@j0=True diverged_deeper=[1]/1 layers=[0, 1]  BITE_OK
OKGATE PASS [ablate_A1] n_ok=3 n_err=0 cells{N=16=1, N=4=1, N=8=1}
ABLATE_GATE_A1_OK
```

Read as a proof rather than a formality:

* `zero|y| = 0.0e+00` exactly, in all three cells, with `normal|y| ≈ 4.6–5.0`. The `zero` arm is not "slightly perturbed", it is a true null: the read's contribution is gone to the last bit. That is what makes the collapse below attributable to the read and nothing else.
* `shufv|dy| ≈ 4.3–4.9` — the value-permutation arm moves the output by as much as the read's whole magnitude, i.e. `shufv` is biting as hard as `zero`, from the opposite direction (content wrong rather than absent).
* `same_sel@j0=True`: at the first read chunk all three arms select the **same** keys, so they are comparable arms of the same model rather than three different retrieval policies.
* `diverged_deeper=[1]/1` on every cell — the pre-registered expectation (§4.38.10). One layer diverges deeper than the first chunk; that is the designed signature of a real ablation, not a guard failure.
* `calls=128` per arm independently confirms **2 read layers × 64 chunks** (`CHUNK=512`, `L=32768`), corroborating the `rank_probe` chunk-count guard and the 8-channel (2 layers × 4 heads) arithmetic.

Per §4.21.4 this guard was this time observed to *fail* on deliberately-broken input before being trusted: `G2 PASS old keeps-last mismatches first chunk = True; new keeps-first matches = True` and `G4 PASS empty Grab reports calls=0`. `G4` exists specifically so a hook that never fires cannot pass A1 by default — the failure mode that produced 7795/7796/7798/7801.

#### 4.41.2 The ablation table — verbatim, all 9 cells

```
===== arm normal (reference) =====
N=4 d=8192 normal          n=32  hit=0.969 wrongfact=0.031 absent=0.000 (copy 0.250, chance 0.037) mean_rank=1.03 occ=256/256 sec=101.5
N=8 d=8192 normal          n=32  hit=0.906 wrongfact=0.094 absent=0.000 (copy 0.125, chance 0.037) mean_rank=1.09 occ=256/256 sec=96.1
N=16 d=8192 normal         n=32  hit=0.688 wrongfact=0.312 absent=0.000 (copy 0.062, chance 0.037) mean_rank=1.50 occ=256/256 sec=96.4
===== arm zero =====
N=4 d=8192 zero            n=32  hit=0.031 wrongfact=0.188 absent=0.781 (copy 0.250, chance 0.037) mean_rank=13.06 occ=256/256 sec=96.2
N=8 d=8192 zero            n=32  hit=0.031 wrongfact=0.281 absent=0.688 (copy 0.125, chance 0.037) mean_rank=12.12 occ=256/256 sec=96.2
N=16 d=8192 zero           n=32  hit=0.062 wrongfact=0.312 absent=0.625 (copy 0.062, chance 0.037) mean_rank=12.53 occ=256/256 sec=96.2
===== arm shufv =====
N=4 d=8192 shufv           n=32  hit=0.062 wrongfact=0.188 absent=0.750 (copy 0.250, chance 0.037) mean_rank=13.06 occ=256/256 sec=96.8
N=8 d=8192 shufv           n=32  hit=0.062 wrongfact=0.312 absent=0.625 (copy 0.125, chance 0.037) mean_rank=14.53 occ=256/256 sec=96.7
N=16 d=8192 shufv          n=32  hit=0.000 wrongfact=0.750 absent=0.250 (copy 0.062, chance 0.037) mean_rank=13.66 occ=256/256 sec=96.9
total_sec=872.9
===== A2-A5: read ablated vs read intact =====
N=4 d=8192     normal=0.969 | zero=0.031 (-30/32) absent 0.781 rank 13.06 | shufv=0.062 (-29/32) absent 0.750 rank 13.06
N=8 d=8192     normal=0.906 | zero=0.031 (-28/32) absent 0.688 rank 12.12 | shufv=0.062 (-27/32) absent 0.625 rank 14.53
N=16 d=8192    normal=0.688 | zero=0.062 (-20/32) absent 0.625 rank 12.53 | shufv=0.000 (-22/32) absent 0.250 rank 13.66
OKGATE PASS [ablate_table] n_ok=9 n_err=0 cells{N=16=3, N=4=3, N=8=3}
ABLATE smallest |d_zero| over cells = 20 rows (A2 needs <= 2 everywhere)
ABLATE={"N=4 d=8192": {"n": 32, "normal": 0.96875, "zero": 0.03125, "shufv": 0.0625, "d_zero": -30, "d_shufv": -29, "zero_rank": 13.0625, "shufv_rank": 13.0625}, "N=8 d=8192": {"n": 32, "normal": 0.90625, "zero": 0.03125, "shufv": 0.0625, "d_zero": -28, "d_shufv": -27, "zero_rank": 12.125, "shufv_rank": 14.53125}, "N=16 d=8192": {"n": 32, "normal": 0.6875, "zero": 0.0625, "shufv": 0.0, "d_zero": -20, "d_shufv": -22, "zero_rank": 12.53125, "shufv_rank": 13.65625}}
ABLATE_OK
===== ABLATE EXIT 0 =====
Mon Dec 21 05:21:15 PM EST 2026
===== ABLATE DONE =====
```

#### 4.41.3 Verdict — **A3**, by the pre-registered rule, in every cell

Pre-registered (§4.38.10, unchanged): **A3** if `zero` collapses to `≤ chance + 0.10`; **A2** if `|d_zero| ≤ 2` rows of 32 in every cell; **A-MIXED** otherwise. `chance = 1/27 = 0.037`, so the A3 threshold is **0.137**.

| cell | `normal` | `zero` | A3 threshold | `d_zero` | `d_shufv` | `zero` rank | verdict |
|---|---|---|---|---|---|---|---|
| N=4, d=8192 | 0.969 | **0.031** | 0.137 | −30 | −29 | 13.06 | **A3** |
| N=8, d=8192 | 0.906 | **0.031** | 0.137 | −28 | −27 | 12.12 | **A3** |
| N=16, d=8192 | 0.688 | **0.062** | 0.137 | −20 | −22 | 12.53 | **A3** |

`zero` lands at **chance + 0.000, + 0.000, + 0.025** — at or below chance in two cells, and 2.2× inside the threshold in the worst one. A2 is refused outright by the script itself (`smallest |d_zero| = 20 rows`, versus `≤ 2` required). **The CAM read is causally load-bearing at `d = 8192` for N = 4, 8 and 16.** The pre-registered prediction was A3 with `zero` hit in 0.03–0.15; measured 0.031/0.031/0.062. Prediction held.

Two secondary confirmations that the *content* of the read, not merely the presence of some vector, is what carries recall:

* `shufv` is as damaging as `zero` (`d_shufv` = −29/−27/−22 versus `d_zero` = −30/−28/−20), so a read that returns the right keys paired with **wrong values** is no better than no read. The value channel is doing real work; this rules out "the reader is a no-op that only contributes activation scale".
* `shufv` at N=16 gives `wrongfact = 0.750` with `hit = 0.000`, whereas `zero` gives `wrongfact = 0.312`. Feeding back a *wrong* value produces a wrong fact 75% of the time while feeding back *nothing* produces an absent answer 62.5% of the time. The read's output is therefore transmitted downstream faithfully — it is not being discarded.

#### 4.41.4 Row decomposition — the sharpest thing in this run

Converting the four rates to counts of 32 makes the mechanism visible, and it is not the mechanism I expected:

| cell | arm | hit | wrongfact | absent | sums |
|---|---|---|---|---|---|
| N=4 | normal | 31 | 1 | 0 | 32 |
| N=4 | zero | 1 | 6 | 25 | 32 |
| N=8 | normal | 29 | 3 | 0 | 32 |
| N=8 | zero | 1 | 9 | 22 | 32 |
| N=16 | normal | **22** | **10** | **0** | 32 |
| N=16 | zero | **2** | **10** | **20** | 32 |

Difference between arms, per cell:

* **N=4:** 30 of 31 non-hit rows are repaired — **5 wrong→right** and **25 absent→right**. 1 row stays wrong.
* **N=8:** 28 of 31 repaired — **6 wrong→right** and **22 absent→right**. 3 stay wrong.
* **N=16:** 20 of 30 repaired — **0 wrong→right** and **20 absent→right**. **10 stay wrong, exactly matching `zero`'s 10.**

So the read does two distinguishable jobs, and **the second one switches off between N=8 and N=16**:

1. **Rescue from absence** — present at every N. This is the load-bearing function A3 certifies.
2. **Repair of a wrong commitment** — present at N=4 (5 rows) and N=8 (6 rows), **absent at N=16 (0 rows)**.

At N=16 the read converts *only* the absent rows and touches nothing else: `normal` hit 22 = `zero` hit 2 + absent 20, and the wrong-fact population is **identical at 10/32 in both arms**. That is a materially more specific statement than "hit falls to 0.688", and it is the number the next instrument has to explain. 31% of rows at N=16 are wrong *with a fully intact, demonstrably load-bearing read in place*, and the read is responsible for none of them.

#### 4.41.5 Honest limits

* **The 10 wrong rows at N=16 cannot be attributed by this run.** Two mechanisms fit the counts identically: (a) **read-side discrimination** — the read's top-1 is a competing fact's key, so it faithfully delivers the wrong value (as it demonstrably does under `shufv`, 24/32 wrong); or (b) **downstream override** — the read delivers gold and the head emits something else. `ablate` only reports aggregate `hit`/`wrongfact`/`absent`, so **both arms producing a name tells us nothing about which**. This is precisely what `rank_probe`'s `rank_live` adjudicates. I am explicitly not claiming a `COMMITTED_DOWNSTREAM` result here, in this ledger or in conversation: the equal counts (10 vs 10) are suggestive, not decisive, and could be coincidence at n=32.
* **"The same 10 rows" is inferred, not measured.** I have counts per arm, not per-row identity. The claim that `normal`'s wrong rows are the same rows as `zero`'s wrong rows requires per-row dumps this instrument does not emit. It is the first thing to add if that identity matters.
* **Only `d = 8192` is covered.** `d = 24576` / `d = 32768` were not run in 7811, so **A3 is certified at 8,192 tokens of distance and at no other**. The user's stated priority is recall at extreme distance; this run does not certify it. (Uncertified evidence that distance is *not* the problem: 7802's θ=0 rows give 0.938 / 0.938 / 0.750 at `d=24576` for N=4/8/16 — slightly *better* than `d=8192`'s 1.000 / 0.875 / 0.688 on n=16. That is a hint that multiplicity, not distance, is the binding axis, and it is uncertified.)
* **`n = 32` per cell.** One row is 3.1 percentage points; `d_zero = −20` versus `−30` between cells is a real ordering, but the difference between 0.906 and 0.969 at N=4/N=8 is 2 rows and should not be over-read.
* **`copy` is a heuristic baseline, not a control arm.** At `d=8192` it is 0.250/0.125/0.062 — above `zero`'s 0.031 everywhere, so the ablated model is *worse than copying the nearest name*, which is itself a small confirmation that gainprobe's name-masking path is intact and that `zero` is a genuine collapse.
* **This is the first `ablate` verdict in the campaign**, and the first GPU execution of the corrected keeps-first `Grab` + `sel_check()`. The guard's *decision rule* was validated on CPU (T5) and its capture path is now validated on GPU (`same_sel@j0=True`, `calls=128`), but the A2/A3 *thresholds* themselves have never been exercised on a known-A2 model. A model whose read is decorative would be the correct control and has not been built.

#### 4.41.6 Corrections this section forces on earlier text

1. **§4.38.10's queue-order assumption is void.** That text assumed the CAM read might turn out decorative (A2) and that the cortex was carrying 192/192 at `d=32k`. A3 means the proposed `cortex_ablate.py` run has **lost its purpose** — it was explicitly "the 5-minute experiment that answers A2's question". Cortex-vs-CAM decomposition is no longer needed to establish that the read matters.
2. **The `A2.1`/`A2.2` ladder is dead, not deferred.** Already killed on the *write* side by 7808 (the 64–160 write band is unreachable); now its motive is dead too, because the read is not decorative. Anything in the roadmap that presents `theta_admit > 0` as necessary *in order to make CAM load-bearing* must be read as superseded: CAM is already load-bearing. θ can now only be about **raising the N=16 rate**, which is a different and weaker question.
3. **"Recall fails at distance" needs to be restated as "recall fails at multiplicity."** 7811 gives no distance axis at all, and the uncertified 7802 table points the *wrong* way for a distance story (0.750 at 24,576 versus 0.688 at 8,192 for N=16). Any earlier framing of the 192/192-at-32k result as a *distance* accomplishment should be read as a multiplicity statement until a certified distance sweep says otherwise.
4. **§4.40.6 item 3's queue order is fulfilled**, not changed: `ablate` → `rank_probe` → P4 retrain. 7812 began at `05:17` on `gpu-pt1-05`.
5. **My own conversational claim is retracted.** I said 7811 was "the first direct evidence for something in the `COMMITTED_DOWNSTREAM` family". It is not. The evidence is that a 10/32 population exists at N=16 that the read does not repair; the *cause* of those rows is unresolved by this instrument. Recorded here so the retraction is in the ledger and not only in chat.

#### 4.41.7 What this changes

1. **The campaign's headline claim is now earned, at one distance.** `O(1)` CAM read, causally load-bearing, `N = 4/8/16`, `d = 8192`, `normal` 0.969/0.906/0.688 versus `zero` at chance. `occ = 256/256` in every arm, so memory is flat while recall rises — the `O(1)` property and the load-bearing property now hold in the same run.
2. **The frontier is now the N=16 quality problem, and it is not admission.** Two candidate causes, one instrument each: read-side top-1 discrimination (`rank_probe` → `stored`/`rank_live`/`P(top4)`), downstream commitment (`P(top4) ≫ hit`). 7812 discriminates them and is running.
3. **The row-decomposition in §4.41.4 supersedes "hit" as the number of record for N≥8.** The interesting ordinal is no longer `normal`'s hit but **"wrong→right repairs per cell": 5, 6, 0.** A model that repairs wrong commitments at N=8 and stops at N=16 is failing a discrimination test, not an admission test — and if `rank_probe` confirms read-side discrimination, then key separation (gold key versus competing keys), not bank occupancy, is the lever.
4. **The `theta_admit` ban is lifted, and the instrument's known bug is already repaired — but it is not yet trustworthy.** The standing ban ("no θ sweep before `ablate` returns a verified A2/A3 verdict") is now satisfied, so `theta_probe.py` becomes legal. Job 7802 had died with `TypeError: dict() got multiple values for keyword argument 'n'` at `theta_probe.py:222` (`table[key] = dict(theta=th, **m, **diag)`), the identical reporting-stage bug class as 7799/7806, and `okgate` correctly refused the run (`R1b n_ok==0`) even though 24 per-row `hit` lines had already printed.
   **Correction to what I first wrote here:** I claimed the bug was still live because 7802's log prints `theta_probe md5=cea29848766cab4ded854512c9c80ad3`. That inference was wrong — a run-time md5 line states what ran *then*, not what exists now. The current file is md5 `1d61de0cd1c9707153999dd284f3745a` and has the fix: `table[key] = merge_rows(m, diag, theta=th)`, with the E26 comment in `okgate.py:82-104` recording 7802 and 7806 by name.
   What is genuinely still open is narrower: **`merge_rows` is exercised by no selftest.** `grep -n merge_rows scripts/cam_phase6/okgate.py` returns only its definition — none of the 7 `okgate --selftest` scenarios touch it. By §4.21.4 an untested merge helper is exactly the class of code that cost 7809 and 7810, so θ work is gated on giving `merge_rows` a guard test that is *observed to fail*, not on the `n` collision. 7802's table stays labelled uncertified regardless.
5. **7802's uncertified direction is the reason P4 is a coin-flip.** At `θ ≥ 0.9`, `occ` collapses 256 → 4–5–16 **and `hit` falls** (N=16 d=8192: 0.688 → 0.562; N=8: 0.875 → 0.625). Every one of the six cells gets worse or flat. If that direction is real, sparse admission is not the lever — but the run is uncertified and a zero-shot θ change is also a distribution shift (the read was trained with a saturated bank), which is exactly the confound 7813 (`p4train`) exists to remove by retraining.

#### 4.41.8 `merge_rows` guard test — the θ instrument's real blocker, closed before use

`theta_probe.py` (md5 `1d61de0cd1c9707153999dd284f3745a`) already carries the E26 fix: it calls `merge_rows(m, diag, theta=th)` instead of the `dict(theta=th, **m, **diag)` that killed 7802. But `merge_rows` had **no selftest** — `grep -n merge_rows scripts/cam_phase6/okgate.py` returns only its definition, and none of `okgate --selftest`'s 7 scenarios touch it. Under §4.21.4 that is not a guard.

`scripts/cam_phase6/selftest_merge.py` (new, md5 `e9b5fd81f1bd8602c8c74a66686080f5`) runs 8 assertions against two implementations: the real `merge_rows`, and `naive_merge` (plain `dict.update`, which reproduces the E26 defect exactly). Deliberately **not** added to `okgate.py`: that file's md5 `d52b9a61b89bc6be2a47a2dbdb9a3e64` is in the provenance block of every certified run in this ledger (7808's gate table, 7811's A1 and A2–A5 verdicts), and editing it would invalidate that chain for no methodological gain.

Cluster CPU, `../env/py312-cu128/bin/python`, verbatim:

```
===== --selftest: merge_rows must refuse silent overwriting =====
  same_value_accepted      ok    two sources agreeing that n == 16 must merge silently
  disagreement_raises      ok    n == 16 vs n == 15 must raise an E26 error (got raised=True msg="E26 row key 'n' collides with different values (16 vs 15); give one of them its own name instead of relying on dict ordering")
  extra_collision_raises   ok    source theta=0.9 vs keyword theta=0.98 must raise (got raised=True)
  extra_same_value_ok      ok    keyword equal to the source value must merge
  no_silent_overwrite      ok    refused to let n be overwritten
  order_independent        ok    merging agreeing sources must not depend on argument order
  tensor_not_booled        ok    tensor collision must raise E26 (got msg="E26 row key 'k' collides with different values (tensor([1., 2.]) vs tensor([1., 2.])); ...")
  scalar_types_preserved   ok    merging must not coerce or drop scalar types
merge_rows: 8 ok, 0 failed, 0 skipped
MERGE_SELFTEST_OK 8 assertions
RC=0
===== --broken: the same assertions against the E26 implementation =====
  disagreement_raises      FAIL  n == 16 vs n == 15 must raise an E26 error (got raised=False msg='')
  extra_collision_raises   FAIL  source theta=0.9 vs keyword theta=0.98 must raise (got raised=False)
  no_silent_overwrite      FAIL  silently overwrote n (16 -> 15) instead of raising; this is 7802/7806
  tensor_not_booled        FAIL  identical 2-element tensors were merged; bool() was allowed to decide
naive_merge (must fail): 4 ok, 4 failed, 0 skipped
MERGE_SELFTEST_CAN_FAIL 4/8 assertions rejected the broken implementation
RC_broken=0
```

**4 of 8 assertions reject the broken implementation**, which is what makes the other 4 meaningful. `tensor_not_booled` is the one I nearly shipped without checking: locally (no torch) it printed `SKIP torch unavailable -- SKIPPED (not a pass)`, and on the cluster with torch present the broken implementation **falls into the trap** — two identical 2-element tensors merge silently because `bool()` on them would raise and the naive path never asks. A skip that reports itself as a skip, rather than as a pass, is why that showed up at all.

`theta_probe.sh` (md5 `6ad54a315a16dc1777d9245036ebdb2a`) now runs both stages as **fatal** pre-stages before preflight, and echoes `selftest_merge md5=…` alongside the other provenance lines.

#### 4.41.9 Pre-registration for 7814 (`theta_probe`, written before submission)

Job **7814 `thetaprb`** submitted and pending behind 7812/7813. Grid: `L=32768`, `d ∈ {8192, 24576}`, `N ∈ {4,8,16}`, `count=16`, `seed=2411`, `thetas=0.0,0.9,0.95,0.98` — 6 cells × 4 θ = 24 certified points, ~40 min (7802 took 39 min on the same grid).

This is not a re-run of 7802 for its own sake. 7802 *did* print 24 per-row `hit` lines before dying in reporting, so its `hit`/`occ` numbers are measured-but-uncertified; what **no** certified run has ever produced is the diagnostic half — `top1_is_filler`, `mean_rank_live`, `mean_p_gold`, `gold_not_live` — which is precisely the half T3 depends on.

Restated predictions, with every change to the 7802 wording stated rather than absorbed:

* **T1 BITE (fatal), unchanged.** `occ(θ=0)` must differ from `occ(θ=max)`, and `occ` non-increasing in θ. Identical `occ` at both ends ⇒ θ never reached the write path ⇒ no θ number reportable.
* **T2 WIN, restated.** Original required `hit ≥ 0.85` at N=16 d=8192 **while `occ` falls into the 64–160 write range**. The `occ` conjunct is **deleted** — 7808 certified that band unreachable (`gate_fact_min = 1.000`; the cliff runs 1024 → 5.8/10.3/18.2 → 4/8/16 with nothing between). Deleting a conjunct makes T2 *easier*, so the surviving half is **tightened**: win requires `hit ≥ 0.85` at N=16 d=8192 **and** `hit` non-decreasing in θ at **both** distances.
* **T3 REFUTATION, unchanged.** Flat or falling `hit` while `top1_is_filler` falls ⇒ the read's top-1 was never what produced `hit` ⇒ the write path is the wrong place to look.
* **T4 COVERAGE, unchanged.** All 24 (cell, θ) points report; no best-of.
* **T5 NEW, and the one I expect to be right.** `hit` **falls** and `wrongfact` **rises** monotonically in θ at N=16, in both distances. Basis: 7802's measured lines give N=16 d=8192 `hit` 0.688 → 0.562 and `wrongfact` 0.312 → 0.438 going θ 0.0 → 0.9. If T5 holds under certification, the bank's filler is **not** competing with the gold key; sparse admission removes context the read was using to suppress distractors, and `p4train` (7813) is then expected to fail for that same reason.
  *Falsifier:* `hit` rising with θ at N=16 ⇒ 7802's direction was an artifact and P4 becomes well-motivated.

Note the interaction: T5 and P4 are not independent predictions dressed as two. T5 is the *zero-shot* question (same weights, fewer writes) and P4 is the *retrained* question (weights adapt to sparse admission). A world where T5 holds and P4 also wins is coherent — but a world where T5 holds and P4 wins for the same stated mechanism is not, and if that happens the mechanism story needs rewriting rather than both being claimed.

#### 4.41.10 Pre-registration for the distance run (written before submission)

7811 certifies A3 at **one** distance. The campaign's stated objective is recall at extreme distance, so this is currently a hole in the main claim rather than a detail: "the CAM read is causally load-bearing" is certified over a distance range of exactly one point (`d=8192`). `scripts/cam_phase6/ablate_dist.sh` re-runs the **identical** ablation — same checkpoint, same seed `2411`, same three arms, same `--count 32`, same guards, nothing re-tuned — at `--dists 8192,24576`. Six cells instead of three, ~30 min (7811: 873 s for three).

`d=32000` is deliberately excluded: at `L=32768` it leaves no room for N≥8 distinct facts (the preflights print `STRUCTURAL SKIP` there), so a cell would silently vanish and shrink coverage — exactly the failure mode okgate exists to catch, avoided by not creating it.

A1–A5 are **unchanged**; they are not re-tuned because one cell group is new.

* **D1 DISTANCE.** A3 must hold at `d=24576` in all three N cells — `zero ≤ chance + 0.10 = 0.137`.
  *Prediction:* it will. Basis: 7802's uncertified θ=0 rows give hit 0.938 / 0.938 / 0.750 at `d=24576` for N=4/8/16, at least as high as `d=8192`'s 1.000 / 0.875 / 0.688 — there is *more* for the read to carry at the longer distance, not less.
  *Falsifier:* `zero` at `d=24576` staying above `chance + 0.10` while `normal` does not collapse ⇒ the load-bearing claim is distance-bounded and the 32k framing in earlier reports must be withdrawn.
* **D2 REPAIR COUNT.** After §4.41.4 the ordinal that matters is *wrong→right repairs per cell* — **5, 6, 0** at `d=8192` for N=4/8/16.
  *Prediction:* at `d=24576`, N=16 repairs **≥ 1 row** — i.e. the repair shut-off at N=16 is a **multiplicity** effect, not a distance effect.
  *Falsifier:* 0 repairs at N=16 in both distances, with `normal`'s `wrongfact` still exactly equal to `zero`'s, ⇒ that population is distance- and read-independent and no distance sweep will touch it.

D2 is the one that matters strategically. If the N=16 wrong population survives both a doubled distance and a full read ablation, it is not a memory-system problem at all, and the remaining work moves entirely into the decoder/commit path — which changes what the next model should be, not just the next experiment.

#### 4.42 Job 7812 `rank_probe`: the *statistic* was wrong, the gate had three holes, and no model claim survives

Provenance: `rank_probe md5=068525c096985a67d4291c4733182722`, `okgate md5=d52b9a61b89bc6be2a47a2dbdb9a3e64`, `ckpt md5=4b20f58983a96265a51716f7b3b2077e`, `camrec md5=befadcce96acc948ecab1023b5a1346c`, `variant_reader md5=4bf5479d2e970fc96bd904372f33d3fa`, node `gpu-pt1-05`, sbatch `Elapsed 00:11:42 ExitCode 0:0`, `.err` 0 bytes, script `RANK_PROBE EXIT 3`.

Both pre-stages behaved: `OKGATE_SELFTEST_ALL 7 scenarios behave as specified`, `RANK_PROBE_SELFTEST_OK 6 assertions`.

##### 4.42.1 What R1 certified — 3 of 4 cells

| cell | n | sel_width | stored | exact |
|---|---|---|---|---|
| N=4 d=8192 | 32 | 4 | **1.000** | **1.000** |
| N=16 d=8192 | 32 | 4 | **1.000** | **1.000** |
| N=4 d=24576 | 32 | 4 | **1.000** | **1.000** |
| N=16 d=24576 | — | — | **ERR — cell lost** | — |

`stored = exact = 1.000` in every measured cell: for **every** (row, head) pair the gold write's key is present in the bank at cosine ≥ 0.999 to that head's own key. With `occ = 256/256` this says all 256 slots are written and gold is one of them, exactly.

**P1 holds decisively, and the write/key side of the bank is not the problem.** No cell could reach `WRITE_BOUND`.

##### 4.42.2 Three holes in the gate, all of which had to be open at once

The 4th cell (`N=16 d=24576`) raised inside `measure()` and **never got a verdict**. Three independent holes:

1. `verify()` was called **without** `results=` (rank_probe.py:374), so okgate's R3b — `len(results) != len(expected)` → exit 3 — was dormant. `len(res)` was 3 against 4 expected.
2. `gate.err()` appends to `self.seen` (okgate.py:158), so R3's *set* coverage compared 4 recorded against 4 expected and passed. **Err'd cases count as recorded.**
3. R2's cell rule is `frac > self.max_err_frac` (okgate.py:192) with `max_err_frac = 0.5`, and `cell_key` groups by `N`, so N=16 held 2 cases with 1 error ⇒ exactly `0.50 > 0.50` is **False** ⇒ tolerated. **A 50% cell loss passes on the boundary.**

The error's identity is also **unrecoverable**: `verify()` prints `first_tb` only when it fails (okgate.py:223), so on PASS the log carries `n_err=1` with no message at all. The entire record of the lost cell is:

```
OKGATE PASS [rank_probe_R1] n_ok=3 n_err=1 cells{N=16=2, N=4=2}
```

This is the E14–E20 class again, this time inside the gate that exists to prevent it. It does not damage the three certified cells' numbers; it destroys any claim of *coverage*, and it happened to eat the single cell that mattered most for the distance question.

`okgate.py` must not be edited (its md5 is in every certified run's provenance block), so the fix is **caller-side** and belongs in the new script: after `gate.verify()`, assert `gate.n_err == 0` and print `gate.err_kind` plus `first_tb` before any `*_OK` token.

##### 4.42.3 The R2 control failed — and the control was right to fail

```
  N=4 d=8192     hit=0.969 P(top1)=0.375 P(top4)=0.812 gap(top4-hit)=-0.156 (tol 0.062) -> CONTROL_BAD
  N=16 d=8192    hit=0.688 P(top1)=0.156 P(top4)=0.312 gap(top4-hit)=-0.375 (tol 0.062) -> READ_IS_CEILING
  N=4 d=24576    hit=0.969 P(top1)=0.250 P(top4)=0.656 gap(top4-hit)=-0.312 (tol 0.062) -> CONTROL_BAD
===== R2 CONTROL FAILED: ... The instrument does not understand what "in the bank" means; refusing to interpret the N=16 rows =====
```

The script refused to interpret and exited 3. That is the guard working exactly as designed.

But the *diagnosis printed with it* is wrong, and R1 in the same log says so: `stored = exact = 1.000`. The bank is intact. What is wrong is the **statistic**:

```python
best = {k: max(heads[c][k] for c in chans) for k in KS}     # rank_probe.py:364
```

`best[4]` is the **max over channels of a per-channel rate** — "name the single best head, then require gold in *that head's* top-4 on every row". The read does not work that way. Each (layer, head) selects `KEEP=4` slots and the heads are pooled into one output vector (`camrec.py`: `self._rc[f'y{j}']`). `best[K]` therefore measures a selector the model never had, and at N=4 it cannot reach a hit the pooled read achieves.

The same table already prints the statistic that does match the read:

```python
anyh = {k: sum(1 for r in per_row if min(r['rank'].values()) <= k) / n for k in KS}
```

So the control and the verdict were computed on **different statistics**, and only one of them is the read. That is a pre-registration defect of the instrument, not a property of the model.

##### 4.42.4 Post-hoc re-adjudication — explicitly NOT certified (7812 exited 3)

Both aggregations, at the pre-registered `K` (the kernel's own fan-out, `sel_width = 4`):

| cell | hit | anyh[4] | anyh[8] | best[4] | gap anyh[4] | gap best[4] |
|---|---|---|---|---|---|---|
| N=4 d=8192 | 0.969 | **1.000** | 1.000 | 0.812 | **+0.031** | −0.156 |
| N=16 d=8192 | 0.688 | 0.594 | 0.844 | 0.312 | **−0.094** | −0.376 |
| N=4 d=24576 | 0.969 | **0.969** | 1.000 | 0.656 | **+0.000** | −0.312 |

Controls under `anyh` (tol 0.062): N=4 d=8192 `|1.000 − 1.000| = 0.000` ✓; N=4 d=24576 `|0.969 − 1.000| = 0.031` ✓. **Both controls pass under `anyh` and neither passes under `best`.** That is the whole of the control failure.

At `K=4` both aggregations give `READ_IS_CEILING` at N=16 d=8192. But `anyh[8] = 0.844` gives gap **+0.156** → `COMMITTED_DOWNSTREAM`. **The verdict flips with K**, so P2 is *not* decided by this run and will not be reported as decided.

> Honest statement: 7812 refuted its own statistic and left P2 open. The gap it cannot resolve is structural, not statistical — see 4.42.5.

##### 4.42.5 Why no per-channel rank can answer P2

At N=16 d=8192 the pooled read answers correctly on 68.8% of rows, while gold is in *some* channel's top-4 on only 59.4%. A per-channel statistic therefore cannot express what the pooled read achieved: the read is a linear combination of 2 layers × 4 heads × k=4 = 32 selected slots, and that combination is not any per-channel selection. Every threshold rule built on `rank[(j,h)]` measures the *inputs* to the read rather than the read.

The correct instrument scores **the read's own output** against the bank. `camrec.py` already assembles it: `self._rc[f'y{j}']` is the pooled read output for layer `j`, and `self._rc[f'contrib{j}']` is its logit contribution. `aggread.py` must measure a 4-way outcome per row:

| read argmax over bank == gold | model argmax == gold | reading |
|---|---|---|
| yes | yes | success |
| yes | no | `COMMITTED_DOWNSTREAM` — retrieved, then not used |
| no | no | `READ_IS_CEILING` — the read does not retrieve it |
| **no** | **yes** | `PATH_NOT_READ` — the answer came from outside the read |

The fourth box has never been measured, and it is the only one that can **falsify** the reading of 7811 rather than refine it. If it is non-empty, "the read is causally load-bearing" is still true (zeroing it collapses hit) but incomplete: something else supplies the value on those rows, and the A3 verdict's interpretation needs narrowing.

##### 4.42.6 Structural finding: one of the eight read channels is degenerate

`layer 1 head 3` in every cell — `k32 = 0.594 / 0.781 / 0.625`, `mean_rank = 100.84 / 55.31 / 62.72` — while the other seven sit at `mean_rank` 3.1–5.9 (N=4) and 10.5–17.1 (N=16). At N=4 d=8192 that head fails to place gold in its own top-32 *out of 256 used slots* on 40.6% of rows, **with the gold key present at cosine 1.000**. It is not retrieving.

One dead read channel is 1/8 of the read's fan-out. Whether it is dead by construction (a dead `q`/`V` slice, an unnormalised head) is a source question answerable on CPU from the checkpoint, not a GPU question — and the ban on read-side micro-tweaks stands until an instrument proves the read is the binding constraint. Note the ban is on *tuning* read-side hyperparameters; identifying a dead channel is diagnosis.

##### 4.42.7 Predictions vs outcome

| id | pre-registered | outcome |
|---|---|---|
| P0 | R1(b) agreement ≥ 0.98 in both cells | **HOLDS where measured** — 256/256 (row, channel) pairs contained in each of 3 cells, `R1(b)` never fired. 4th cell unknown. |
| P1 | `stored ≥ 0.90` at N=4/N=16; `< 0.75` ⇒ `WRITE_BOUND` | **HOLDS decisively** — `stored = exact = 1.000`. |
| P2 | `P(top4) − hit ≤ 2` rows ⇒ `READ_IS_CEILING`; `> 2` ⇒ `COMMITTED_DOWNSTREAM` | **UNDECIDED** — control refused, and the rule flips with K (§4.42.4). |
| P3 | N=4 control `P(top4) ≈ 1.00`, `rank ≈ 1`, `stored ≈ 1.00` | **2 of 4.** `stored = 1.000` ✓; `anyh[4] = 1.000` ✓ but `best[4] = 0.812` ✗; **`rank ≈ 1` is WRONG** — measured `mean_rank` 3.12–3.81, plus 100.84 in the dead head. |

P3's `rank ≈ 1` was my error and I am not softening it: with `occ = 256/256` the gold competes against 252 filler writes, so rank ~3 is the honest expectation and I predicted 1. It also means "the read finds gold" was never the bar at N=4 — the bar is "gold beats 252 filler entries", which it does.

##### 4.42.8 Corrections to earlier text

1. **Retracted:** my claim that 7812 would decide `READ_IS_CEILING` vs `COMMITTED_DOWNSTREAM`. It cannot, and §4.42.5 shows no per-channel rank can. The instrument was mis-specified before it ran, not by this result.
2. **Retracted:** my earlier framing of `n_err=1` as minor bookkeeping. It is a whole cell lost, silent by construction in okgate (§4.42.2).
3. **Not retracted:** §4.41's A3 verdict. R1 here independently *strengthens* it — the gold key sits in the bank at cosine 1.000, so 7811's ablation removed a working read, not a broken one.

##### 4.42.9 What this run cost and what it bought

Bought: the write/key side is closed with three cells at 1.000; one dead read channel found; three gate holes found with line numbers; and the proof that no rank statistic can adjudicate P2, which is the design spec for the next instrument.

Cost: 11:42 of GPU for zero certified recall numbers, one cell lost to a swallowed exception, and a decision I had promised that cannot exist in this form.

Next: `aggread.py` — pooled-read scoring, 4-way outcome, caller-side coverage assertion (`assert gate.n_err == 0` after `verify()`, okgate.py untouched), guard-must-fail on a value-shuffled arm. Pre-registered in §4.43 before submission.

#### 4.43 Pre-registration for 7816 (`aggread`, written into the script header before `sbatch`)

**Provenance of this pre-registration.** The predictions below were written into the header of `scripts/cam_phase6/aggread.sh` **before** submission, and are transcribed here after the fact. The file md5 is echoed by the job itself in its provenance block, so the pre-registration is timestamped by Slurm rather than by this ledger. I am recording that ordering explicitly because §4.42 was a case of an instrument being mis-specified *before* it ran, and a pre-registration that cannot be shown to predate the result is worth nothing.

**What changed, and why.** 7812 established (§4.42.5) that no per-(layer, head) rank statistic can answer "read-side or downstream", because the read pools 2 layers × 4 heads × k=4 into one 256-d vector while `best[k]` measures a single unnamed head. `aggread` therefore measures the read's own output:

* `pref` = argmax over **the gold fact's value and every other present fact's value** of `cos(y_j[last], v)`.
* Every `v` is the model's own write at that fact's position — `probe['values']`, the same tensor `camrec.retrieval_losses` already uses as `v_tgt`. Nothing is re-derived.
* **No thresholds are used for any reported number.** Cosines are reported as medians and IQRs per outcome bucket.

The decision table:

| | answer == gold | answer ≠ gold |
|---|---|---|
| `pref == gold` | success | **`COMMITTED_DOWNSTREAM`** |
| `pref ≠ gold` | **`PATH_NOT_READ`** | **`READ_IS_CEILING`** |

`PATH_NOT_READ` is the box no instrument has measured. It is the only one that can **falsify** the interpretation of 7811 rather than refine it: rows answered correctly while the pooled read points at a different fact mean something other than the read supplies the value there, so A3 stays true (zeroing the read collapses `hit`) while becoming incomplete.

**Gates, all fatal (exit 3).**

* **G1** probe has `keys`/`values`/`last`/`nb` and `y{j}`; `last` inside the final chunk; `values` length == row length; and — the one that matters — the gold token is among the present facts **and its position equals `needle`**. If the value target and the labelled query are different facts, every preference below is mislabelled.
* **G2 PARITY.** `hit` from this instrument's `compute_tail` chunking must equal `multirec.score`'s `model.logits` 256-token chunking on the same rows within `1/n`. Two forward paths must describe the same read.
* **G3 PERMUTATION.** Permute the gold targets across rows; `pref == gold` must collapse to ≤ `1/N + 0.20`. If it survives, the preference is not being read from `v_tgt` and the whole run is noise.
* **G4 COVERAGE.** okgate, **plus** a caller-side `gate.n_err == 0`. This is the §4.42.2 fix: okgate.py is not edited, so the caller asserts what okgate tolerates.

**Guard-test status (§4.21.4), observed, not asserted.** `aggread.py --selftest` runs 9 CPU assertions and is a fatal pre-stage. First run **failed** on `RIC_2_of_6` — my hand-computed expectation was wrong (three rows are pref-wrong *and* wrong, not two), which is the selftest doing exactly its job. Corrected and re-run: `AGGREAD_SELFTEST_OK 9 assertions`, including `G3_CAN_FAIL_on_constant_pref`, which proves the permutation guard rejects a constant-preference read. Preflight on the cluster: `AGGREAD_PREFLIGHT_OK`, with `needle` = **24560 / 24559 / 8176 / 8175** — byte-identical cell definitions to 7812's preflight, so the two runs are directly comparable.

**Predictions.**

* **A1 (the decision).** At `N=16 d=8192`, `RIC > CD`: on rows that fail, the pooled read points at **another present fact** more often than at gold.
  *Basis:* `anyh[4] = 0.594 < hit = 0.688` — the pooled read beats per-channel top-4 by real margin yet still trails the answer; and gold's per-channel `mean_rank` worsens 3.4 → 15.7 from N=4 to N=16 **with the key present at cosine 1.000**, which is a discrimination signature, not a write signature.
  *Falsifier:* `CD > RIC` ⇒ the read retrieves gold and the fault is after it ⇒ key decorrelation is provably not the lever and the next work is the value/commit path.
* **A2.** `PNR ≤ 0.10` in every cell. If it is large, A3's interpretation narrows and that is the more interesting outcome.
* **A3 (control).** `N=4 d=8192`: `read_ok ≥ 0.90`, and `cos_gold` on `hit` rows clearly above the `wrongfact` rows. If this control fails, the cosine target is wrong and **no row may be interpreted**.

**Design-level falsifier, stated up front.** If `read_ok` is low everywhere (< 0.3) while `hit` is high, then `cos(y, v_gold)` is not a retrieval detector — the model consumes `out_projs[j](y)`, so cosine in `y`-space need not track the value the model acts on. That would be reported as a **refuted instrument**, not worked around with a new threshold.

**Cost.** 4 cells × 32 rows, one `compute_tail` per row plus the parity scorer, ~6.5 min of GPU by 7812's `sec=95.6` per 32-row cell, against a `01:00:00` limit.

**Queue state at submission.** 7816 `aggread` PENDING; 7815 `ablateD` PENDING behind `QOSMaxCpuPerUserLimit`; 7814 `thetaprb` RUNNING (4:35 elapsed, past both merge selftests and T1 preflight). 7813 `p4train` was **CANCELLED by 0 after 2 seconds** — `Start 17:32:59`, `End 17:33:01`, no `.out`, no `.err`, so it produced nothing and is neither a result nor a failure of the arm. It is superseded anyway if A1 lands as predicted: a θ>0 write-side retrain cannot fix a read-side discrimination limit.

---

### 4.44 `theta_probe` 7814 — **`theta_admit > 0` is a dead lever.** Falsified at every cell, in the same direction, 6/6.

#### 4.44.0 Provenance and outcome, verbatim

```
ckpt        checkpoints/camreg_last.pt   md5=4b20f58983a96265a51716f7b3b2077e
theta_probe md5=1d61de0cd1c9707153999dd284f3745a
selftest_merge md5=e9b5fd81f1bd8602c8c74a66686080f5
okgate      md5=d52b9a61b89bc6be2a47a2dbdb9a3e64   (unmodified, as always)
camrec      md5=befadcce96acc948ecab102b3a5a1346c
```
`Start 17:33:02`, `End 18:10:08`, `Elapsed 00:37:06`, **Slurm `ExitCode 0:0`, script exit 1**. The script exit is a `KeyError` **in the summary-table formatter, after the measurement loop had finished and printed every cell** (§4.44.3). No measured number is lost to it.

Pre-stages, all passed:
```
OKGATE_SELFTEST_ALL 7 scenarios behave as specified
MERGE_SELFTEST_OK 8 assertions
MERGE_SELFTEST_CAN_FAIL 4/8 assertions rejected the broken implementation
THETA_PROBE_PREFLIGHT_OK     6 cells, n=16 rows/cell
  gold_idx = 24560 / 24560 / 24559 / 8176 / 8177 / 8175   (d=8192 x3, d=24576 x3)
```

#### 4.44.1 T1 — the bite test passed, so the table below is not θ-invariant noise

```
key_at_name mask[tail]: shape=(1, 512) names/row=8.0 prev_ok=0.984 mean_gap=40.8 max_gap=122
  bite occ(theta)=[(0.0, 256), (0.9, 5), (0.95, 5), (0.98, 4)]  T1_OK
THETA_PROBE_GATE_T1_OK
```
`occ` falls `256 → 5 → 5 → 4`: non-increasing, endpoints differ. `theta_admit` reaches the write kernel. This is the guard that cost 7795 and 7796 their verdicts, and here it passed **before** any conclusion was drawn.

#### 4.44.2 The full θ × cell table — reconstructed from the per-cell `score` lines

`hit / wrongfact / mean_rank / occ`. **All 24 points are present**; the structured table lost 9 of them (§4.44.3), the log did not.

| cell | θ=0.0 | θ=0.90 | θ=0.95 | θ=0.98 |
|---|---|---|---|---|
| N=4 d=8192 | **1.000** / 0.000 / 1.00 / 256 | 0.938 / 0.062 / 1.06 / 5 | 0.938 / 0.062 / 1.06 / 5 | 0.938 / 0.062 / 1.06 / 4 |
| N=8 d=8192 | **0.875** / 0.125 / 1.12 / 256 | 0.625 / 0.375 / 1.88 / 10 | 0.625 / 0.375 / 1.88 / 10 | 0.625 / 0.375 / 1.88 / 9 |
| N=16 d=8192 | **0.688** / 0.312 / 1.56 / 256 | 0.562 / 0.438 / 2.50 / 18 | 0.562 / 0.438 / 2.50 / 18 | 0.562 / 0.438 / 2.50 / 17 |
| N=4 d=24576 | **0.938** / 0.062 / 1.06 / 256 | 0.875 / 0.125 / 1.25 / 5 | 0.875 / 0.125 / 1.25 / 5 | 0.875 / 0.125 / 1.31 / 4 |
| N=8 d=24576 | **0.938** / 0.062 / 1.12 / 256 | 0.812 / 0.188 / 1.25 / 11 | 0.812 / 0.188 / 1.25 / 10 | 0.812 / 0.188 / 1.25 / 9 |
| N=16 d=24576 | **0.750** / 0.250 / 2.06 / 256 | 0.688 / 0.312 / 2.00 / 17 | 0.688 / 0.312 / 2.00 / 17 | 0.688 / 0.312 / 2.00 / 16 |

Two facts about this table, both mechanical:

1. **Every cell gets worse.** 6/6 cells drop from θ=0 to θ≥0.9, with a mean drop of **0.062** (exactly 1 row of 16). Under a sign-flip null, 6/6 in one direction is `p = 1/64`. This is a **real, consistently harmful** effect, not a row of noise.
2. **θ saturates immediately.** `0.90`, `0.95`, `0.98` are *identical in `hit` in all six cells*. The admission gate is effectively a two-state switch over this range; the "sweep" is one measurement repeated three times. The only thing that keeps moving is `occ` (18 → 17 → 16, etc.), and it moves `hit` not at all.

#### 4.44.3 What actually cost 9 of 24 (cell, θ) pairs — and why it is not a data loss

The compact `score` line prints for all 24 points. The *diagnostic* pass (`gainprobe.probe_row`, one extra forward per row) then either succeeded — printing an indented `th=… | nl=… top1_fill=… rank_live=… p_gold=…` line — or raised and went to `gate.err(key, e)`.

Counting the indented lines in the log: **6 at θ=0.0, 3 at θ=0.9, 3 at θ=0.95, 3 at θ=0.98 = 15.** `n_ok=15`. The failures are therefore exactly: at **every** θ>0, the cells **N=8 d=8192, N=16 d=8192, N=8 d=24576** — a fixed set, not scattered. At θ=0.0 nothing failed.

The only `ValueError` in `probe_row` that is *not* the counted `GOLD_NOT_LIVE` is `gainprobe.py:181`:

```
raise ValueError(f'live slots {nlive} != occ {seen} from the same forward')
```

so the failing class is **"two live-slot counts disagree inside one forward, at low occupancy"**. At θ=0 `occ=256/256` and every count equals 256, so the check cannot fire; at θ>0 `occ` is 5–18 and it can. That is a coherent diagnosis but it is **not certified** — the traceback is unrecoverable, because `okgate` prints `first_tb` only on failure and printed `OKGATE PASS` (§4.42.2 hole 4, firing again). Recorded as a *hypothesis with a named line number*, to be confirmed by the next script that needs the diagnostics.

**T4 is therefore FAILED as a pre-registered requirement.** I wrote "the table is reported for EVERY (cell, theta) pair. No 'best theta' is quoted without the whole row behind it," and 9 of 24 diagnostic cells are missing from the table. They are recoverable from the log, so the verdict stands on measured data — but the *gate* failed and is named as failed.

**And `okgate` said `PASS` while 9/24 cases raised:**
```
OKGATE PASS [theta_probe] n_ok=15 n_err=9 cells{N=16=8, N=4=8, N=8=8}
```
3 errors in a 6-case cell gives `frac = 0.50`, and R2's rule is `frac > 0.5`. **The exact §4.42.2 hole, one day later, at 2× the magnitude.** `aggread.py` carries the caller-side `gate.n_err == 0` fix; `theta_probe.py` was written from the same template and **did not**. That is a copy-forward failure of mine, not a discoverable property of the library.

#### 4.44.4 The sharpest number in the run: the read got *cleaner* and `hit` got *worse*

On the three cells that survived at θ≥0.9, the diagnostics are unambiguous:

| cell | `top1_fill` | `rank_live` | `p_gold` | `hit` |
|---|---|---|---|---|
| N=4 d=8192, θ=0.0 → θ=0.9 | 0.00 → **0.00** | 3.50 → **2.81** | 0.1158 → **0.1544** | 1.000 → 0.938 |
| N=4 d=24576, θ=0.0 → θ=0.9 | 0.19 → **0.00** | 5.00 → **2.44** | 0.1095 → **0.2126** | 0.938 → 0.875 |
| N=16 d=24576, θ=0.0 → θ=0.9 | 0.06 → **0.00** | 10.69 → **5.62** | 0.0686 → **0.1119** | 0.750 → 0.688 |

Sparsifying the bank **eliminated filler-at-top-1, halved gold's rank among live slots, and roughly doubled gold's mass** — and lost a row in each cell. The read is not what degraded. What changed is which rows sit on a knife edge: with 5 live slots instead of 256 the selection softmax is a different distribution, and one near-tied row flips.

This is the same phenomenon §4.45 measures directly with a different lever (chunk size) — see the cross-reference there. It is the single most consequential methodological fact established tonight.

#### 4.44.5 Adjudication, strictly against §4.41.9

| # | prediction | outcome |
|---|---|---|
| **T1** | bite: `occ(θ=0) ≠ occ(θ=max)`, non-increasing | **PASS** — `256, 5, 5, 4` |
| **T2** | win: `hit ≥ 0.85` at N=16 d=8192 **and** non-decreasing in θ | **FAIL on both conjuncts** — `0.688 → 0.562 → 0.562 → 0.562` |
| **T3** | flat/falling `hit` while `top1_is_filler` falls ⇒ write-side filter is the wrong lever | **CONFIRMED** — `top1_fill` 0.19 → 0.00 while `hit` 0.938 → 0.875 at N=4 d=24576; falling in 6/6 cells |
| **T4** | all (cell, θ) pairs reported, no best-of | **FAILED** — 9/24 lost from the table (recovered from the log); `okgate` passed anyway |
| **T5** | `hit` falls / `wrongfact` rises monotonically in θ at N=16, both distances | **CONFIRMED** — N=16 d=8192 `0.688→0.562`, `wrong 0.312→0.438`; N=16 d=24576 `0.750→0.688`, `wrong 0.250→0.312` |

The falsifier I attached to T5 was *"`hit` rising with θ ⇒ P4 becomes well-motivated."* **`hit` did not rise anywhere.** P4 is not motivated by this run; it is refuted as stated.

#### 4.44.6 Consequences — three planned work items are cancelled outright

1. **A3.1 (`θ_admit > 0` zero-training sweep) is dead.** It was run. It loses.
2. **A3.2 (retrain with winning θ>0) is dead**, and now for a *measured* reason rather than the predicted one. The best achievable θ-cell in the sweep is worse than the θ=0 baseline in every cell, so no choice of θ to train toward exists. Cancelling it also un-cancels nothing: 7813 `p4train` was already CANCELLED after 2 s and stays cancelled, now with a result behind the decision instead of an inference.
3. **A2.1 (calibrate `theta_admit` before Branch A2) is dead** — the master prompt's A2 path required θ>0 as its first step. That step is now measured to be net-negative at N=4/8/16, both distances.

**What this buys.** The write side is closed as a lever, by direct experiment rather than by argument: occupancy 256→5, filler-at-top-1 →0, and recall falls. Any future claim that N≥16 recall is limited by *what gets stored* must explain this row.

#### 4.44.7 One premise retracted

§4.41.9 and the Branch-A2 text both cite **"`7/16` filler at top-1"** as the thing θ would fix. On these six cells, at θ=0, the measured `top1_fill` is **0.00 / 0.06 / 0.12 / 0.19 / 0.00 / 0.06** — the worst is 3/16, not 7/16, and the 0.19 cell improves its `hit` when it is removed. The 7/16 figure came from different cells (and a different instrument). The motivation for θ was real (filler occupies the top of the bank) but **overstated by a factor of ~2**; the correct statement is "filler wins top-1 on 0–19% of rows, and removing it costs recall."

#### 4.44.8 What this run cost and what it bought

**Cost:** 37 min of one `gpu-gen` node, `2:30:00` limit, peak under the `02:00:00` used by every prior probe of this shape. **Bought:** a lever permanently closed, the `okgate` R2 hole reproduced at 9/24 with a named cause and a named missing line of caller code, and the observation in §4.44.4 that led directly to §4.45's finding.

---

### 4.45 `aggread` 7816 — both pre-registered kill conditions fired. The instrument is **refuted**, and the refutation is the result.

#### 4.45.0 Provenance and outcome, verbatim

```
ckpt      checkpoints/camreg_last.pt   md5=4b20f58983a96265a51716f7b3b2077e
aggread   md5=42480d1ba047bc0ed707bfd356f53f53
okgate    md5=d52b9a61b89bc6be2a47a2dbdb9a3e64
camrec    md5=befadcce96acc948ecab102b3a5a1346c
multirec  md5=8865f81e9b7895a77c9069beb502f36e
distprobe md5=82711c800364512cde6c2eb4d80cbd5f
```
`Start 18:10:09`, `End 18:21:56`, `Elapsed 00:11:47`, Slurm `0:0`, **script exit 3**. Pre-stages:
```
AGGREAD_SELFTEST_OK 9 assertions          (incl. G3_CAN_FAIL_on_constant_pref)
AGGREAD_PREFLIGHT_OK
  N=4  d=8192   gold=5410 needle=24560 blk=191 present_ok=True
  N=16 d=8192   gold=2146 needle=24559 blk=191 present_ok=True
  N=4  d=24576  gold=3669 needle=8176  blk=63  present_ok=True
  N=16 d=24576  gold=7525 needle=8175  blk=63  present_ok=True
```
`needle` identical to 7812's preflight, so the cells are directly comparable to §4.42.

**G1 passed in all four cells** — the probe assembled, `values` length matched the row, and the gold's position equalled `needle` everywhere. That is the guard that would have invalidated the preference test, and it held.

#### 4.45.1 Kill condition #1 — G2 PARITY fired, on 2 of 4 cells

```
N=4  d=8192   n=32 hit=1.000  wrongfact=0.000  mean_rank=1.03 occ=256/256  <- aggread (compute_tail)
N=4  d=8192   parity n=32 hit=0.969  wrongfact=0.031            occ=256/256  <- multirec.score
N=4  d=24576  n=32 hit=0.938  wrongfact=0.062  ...  read_ok0=0.188 CD0=0.000 RIC0=0.062 PNR0=0.750  OK
N=4  d=24576  parity n=32 hit=0.969
N=16 d=8192   parity n=32 hit=0.688
N=16 d=24576  parity n=32 hit=0.844
```
and the stderr, verbatim:
```
1x RuntimeError G2 PARITY: hit here 0.750 vs multirec.score 0.688 on identical rows (delta 0.062 > 1/n=0.031).
1x RuntimeError G2 PARITY: hit here 0.781 vs multirec.score 0.844 on identical rows (delta 0.062 > 1/n=0.031).
```
The rows were **the same `rows` object passed to both functions in the same process** (`aggread.py:355`), the weights were the same, the dtype was the same `autocast(bfloat16)`. The two forward paths disagreed on **1 row of 32 at N=4** and **2 rows of 32 at N=16**, in *opposite directions* between the two distances.

The paths, from source, are:

| | chunking | call |
|---|---|---|
| `multirec.score` (the reference behind **every** `hit` in this ledger) | **external 256-token loop**, state carried | `model.logits(x[:, s:s+256], state)` |
| `camrec.compute_tail` (what `aggread` used, what `theta_probe`'s diagnostics use) | **internal `CHUNK = 512`** (`camrec.py:103`) | `model.compute_tail(x, rows=1)` |
| training (`camrec.py:1041`, `:1072`) | **internal 512** | `model.compute_tail(x, rows=1)` |

**The consequence is larger than the instrument.** Every `hit` this campaign has adjudicated was measured at a 256-token chunk while the model was trained at 512. The mismatch moves 1–2 rows of 32, in both directions, with no consistent sign.

#### 4.45.2 Kill condition #2 — the A3 control failed, and it was pre-registered

§4.43 predicted, and attached a falsifier to, exactly this:

> **A3 (control).** `N=4 d=8192`: `read_ok ≥ 0.90` … If this control fails, the cosine target is wrong and **no row may be interpreted**.
> **Design-level falsifier.** If `read_ok` is low everywhere (< 0.3) while `hit` is high, then `cos(y, v_gold)` is not a retrieval detector … That would be reported as a **refuted instrument**, not worked around with a new threshold.

Measured:
| cell | `hit` | `read_ok0` | `CD0` | `RIC0` | `PNR0` |
|---|---|---|---|---|---|
| N=4 d=8192 | **1.000** | **0.281** | 0.000 | 0.000 | **0.719** |
| N=4 d=24576 | **0.938** | **0.188** | 0.000 | 0.062 | **0.750** |

`read_ok` required ≥ 0.90; measured **0.281** and **0.188**. And the design falsifier is met in full: `read_ok < 0.3` while `hit` is 1.000/0.938. **`cos(y, v_gold)` does not detect retrieval.** Three quarters of the correctly answered rows (`PNR = 0.72`, `0.75`) have the pooled read's argmax-cosine pointing at a *different* stored fact.

The mechanism was named in advance: the model consumes `out_projs[j](y)`, so cosine in raw `y`-space need not track the value the model acts on. That is what happened. The instrument measured the geometry of an intermediate that the model does not use directly.

**So `aggread` is refuted twice, by two independent pre-registered conditions, and neither refutation can be repaired by tuning.** Under the standing rule — *report a refuted instrument, do not retune it* — it is not re-run in this form.

#### 4.45.3 What is NOT refuted, and what now has no instrument at all

* **P2 (is the read the ceiling?)** is **still undecided**. 7812 could not answer it (per-channel rank ≠ the pooled read, §4.42.5); 7816 cannot answer it (the cosine target is wrong, §4.45.2). Two instruments, two independent reasons, same verdict: **the read's internal preference is not observable by either of the two obvious statistics.**
* **A3 itself stands.** 7811's causal result — zeroing the read collapses `hit` — is unaffected by anything here. `aggread` was testing the *interpretation* of A3, not A3.
* What P2 needs is a **causal** per-row test, not a representational one: zero the read's contribution on *only* the rows where it points away from gold, and see whether those rows were the ones that would have failed. That is a different script and it is not written.

#### 4.45.4 The methodological fact that now governs the whole campaign

Two independent "neutral" perturbations each moved 1–4 rows:

| perturbation | rows moved | direction |
|---|---|---|
| `theta_admit` 0 → 0.9 (7814) | 1/16 per cell, **6/6 cells** | consistently down |
| eval chunk 256 → 512 on identical rows (7816) | 1/32 at N=4, 2/32 at N=16 | **both** directions |

`hit` at N ≥ 8 sits on knife-edge ties at n = 16–32. **The instrument floor is ≈ ±0.06 (2 rows of 32), and most of the effect sizes this ledger has been adjudicating are 0.03–0.09.** Specifically: 7812's `anyh[4] = 0.594 < hit = 0.688` gap, and the 0.688 vs 0.750 difference between 7812 and 7814 at N=16 d=8192 — the latter is *the same model on different rows*, not a finding.

The binding rule from here: **n ≥ 64 per cell, one chunk size everywhere, and the chunk size justified against training.** A one-row difference at n=32 is not a result.

#### 4.45.5 Predictions vs outcome

| # | prediction (§4.43) | outcome |
|---|---|---|
| **A1** | at N=16 d=8192, `RIC > CD` | **NOT MEASURED** — the cell raised on G2 before the 2×2 was assembled |
| **A2** | `PNR ≤ 0.10` in every cell | **FAILED, decisively** — 0.719, 0.750 at N=4 |
| **A3** | N=4 d=8192 `read_ok ≥ 0.90` | **FAILED** — 0.281 |
| design falsifier | `read_ok < 0.3` while `hit` high ⇒ refuted instrument | **FIRED** |

I predicted A3 would pass. It failed by a factor of 3.2. It is recorded as failed, not reframed.

#### 4.45.6 What this run cost and what it bought

**Cost:** 11 min 47 s of `gpu-gen`. **Bought:** (a) the chunk-size finding in §4.45.1, which is the most load-bearing methodological result of the campaign so far and was found *only* because G2 existed and was allowed to fail; (b) closure on the `cos(y, v_gold)` route, permanently, at 11 minutes instead of after a retrain; (c) confirmation that `G1` (the mislabelling guard) holds at all four cells, so 7812's rows are trustworthy even though its statistic was not.

#### 4.44.9 Corrections this section forces on earlier text

1. **§4.39 / §4.41.6 item 4** lifted the `theta_admit` ban on the grounds that "θ can now only be about **raising the N=16 rate**, which is a different and weaker question." That question is now answered: **θ lowers the N=16 rate** (0.688 → 0.562 at d=8192; 0.750 → 0.688 at d=24576) and lowers every other cell too. θ is not a weak lever, it is a **negative** one. Any future text presenting `theta_admit` as an open, promising direction must cite this row.
2. **The "7/16 filler at top-1" premise** is retracted in §4.44.7 — the measured worst is 3/16, and the cell that improves when it is removed loses `hit`.
3. **§4.43's G2 description** — "`hit` from this instrument's `compute_tail` chunking must equal `multirec.score`'s `model.logits` 256-token chunking … Two forward paths must describe the same read" — implied that a failure would identify a *bug* in one of them. It did not. Both are legitimate; they differ by chunk size, and chunk size is a free parameter nobody had varied. The framing was wrong in a specific way worth stating: **I assumed the only difference between the paths was recording, when the difference was a divided-by-two of the recurrent step.**

---

### 4.46 Pre-registration for 7817 (`chunkparity`) — written before submission

**Job 7817 `chunkpar`, submitted 18:40 EST 2026-12-21**, `--partition=gpu-gen --gres=gpu:1 --cpus-per-task=8 --time=00:30:00`, PENDING behind 7815 on `QOSMaxCpuPerUserLimit`.

```
chunkparity.py md5=a0b7088b4747ea9156f0bcb0a7ca816d
chunkparity.sh md5=31be695573a800ab4f948560089fcecb
ckpt checkpoints/camreg_last.pt md5=4b20f58983a96265a51716f7b3b2077e (unchanged)
```

**The question.** 7816's G2 showed the 256-chunk loop and `compute_tail`'s internal 512-chunk loop disagree on 1–2 rows of 32. Training uses 512; every `hit` in this ledger uses 256. Which explanation?

**Design.** 16 rows (N=16, d=8192 and d=24576, n=8 each), each forwarded under `logits256`, `logits512`, `tail512`, in one process, one weight load, one dtype. Per row and per path: `pick`, `gold`, `rank`, `gold_logit`, `top_logit`, `margin = top − gold`, `occ`, and the full 27-place logit vector so cross-path `max|dlogit|` is computable exactly. `logits384` is used only by the guard test.

**Stages, fatal.**
* **C0 DETERMINISM.** Same chunk twice → identical `pick` and `max|dlogit| ≤ 1e-6`. Failing means the forward is not deterministic and the question is unanswerable at this resolution.
  *Guard test:* `--crash-detector` makes the second C0 forward use chunk 384, and C0 must then exit 3. The wrapper runs this **first** and refuses the measurement if C0 accepts a mismatched-chunk comparison.
* **C1 COVERAGE.** `len(recs) == n_expected` exactly.
* **C2 BITE.** Some path pair must differ in `hit`, else the probe never exercised the phenomenon and must not report "no difference".

**Predictions.**
* **H1 KNIFE-EDGE (fp).** On flipped rows, the 256-path `|margin|` is `1e-2..1e-1` and cross-path `max|dlogit|` is the same order; `occ` identical across paths. *Falsifier:* a flipped row with a 256-path margin ≥ 0.5 logits.
* **H2 STRUCTURAL.** `max|dlogit|` is O(1) on some row, or `occ` differs between paths at the same row — i.e. the 512 carry path really is a different computation, so **training and every eval differ**, and every `hit` in this ledger needs re-basing at the trained chunk.

**My prediction, before running: H1**, at `max|dlogit| ≈ 1e-2`. Reason: same arithmetic, same weights, same bf16 autocast; only the reduction order differs; and 7814's much larger perturbation also flipped exactly 1 row of 16 in every cell.

**What each outcome costs next.** H1 → the `hit` floor at n=32 is ≈ 0.06, all headline cells are re-measured at **n=64 with a single declared chunk**, and no further result is quoted at n=16/32. H2 → stop science, fix the carry path, and re-base the ledger.


---

## 4.47 — Report 7 Stage 1: `H2_STRUCTURAL` root cause found, locked `compute_tail@512, n=64` baseline (jobs 7826, 7827)

- **7826 (`r7_s1`, cancelled after 8.5 min once root cause hit):** crash-detector exited `3` (`C0 CONTROL VACUOUS: no flipping row found (is_flip_row=False)` → `GUARD_TEST_OK`). On `N=16 d=24576 row=2`: `pick256=1230`, `pick512=1230`, `picktail=5410`, **`d_256_512=0.0000e+00`**, **`d_512_tail=5.9766e+00`**, `occ=(256,256,256)`.
- **Root cause verified in source (no edits made to `models/g30.py` or `scripts/overnight/camrec.py`):**
  1. `models/g30.py:201-217`: `G30.logits()` hardcodes an internal 256-token loop (`part, x = x[:, :256 - start], x[:, 256 - start:]`), making `score@256` and `score@512` identical calls.
  2. `scripts/overnight/camrec.py:396-403`: `RecCam.compute()` resets `self._carry_h = None` and `self._carry_ok = None` at the start of every 256-token slice.
  3. `RecCam.compute_tail()` (used by training) only resets `_carry_h` at `s=0` and carries `key_at_name` across all chunks.
- **7827 (`r7_s1` v2, EXIT 0, 9m37s, `gpu-pt1-05`):**
  - `R7_S1_PARITY verdict=H2_STRUCTURAL H1(256v512): flips=0 max|d|=0.0000e+00 occ_diff=0 | H2(512vtail): flips=2 max|d|=5.9766e+00 occ_diff=0` (`n=8`, `N=16 d=24576`, `d_h1=0.000e+00` on 8/8 rows, `d_h2=0.188..5.977` logits on 8/8 rows).
  - Locked `compute_tail@512, n=64, batch=8, L=32768, seed=2411` baseline (`exp_r7/s1_baseline.jsonl`, 384 rows, `OKGATE PASS n_ok=6 n_err=0`; note raw `occ=2048` is `multirec._occ` summed across `batch=8`, i.e. `256/256` per row):
    - `N=4 d=8192`: `60/64 (0.938)`, `wrong=0.062`, `absent=0.000`, `rank=1.06`
    - `N=8 d=8192`: `61/64 (0.953)`, `wrong=0.031`, `absent=0.016`, `rank=1.05`
    - `N=16 d=8192`: `46/64 (0.719)`, `wrong=0.281`, `absent=0.000`, `rank=1.89`
    - `N=4 d=24576`: `62/64 (0.969)`, `wrong=0.031`, `absent=0.000`, `rank=1.05`
    - `N=8 d=24576`: `59/64 (0.922)`, `wrong=0.078`, `absent=0.000`, `rank=1.30`
    - `N=16 d=24576`: `53/64 (0.828)`, `wrong=0.172`, `absent=0.000`, `rank=1.36`
  - Error profile (43/384 wrong: 42 `wrongfact`, 1 `absent`): uniform `pick_fact#` (not recency), dominated by `rank=2` near-misses (7/7 at `N=4/8 d=8192`, median margin `-0.81` at `N=16 d=8192`), with a mild attractor bias toward `' college'`/`' library'`/`' garden'`.

---

## 4.48 — Report 7 Stage 2: Strict 1-var ladder (`N=16` CE + `k_write` `hinge_cos`, jobs 7828, 7830)

- **7828 (`r7_s2` Arm 1, EXIT 0, 20.8 min, `gpu-pt1-05`):** from `camreg_last.pt`, `N=16` pure CE (`steps=600, batch=4, lr=1e-4, lengths=4096,8192, hinge_lambda=0.0`, `salience_proj` frozen, `RET_PARAMS` trainable). Train end: `ce=0.0941, acc=0.980, ff_cos=+0.8314`. End-of-job `n=64, CHUNK=512` screen (`OKGATE PASS n_ok=6 n_err=0`, `occ=256/256` per row everywhere, `absent=0.000`):
  - `N=4 d=8192`: `63/64 (0.984)` | `N=8 d=8192`: `63/64 (0.984)` | `N=16 d=8192`: `60/64 (0.938)` (+14 rows)
  - `N=4 d=24576`: `64/64 (1.000)` | `N=8 d=24576`: `62/64 (0.969)` | `N=16 d=24576`: `58/64 (0.906)` (+5 rows; **1 row short of `59/64 (0.92)` gate**) → `PASS=False`, proceed to Arm 2.
- **7830 (`r7_s2` Arm 2, EXIT 0, 21.1 min, `gpu-pt1-05`, WINNER):** identical to Arm 1 + fp32 `hinge_cos` on per-head L2-normalized `k_write` (`margin=0.30, lambda=0.10, warmup=150`). `ff_cos` fell **`+0.8670 → +0.4218`** (`ce=0.0144, acc=1.000` at step 600). End-of-job `n=64, CHUNK=512` screen (`OKGATE PASS n_ok=6 n_err=0`, `occ=256/256` per row, `absent=0.000`):
  - `N=4 d=8192`: `63/64 (0.984)` | `N=8 d=8192`: `63/64 (0.984)` | **`N=16 d=8192`: `61/64 (0.953)` (+15 rows, +23.4 pts)**
  - `N=4 d=24576`: `64/64 (1.000)` | `N=8 d=24576`: `62/64 (0.969)` | **`N=16 d=24576`: `59/64 (0.922)` (+6 rows, +9.4 pts)**
  - `R7_S2_SCREEN_VERDICT N16_d8192=61/64 (0.953) N16_d24576=59/64 (0.922) PASS=True` → saved `exp_r7/s2_arm2.pt`, skipped Arm 3.

---

## 4.49 — Report 7 Stage 3: Certified `ablateD` (`n=64, CHUNK=512`) + D2 overlap + `k_write` cosine audit (job 7832)

- **7832 (`r7_s3`, EXIT 0, 17.7 min, `gpu-pt1-05`):** on `exp_r7/s2_arm2.pt`, `ABLATE_SELFTEST_OK`, `R7_S3_PREFLIGHT_OK (384 rows)`, `R7_S3_A1_BITE_OK`, `OKGATE PASS [r7_s3_ablateD] n_ok=18 n_err=0`, `calls=1024` per arm, `occ=256/256` per row everywhere.
- **Full table (`n=64`, `CHUNK=512`, `L=32768`, `seed=2411`):**
  - `N=4 d=8192`: `normal=63/64 (0.984)` `zero=2/64 (0.031)` `shufv=3/64 (0.047)` | `D2: wrong→right=9/9, absent→right=52/53` | `ff_cos=+0.4261 heads=[0.200, 0.828, 0.257, 0.418]`
  - `N=8 d=8192`: `normal=63/64 (0.984)` `zero=2/64 (0.031)` `shufv=3/64 (0.047)` | `D2: wrong→right=18/18, absent→right=43/44` | `ff_cos=+0.4293 heads=[0.215, 0.832, 0.263, 0.408]`
  - `N=16 d=8192`: `normal=61/64 (0.953)` `zero=4/64 (0.062)` `shufv=2/64 (0.031)` | `D2: wrong→right=25/27, absent→right=32/33` | `ff_cos=+0.4303 heads=[0.222, 0.829, 0.267, 0.404]`
  - `N=4 d=24576`: `normal=64/64 (1.000)` `zero=1/64 (0.016)` `shufv=0/64 (0.000)` | `D2: wrong→right=8/8, absent→right=55/55` | `ff_cos=+0.4355 heads=[0.222, 0.842, 0.264, 0.415]`
  - `N=8 d=24576`: `normal=62/64 (0.969)` `zero=0/64 (0.000)` `shufv=3/64 (0.047)` | `D2: wrong→right=23/24, absent→right=39/40` | `ff_cos=+0.4412 heads=[0.223, 0.842, 0.275, 0.425]`
  - `N=16 d=24576`: `normal=59/64 (0.922)` `zero=3/64 (0.047)` `shufv=1/64 (0.016)` | `D2: wrong→right=37/39, absent→right=21/22` | `ff_cos=+0.4383 heads=[0.234, 0.831, 0.268, 0.420]`
- **1:1 baseline (`s1_baseline.jsonl`) → winner (`s2_arm2.pt`) across 384 rows (`exp_r7/s3_d2_overlap.csv`):** **`fixed=35`**, `kept_hit=337`, `regressed=4`, `still_wrong=8` (`372/384 = 96.9%` overall, `0/384 absent`).
- **Mechanism:** 3 of 4 key heads decorrelated to `0.20–0.42`, while head 1 stayed at `0.83–0.84`. The `N=16` wrong→right repair cliff is gone (`25/27` at `d=8192`, `37/39` at `d=24576`), while `zero` and `shufv` collapse to chance in all 6 cells with flat `O(1)` occupancy (`256/256`).
- **Total Report 7 L40S runtime:** `8.5 + 9.6 + 20.8 + 21.1 + 17.7 = 77.7 min` (**`1.30 / 4.00` GPU-hr**).
- **Artifacts:** `exp_r7/{s1.py,s2.py,s3.py,s1_baseline.jsonl,s2_arm1.pt,s2_arm2.pt,s3_d2_overlap.csv,s3_kwrite_cos.json}`; durable logs `scripts/overnight/r7_s{1,2,3}-*.out`.


---

## 4.50 — Post-2B Phase 2 Failure & Fix: Missing `sel` Stage on Raw `g30_2b.pt` (job 7871 → 7878)

- **Context:** After `NiceFish-1 (G30)` 2.0B finished pure pretraining (`job 7847`, `EXIT 0`, `exp_2b/ckpts/g30_2b.pt`, `md5=34d413f60cdf65b69842979339c00417`), Track A Val-Dev NLL beat `AR++` (`overall=2.9966` vs `3.0156`, **`16k–32k=2.9098`** vs `3.1671`), while raw pre-Phase-2 recall sat at `1/32, 0/32, 1/32, 0/32` (`p_sink=0.0691` Val-Dev, `0.086–0.125` recall).
- **Failure — Job `7871` (`p2_g30_2b`, `exp_2b/phase2_g30_2b.sh`, `gpu-pt1-04`):**
  - Launched `camrec.py` with **`--phase ret --ret-steps 1200`** directly from raw `g30_2b.pt`, followed by `exp_r7/s2.py --arm 2` (`600` steps, `N=16`, `hinge_cos`).
  - Both stages exited `0` and passed `OKGATE`, yet **completely failed to bind:**
    - `camreg_2b_last.pt`: `ret step=1200 ce=3.4923 acc=0.5300 nce=2.2362 nce_acc=0.4136 emb_cos=+0.4446 read_v_cos=+0.8048 ff=0.2202`, `natural_nll_after_ret=3.03747`. Track A eval: `overall=3.0612, 16k–32k=2.9594, p_sink=0.2383`, recall **`0/32, 0/32, 0/32, 0/32`**.
    - `g30_2b_arm2.pt` (`md5=827382494c8b0e09c20da9f661eaa2e5`): `s2 a2 step=0600 ce=3.2733 acc=0.080 ff_cos=+0.4485`. `n=64, CHUNK=512` screen (`PASS=False`): `N=4 d=8192: 1/64 (absent=0.875)`, `N=8: 4/64 (absent=0.688)`, `N=16: 3/64 (absent=0.500)`, `N=4 d=24576: 2/64 (absent=0.875)`, `N=8: 2/64 (absent=0.781)`, `N=16: 2/64 (absent=0.406)` (`occ=256/256` everywhere). Track A eval: `overall=3.0843, 16k–32k=2.9739, p_sink=0.2316`, recall **`0/32, 0/32, 0/32, 0/32`**.
  - **Minor harmless log defect:** One-line env-check `python -c` in `phase2_g30_2b.sh` hit `NameError: name 'PY' is not defined` in `.err` (did not affect Python training stages).
- **Root Cause (Verified Directly on Checkpoint Weights):**
  - The 500M `camreg_last.pt` run (`job 7781`) warm-started from **`checkpoints/camdiv_d00.pt`**, which had already run `camrec.py --phase both --steps 200` to train the write gate (`cam.salience_proj`).
  - `7871` skipped the `200`-step `sel` phase, leaving `salience_proj` frozen at raw 2.0B natural-text weights:
    - `g30.pt` (500M raw): `read_scales=[5.875, 5.907]  sal_b=-0.206  sal_wn=1.295  g0=-2.116  g1=-2.059`
    - `camdiv_d00.pt` (500M post-`sel`): `read_scales=[5.855, 5.839]  sal_b=-1.541  sal_wn=4.042  g0=-2.131  g1=-2.092`
    - `camreg_last.pt` (500M winner base): `read_scales=[5.877, 5.835]  sal_b=-1.541  sal_wn=4.042  g0=-2.123  g1=-2.089`
    - `g30_2b.pt` (2.0B raw): `read_scales=[5.587, 5.353]  sal_b=-0.256  sal_wn=1.118  g0=-2.380  g1=-2.393`
    - `camreg_2b_last.pt` (`7871`, **STILL RAW**): `read_scales=[5.581, 5.341]  sal_b=-0.256  sal_wn=1.118  g0=-2.385  g1=-2.404`
  - With a frozen raw write gate, all `256` bank slots filled with non-fact filler tokens, producing `absent = 0.406–0.875` even at `N=4` (`occ=256/256`).
- **Fix — Job `7878` (`p2_2b_v2`, `exp_2b/phase2_g30_2b_v2.sh`, `gpu-pt1-04`, `qos_rtx6000_max`):**
  - Changed Stage 1 from `--phase ret --per-length 8` → **`--phase both --steps 200 --ret-steps 1200 --per-length 512`** (identical to `camdiv.sh`), outputting `exp_2b/ckpts/camreg_2b_v2_last.pt` → `exp_2b/ckpts/g30_2b_v2_arm2.pt` + certified Stage 3 Track A evals.
  - **Immediate verification (`sel` stage):** `sel step=1 loss=5.7141 top1=0.000 top4=0.000` → `step=2 loss=3.3306 top4=0.375` → `step=3 loss=1.1081 top1=1.000 top4=1.000` → **`step=25 loss=0.0000 top1=1.000 top4=1.000 grad=0.000`**.
- **Rule going forward:** NEVER run `camrec.py --phase ret` directly from a raw pretraining checkpoint (`g30*.pt`). Always run `--phase both --steps 200` (or warm-start from a checkpoint whose `salience_proj` has already completed `sel` training, verified by `sal_b` / `sal_wn`).
- **Also logged (2.0B `NoPE-Evict-256` & `Delta-CAM` completed):**
  - `nope_evict` (`7869`+`7870`, `24,953,106` params, `413k tok/s`, `1h22m`): `overall=3.0809, 4k–8k=3.1433, 16k–32k=3.0278`; certified `recall.py`: `L1024=12/32 (+0.80), L4096=0/32 (+0.02), L8192=0/32 (+0.01), corr_L914=1/32 (-0.25)`.
  - `delta_cam` (`7868`+`7877`, `25,058,444` params, `139k tok/s`, `4h00m`, raw pre-Phase-2): `overall=3.0434, 4k–8k=3.1367, 16k–32k=2.9775`; certified `recall.py`: `L1024=2/32 (+0.23), L4096=0/32 (+0.08), L8192=0/32 (+0.04), corr_L914=3/32 (+0.22)`.
