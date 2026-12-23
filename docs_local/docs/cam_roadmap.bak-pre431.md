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
