# DeltaCAM Architectural Audit: What It Is vs. What It Should Be

## 1. Fundamental Contract: What We Actually Want From CAM

CAM has **one** job in Nicefish — the job that `128`-token SWA and `8`-token-pooled SpatialCortex *cannot* do:

> **Given a stream of token hidden states $z_t \in \mathbb{R}^D$, maintain a fixed-size bank of $M$ addressable key-value records $(K, V)$ that (1) stores rare/salient contextual facts without losing their value scale, (2) overwrites stale facts cleanly when updated, and (3) returns the stored value when a later query matches — and returns `0` when nothing matches.**

- **Expected Input:** Contextual hidden state $z_t \in \mathbb{R}^D$ (which has *already* passed through 3 layers of SWA + Canon filters, so it already contains multi-token lexical context, entity identity, and syntactic role!).
- **Expected Output:** Sparse residual update $\Delta_t \in \mathbb{R}^D$ that is **near-zero on non-retrieval tokens** and **full-strength on true memory hits**.

---

## 2. How CAM Actually Works Today (vs. What We Expect)

| Stage | What We Expect | What CAM Actually Does (`nicefish_g2_5.py` + `triton_cam_*.py`) | Why It Hurts |
|---|---|---|---|
| **Key representation** | Contextual keys built from layer-3 hidden state $z_t$. | Splits 4 heads into 2 **raw-embedding** lexical heads (`triton_lex_pool` over `emb` with corpus `idf_prior`) + 2 contextual heads (`k_ctx_proj(z)`), using **one shared `w_lex`** for both queries (`lags 0..4`) and keys (`lags 1..4`). | **1.** Ignores 3 layers of SWA/Canon representation for half the key. **2.** Forces symmetric `w_lex` to match different lag windows (`0..4` vs `1..4`) → `67–81%` top-4 miss rate. **3.** Adds a custom Triton kernel (`triton_lexpool.py`), `idf_prior` buffer, and `s_ent_net` just to approximate what layer-3 $z_t$ already has. |
| **Write selection** | Learned salience picks which tokens deserve a slot. | Hard `top-4` per 16-token block ranked by `gate + idf_prior + s_ent_net(emb)`. | `idf_prior` (`0..9.9`) drowns out `gate` (`0..1`) → drops `44%` of answer tokens (`36/64`) before they ever reach the bank. |
| **Slot admission & update** | Write full-strength `(k, v)` into a free/LRU/low-priority slot, or overwrite on hit. | 10-equation serial state machine: runs a **full extra 256-slot softmax read** inside the writer to compute `err_t`, multiplies 3 sigmoids (`phi_hit`, `sig_pt`, `sig_nov`) with 4 hardcoded temperatures (`16, 50, 20, 12`) and 2 thresholds (`theta_hit=0.65`, `theta_novel`), blends `V` by `w_write`, and gates visibility behind a non-differentiable `(sel > 0.1)` binary `used` flag. | **1.** Caused the G2.7/G2.8 dead-memory collapse (`theta_novel → 1.02`, `used = 0`). **2.** Shrinks stored `V` norm by `~6×` (`best_v S=+0.22` vs `source_v S=+1.28`). **3.** Extra 256-slot read per write burns serial SM time. **4.** `0.85 * sig_nov` partial blend prevents clean fact overwrite (`correction S = -0.136`). |
| **Readout & gating** | Return `0` on misses, full-strength value on hits. | Top-4 softmax (`tau = 0.07`) **without a null slot** (always sums to `1.0` even on garbage matches), multiplied by a **single global scalar `r_gates[j]`**. | **The #1 bottleneck:** forces a prose-vs-recall deadlock. Optimizer must throttle `r_gate` to `~6%` to stop unrelated slots from wrecking prose NLL, strangling true hits by `6.5×`. |

---

## 3. Unnecessary Abstractions We Should Delete

1. **Corpus `idf_prior` + `s_ent_net` + `triton_lex_pool` (raw-embedding lexical heads):**
   - *Why it existed:* A historical crutch from earlier versions where keys struggled to form from hidden states.
   - *Why it's unnecessary:* Layer-3 `z` already has 3 layers of SWA (`W=64`) + 6 Canon filters + `emb` skip via `mHC`. Pure learned projections `k_proj(z)` and `q_proj(z)` (asymmetric, 4 full contextual heads) are simpler, faster, corpus-agnostic (no `idf.npy` dependency!), and don't force `lags 0..4` and `lags 1..4` through a symmetric matrix.
2. **Reconstruction-error novelty gate (`v_pre_h`, `err_t`, `theta_novel`, `sig_nov`):**
   - *Why it existed:* To avoid writing duplicate values.
   - *Why it's unnecessary:* A hit check (`sim > theta_hit`) *already* handles deduplication by routing matching keys to the same slot! Running a full extra 256-slot softmax read inside the writer just to compute `||vt - v_pre|| / ||vt||` adds huge serial compute, shrinks `V` norm, blocks clean overwrites on corrections, and created the absorbing dead-memory trap.
3. **Non-differentiable binary `used = (sel > 0.1)` flag + 3-sigmoid `raw_w` product:**
   - *Why it existed:* To gate empty vs occupied slots.
   - *Why it's unnecessary:* Simply track slot occupancy as a clean state (empty slots have `prio = 0` and are filled first with full write `w = 1.0`, no attenuation; once full, overwrite `argmin(prio)` if `pt > p_min`, or overwrite `argmax(sim)` on a key hit!).
4. **Global scalar `r_gates[j]` without a null-slot sink:**
   - *Why it existed:* Minimal residual scaling.
   - *Why it's broken:* Cannot distinguish a `cos = 0.95` hit from a `cos = 0.10` miss.

---

## 4. Clean First-Principles CAM Architecture ("What We Actually Want")

Strip CAM down to **4 clean, orthogonal primitives**:

1. **Pure Asymmetric Contextual Projections (at layer 3 write, layers 3 & 5 read):**
   - Write: `k = safe_l2_norm(k_proj(w_norm(z)))` (`4 × 32`), `v = v_proj(w_norm(z))` (`4 × 64`), `sal = sigmoid(salience_proj(w_norm(z)))`. No `idf_prior`, no `triton_lex_pool`, no `s_ent_net`.
   - Read: `q = safe_l2_norm(q_projs[j](r_norms[j](z)))` (`4 × 32`).
2. **Clean Slot Writer (Hit-Overwrite or Free/Min-Prio Admit, Full-Scale `V`):**
   - Select top-`k` (`k=4`) tokens per 16-token block by **learned `sal`** alone (no `idf` drowning).
   - For each selected token:
     - **Hit (`max_sim > theta_hit`):** overwrite the matched slot (`K ← k`, `V ← (1 - α) V + α v` with high `α`, e.g. `α = 1.0` or learned update gate `u(z)`) — fixes `correction` (`-0.136 → positive`)!
     - **Miss & empty slot exists:** write directly (`K ← k`, `V ← v`, `used ← 1`, `prio ← sal`) — **zero norm attenuation!**
     - **Miss & bank full:** evict `argmin(prio)` if `sal > p_min` (with priority decay `0.999`/block).
3. **`softmax1` Null-Slot Sink Read (`triton_cam_read`):**
   - Softmax over `{top-4 slots} ∪ {null slot at cos_sink = 0.45}` (fixed or clamped `<= 0.65`).
   - Returns both `out` and total hit confidence `conf = sum(p_top4) ∈ [0, 1]`.
4. **Confidence-Gated Normalized Readout:**
   - `delta_cam = conf * g_read(z) * out_projs[j](rms_norm(out))`
   - Misses (`conf ≈ 0`) add **exact `0.0`** to the residual stream; true hits (`conf ≈ 1`) inject full-scale, unit-RMS retrieved values with a learned per-token gate `g_read(z)`.

### Result of Stripping the Abstractions
- **Deletes:** `idf_prior`, `s_ent_net`, `triton_lex_pool`, `v_pre_h` writer-side read, `err_t`, `theta_novel`, `sig_nov`, `budget` penalty, binary `(sel > 0.1)` dead zone, and the global scalar `r_gate` bottleneck.
- **Keeps:** `O(1)` memory (`256` slots, `386 KiB`), `~80k+ tok/s` speed (actually **faster** without `triton_lex_pool` and writer-side `v_pre_h` softmax!), `25.0M` param budget, and directly fixes every single bottleneck measured in `job 7413`.

---

## 5. The binding asymmetry: the fault, named (added after jobs 7762–7765)

Four jobs tried to make the key side separate better — centring keys by the bank mean (7763), a separation
loss over all live pairs (7764), the same loss over the correct fact-pair population (7765). All four
returned nulls, and the reason they were all null is visible in the same set of numbers and was never
written down as the fault:

| side of the binding | where the information sits | measured |
|---|---|---|
| **value** must carry the *attribute* (the place) | the attribute is **the token being written** — lexically present | `read_v_cos` **+0.73**, `absent` **0.000**, `written` **1.0000** |
| **key** must carry the *entity* (the name) | the entity is **six tokens upstream**, inside a fixed template | `fact-fact` cos **0.985** between keys at *distinct* places |

The needle is `' A later note puts {name} at the {place}.'`. At the write position the attribute is the
current token and the entity is six positions back, behind a template that every fact shares. The only
trained object between a hidden state and a key is **linear** — `k_proj` is `nn.Linear(512, 128)` — over
a context-averaged state on a **frozen** backbone. A linear map of an average cannot recover *which of
304 names* appeared six tokens ago. So `fact-fact ≈ 0.985` is not a training deficiency to be pushed
harder; it is what this architecture computes.

This is consistent with every negative result in the file:
- 7763: separating the stored keys helped nothing, because the keys never held the entity to separate.
- 7764/7765: the separation term is asking a linear map to produce a distinction it cannot compute, so
  the only way to satisfy it is on the specific rows it is shown — which is exactly what happened
  (in-log `decor` fell, fresh `fact-fact` moved 0.11 and stopped at 0.873).
- 7762/7763/7765: `frank` at chance and `qgap ≈ −0.02` on the query side, because the query is the same
  kind of linear map of the same kind of average at the question's final token.

### The structural fix

Give both sides a **lexical channel to the entity** instead of asking a linear map to infer it:

```
key_t = k_proj( h_t + tanh(g) * sum_{j=1..K} softmax(q_a . h_{t-j}) h_{t-j} )
q_t   = q_proj( r_t + tanh(g) * same_lookback(r_t) )
```

One shared detector of width `K` (16 costs ~512·512 params and `K·512` scores per position, so it stays
`O(1)`). It is the *same* operation on both sides, which is the point: at the write position it reaches
the name six tokens back, at the read position the same name is one to three tokens upstream, and the two
then match **lexically rather than anaphorically**. This is the one operation the frozen backbone cannot
be relied on to have performed, and it is the only change proposed here that alters *what the key can
see* rather than how hard the loss pushes it.

Implemented as `--anchor K` in `camrec.py`, default `0` = byte-identical to every earlier checkpoint
(gamma initialised to exactly 0, so a warm start reproduces its parent bit for bit on step 0 and the
anchor must earn its way in). The premise it rests on — that the place-token state does not linearly
determine the entity, while the name-token state does — is job **7768**'s `lin` vs `lin_nm` comparison,
not an assumption.

---

## 6. Where the design is actually lacking, ranked by measured derivative (added after 7765 arm 1.0 and 7766)

Sections 1–5 were written from theory. Three more jobs have now closed three hypotheses by measurement,
and it is worth stating plainly what that leaves, because the ranking below is not a matter of taste —
each item is ranked by how much recall has actually moved when that item was changed.

### 6.1 The evidence ledger (each row has a control that could have failed)

| what was changed | measured effect on recall | closed? |
|---|---|---|
| key-separation weight, `w_decor` 0.3 → 1.0 (7765) | held-out `fact-fact` 0.873 → 0.681; N=8 `hit` 0.188/0.062/0.125 → 0.188/0.125/0.000, i.e. **no change within noise** | **closed** — separation is not the axis |
| removing the shared template subspace from q and/or k, rank 1–4 (7766) | `qgap` negative in every one of 24 cells; `proj=both r=1` makes it **worse** (−0.148 vs −0.010) | **closed** — the template is not the obstacle |
| number of facts N, vs one-fact control (7765 regression) | N=1: `acc` 1.000, margin +14.82, `both` 8/8 at L=8192. N=2: 0.500. N=8: 0.19/0.13/0.00 | **isolated** — distance is not the problem, *multiplicity* is |
| whether the fact slot is written at all (every run) | `written` = 1.0000 at every logged step, both arms | **closed** — storage works |
| whether the stored value is right | `read_v_cos` 0.706–0.744, `emb_cos` 0.729–0.744, `absent` = 0.000 in all 14 cells | **closed** — the value is stored correctly |

The pattern in that table is the finding: **everything that post-processes or re-weights the existing key
moves the metric and moves recall by nothing.** So the remaining fault cannot be in the loss, in the
weights, or in the key's normalisation. It has to be in *what the key is computed from*.

### 6.2 Fault 1 — key and value are read from the same position (structural, primary)

Per write, `k_t = W_k h_t` and `v_t = W_v h_t` at the **same** `t`, with `t` chosen by the salience gate.
The needle is `' A later note puts {name} at the {place}.'` and the write fires at `{place}`. So one 512-d
frozen vector must supply both the entity (six tokens upstream, inside a shared template) and the
attribute (lexically present). The architecture therefore *requires* the frozen backbone to have already
bound entity→attribute at that position, and then requires a rank-128 linear map to unbind the entity
part from the attribute part of one normalised vector.

That is two demanding assumptions stacked, and it is the only explanation on the table that predicts all
the numbers at once: `written` 1.0 (the value is there), `read_v_cos` 0.73 (the value is right),
`fact-fact` 0.985 (the key does not encode which entity), `absent` 0.000 (the query still lands in the
fact cluster, because the cluster is separable and the members are not), `wrongfact` = 1 − `hit` exactly
(every error is a *different fact*, never a filler and never a refusal).

**Confirmed by intervention in job 7769, not by inference.** Hold the fitter, the 160 training rows and the
capacity fixed and move only the token the key is read at:

| key read at | held-out row P(rank1) | frank | chance |
|---|---|---|---|
| place token (deployed) | 0.094–0.271 | 4.1–4.6 | 0.125 / 4.5 |
| **name token** | **0.552–0.562** | **2.08–2.11** | 0.125 / 4.5 |

A 5.9× gap on `camdiv2_d03` (0.094 → 0.552) reproduced on `camhard_wb128` (0.115 → 0.562), with a linear
map in both cases. The entity is in the name-token state and is not recoverable from the place-token
state. Two corollaries: the map should stay **linear** (`mlp_nm` 0.167 is far below `lin_nm` 0.552, so
nonlinearity only overfits 160 rows), and bank scope remains weak even for the name token (frank ~119 of
1280), so this is a decisive improvement and not a solution.

### 6.3 Fault 2 — the rank-128 bottleneck: **measured, and refuted**

This was written as the cheap decisive test and job 7769 ran it. The only trained object between `h` and
the key is `k_proj: 512 → 128`, and the score is a rank-128 bilinear form `uᵀ Qᵀ C h`, so the suspicion
was that rank 128 was the ceiling. Free-fitting every capacity class on disjoint rows, with the key at the
**place** token:

| capacity | held-out row P(rank1) |
|---|---|
| free 512×512 bilinear (`lin`) | 0.094 |
| shared 1-hidden-layer φ (`mlp`) | 0.104 |
| deployed rank-128 form (`d128`) | 0.271 |
| rank 512 (`d512`) | 0.250 |

All four sit at chance (0.125), and `d128` ≈ `d512` to two hundredths. **Rank is not the constraint at the
place token, and `d_k = 512` would be wasted work there.** Note also the correction to what §6.6
originally claimed: widening `d_k` is *not* a one-line change in this codebase. `models/g30.py:53`
constructs `CleanCAM(d_k=128, n_heads=4)` and lines 93/117 hard-code `reshape(b, n, 4, 32)`, so
`n_heads`, both reshapes and the Triton head loop all move with `d_k`, and no existing checkpoint can
warm-start.

**Scope limit on that conclusion, stated because the number invites over-reading.** The rank contrast was
run *only* in the regime where every capacity class is at chance, so it shows that capacity is not why the
place-token key fails; it says nothing about capacity once the key carries the entity. The one measurement
in the informative regime points the other way: at the name token the deployed class gives `d128_nm`
0.344 against `lin_nm` 0.552, a 1.6× gap. That gap is confounded — `lin` is a free asymmetric bilinear with
a dot-product score, `d128` is symmetric-normalised cosine on both sides — so it is not yet a rank
measurement. But it means the honest position is **"`d_k` is deferred until the key is read at the entity
token, when it can finally be measured"**, not "`d_k = 512` is refuted". Fixing `k_proj: 512 → 128` and
`q_proj` at 128 while `h` is 512 is the one place the architecture throws away 3/4 of its own input, and
that decision has never been tested with an informative key in the slot.

**CLOSED IN THE INFORMATIVE REGIME BY 7774. Rank is not the constraint; `d_k = 512` is refused.** The
test left open above was run with the key at the name token, where there is signal for rank to carry,
holding the per-head/global normalisation confound fixed:

| variant (name-token key) | `camdiv_d00` | `camfresh_b` | `camfresh_a` |
|---|---|---|---|
| rank 128, **global** norm (`d128g_nm`) | 0.479 | 0.500 | 0.479 |
| rank 512, global norm (`d512_nm`) | 0.448 | 0.500 | 0.448 |

Four times the rank buys **nothing**, on all three checkpoints. The question is settled: **do not widen
`d_k`.** What the same columns do show is a real fault in the *implementation* rather than the design —
the deployed per-head normalisation is a measurable tax:

| variant, rank 128 | `camdiv_d00` | `camfresh_b` | `camfresh_a` |
|---|---|---|---|
| per-head 4×32 norm (`d128_nm`, = the deployed shape) | 0.375 | 0.427 | 0.427 |
| global 128-dim norm (`d128g_nm`) | 0.479 | 0.500 | 0.479 |
| per-head (`d128h`) — place token, for contrast | 0.188 | 0.167 | 0.188 |
| global (`d128`) — place token, for contrast | 0.271 | 0.271 | 0.271 |

`safe_l2_norm(dim=-1)` fires *after* the `(4, 32)` reshape, so the deployed score is a sum of four 32-dim
cosines; taking one 128-dim cosine instead is worth **+0.05 to +0.10 absolute P(rank1)** at the entity
token and +0.06 to +0.08 at the place token. That is a score-function change in the Triton kernels, not a
capacity change: no new parameters, no new state, nothing warm-started and nothing broken. It is the
cheapest remaining item here — but second-order, since it moves 0.375 to 0.479 when 1.0 is wanted.

**And the number that matters more than any of the above, from the same job: the deployed map cannot bind
at the entity token at all.** `model_nm` — the deployed `k_proj` applied to the name-token state with no
fitting whatsoever — is **0.115 / 0.104 / 0.115** on the three checkpoints, against the place token's
0.115 / 0.083 / 0.115 and chance 0.125. Identical to the place token. So every `*_nm` number in this
section is a statement about what a *refitted* map could do, and none of them describes what the model
today does. The pending register therefore cannot ship as plumbing (see §6.6 item 4).

### 6.4 Fault 3 — there is no direct route from the read vector to the answer

`emb_cos` 0.73 says the read vector is already close to the gold place embedding, while the 27-way argmax
is right 1 time in 8. The retrieval result currently has to survive `out_proj → residual → frozen lm_head`
to affect a logit. `--vocab-ptr` exists and is plumbed through save/load, but `ptr_proj` is
zero-initialised and **has never been trained**, so the direct route is present and inert. `oracle.py`'s
`read_nn` measures the exact ceiling of that route (its α→∞ limit) and the α sweep says how much of the
gap a trained pointer would close. If `read_nn` ≫ `hit(α=0)`, this is an independent second bottleneck
and a trained `ptr_proj` is a cheap parallel fix worth folding into the same arm.

### 6.5 Fault 4 — every number in this line is measured on a pool the optimiser can game (pre-condition)

The training pool is `--per-length 512` **fixed rows per cell, cycled ~37 times**. Measured optimism,
now with both sides of the same quantity: pool `ff` 0.25 (arm 1.0) against held-out 0.68, a **2.7×** gap;
and pool `nce_acc` 0.44 against held-out `frank` at chance. This is not a nuisance — it is why three
consecutive jobs read a falling pool metric as progress. **No result in this line is a held-out estimate
until this changes**, and the fix is small: `MultiFact` is deterministic from a seed, so an incrementing
seed per batch yields unlimited disjoint rows at one row-build per step.

### 6.5b Fault 5 — the memory horizon is set by write-rate arithmetic, not by learning (found in 7772)

Both arms of 7772 reported occupancy from the keysep harness, and the three lengths agree exactly:

| length | live slots | occupancy |
|---|---|---|
| 2048 | 256 | 64 |
| 4096 | 256 | 128 |
| 8192 | 256 | **256 (saturated)** |

`occ = L/32` up to capacity. That is **one admitted slot per 32 tokens**, and it is not a design
parameter anyone chose — `THETA_HIT=1.5` sits above every attainable cosine so `phi_hit ≈ 0` and the
writer never blends, which leaves admission to `phi_admit = sig_pt = σ(20(pt − p_min − 0.05))` against
the argmin-priority slot. With empty slots `p_min = 0`, so admission needs only that the salience gate
exceeds ≈0.05, and roughly one token in eight clears it.

Two consequences, and the first one bites the stated goal directly:

1. **The horizon is `capacity × 32 = 8192` tokens.** Past L=8192, `prio *= 0.999` per write step combined
   with `argmin(prio)` admission recycles slots, so the bank holds the most recent ~8192 tokens and
   nothing else. At L=8192 it is *exactly* saturated: there is no headroom at all. Memory is genuinely
   `O(1)` in the sequence, which is what was claimed — but the constant is a fixed distance, and
   increasing L does not increase capacity, it evicts.
2. **The write budget is spent on filler.** At N=8 and L=8192, eight of 256 live slots are facts — about
   **3 % of memory is the needles** and the reader must locate them among ~248 filler keys written at
   the same priority. That is the same statement as `fact-fact`/`oo_cos` from the other direction.

This is a second and independent argument for item 4 below: the pending register writes **one slot per
fact** rather than one per 32 tokens, a ~32× reduction in memory pressure, so 256 slots would hold 256
facts at *any* distance. **It is the only change on this list that makes the horizon
distance-independent**, which is exactly the "insane distances" half of the goal.

Honest scope limit: eviction has **not** been observed yet. `absent = 0.000` in all 14 multirec cells up
to L=8192, so nothing in the measurements so far contradicts a working store at these lengths. The
prediction above is that `hit` collapses past L=8192 as the gold slots are recycled, and **no job in this
line has run L=16384 or beyond** — that is a specific, cheap, falsifiable next measurement, and it should
be run before the register is built on this argument alone.

### 6.6 The improvement, in the order it should be built

1. **Fresh rows per batch.** Costs nothing, removes the 2.7× optimism, and must land *before* any
   architecture conclusion is drawn from a training run. Without it, fault 2's answer cannot be acted on.
2. **`d_k` is CLOSED: rank is not the constraint (§6.3).** 7774 measured it in the informative regime at
   last — `d128g_nm` 0.479/0.500/0.479 against `d512_nm` 0.448/0.500/0.448 on three checkpoints — so
   four times the rank buys nothing and `d_k = 512` is refused. Do not reopen it. The same job found the
   *cheaper* fault worth taking instead: the deployed per-head 4×32 normalisation costs 0.05–0.10 absolute
   P(rank1) against one global 128-dim cosine, for no parameters at all.
3. **Train `ptr_proj` if `read_nn` ≫ `hit(α=0)`.** The route already exists and is inert.
4. **Bind the key at the entity token** — the structural fix, and it is the one the measurement supports
   directly (§6.2). Two implementations, in order of how much they ask of the optimiser. The `O(1)`
   **pending register** binds by construction:

   ```
   at the entity token:      slot <- next free;  K[slot] <- W_k h_entity      (open)
   at the attribute token:   V[slot] <- W_v h_attribute;  publish slot      (close)
   ```

   The key carries the entity **because it is read at the entity token**, and the value carries the
   attribute **because it is read at the attribute token**. No lookback hyperparameter, no detector to
   learn, state is one slot index plus one key vector — still `O(1)` in sequence length. The Triton kernel
   is untouched: `k_proj`/`v_proj` are already applied per position, so this is a gather at two positions
   before a single `write_cam`, and the kernel only ever receives two same-shaped tensors. Its one open
   requirement is a signal for *when* a token is an entity to open on, which is one gate rather than a
   softmax over `K` positions.

   The cheaper approximation is the already-implemented `--anchor K` soft lookback (§5), which asks a
   learned 512×512 detector with a softmax over `K=16` positions to find the name. It is running now as
   arm B of job 7770 alongside a fresh-rows control.

Items 1–3 are gated on measurements already running. Item 4's original gate — "`d128_nm` beating `d128`" —
is answered and it fired: 0.375–0.427 against 0.167–0.271 on every checkpoint, so **the write position is
the fault.** The sentence that used to follow, saying item 4 therefore needs "no further diagnostics", was
wrong and 7774 refuted it: `d128_nm` is a *refitted* map, and the deployed one is at chance even at the
entity token (`model_nm` 0.104–0.115). Item 4 therefore ships **with a trained q/k pair**, not as plumbing,
and 7775 is testing whether that pair should be entity-to-entity — query at the question's name token —
rather than entity-to-final-token, which 7775 has since answered; the measurement is in the block below.

One reading from 7774 bears directly on the goal and belongs here rather than in a job log. The binding
numbers are **the same on all three checkpoints** — `camdiv_d00`, and two 1200-step fresh-row runs with
and without the anchor. Training moved `model_nm` by ≤0.011 and `d128g_nm` by ≤0.021, inside the n=96
noise. **Binding availability is a property of the frozen backbone and the token the key is read at, not
of the trained weights.** No loss, pool, schedule or temperature change can reach it. That is why three
consecutive trained arms moved nothing, and it means item 4 is the only item on this list that can move
the number.

**7775 then fixed item 4's spec, so it is measured rather than argued.** Holding the key at the needle's name
token and moving only the query, from the row's final token to the question's name token, is worth more than
every other change this line has tried combined:

| key at | query at | form | row P(rank1) |
|---|---|---|---|
| needle's name | row's final token | 128-dim global cosine, fitted | 0.479 |
| needle's name | **question's name token** | 128-dim global cosine, fitted | **0.823** |
| needle's name | question's name token | free 512×512 bilinear | 0.760 |
| needle's name | question's name token | 512-dim global cosine, fitted | 0.833 |
| needle's name | question's name token | **deployed weights, no fitting** | 0.135 (chance 0.125) |

So item 4's two positions are settled: **key at the needle's name token, query at the question's name token,
one global cosine at `d_k = 128`.** The 128-dim cosine beating the free 512×512 bilinear is the third
independent confirmation (7774, then twice in 7775) that cosine is the right metric for identity matching and
that `d_k = 128` is not merely adequate but better than wider. The last row is the one that matters for
scheduling: the *representation* supports 0.82 while the *deployed* q/k pair sits at chance, so item 4's
entire remaining cost is "train the pair" — the branch 7775's registration fired.

**Distance does not break it.** Same weights (`camdiv_d00`), L=2048 to L=8192: `d128g_nmq` 0.823 to **0.750**
(-0.073 at n=192, SE about 0.029), `d512_nmq` 0.833 to 0.750, free bilinear 0.760 to 0.771 (+0.011),
`model_nmq` 0.135 to 0.115. Four times the length costs the fitted 128-dim key about a tenth, in the direction
the stated goal cares about: **binding at 8192 is still 0.75, not chance.**

One caveat that must not be lost. Bank-scope `frank` and P(rank1) on a `*_nmq` row read 0.021 and are *not* a
refutation of the 0.823: the harness has `names = 304` and samples 8 distinct names per row, so a query name
occurs about 2.5 times in a 768-key bank and a name-only key cannot separate same-name entries. Its ceiling is
about 0.40, not 1.0. Row scope is not the softer test — with N needles inside one sequence it *is* the
deployed competition.

### 6.7 Fault 6 — the anchor is additive, so `tanh γ ≤ 1` caps it at a 50/50 blend (found reading code for 7775)

This one is not a measurement. It is the two call sites, and it bounds what *any* γ can achieve:

```python
hk = h  + self._ag() * self._anchor(h)     # write_cam — key side
rn = rn + self._ag() * self._anchor(rn)    # read_cam  — query side and read gate
```

`tanh γ ≤ 1` holds the neighbour term at *the same weight as the current token's own state*, so the key is at
best an even mixture of "state at the place token" and "16-state lookback". 7775's 0.823 was measured with a
key that **is** the name-token state, not a mixture of it. The additive form therefore cannot express the
configuration 7775 validated; the replacement form `(1 - γ)·x + γ·_anchor(x)` can, exactly, at γ = 1. This is
why γ is worth pushing but is not by itself expected to close the gap.

Two further consequences fall out of the same two lines:

* `anchor_q` enters the graph only multiplied by `_ag()`. With `anchor_g` initialised at 0 and reaching at most
  **0.0102** in 1200 steps (7772 arm B), the 16-way selector **has never received usable gradient** and is
  still at initialisation. So no result in this line yet tests "the soft lookback cannot find the name" — only
  "at 1 % of design strength it does not matter", which is what 7772 arm B actually said.
* The anchor also feeds `g_read[j]`, so at high γ every position with no name in its last 16 computes its read
  gate from a random mixture. That is an argument for **capping** γ, not maximising it, and a second reason the
  hard register is the better bet than the soft lookback.

The measurement that would settle which of the two is binding costs no GPU: log `cos(h, _anchor(h))` and
`‖_anchor(h)‖ / ‖h‖` at the needle's place and name tokens. If adjacent states are correlated — the usual case
in a residual stream — then `dir(h + a) → dir(h)` and no γ pivots the key, making fault 6 the cause. If they are
near-orthogonal, the additive form is fine and the failure is purely an untrained selector.

**7776 then ran the outward version of that test and confirmed the symptom, not the cause.** Holding
`--anchor 16` and varying only `--anchor-g0` across 0.35 / 1.00 / 3.00 (tanh γ 0.336 / 0.762 / 0.995),
with the same init, the same 1200 fresh-row steps and the same data, every retrieval number came back
the same: fresh-row `fact-fact` **0.986-0.990 in all three arms**, `own` 1.000, `fact-fill` -0.355 to
-0.414, and N=8 `hit` **0.062 / 0.062 / 0.062** at L=2048 and 0.125 / 0.250 / 0.188 at L=8192 — every
cell at or below its own `copy` baseline of 1/N. `natural_nll_after_ret` 3.2648-3.2667, below the
frozen backbone's 3.28652, so the arms bought nothing and cost no language either.

Two details of that run are themselves evidence *for* fault 6 rather than against it:

* **γ was not held where it was set.** The optimiser pulled it down in the unsaturated arms
  (0.3364 -> 0.2326, 0.7616 -> 0.6825) and could not move g99 (0.9951 -> 0.9930) because `d tanh/dx`
  at x = 3 is 0.0099, a hundredfold smaller gradient. g99 is therefore a **saturated** arm: the
  cleanest available test of "does a near-pure anchor key help", and the answer is no.
* **The key path is shedding the anchor, not using it.** `anchor_q`'s gradient *decayed* in all three
  arms (0.825 -> 0.032, 0.771 -> 0.069, 0.755 -> 0.138) while the training `ff` fell 0.98 -> **0.431
  in all three arms to three decimal places** (0.4316 / 0.4309 / 0.4312). Three arms differing by 4x in
  γ, converging on the same statistic to four significant digits, is what a *discarded* channel looks
  like: `k_proj` is free to project the anchor component out, and the gradient says it began to.

That leaves the direction of causation open — "a soft average cannot point" and "a soft average gets
projected away" are different faults with different fixes. 7777 (`anchordiag`) measures the geometry
directly: `cos(h, a)`, `|a|/|h|` and `cos(k(h + γa), k(h))` at γ = 0.233 / 0.683 / 0.993 on the trained
g99 and g34 anchors, the softmax weight on the name position against the uniform baseline, and a
7775-scale decodable sweep with the key at `h_place`, `h_name`, `h_place + γa` and `a_place` alone. Its
reading is pre-registered in its own header, including the obligation to **retract** the "the softmax
lookback cannot point" branch if `cos(k(h + 0.993a), k(h))` returns near 1.

### 6.8 Fault 7 — the write key is projected from the wrong token; the fix is a hard gather

This is the one fault on the list that is settled by measurement rather than by argument, and it is
now implemented as `--key-at-name`.

**The fault.** `write_cam` projects the key from the state at the token it is writing — the attribute's
place token — while 7775 measures where the entity actually lives:

| key read at | query read at | row P(rank1) |
|---|---|---|
| place token | question's name token | 0.479 |
| **name token** | **question's name token** | **0.823** |
| name token | question's name token, free 512x512 bilinear | 0.760 |
| name token | question's name token, 512-dim global cosine | 0.833 |

`fact-fact` 0.988 is the same fact stated a second way: the keys of different facts are nearly
identical vectors, because the place-token state is dominated by "this sentence is a fact" and carries
almost nothing about *which* entity. Distance is not the cause — the same weights at L=8192 give 0.750.

#### Which name token — and why the 0.823 is a ceiling, not a floor

The table above is measured at `enc(' ' + name)[0]`, the **first** token of the person's name, because
that is the convention `bindprobe` used. Reading `multifact` properly bounds what that position can ever
show. `MultiFact` draws its 304 names from **16 first names × 16 surname endings**, so a name is 2-4
tokens and *both* its first and its last token are 16-way:

```
'John Hill'   -> ['ĠJohn', 'ĠHill']          2 tokens
'John Stone'  -> ['ĠJohn', 'ĠSt', 'one']     3 tokens
unique first-token ids 16 | unique last-token ids 16 | overlap 0
```

The backbone is causal, so **at the first token the state holds the first name and nothing else.** Two
facts whose names share a first name are indistinguishable there. The frequency is measurable — 400
draws per N, duplicate first token in **7.5%** of N=2 rows, 33.8% of N=4, **88.2%** of N=8 (last token:
6.2 / 36.0 / 86.8; the same thing).

That makes 0.823 a ceiling rather than a floor: with 8 facts and 16 first names,

$$P(\text{no other fact shares the gold's first name}) = \left(1-\tfrac{1}{16}\right)^{7} = 0.636$$

and the gold wins roughly half of the remaining ties, giving

$$0.636 + \tfrac{0.31}{2} + \dots \approx 0.81$$

which is **0.823 to within its error bar**. The honest reading of 7775's headline row is therefore: *the
first name is linearly decodable from the name-token state and matchable against the question's first
name.* It is **not** a measurement of entity binding, and no projection — `d128g`, `d512`, however wide —
can push a first-token key past 0.81 on this task. The negative half of 7775 is unaffected: 0.479 at the
place token and 0.135 for the deployed maps are floors, and a floor stays a floor.

The consequence for the fix is direct. At the name's **last** token the state holds first *and* surname,
i.e. the whole 304-way entity, so the gather should land there. Checked on 48 real rows before any run:
the last-token gather lands exactly **3 tokens before every place token** — 192 of 192 cells, 0 misses,
no spurious match in 2048- or 8192-token rows — while the first token gives a 4/5/6-token gap because
names differ in length. `--name-token {first,last}` is therefore a CLI switch with `last` as the default,
and `camreg` runs **both**: one factor with two levels, and the first genuine test of whether the entity
binds rather than the first name.

**The fix, as built.** The key is gathered from the most recent name token; the value still comes from
the token being written (`read_v_cos` 0.73 already works there); the read path is untouched, because the
question names the entity again and the read already fires with the entity in its query.

```python
# camrec.py, write_cam -- replaces the additive anchor as the key source
h  = cam.w_norm(z)
hk = self._key_source(h)     # hard gather at prev-name index, NOT h + γ·_anchor(h)
keys   = safe_l2_norm(cam.k_proj(hk).reshape(b, n, 4, 32)).flatten(2)
values = cam.v_norm(cam.v_proj(h))          # unchanged
```

The lookback index is `cummax(t if name else -1)`, so a name position gathers its own state and every
other position gathers its predecessor's; a chunk containing no name at all inherits the previous
chunk's last name state, which matters because at long length the inter-needle gap exceeds `CHUNK=512`
and whole chunks are name-free. The five behaviours that could silently reduce this to the old model —
lookback order, gather target, cross-chunk carry, carry preservation, and default-off bit-identity —
are asserted in `regtest.py`, CPU-only, before any GPU time is spent.

**The property that makes it a clean experiment: it adds no parameters at all.** The gather is a data
movement change, so the model warm-started from `camdiv_d00.pt` has an identical parameter set —
`missing=[]` in the warm start is a hard requirement of the run, not a diagnostic. Same init, same
optimiser, same 1200 fresh-row steps, same rows as 7776's arms; the key source is the only difference.
That also preserves the `O(1)` claim: state is the bank, unchanged, plus one carried 512-vector.

**Registered reading for `camreg`** (n=8 keysep, n=16 multirec), revised before submission and with
the revision stated rather than hidden: N=8 `hit` above 0.375 at two or more lengths is the success
condition; `hit` for the LAST arm at `copy` at every length means the write key was never the binding
constraint and fault 7 as written is wrong, with `bindprobe` on the new checkpoint as the cheap
discriminator; `hit(LAST) > hit(FIRST)` confirms the causal argument above, and `hit(FIRST)` sitting at
its pre-computed 0.81 ceiling would be the strongest single confirmation available because the ceiling
was derived before the number existed; `fact-fact` falling while `hit` stays at `copy` says the keys now
separate but the read cannot point at them, which is a different job. **`fact-fact` itself is on
probation:** on `camgate_g34.pt` the training log reads `ff` = 0.4316 while `keysep` reads `fact-fact` =
0.986-0.990, for what both files document as the same quantity. Stage 0 of `camreg` measures both on one
probe — train vs eval mode, and the two position-gathering paths — before either is allowed to carry an
argument.

> [!IMPORTANT]
> **Resolved by 7781 stage 0: `ff` is withdrawn, `fact-fact` stands.** On one probe, on
> `camgate_g34.pt`, both gather paths and both modes read **0.9886 / 0.9883** — including
> `retrieval_losses(...)['ff']`, the exact call the training log prints. So `ff = 0.4316` is not
> reproducible from that checkpoint at all and must not be quoted; the 7776 verdict is unaffected
> because it always quoted `fact-fact`. The distribution behind 0.9886 is unanimous: 224 pairs,
> min +0.972, max +1.003, none negative — the place-token key is the same vector to within a bf16
> rounding step. See `cam_roadmap.md` §4.6.

**One thing deliberately not changed, and why.** The deployed score is four 32-dim per-head cosines and
§6.6 item 2 measured that shape costing 0.05-0.10 absolute against one global 128-dim cosine for no
parameters. Switching looks free and is not: the per-head score lives in [-4, 4] and `theta_hit = 1.5`
and `fixed_tau` are calibrated against that range, so a global cosine in [-1, 1] would silently stop the
admission gate from ever firing and change nothing else visibly. That rescaling is the correct second
step, after the position is proven — one variable at a time.

