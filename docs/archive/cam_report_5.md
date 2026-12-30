# Report 5 — The Read Is Not the Mechanism

**Period covered:** `cam_roadmap.md` §4.7 → §4.30
**Supersedes nothing; continues** [cam_architecture_audit.md](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/cam_architecture_audit.md) (which ended at §6.8 / roadmap §4.6)
**Checkpoint throughout:** `camreg_last.pt`, md5 `4b20f58983a96265a51716f7b3b2077e`, step 1200, phase `ret`, `wb=128`, capacity 256

---

## 1. The bottom line, in one paragraph

Last report's conclusion was that the key is read at the **wrong token** (the place token instead of the name token), and that this explains `fact-fact ≈ 0.985` and every downstream failure. That diagnosis is **still the best explanation of the key geometry**, and the fix for it (`--key-at-name`) is built and trained. But this period produced something that outranks it: **the CAM read is not what produces the model's correct answers.** A read that puts the gold slot at rank 2–3 of 256 with zero filler confusions scores *no better* than a read that puts it at rank 12 of 256 and picks a non-fact slot 7 times in 16. And sharpening that read — the change the whole `τ / key-cone` story said would help — makes recall monotonically **worse**. Three candidate root causes are now eliminated by measurement (capacity, distance, head coordination), the `τ` lever is refuted, and the causal test that decides whether the CAM matters at all (`ablate`, job 7795) is queued behind the current job.

**Nothing here says the architecture is wrong. It says we have been measuring the wrong thing and calling it memory.**

---

## 2. What the last report predicted, and what happened

| Last report's claim | Status after this period |
|---|---|
| Key is read at the wrong token; `--key-at-name` is the structural fix (§6.8) | **Holds as geometry.** The gathered-key checkpoint (`camreg_*`) is what every job below uses. But it did not produce the promised recall jump on its own, and we now know why that was never a fair test (§6). |
| `d_k = 512` is refused; rank is not the constraint (§6.3) | **Holds.** Not reopened. |
| Distance is not the problem; *multiplicity* is (§6.1) | **Refuted in this period.** Distance was never measured before; now it has been, and both distance *and* multiplicity turn out to be nearly free (§3, §4). |
| The write horizon is `capacity × 32 = 8192` tokens (§6.5b) | **Holds and sharpened.** Confirmed from code and checkpoint: admission is unconditional, so the horizon is a hard 8192-token window and memory is mostly filler (§7). |
| No result is held-out until fresh rows land (§6.5) | **Holds.** Fresh rows are in use in every job below. |

---

## 3. Part I — Distance, measured directly for the first time

Every "distance" number in the ledger before this period was really a *length* number: `MultiFact` drew its gaps at random, so a cell labelled `L=32768` was a mixture over distances with mean ~16K. Job **7785** (`distprobe`) made distance the axis, pinning the gold needle exactly `d` tokens before the query at fixed `L=32768`.

```
N=1 d=512     hit=1.000  mean_rank=1.00  absent=0.000  occ=256/256
N=1 d=2048    hit=1.000  mean_rank=1.00  absent=0.000  occ=256/256
N=1 d=8192    hit=1.000  mean_rank=1.00  absent=0.000  occ=256/256
N=1 d=16384   hit=1.000  mean_rank=1.00  absent=0.000  occ=256/256
N=1 d=24576   hit=1.000  mean_rank=1.00  absent=0.000  occ=256/256
N=1 d=32000   hit=1.000  mean_rank=1.00  absent=0.000  occ=256/256
```

**192/192 across a 62.5× span of distance.** And the axis is not idle: the bank horizon is ~8192 tokens (256 slots × 32 tokens per admission), so `d=32000` is **3.91× bank turnover** — the gold's slot has been recycled and rewritten several times over, and recall is still perfect. This is the strongest O(1)-in-distance number the project has.

> [!IMPORTANT]
> This result is real but **unattributed**. A perfect score at 3.91× turnover is equally explained by a content-addressed CAM *or* by the model's recurrent state (§8). At the time it looked like vindication of the CAM. Part IV is why that reading no longer survives on its own.

---

## 4. Part II — Interference, measured and dissolved

**Axis B** held `d=8192` fixed and varied the fact count, with the gold pinned at a known depth:

```
N=2   d=8192  hit=0.906  wrongfact=0.094  mean_rank=1.09
N=4   d=8192  hit=1.000  wrongfact=0.000  mean_rank=1.00
N=8   d=8192  hit=0.906  wrongfact=0.094  mean_rank=1.12
N=16  d=8192  hit=0.656  wrongfact=0.344  mean_rank=1.62
```

A single knee at N=16, and `absent = 0.000` in every cell — every error is a *different fact*, never a refusal. The pre-registered reading (§4.14.4) placed the knee at the reader's top-4 width, then corrected itself the same session (§4.14.7) to **head agreement**: the failure appears when the number of competitors exceeds what the heads can jointly keep in play.

**Job 7786 (`distnear`)** then attacked the knee directly by building two arms with the *same* N and the same distance but opposite residency: `far` bunches every competitor into the window between gold and query (all resident at `d=2048`), `near` spreads them over the ~24k prefix (most evicted).

```
cell             near           CP95 near    far            CP95 far  ovl  p(2-sided)
N=4 d=2048     30/32  [0.79,0.99]  32/32  [0.89,1.00]  YES   0.492
N=4 d=8192     32/32  [0.89,1.00]  26/32  [0.64,0.93]  YES   0.024
N=4 d=24576    30/32  [0.79,0.99]  28/32  [0.71,0.96]  YES   0.672
N=8 d=2048     28/32  [0.71,0.96]  30/32  [0.79,0.99]  YES   0.672
N=8 d=8192     29/32  [0.75,0.98]  30/32  [0.79,0.99]  YES   1.000
N=8 d=24576    30/32  [0.79,0.99]  28/32  [0.71,0.96]  YES   0.672
overlap cells = 6/6
```

**R2 (content-addressed) fires 6/6.** At `d=2048`, `far` puts **all** competitors live in the bank and still scores 30/32 at N=8 — indistinguishable from `near`, where most are evicted. In-bank competitor count is not the operative variable. Sign of the row difference alternates with `d` (`+2,−6,−2,+2,+1,−2`), and the one nominally significant cell does not survive the Bonferroni threshold stated in advance (α=0.05/6). **Capacity and distance are eliminated at N ≤ 16.**

---

## 5. Part III — The arithmetic, and why it was a reasonable hypothesis

With keys at cosine 0.986–0.990 in 32 dims per head, the usable spread is `δ ≤ 0.014`, so at `τ = 0.07` with 3 competitors:

$$p_{\text{lead}} \le \frac{1}{1 + 3e^{-\delta/\tau}} \le \frac{1}{1+3e^{-0.014/0.07}} = 0.289$$

The gold slot cannot hold more than ~29% of the read mass even when it is the best slot. This converts the failure from statistical to arithmetic, and it predicted the three observed symptoms (`wrongfact`-never-`absent`, `frank ≈ chance`, hit falling with N) with no free parameters.

It was the right hypothesis. It is also, as of this period, **irrelevant to `hit`** — see §6.2.

---

## 6. Part IV — The headline: a controlled dissociation

### 6.1 Head coordination is the third elimination

Job **7789 (`coupleread`)** forced all four heads to share one top-4 set (chosen by the head-mean) instead of each taking its own. If the failure were heads disagreeing about *which slots to consider*, this would fix it.

```
N=4  d=8192  indep=0.969  coupled=0.969  delta=+0 rows of 32
N=8  d=8192  indep=0.906  coupled=0.906  delta=+0 rows of 32
N=16 d=8192  indep=0.688  coupled=0.688  delta=+0 rows of 32
```

**Zero rows changed in 96.** Before scoring this as a null I verified it was not a no-op — it isn't (`coupleread.py:120-123` gathers each head's scores at the shared indices). For the two arms to agree *exactly*, every head's own top-4 set must already equal the head-mean's top-4 set. So the heads do not merely agree on the winner, **they return the same four candidate slots.**

That is the third elimination: **capacity** (7786), **distance** (7785), **head coordination** (7789). Three of four candidates gone.

### 6.2 The dissociation

`gainprobe` (7791) reports, per cell, where the gold slot sits **by the read's own score** over the live bank, and whether the top-scoring slot holds a fact at all:

```
near N=4  BLIND=8/16  top1_is_filler=6/16  mean_rank_live=5.56   mean_p_gold=0.1162
near N=8  BLIND=15/16 top1_is_filler=7/16  mean_rank_live=12.00  mean_p_gold=0.0336
far  N=4  BLIND=1/16  top1_is_filler=0/16  mean_rank_live=2.25   mean_p_gold=0.2471
far  N=8  BLIND=4/16  top1_is_filler=0/16  mean_rank_live=3.38   mean_p_gold=0.1480
```

Compare the two arms at N=8 — same job, same checkpoint, same `τ`, same N, same gold distance:

| | `near` N=8 | `far` N=8 | |
|---|---|---|---|
| gold rank of 256 | 12.00 | **3.38** | 3.6× better |
| top-1 is a non-fact | 7/16 | **0/16** | qualitative |
| gold's mass share | 0.0336 | **0.1480** | 4.4× |
| **`hit`** | **0.938** | **0.875** | **worse** |

The arm with a **demonstrably working read** scores *lower* than the arm with a **demonstrably broken read**, at both N (N=4: 0.938 vs 1.000).

> [!IMPORTANT]
> A mechanism cannot be responsible for an outcome that does not co-vary with it. The read's quality varies by 3.6× in rank and from 7/16 filler confusions to 0/16, while `hit` varies by *zero* — or backwards. **The CAM read is not what produces the answer.**

The usual confound — that `near`/`far` differ in more than read quality — does not rescue the read, because it cannot rescue the *direction*. Whatever else differs, the read was measured and it is not tracking the outcome.

### 6.3 The τ lever is refuted, monotonically

If `p_lead ≤ 0.289` were what limited `hit`, lowering `τ` should raise it. It does the opposite:

```
                  k=1     k=2     k=4     k=8      (tau = 0.07/k)
near N=8        0.938   0.812   0.750   0.625      monotone DOWN, −31 points
far  N=4        0.938   0.938   0.875   0.812      monotone DOWN
near N=4        1.000   1.000   1.000   1.000      pinned at ceiling
far  N=8        0.875   0.875   0.875     —        flat
```

Sharpening a *wrong* address amplifies errors. Four levels at N=8, three at `far N=4`, no exceptions.

**Consequences, stated plainly:**
- §4.13's arithmetic is **correct and irrelevant**. It describes the mass distribution accurately; the mass distribution is not what limits `hit`.
- The pre-registered knee criterion (`κ ≈ 0.077/margin`) is **refuted** — there is no knee, only monotone degradation.
- `tausweep` (staged, never submitted) is **cancelled**, not deferred. The question it was built for has been answered in the negative.

### 6.4 Where that leaves the diagnosis

```mermaid
flowchart TD
    A["Recall fails at N≥8<br/>always wrongfact, never absent"] --> B{"Where?"}
    B --> C["Capacity?<br/>7786 far arm, all resident"]
    B --> D["Distance?<br/>7785, 192/192 to 32000"]
    B --> E["Head coordination?<br/>7789, +0 rows in 96"]
    B --> F["Read mass / tau?<br/>7791 sweep, monotone worse"]
    C --> G["ELIMINATED"]
    D --> G
    E --> G
    F --> G
    G --> H["Read quality does not track hit<br/>rank 2 vs rank 12, same outcome"]
    H --> I["ablate 7795<br/>zero the read, see if hit moves"]
    I --> J["A2: read decorative<br/>→ all numbers are not memory numbers"]
    I --> K["A3: read load-bearing<br/>→ rank_live mismeasures; fix write path"]
```

---

## 7. Part V — What the write path actually does

Found by reading code and the checkpoint, not by a job, and it is the only mechanism in the system that can put a non-fact at rank 1 — which §6.2 shows happening 7 times in 16 rows.

1. `camrec_live.py:170-171` — `write_cam` keeps the top-4 gates **per 128-token block and writes them unconditionally**, so an L-token sequence makes L/32 write attempts. At L=32768 that is **1024 attempts into 256 slots**.
2. `camrec_live.py:346-356` — admission exists as `theta_admit`, gating each candidate independently.
3. The checkpoint carries **`theta_admit = 0.0`**, `theta_hit = None`, `anchor = 0`.

So the bank is re-cycled ~4× per sequence and holds mostly filler. `occ = 256/256` appears in every cell of every job — previously read as *"the bank fills by 8192 tokens"* (an achievement), and it is equally *"the bank saturates with whatever the gate selected."*

> [!NOTE]
> **Why 7786 missed this.** The `far` arm kept every *fact* competitor resident and still scored 30/32, which was read as "competitor count doesn't matter." That inference is sound for facts drawn from the 29-word place pool. Filler writes are present at identical density in **both** arms, so the arm contrast was blind to them. What differs between `near`/`far` is *fact* residency; what is constant — and apparently dominant — is *filler* residency.

`theta_admit > 0` is implemented and has never been run. It is now a first-class lever, not a footnote.

---

## 8. Part VI — A correction to my own reasoning

In the first draft of this diagnosis I named **dense attention** as the alternative mechanism that could explain a high `hit` with a weak read. That is wrong, and the evidence was already in the code:

```
models/g28.py:9             ATTN_HIST = 144
models/nicefish_g2_5.py:15  WINDOWS = (64, 64, 64, 64, 128, 128)
models/g30.py:137           context = extend('ids', ids, ATTN_HIST)
models/g30.py:160-168       mask = masks[int(WINDOWS[i] == 128)]; ... kv = k, v
```

Attention is a sliding window with **144 tokens of history**. A needle 8192 tokens back is outside every window in the stack. Attention cannot be the route.

The route is the **recurrent path**: `g30` threads `kv = k, v` from layer to layer and `state` from chunk to chunk. The model is chunk-recurrent with fixed-size state, and the CAM is *one channel* inside that recurrence — not the only one. So `distprobe`'s perfect score at `d=32000` (§3) is **unattributed**: equally explained by the CAM or by the recurrent state, and this period provides no evidence which.

No numbers move. The named alternative is retracted and replaced.

---

## 9. Part VII — The instrument tax: seven defects, one of them serious

This period's cost was dominated by instruments failing in ways that looked like results. Recorded in full because the pattern is the actual bottleneck.

| # | defect | how it was caught | what it would have cost |
|---|---|---|---|
| **E14** | pre-registered exact McNemar on `distnear`, whose arms are unpaired by construction | arithmetic, before data | would have reported a category error as a p-value |
| **E15** | `coupleread`: broadcast rank (τ rank-4 vs rank-5) and `peak = s4[...,0]` instead of `amax` | CPU unit test, first run | `inf/inf = nan` → "coupling destroys the read" |
| **E16** | `gainprobe`: `float32 buffer != 0.07` float64 literal | job 7787 died | killed the job; fixed to a tolerance |
| **E17** | `headagreement` carried E16 **verbatim** — nobody grepped for the class | job 7788 died | fixed the site, not the class |
| **E18** | softmax1 assertion `p.sum() == 1` encoded the wrong model (sink holds mass) | job 7790 died | asserted away the invariant the campaign relies on |
| **E19** | gate sampled 6% of rows; `indep` 31/32 vs kernel 32/32 on identical rows | the control caught it | a gate that certified 100% from 6% |
| **E20** | `headagree` measured **nothing** (128 rows, wrong argument *type*) and printed `_OK`, exit 0 | reading the log | a broken job indistinguishable from a clean null |

E20 is the serious one. `HEADAGREEMENT={}` followed by `HEADAGREEMENT_OK` and exit 0:

> **`_OK` certified that the loop terminated, not that a measurement existed.** A grep of the tree shows 60+ instruments print `*_OK` unconditionally at the end of `main()`. Every one would have done the same.

Three fail-closed guards were added to `headagreement.py` and it is resubmitted-ready: `n == 0` → exit 3; a repeated-error rule (one message on >half a cell's rows is a code defect, not a bad row → exit 3); an output-exists rule (`len(allout) != len(cases)` → exit 3). The systemic fix — a shared `okgate` helper — is **deferred as debt**, deliberately: adding an import to 60 scripts while two jobs are queued is exactly the edit that corrupts a running job.

Two rules were also earned and written into the ledger:

- **§4.21.4 guard hygiene:** *a guard must be tested on a case where the thing it guards is CORRECT, before it is trusted to reject an incorrect one.* This is why every ablation now carries an "is it a no-op?" check (§10).
- **Fix the class, not the site.** E16→E17 is the proof.

---

## 10. Part VIII — What is queued

| job | instrument | state | what it decides |
|---|---|---|---|
| **7791** | `gainprobe` | **RUNNING**, 15/16 sweep cells | G1–G6 at completion. G2 is §6.2; G3/G4 already refuted (§6.3) |
| **7793** | `coneread` | PENDING | Is the key cone removable? 3×2 arms (geometry × scale), all-row gate on `\|dp\| > 1e-3` |
| **7795** | `ablate` | PENDING | **The decisive one.** `zero` and `shufv` ablations of the read |
| — | `headagree` | ready, cancelled for the queue slot | P14–P19; superseded by G2's per-head ranks |
| — | `tausweep` | **cancelled** | refuted by §6.3 |
| — | `pairnear`, `leverprobe`, `bigfact`-ladder | staged | lower priority |

**`ablate` (7795)** is the experiment that matters. Two ablations, same cells as 7789/7793 so the `normal` arm is directly comparable:

- **`zero`** — the real kernel runs (same idx, same p, same hook) and its output is multiplied by exactly `0.0`.
- **`shufv`** — keys and used-mask untouched, `p` identical by construction, **value** vectors permuted along the slot axis. Same selection, wrong content. The sharper test: `zero` removes a term that recurrence might survive; `shufv` preserves its magnitude and destroys only its meaning.

Its gate (A1) is fatal and follows §4.21.4 exactly: `ZeroRead`'s underlying read must not itself be all-zero; `shufv` must reproduce `normal`'s `idx` **exactly** on the first row of every cell; and `normal` must reach ≥0.85 at N=4 — because a broken harness and a dead CAM look identical from outside, which is precisely how E20 happened.

Pre-committed verdicts: **A2** `|d_zero| ≤ 2` rows in every cell ⇒ the read contributes nothing and every recall number in this ledger is not a memory number. **A3** `zero` collapses to ≤ chance+0.10 ⇒ the read is load-bearing, `rank_live` mismeasures it, and the diagnosis returns to the write path.

---

## 11. Part IX — What "insane recall at insane distance, O(1) memory" means now

Your two requirements, assessed honestly against what was measured:

**O(1) memory — done, and stronger than claimed.** 256 slots, 386 KiB, `occ` pegged at 256/256, cost flat in both `d` and `N` (94.6–102.2 s across `d=2048…24576`, 0.3% spread across `N=2…16`). This half of the goal is real.

**Insane recall at insane distance — the distance half is measured and excellent; the recall half is not yet attributable.** `hit = 192/192` at 3.91× bank turnover is a genuine number. But §6.2 shows the read's own quality does not track the outcome, so we cannot yet say the CAM produced it. Right now we have a **40-point-and-falling uncertainty about what we are actually measuring**, and the honest position is that the campaign's headline recall numbers are **not yet memory numbers**.

What that changes going forward:

1. **`ablate` decides whether the model uses the CAM at all.** Everything else waits on it.
2. If it is decorative, the fix is to make the fact exist *only* in memory during training — occlude the needle from attention after the write, or ablate the read stochastically — so the model has no alternative route. Until then, no read-side improvement can show up in `hit`, because `hit` does not depend on the read.
3. If it is load-bearing, the first lever is `theta_admit > 0` (implemented, never used) to stop 1024 unconditional writes from saturating 256 slots with filler.

Either way, the "improve the read" programme — cone whitening, temperature, head coupling — has now been tested four separate ways and moved nothing. That is a strong, useful negative.

---

## 12. Part X — What I got wrong this period

Stated plainly, because the pattern matters more than the individual errors.

1. **I named dense attention as the fallback mechanism.** It has a 144-token window. Wrong, and checkable in the source I had already read (§8).
2. **I claimed `bigfact` would remove the N>27 ceiling.** It doesn't: 89 candidate nouns, **2** survived the single-token filter (`palace`, `keep`). The cap is the tokenizer's vocabulary, not the model. N ≤ 16 is the entire measurable range of fact-count (§4.23).
3. **I built `coneread`'s `mean`/`std` arms without normalising.** They computed `|k−μ|`, not the angle between residuals — so D3 would have tested a statistic it did not name. Caught by reading the arms against the hypothesis before submission; all arms now unit-normalise (§4.27).
4. **I trusted a 6%-sampled gate** (E19) and only caught it because a control cell disagreed by one row.
5. **I let an instrument print `_OK` with an empty result dict** (E20). This is the one that should not have happened: it is the same failure shape as the fail-open guard I had already written a rule against.

The through-line: **every one of these was caught by a control, an arithmetic check, or a unit test — none by the metric the instrument was built to report.** That is the argument for keeping the gates fatal even when they cost GPU slots.

---

## 13. Open decisions for you

1. **Wait for `ablate` (7795), or intervene now?** It is queued behind `coneread` (7793) under a 3-job cap. `coneread` stays valid under either branch, so the current order is deliberate.
2. **If A2 fires (read is decorative), do we retrain with the needle occluded from attention?** That is a genuine architecture-and-training change, not a read tweak, and it is the only way to make recall numbers mean something.
3. **Should `theta_admit` be swept before the ablation returns?** It is cheap and already implemented, but it is a write-path change and would confound a read-side verdict if run alongside.
