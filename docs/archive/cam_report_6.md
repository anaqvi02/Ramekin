# NiceFish-1 / CAM Recall — Report 6

**Window:** 2026-12-21, 17:33 → 18:54 EST (jobs 7814–7817, plus resubmission 7823)
**Checkpoint:** `camreg_last.pt` md5 `4b20f58983a96265a51716f7b3b2077e` (unchanged all window)
**Cluster:** `mfcf-teaching`, partition `gpu-gen`, project `/work/ah2naqvi/caldera/arena_8k_g27`

Provenance for the window:

```
camrec.py         befadcce96acc948ecab1023b5a1346c
multirec.py       8865f81e9b7895a77c9069beb502f36e
okgate.py         d52b9a61b89bc6be2a47a2dbdb9a3e64   (never edited)
distprobe.py      82711c800364512cde6c2eb4d80cbd5f
aggread.py        42480d1ba047bc0ed707bfd356f53f53
theta_probe.py    1d61de0cd1c9707153999dd284f3745a
chunkparity.py    a0b7088b4747ea9156f0bcb0a7ca816d
chunkparity.sh    92f14d1f20bcdeecda11c42f62810e32   (fixed; was 31be695573a800ab4f948560089fcecb)
```

| job | name | elapsed | exit | verdict |
|---|---|---|---|---|
| 7814 | `theta_probe` | 37m06s | 0:0, script 1 | **falsification** — `theta_admit` is net-negative |
| 7816 | `aggread` | 11m47s | 0:0, script 3 | **refutation** — `cos(y,v_gold)` is not a retrieval detector |
| 7815 | `ablateD` | 30m01s | 0:0, script 0 | **certification (partial)** — D1 PASS, D2 unadjudicable |
| 7817 | `chunkpar` | 0m02s | 3:0 | **infrastructure failure** — wrong node class |
| 7823 | `chunkpar` (retry) | 00m40s | 3:0 | **guard refused** — C0 vacuous on an easy row, no measurement; H1/H2 unsettled |

---

## 0. Executive summary

Five jobs, four of which changed what we believe, and one of which exposed a bug in *how we submit jobs*.

1. **`theta_admit > 0` is dead.** Falsified 6/6 cells, monotone in the wrong direction. Every cell got worse. The lever that four separate work items were queued behind (`A3.1`, `A3.2`, `A2.1`, and indirectly `A2.2`) is now cancelled on measurement, not on inference. Its premise — "the bank is 94% filler, so prune filler" — is **retracted**: the measured worst case was 3/16 filler at top-1, not the 7/16 that had been quoted.

2. **The CAM read *is* causally load-bearing at long distance.** D1 passed in all three cells at `d = 24,576`: ablating the read collapses `hit` to 0.000–0.062 against a chance+0.10 threshold of 0.137, while `normal` stays at 0.844–0.969. The main claim is no longer certified over a single distance point.

3. **The bottleneck is not retrieval and not persistence — it is disambiguation.** With CAM intact, `absent = 0.000` in all six cells, including `N = 16`. The model **never once** concludes "not in memory." Every single error is `wrongfact`: it returns a fact it *did* see, just the wrong one. Under ablation that flips — `absent` rises to 0.25–0.84. So the memory system's job (store it, find something) is done; the selection problem (which of 16) is what remains.

4. **Two independent external proxies for "the read found gold" both failed to predict `hit`.** This is the most useful structural finding of the window and it is now consistent across two instruments:
   - 7816: pooled `cos(y, v_gold)` = 0.281/0.188 while `hit` = 1.000/0.938.
   - 7814: under `theta_admit`, live-slot `mean_rank` **halved** (10.69 → 5.62) and `p_gold` **doubled** (0.0686 → 0.1119), and `hit` still **fell**.
   Read quality as measured externally and the answer the model gives are decoupled. The CAM's contribution to the logit is not the identity of the retrieved value. Any future instrument built on "did the read point at gold" is measuring the wrong quantity.

5. **We found a ±0.06 measurement floor at n=32, larger than most effects this ledger has adjudicated.** All evaluation used `CHUNK = 256`; training and `compute_tail` use `CHUNK = 512`. The mismatch moves 1–2 rows of 32, in both directions. `CHUNK = 256` was never justified against training — it is a default that leaked. This is a methodology bug that predates the window and affects prior verdicts.

6. **7817's failure was not a typo, it was a scheduling bug with a silent-corruption shape.** The wrapper used a bare `--gres=gpu:1`; every prior job pinned `--gres=gpu:l40s:1`. Bare GRES let Slurm place the job on `gpu-pt1-03` — the partition's only **GTX 1080 Ti** node — where the venv's `bin/python3 → /usr/bin/python3` resolves to **Python 3.10.12 with no torch** (vs 3.12.3 on the L40S node). A 1080 Ti also cannot execute bf16 at all. Fixed by pinning the GRES, plus a new fatal environment guard (interpreter + torch + `torch.cuda.is_bf16_supported()`) so this class of failure is loud instead of landing mid-measurement. Resubmitted as **7823**, which ran correctly on `gpu-pt1-05` and passed the guard (`3.12.3 / torch 2.8.0+cu128 / NVIDIA L40S`).

7. **7823 then refused to measure, because its own C0 guard proved vacuous.** The retry's guard test asked C0 to distinguish a 256-chunk from a 384-chunk forward, and C0 reported `max|dlogit| = 0.000e+00` — *bit-identical*. On that row chunking is inert, so C0 cannot detect a cross-path difference and the script correctly refused. Verdict: **neither H1 nor H2 is adjudicated.** The guard test was under-powered by construction — it targeted a comfortable row (~3.8-logit separation, `prev_ok=0.969`) rather than the knife-edge cells where 7816 actually observed flips. Details in §4.5.

**Net position:** the O(1) CAM hypothesis survives and is now distance-certified. The thing standing between us and the stated objective is not memory capacity, not distance, and not admission policy — it is **selectivity among stored items**, and our instruments for reading out "how good was the retrieval" are currently invalid.

---

## 1. Job 7814 — `theta_probe`: `theta_admit` is refuted, 6/6

37m06s, Slurm `0:0`, script exit 1.

### 1.1 What the job was for

`theta_admit` gates writes by a per-entry salience threshold. The hypothesis was that the bank is mostly filler, so admitting fewer, better entries would make the read cleaner and lift `hit` at high multiplicity. This was the pivot of the entire A3 plan: `A3.1` (zero-training sweep), `A3.2` (retrain with winning θ), `A2.1` (calibrate θ), `A2.2` (θ + cortex dropout) all presupposed it.

### 1.2 T1 bite — passed

```
occ = [(0.0, 256), (0.9, 5), (0.95, 5), (0.98, 4)]
```

`occ` differs between θ=0 and θ>0 and is non-increasing in θ, so the θ attribute demonstrably reaches the write path. The numbers below are reportable.

### 1.3 Full table — every cell, every θ (no "best θ" quoting)

`hit / wrongfact / mean_rank / occ`, n=16 per cell:

| cell | θ=0.00 | θ=0.90 | θ=0.95 | θ=0.98 |
|---|---|---|---|---|
| N=4  d=8192  | **1.000** / 0.000 / 1.00 / 256 | 0.938 / 0.062 / 1.06 / 5 | 0.938 / 0.062 / 1.06 / 5 | 0.938 / 0.062 / 1.06 / 4 |
| N=8  d=8192  | **0.875** / 0.125 / 1.12 / 256 | 0.625 / 0.375 / 1.88 / 10 | 0.625 / 0.375 / 1.88 / 10 | 0.625 / 0.375 / 1.88 / 9 |
| N=16 d=8192  | **0.688** / 0.312 / 1.56 / 256 | 0.562 / 0.438 / 2.50 / 18 | 0.562 / 0.438 / 2.50 / 18 | 0.562 / 0.438 / 2.50 / 17 |
| N=4  d=24576 | **0.938** / 0.062 / 1.06 / 256 | 0.875 / 0.125 / 1.25 / 5 | 0.875 / 0.125 / 1.25 / 5 | 0.875 / 0.125 / 1.31 / 4 |
| N=8  d=24576 | **0.938** / 0.062 / 1.12 / 256 | 0.812 / 0.188 / 1.25 / 11 | 0.812 / 0.188 / 1.25 / 10 | 0.812 / 0.188 / 1.25 / 9 |
| N=16 d=24576 | **0.750** / 0.250 / 2.06 / 256 | 0.688 / 0.312 / 2.00 / 17 | 0.688 / 0.312 / 2.00 / 17 | 0.688 / 0.312 / 2.00 / 16 |

**6/6 cells worse.** Mean drop 0.062 (one row in sixteen); under a sign-flip null, p = 1/64. No cell improved at any θ. θ saturated immediately: 0.90 / 0.95 / 0.98 give **identical `hit` in all six cells** — only `occ` keeps falling, so the effect is flat over a 5× write-reduction range rather than being a badly-chosen threshold. There is no θ to tune.

### 1.4 The paradox that matters

Diagnostics on the three cells that survived:

| statistic | θ=0 | θ>0 | direction |
|---|---|---|---|
| filler at top-1 | 0.00–0.19 | **0.00** | improved |
| `mean_rank_live` | 10.69 | **5.62** | halved |
| `p_gold` | 0.0686 | **0.1119** | doubled |
| `hit` | baseline | **lower** | worse |

The read got *cleaner by every measure we have* and the answer got *worse*. Filler was eliminated from top-1, the live-slot rank of gold halved, the probability mass on gold nearly doubled — and `hit` fell in all six cells.

This is not noise (6/6) and it is not a tuning failure (flat across θ). It says the model's output does not consume "which value the read selected." Something about the dense, filler-inclusive bank state is load-bearing for the answer — most plausibly the contrast between gold and neighbouring entries, or a low-rank aggregate of the whole bank that acts as a bias the decoder relies on. **This is the same conclusion 7816 reached from the opposite direction** (§2), and together they are the strongest architectural signal in the window.

### 1.5 Adjudication against §4.44 pre-registration

- **T1 BITE** — PASS.
- **T2 WIN** (hit ≥ 0.85 at N=16 d=8192 and non-decreasing in θ at both distances) — **FAIL**, both conjuncts.
- **T3 REFUTATION** (flat or falling `hit` while `top1_is_filler` falls ⇒ the read's top-1 was never what produced `hit`, and the write path is the wrong place to look) — **FIRED, as predicted.**
- **T4 COVERAGE** — **PARTIAL FAIL.** 9 of 24 diagnostic records lost (see §1.6).
- **T5** (hit falls and wrongfact rises monotonically at N=16, both distances) — **PASS**, and it is the prediction that was flagged as most likely correct.

### 1.6 The coverage loss, named

`KeyError: 'N=8 d=8192 theta=0.9'` at `theta_probe.py:250`, in the **summary formatter**, after the measurement loop had finished. `okgate` had already printed `OKGATE PASS [theta_probe] n_ok=15 n_err=9`, so:

- `gainprobe.probe_row` raised on a fixed set of cells (N=8 d=8192, N=16 d=8192, N=8 d=24576) at every θ>0, so those keys never entered `table`, so the formatter indexed a missing key.
- The only non-counted `ValueError` in `probe_row` is `gainprobe.py:181`: `live slots {nlive} != occ {seen} from the same forward`. Consistent with θ>0 desynchronising the two counts.
- **The error identity is unrecoverable** — okgate prints `first_tb` only on failure, so a PASS with `n_err=9` carries no message. Same defect as §4.42.2.
- `n_err=9` passing at all reproduces the §4.42.2 boundary hole at 2× magnitude: 3 errors in a 6-case cell gives `frac = 0.50`, and R2's rule is `frac > 0.5`.

All 24 `hit`/`wrongfact`/`mean_rank`/`occ` values survived on the `score` lines, so the scientific result is intact; only the auxiliary diagnostics were lost. `theta_probe.py` was **not** repaired in place because its numbers were already recovered — but it still carries the defect and is listed in §7.

### 1.7 Premise retracted

The ledger repeatedly justified θ by "7/16 filler at top-1." Measured worst is **3/16 (0.19)**; the six cells are 0.00 / 0.06 / 0.12 / 0.19 / 0.00 / 0.06. The premise was wrong by more than 2×. Corrected in `cam_roadmap.md` §4.44.9 against §4.39, §4.41.6, §4.43.

### 1.8 Consequence

Cancelled outright: **A3.1**, **A3.2**, **A2.1**. `A2.2` (θ + stochastic cortex dropout) loses its θ conjunct. `7813 p4train` stays cancelled. Nothing in the A3 branch of the master prompt survives as written, and the branch decision now rests entirely on `cortex_ablate` (A2.0) — which is still unwritten.

---

## 2. Job 7816 — `aggread`: `cos(y, v_gold)` is not a retrieval detector

11m47s, Slurm `0:0`, script exit 3. Two gates fired, both correctly.

### 2.1 Both pre-registered kill conditions fired

```
G2 PARITY: 2 of 4 cells, 2 rows of 32, opposite directions
A3 CONTROL: read_ok = 0.281 / 0.188  (required >= 0.90)
            hit    = 1.000 / 0.938    =>  PNR = 0.719 / 0.750
```

A row can have `hit = 1.000` and a pooled cosine between the read and the gold value of **0.281**. The instrument's control demanded the two agree to 0.90; they do not agree at all.

### 2.2 Why the instrument was wrong (predicted before submission)

The model does not consume `y` directly. It consumes `out_projs[j](y)`. A cosine in raw `y`-space is therefore not required to track the value the decoder acts on — the projection can rotate, rescale, or largely discard the component that points at `v_gold`. The refutation was called in advance from reading `camrec.py`, and it landed.

**This instrument is closed.** It is not to be re-tuned, and G2's tolerance is not to be widened. It joins 7812's per-channel rank statistic as the second invalid proxy for "the read found gold" — and note the independent failure mode: 7812 failed because it measured a *selector the model never had* (max over per-head rates instead of the pooled read); 7816 failed because it measured the read in a *basis the model never uses*. Two different mistakes, same lesson: **verify the statistic against the computation before the threshold.**

### 2.3 The chunk-size discovery — the most consequential finding of the window

Chasing G2's parity failure produced something bigger than the experiment:

- `multirec.score` uses an **external 256-token loop** — every evaluation in this ledger.
- `camrec.compute_tail` uses an internal `CHUNK = 512` (`camrec.py:103`).
- **Training** calls `compute_tail` (`camrec.py:1041`, `:1072`) — so training is 512.

So training and every eval are *different computations* in chunking, and the mismatch moves 1–2 rows of 32 **in both directions**. Direct consequences:

- **The n=32 instrument floor is ≈ ±0.06** — as large as most effects this ledger has adjudicated as real.
- 7812's `anyh[4] = 0.594` vs `hit = 0.688` gap is **not resolvable** at n=32.
- The 0.688-vs-0.750 spread of the same nominal cell across runs is **not resolvable** at n=32.
- The 256 default was never justified against training. It leaked in and propagated into every published `hit`.

**Binding rule from here:** n ≥ 64 per cell, and **one declared chunk size everywhere**, justified against training rather than inherited. This is now a standing constraint, not a per-experiment choice.

**Caveat added after 7823 (see §4.5).** The *disagreement* is measured and real, but its *attribution* is not. 7823 showed that varying the chunk parameter 256 → 384 inside a single code path yields `max|dlogit| = 0.000e+00` on a comfortable row. So "chunk size" may not be the causal variable at all; the difference between `multirec.score` and `compute_tail` may be structural rather than a re-chunking. The binding rule stands either way — one declared path, n ≥ 64 — but do not state in writing that the 256/512 mismatch *causes* the ±0.06 floor until C0 has been re-targeted at a flipping cell and returned a non-zero difference.

---

## 3. Job 7815 — `ablateD`: the distance run

30m01s, Slurm `0:0`, `ExitCode 0:0`, full 18-cell table, `ABLATE_OK`, `ABLATE EXIT 0`. This is the run that tests whether the load-bearing claim is distance-bounded; §4.41.10 is its pre-registration.

### 3.1 Pre-stages

```
ABLATE_SELFTEST_OK  install/restore is idempotent across 3 arms, does not clobber unrelated bindings
SELFTEST_GRAB_OK
ABLATE_PREFLIGHT_OK  (6 cells, gold_idx/blk printed per cell)
OKGATE PASS [ablate_A1] n_ok=6 n_err=0 cells{N=16=2, N=4=2, N=8=2}
ABLATE_GATE_A1_OK
OKGATE PASS [ablate_table] n_ok=18 n_err=0 cells{N=16=6, N=4=6, N=8=6}
```

`n_err = 0` in both gates. Coverage complete — 18/18. No E14-class hole.

### 3.2 A1 bite, per cell — every arm observed non-vacuous

| cell | normal \|y\| | zero \|y\| | shufv \|Δy\| | same_sel@j0 | diverged_deeper |
|---|---|---|---|---|---|
| N=4  d=8192  | 5.044 | **0.0e+00** | 4.908 | True | [1]/1 |
| N=4  d=24576 | 3.818 | **0.0e+00** | 3.252 | True | [1]/1 |
| N=8  d=8192  | 4.553 | **0.0e+00** | 4.270 | True | [1]/1 |
| N=8  d=24576 | 3.721 | **0.0e+00** | 3.734 | True | [1]/1 |
| N=16 d=8192  | 4.609 | **0.0e+00** | 4.284 | True | [1]/1 |
| N=16 d=24576 | 4.076 | **0.0e+00** | 3.425 | True | [1]/1 |

`zero` really is zero, `shufv` really perturbs (3.25–4.91), the selection at the first layer is identical across arms (`same_sel@j0 = True`, so the arms diverge *because of* the ablated value, not because they entered the stack differently), and the divergence deepens at layer 1 in every cell. `calls` are 128/128/128 — equal budget. The ablation is doing what it claims.

### 3.3 Full 18-cell table (n=32, chance 0.037, threshold 0.137)

| cell | arm | hit | wrongfact | absent | mean_rank | occ |
|---|---|---|---|---|---|---|
| N=4 d=8192 | normal | **0.969** | 0.031 | **0.000** | 1.03 | 256/256 |
| | zero | 0.031 | 0.188 | 0.781 | 13.06 | 256/256 |
| | shufv | 0.062 | 0.188 | 0.750 | 13.06 | 256/256 |
| N=4 d=24576 | normal | **0.969** | 0.031 | **0.000** | 1.03 | 256/256 |
| | zero | 0.031 | 0.156 | 0.812 | 12.72 | 256/256 |
| | shufv | 0.000 | 0.156 | 0.844 | 15.06 | 256/256 |
| N=8 d=8192 | normal | **0.906** | 0.094 | **0.000** | 1.09 | 256/256 |
| | zero | 0.031 | 0.281 | 0.688 | 12.12 | 256/256 |
| | shufv | 0.062 | 0.312 | 0.625 | 14.53 | 256/256 |
| N=8 d=24576 | normal | **0.938** | 0.062 | **0.000** | 1.12 | 256/256 |
| | zero | 0.000 | 0.438 | 0.562 | 13.88 | 256/256 |
| | shufv | 0.062 | 0.500 | 0.438 | 14.94 | 256/256 |
| N=16 d=8192 | normal | **0.688** | 0.312 | **0.000** | 1.50 | 256/256 |
| | zero | 0.062 | 0.312 | 0.625 | 12.53 | 256/256 |
| | shufv | 0.000 | 0.750 | 0.250 | 13.66 | 256/256 |
| N=16 d=24576 | normal | **0.844** | 0.156 | **0.000** | 1.59 | 256/256 |
| | zero | 0.062 | 0.688 | 0.250 | 12.28 | 256/256 |
| | shufv | 0.031 | 0.656 | 0.312 | 17.00 | 256/256 |

Net drops vs `normal`: −30, −30, −28, −30, −20, −25 of 32 for `zero`; −29, −31, −27, −28, −22, −26 for `shufv`.

Two controls hold throughout: **`occ = 256/256` in all 18 rows** — both ablations are read-side only, the write path is untouched, so the comparison is clean; and `shufv` (a value permutation) is as damaging as `zero` (removal), which rules out "the model just needed *any* signal present."

### 3.4 D1 DISTANCE — **PASS**, prediction correct

Requirement: at `d = 24,576`, `zero ≤ chance + 0.10 = 0.137` in all three N cells.

| cell | `zero` hit | ≤ 0.137? | `normal` hit |
|---|---|---|---|
| N=4 d=24576 | 0.031 | ✓ | 0.969 |
| N=8 d=24576 | 0.000 | ✓ | 0.938 |
| N=16 d=24576 | 0.062 | ✓ | 0.844 |

Passes with enormous margin (worst case 0.062, less than half the threshold), and `normal` does not collapse. The pre-registered prediction — that the claim would hold at the longer distance because "there is *more* for the read to carry, not less" — is confirmed.

**The load-bearing claim is no longer bounded by a single distance point.** It now stands at `d ∈ {8192, 24576}`, `N ∈ {4, 8, 16}`, `n = 32`, with complete coverage and `n_err = 0`.

The stated falsifier — "the load-bearing claim is distance-bounded and the 32k framing must be withdrawn" — did **not** fire. The 32k framing stands on this evidence.

### 3.5 D2 REPAIR COUNT — **unadjudicable, and the ordinal itself is broken**

D2 was flagged in §4.41.10 as "the one that matters strategically." It cannot be settled from 7815, for two independent reasons:

**(a) The quantity was never logged.** `ablateD` emits per-arm `hit`/`wrongfact`/`absent`/`mean_rank`/`occ` and a *net* delta (`-25/32`), but never wrong→right repair counts per cell. And a net delta does not determine repairs: with `normal` correct on 27/32 and `zero` correct on 2/32, repairs = `2 − |both correct|`, so repairs ∈ {0, 1, 2} and the log cannot separate them. The pre-registered falsifier ("0 repairs at N=16 in both distances") is therefore neither confirmed nor refuted.

**(b) The §4.41.4 baseline is arithmetically impossible.** That section reports repairs of **5, 6, 0** at `d = 8192` for N=4/8/16, while the same section reports `zero` hit = 0.031 = **1 row of 32** at N=4. A repair is by definition a row that `zero` gets *right*; with only one such row available, 5 repairs cannot exist. The published ordinal must have been computed on some other quantity (rank improvement? margin change?) and was mislabelled. **Do not carry 5/6/0 forward.** D2 needs rewriting with an explicit, per-row, emitted definition before it can be run again.

This is recorded as a **failed pre-registration**, not reframed. It also means the strategic question D2 was built to answer — "is the N=16 wrong population distance- and read-independent?" — is still open, and it is the most important open question in the campaign.

### 3.6 A real inversion, at the second attempt

At N=4 and N=8, `d = 8192` is at least as good as `d = 24576` (0.969/0.969, 0.906/0.938). At **N=16 the ordering reverses**: 0.688 at `d = 8192` vs **0.844 at `d = 24576`**. The gap 0.156 is well above the ±0.06 floor, so it is not a chunk artefact.

The mechanism is plausible and worth stating because it changes how the next model should be built: with `capacity = 256` and turnover of ~3× at `d = 24576`, the *distractor* facts written early are themselves heavily overwritten by the filler stream. Longer distance partially **prunes the competition**, so a 16-fact problem at 24k behaves like a lower-multiplicity problem. That is not "distance is easy"; it is eviction operating on distractors as well as on gold, and it is accidental rather than designed. A CAM whose selectivity depends on distractors being evicted is fragile in exactly the regime we claim to want.

### 3.7 Error signature: `absent → wrongfact`

The single sharpest result in the table:

| | normal | zero | 
|---|---|---|
| `absent`, N=16 d=8192 | **0.000** | 0.625 |
| `absent`, N=16 d=24576 | **0.000** | 0.250 |
| `wrongfact`, N=16 d=8192 | 0.312 | 0.312 |
| `wrongfact`, N=16 d=24576 | 0.156 | **0.688** |

With the memory intact, the model **never** answers "absent" — 0.000 in all six cells. It always names *some* stored fact; when it is wrong, it names a fact that is genuinely in the sequence. Remove the read and the failure mode changes qualitatively: `absent` rises to 0.25–0.84, i.e. the model becomes aware that nothing usable is there.

So there are two distinct failure signatures and we were previously conflating them:
- **memory removed** → "nothing is there" (absent).
- **memory present, selectivity exceeded** → "that one is there, take it" (wrongfact, 100% of N=16 errors).

The N=16 problem is *entirely* the second kind. It will not be fixed by anything that improves persistence, distance, or admission — all three are already adequate. It will be fixed by sharper discrimination among ~16 simultaneously-valid, similar-looking entries.

---

## 4. Job 7817 — `chunkpar` failed in 2 seconds, and the reason matters

`ExitCode 3:0`, elapsed 00:00:02.

### 4.1 What happened

```
ckpt checkpoints/camreg_last.pt md5=4b20f58983a96265a51716f7b3b2077e
chunkparity md5=a0b7088b4747ea9156f0bcb0a7ca816d
distprobe md5=                                  <-- empty: md5sum: scripts/cam_phase6/distprobe.py: No such file
ModuleNotFoundError: No module named 'torch'    <-- chunkparity.py:81
CHUNKPARITY_PREFLIGHT_FAIL rc=1
```

The stage ordering did its job: preflight failed, `exit 3`, no measurement was attempted and no GPU time was wasted on bad numbers.

### 4.2 Root cause — not the interpreter path, the node

My first hypothesis was that `$PY=../env/py312-cu128/bin/python` resolved wrong. It does not; I verified torch imports fine from that exact path on the login node. The real cause is upstream of the script:

**The wrapper used a bare `--gres=gpu:1`. Every other wrapper in the project pins `--gres=gpu:l40s:1`.** Bare GRES let Slurm place the job on **`gpu-pt1-03`**, the only non-L40S node in the partition:

| node | state | GRES | `/usr/bin/python3` | venv torch |
|---|---|---|---|---|
| gpu-pt1-02 | down | gtx1080ti ×7 | — | — |
| **gpu-pt1-03** | idle | **gtx1080ti ×7** | **3.10.12** | **MISSING** |
| gpu-pt1-04 | mix | rtx6000 ×5 | (not tested) | — |
| **gpu-pt1-05** | mix | **l40s ×3** | **3.12.3** | **2.8.0+cu128** |
| gpu-pt1-06 | mix | rtx_pro_6000 ×1 | (not tested) | — |

On `gpu-pt1-03`, the venv's `bin/python3` is a symlink to `/usr/bin/python3`, which is **Python 3.10.12** — and `/usr/bin/python3.12` does not exist there at all, so even the versioned binary degrades to 3.10. The venv was built against `/usr/bin/python3.12` (`pyvenv.cfg: executable = /usr/bin/python3.12`), so on 3.10 it finds no `site-packages` and no torch. `session` interpreter resolution is therefore **node-dependent**, which is a footgun independent of this job.

Secondly, `gpu-pt1-03` is a **GTX 1080 Ti** — Pascal, no bf16. Even a working interpreter would have computed a different model than training.

Verification of the correct node: `srun -w gpu-pt1-05` prints `Python 3.12.3`, `TORCH 2.8.0+cu128`.

### 4.3 Why nothing is contaminated

Worth stating explicitly because it looks alarming: the failure mode is **loud, not silent**. On a 3.10 node `import torch` raises immediately, so no job that produced numbers can have run on it. All three successful jobs this window ran on `gpu-pt1-05`:

```
thetaprb-7814.out -> gpu-pt1-05.math.private.uwaterloo.ca
ablateD-7815.out  -> gpu-pt1-05.math.private.uwaterloo.ca
aggread-7816.out  -> gpu-pt1-05.math.private.uwaterloo.ca
```

No prior result in this ledger needs to be withdrawn on node-class grounds.

### 4.4 Fix, applied

`chunkparity.sh` (md5 `92f14d1f20bcdeecda11c42f62810e32`, was `31be695573a800ab4f948560089fcecb`):

1. `--gres=gpu:1` → **`--gres=gpu:l40s:1`**, with the reason recorded in the header so it is not "simplified" back.
2. `distprobe` md5 path → `scripts/overnight/distprobe.py` — confirmed, and it matches the known md5 `82711c800364512cde6c2eb4d80cbd5f`.
3. **New fatal ENV GUARD** — asserts interpreter, torch, and `torch.cuda.is_bf16_supported()` before anything else runs, printing `PYVER` / `TORCH` / `GPU` and exiting 3 on failure:

```
$PY -c "import sys, torch; assert torch.cuda.is_bf16_supported(), 'bf16 unsupported'; ..."
rc=$?; if [ $rc -ne 0 ]; then echo "ENV_GUARD_FAIL ..."; exit 3; fi
```

This converts a node-placement mistake from "dies 40 minutes into a measurement" into "refuses in 2 seconds with the reason." The measurement logic and the pre-registered H1/H2/H0 predictions were **not** touched.

### 4.5 Resubmission 7823 — the wrapper fix worked, then the guard proved vacuous

**Job 7823**, submitted after the fix. Node placement correct, environment guard passed:

```
gpu-pt1-05.math.private.uwaterloo.ca
chunkparity md5=a0b7088b4747ea9156f0bcb0a7ca816d
distprobe md5=82711c800364512cde6c2eb4d80cbd5f
===== environment guard: interpreter, torch, bf16 =====
PYVER 3.12.3
TORCH 2.8.0+cu128
GPU NVIDIA L40S
===== preflight =====
places=27 asks=3 names=304
row_sets=2 rows=16 paths=('logits256','logits512','logits1024','tail512') expected_records=64
  N=16 d=8192    facts=16 needle=24559 gold_at=24559 present_ok=True
  N=16 d=24576   facts=16 needle=8175  gold_at=8175  present_ok=True
CHUNKPARITY_PREFLIGHT_OK
```

Both 7817 defects are gone. But the run then **stopped at its own guard test**, and that is the interesting part:

```
loaded checkpoints/camreg_last.pt wb=128 cap=256 step=1200 theta_admit=0.0 model.CHUNK=512 eval_chunk=256 crash_detector=True
key_at_name mask[compute]: shape=(1, 256) names/row=4.0 prev_ok=0.969 mean_gap=42.0 max_gap=97
  N=4 d=8192 row0 done
  C0 N=4 d=8192: logits256 vs logits384 pick 5410==5410 True max|dlogit|=0.000e+00
CHUNKPARITY_GATE_C0_DETERMINISTIC_OK

===== hit per path =====
  cell               logits256
  N=4 d=8192            1.000

CHUNKPARITY flipped_rows=0 flip_rate=0.0000 verdict=NO_FLIP_ON_THIS_SAMPLE
CHUNKPARITY_OK
GUARD_TEST_FAIL C0 accepted a cross-chunk comparison (rc=0); C0 is not a guard
===== (measurement stage never reached) =====
```

Exit 3. **No measurement ran and none was reported.** The §4.21.4 rule did its job: the guard was observed to be unable to fail, so the job refused rather than producing numbers that a guard had already disqualified. This is the second consecutive job in which the pre-stage cost 40 seconds and saved a 30-minute measurement — that is the instrument hygiene of §4.44–4.46 paying for itself.

**What this means for H1/H2: neither is adjudicated.** But the failure mode is informative in a way I did not anticipate when I pre-registered:

- A 1.5× change in chunk (256 → 384) produced `max|dlogit| = 0.000e+00` across all 27 places — **exactly** bit-identical, not merely small. The pre-registered H1 expected that difference to be of order `1e-2`..`1e-1`. It is zero. On this row, chunking is **inert**: it does not perturb the reduction at all.
- That row was a comfortable one: `gold_logit = 16.75` against `second = 12.94`, a ~3.8-logit separation, `prev_ok = 0.969`. Comfortable rows are exactly where a knife-edge perturbation would be invisible.

**So the guard test was under-powered by construction.** It asked C0 to detect a difference on the one kind of row where no difference can exist, was told `0.0`, and therefore cannot distinguish "chunking is inert everywhere" from "chunking is inert on easy rows." The honest verdict is **H0: unanswerable by this instrument as designed** — but *not* for the pre-registered H0 reason (nondeterminism). The cause is that C0's positive control had no signal to find.

The fix is narrow and does not touch the measurement logic: **re-target the C0 crash-detector at a cell that is known to flip** — `N=16 d=24576` or `N=8 d=24576`, the cells where 7816's G2 parity gate actually fired — instead of `N=4 d=8192` row 0. If a 256-vs-384 comparison there still returns `0.0`, then chunk size is *provably not the cause* of 7816's disagreement, and the difference must live in the structural gap between `multirec.score`'s external 256 loop and `camrec.compute_tail`'s internal 512. That is the H2 reading, it is now the leading hypothesis by elimination, and it still outranks every scientific question currently open.

This must **not** be resolved by loosening C0, and 7823's single-path `NO_FLIP_ON_THIS_SAMPLE` row must **not** be quoted as evidence for anything: one easy row, one path, no cross-path comparison performed.

---

## 5. Where this leaves the architecture

### 5.1 What is now established

| claim | status | evidence |
|---|---|---|
| O(1) memory, flat in distance | **holds** | bank `occ = 256/256` at `d = 8k` and `24.5k`, capacity 256, no growth |
| CAM read is causally load-bearing | **certified**, now at two distances | 7815, 18/18 cells, `n_err=0`; `zero` collapses to ≤0.062 vs threshold 0.137 |
| The ablation is non-vacuous | certified | A1 bite per cell, `same_sel@j0=True`, `diverged_deeper=[1]/1` |
| Read-side ablations leave writes intact | certified | `occ = 256/256` in all 18 ablation rows |
| `theta_admit` improves recall | **refuted 6/6** | 7814 full table |
| `cos(y, v_gold)` predicts recall | **refuted** | 7816, `read_ok` 0.281 vs `hit` 1.000 |
| per-channel rank predicts recall | **refuted** | 7812, wrong selector |
| H1/H2 on the chunk mismatch | **open — not adjudicated** | 7823: C0's positive control proved vacuous on an easy row (`max|dlogit| = 0.0`); H2 now leading by elimination |

### 5.2 What the pattern says

Three independent probes now agree that the obvious "quality of retrieval" statistics do not predict `hit`:

- make the read *cleaner* (θ): rank halves, `p_gold` doubles, `hit` falls;
- measure the read against gold (cosine): 0.281 while `hit` is 1.000;
- measure per-head rank: measures a selector the model doesn't have.

The consistent explanation is that the decoder does not consume the retrieved value. It consumes a projection of a *pool* of retrieved values, and the useful signal is relative — gold versus the other 15 entries — not absolute. Under that reading, everything observed follows:

- removing filler (θ) removes the reference frame, so the *absolute* alignment improves and the *relative* one degrades → `hit` falls;
- cosine to gold is meaningless because the projected basis is not `y`-space;
- at N=16 the pool contains 15 valid alternatives, and 16 near-identical keys in a 256-slot bank with `tau = 0.07` × 4 heads cannot be separated → wrongfact, never absent;
- at `d = 24576` with N=16, eviction thins the distractor pool, so the relative signal sharpens → 0.844 > 0.688.

**This is a hypothesis, not a result.** It is stated here because it is the cheapest thing to falsify next and every candidate in §7 tests it.

### 5.3 Honest verdict against the stated goal

The goal was *insane recall at insane distances with O(1) memory*.

- **O(1) memory: achieved** and measured.
- **Insane distance: demonstrated** to 24,576 tokens in a 32,768 context, with the mechanism (the read) proven causally necessary.
- **Insane recall: not achieved.** 0.688 at `N=16, d=8192`; 0.844 at `N=16, d=24576`. Certified load-bearing, but not accurate enough to call solved, and the shortfall is *entirely* selectivity among stored items, not memory.

Report 5's framing — that the open problem was admission/filler — was **wrong**, and this window falsified it directly. The open problem is discrimination.

---

## 6. Instrument contract (changes to how we measure, effective now)

These are not preferences; each is traceable to a failure this window.

1. **n ≥ 64 per cell.** At n=32 the floor is ±0.06 (§2.3), which is larger than most effects adjudicated so far. Any quote of a difference below ~0.06 at n=32 must be re-run.
2. **One declared chunk size, everywhere, justified against training.** `CHUNK=512` is what training uses; the 256 default in the eval path was never justified. Nothing is "just the eval path."
3. **Pin the GRES type** (`--gres=gpu:l40s:1`) and keep the fatal ENV GUARD in every wrapper (§4.4).
4. **Callers assert `gate.n_err == 0`.** `okgate`'s R2 tolerates exactly 50% cell loss, and `gate.err()` marks err'd cases as *recorded*, so R3 coverage can pass while a cell is gone. `okgate.py` is never edited; the assertion is the caller's job. `theta_probe.py` and `rank_probe.py` are both missing it.
5. **No `*_OK` token before the guard has been observed to fail.** Every new guard ships with a `--crash-detector` / `--broken` counterpart that must exit non-zero (§4.21.4). 7817's C0 was tested *before* the measurement ran, which is why this failure cost 2 seconds instead of 30 minutes.
6. **Never quote a summary statistic whose definition was not emitted per row.** D2's 5/6/0 is the cautionary case: a number that could not have existed, carried for two sections.
7. **Probes set `TORCHDYNAMO_DISABLE=1`.** No 25-minute compile tax on diagnostics.
8. **No `==` on float32 buffers.** `math.isclose` / `abs(a-b) < 1e-6`.

---

## 7. Next work, ranked

1. **Re-target and re-run C0, then settle H1 vs H2.** The C0 crash-detector must compare 256 vs 384 on a cell where 7816's G2 parity gate **actually fired** (`N=16 d=24576` or `N=8 d=24576`), not on a comfortable `N=4` row where the forward is provably bit-inert (`max|dlogit| = 0.000e+00`). Only then does a cross-chunk comparison mean anything. H1 (knife-edge fp non-associativity) ⇒ ±0.06 is a floor and the fix is n≥64 plus one chunk. H2 (structural difference between `multirec.score` and `camrec.compute_tail`) ⇒ the ledger needs re-basing, and H2 outranks every open scientific question. Both `CHUNKPARITY_GATE_C0_DETERMINISTIC_OK` **and** a `GUARD_TEST_OK` line are required; a C0 that never failed has certified nothing, as 7823 demonstrated.
2. **Rewrite D2 with a per-row, emitted definition**, then run it. This is the strategic question: is the N=16 wrong population distance- and read-independent? If yes, no memory experiment will ever fix N=16 and the work moves to the decoder/commit path.
3. **Write `cortex_ablate.py` (A2.0).** It is now the *only* surviving branch input, since the whole A3 branch died with 7814. It answers: does `ParallelBlockCortex` carry the 192/192 at 32k, and does Cortex saturate at N=16 (which would explain 0.688 without any memory story)?
4. **Re-base the two numbers §4.45.4 flagged** — 7812's `anyh[4]` gap and the 0.688-vs-0.750 cross-run spread — at n=64 with a single chunk.
5. **The P2 causal test** (still unwritten): zero the read's contribution *only* on rows where the pooled read points away from gold, and check whether those are the rows that fail. This is the first instrument that would test the §5.2 hypothesis without relying on an external proxy.
6. **Repair `theta_probe.py`'s two defects** (`table.get(key)` with an `ERR` print; caller-side `n_err == 0`) and `rank_probe.py`'s missing `results=` argument. Neither changes a verdict; both are traps for the next person.
7. **Note for the ledger:** every submitted job must record its `NODELIST`. Three jobs in a row ran on `gpu-pt1-05` and I could only establish that after the fact by grepping `.out` files; `sacct` is not on `PATH` here.

---

## 8. Ledger state

`cam_roadmap.md` carries §4.44 (7814), §4.44.9 (corrections to §4.39 / §4.41.6 / §4.43), §4.45 (7816), and §4.46 (7817 pre-registration, written before submission). **Still to append:** §4.47 (7815 write-up + D2 failure), §4.48 (7817 root cause and the node audit), §4.49 (7823 result).

Per the standing commitment, these are recorded as falsifications and failed pre-registrations rather than quietly dropped: `theta_admit` (6/6 against), `cos(y, v_gold)` (control failed), D2 (unadjudicable, ordinal impossible), and 7817 (wrapper defect, two independent causes).
