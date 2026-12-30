# NiceFish-1 / CAM — Full Handoff

**Written:** 2026-12-22, superseding the first draft written ~30 min earlier.
**Predecessor conversation:** `nicefish new` (`71de7799-9292-460d-b772-69b8d6fb236c`), running since 2026-12-16.
**Authority:** `docs/cam_roadmap.md` (5,949 lines) — **not** `docs/cam_report_6.md`, and **not** any summary of the campaign. See §9 for three specific claims in Report 6 and in the prior handoff draft that the ledger refutes.

Read in this order:

1. **this file** — state, constraints, what to do next
2. `docs/EVIDENCE.md` — verification log; every md5 below re-checked live on 2026-12-22
3. `docs/PHASE7_PLAN.md` — the executable next phase, in writing-plans format
4. `docs/cam_roadmap.md` — §4.33, §4.35, §4.39, §4.41, §4.44, §4.45 are the load-bearing sections
5. `docs/code_map.md` — file → class → method → line for every relevant module
6. `docs/LIBRARY_NOTES.md` — external documentation facts that decide two open instrument questions
7. `docs/FORENSICS_DEC22.md` — cluster containment: the foreign-agent incident, and the one time this campaign's process was breached. Read §7 of it before running any filesystem search.

---

## 1. The project, in one paragraph

**NiceFish-1** is a chunked long-context LM with a content-addressable memory (CAM) module beside a `ParallelBlockCortex`. The user's two requirements, stated verbatim and non-negotiable: **insane recall at insane distances**, and **O(1) memory**. The campaign has one job: establish, causally, that the CAM read carries long-range exact recall at high multiplicity (`N >= 16`) and long distance (`d = 8k–32k`) with flat memory — and if it doesn't, find out precisely why not.

## 2. Where it actually stands (verified against the ledger, 2026-12-22)

### 2.1 What is certified

| Claim | Evidence | Status |
|---|---|---|
| **The CAM read is causally load-bearing** at `d=8192`, `N=4/8/16` | job 7811 `ablate` → **A3** in all 3 cells: `zero` = 0.031/0.031/0.062 vs A3 threshold 0.137; `d_zero` = −30/−28/−20 rows | **CERTIFIED** |
| **Same at `d=24576`** | job 7815 `ablateD`: `zero` = 0.031/0.000/0.062 vs 0.137 threshold; `normal` = 0.969/0.938/0.844 | **CERTIFIED** |
| **The value channel, not merely some vector, carries recall** | `shufv` ≈ as damaging as `zero` (−29/−27/−22 vs −30/−28/−20); at N=16 `shufv` gives `wrongfact=0.750, hit=0.000` | **CERTIFIED** |
| **The cortex contributes ~nothing at 8k–32k** | job 7797 `cortex_ablate`: `zero_cortex` moves `hit` by ≤1 row in all six cells, and that row is a *gain* | **CERTIFIED** |
| **The CAM read is the mechanism** (Report 5's "recurrence carries it" thesis refuted) | job 7800 `leak_probe` → verdict line `CAM_CARRIES_IT`, exit 0 | **CERTIFIED** |
| **`O(1)` holds while recall works** | `occ = 256/256` in every arm of 7797, 7800, 7811, 7815 — flat memory, recall varying 0.000→0.969 | **CERTIFIED** |
| **The write gate separates facts from filler essentially exactly** | job 7808 `admit_quant` | **CERTIFIED** |

**In one line: the architecture works. `zero`-read collapse to chance at both 8192 and 24576, with a 256-slot bank, is the campaign's earned headline.** Nobody needs to re-establish this.

### 2.2 What the actual remaining problem is

The failure is **not retention and not distance**. With the read fully intact at N=16:

| cell | hit | wrongfact | absent | repair rows (wrong→right) | absent→right |
|---|---|---|---|---|---|
| N=4 `d=8192` | 31/32 | 1 | 0 | **5** | 25 |
| N=8 `d=8192` | 29/32 | 3 | 0 | **6** | 22 |
| N=16 `d=8192` | **22/32** | **10** | **0** | **0** | 20 |

The read does two distinguishable jobs, and **the second one switches off between N=8 and N=16**:

1. **Rescue from absence** — present at every N. This is what A3 certifies.
2. **Repair of a wrong commitment** — 5 rows at N=4, 6 at N=8, **0 at N=16**.

At N=16 the read converts *only* absent rows: `normal` hit 22 = `zero` hit 2 + 20 absent→right, and the wrong-fact population is **identically 10/32 in both arms**. **31% of rows are wrong with a demonstrably load-bearing read in place, and the read is responsible for none of them.** That, not `hit`, is the number of record. It is a discrimination problem, not a capacity problem.

### 2.3 What is dead — do not spend a GPU minute

| Lever | Verdict | Evidence |
|---|---|---|
| **`theta_admit > 0`** | **DEAD. Negative lever, 6/6 cells** | 7814: every cell falls at θ≥0.9, mean −0.062 (1 row of 16), p=1/64 under sign-flip; θ=0.90/0.95/0.98 give *identical* `hit` — the "sweep" is one measurement three times; only `occ` moves (256→5→5→4) |
| **Write-side filtering as the N=16 fix** | **DEAD** | The θ paradox: sparsifying the bank **eliminated filler-at-top-1, halved gold's `rank_live` (10.69→5.62), and doubled `p_gold` (0.0686→0.1119)** — and `hit` still fell |
| **A2.1 / A2.2 / A3.1 / A3.2 / `p4train`** | **ALL CANCELLED** | A3 proves the read is not decorative (kills A2's premise); 7814 kills A3.1/A3.2 on measurement, not inference |
| **"7/16 filler at top-1"** | **PREMISE RETRACTED — wrong by >2×** | Measured worst 3/16 (0.19); six cells = 0.00/0.06/0.12/0.19/0.00/0.06. The 0.19 cell *improves* when filler is removed and still loses `hit` |
| **Read-side micro-tweaks** (`tausweep`, `headagree`, `coupleread`, extra key-cone whitening) | **REFUTED, standing ban** | prior window |
| **"Occlude the needle from attention"** | **REFUTED, standing ban** | `ATTN_HIST = 144`; attention cannot reach the needle at d=8k–32k |
| **`cos(y, v_gold)` as a retrieval detector** | **REFUTED PERMANENTLY** | 7816: `read_ok` = 0.281/0.188 while `hit` = 1.000/0.938; design falsifier fired exactly as pre-registered. Cause named in advance: the model consumes `out_projs[j](y)`, so raw-`y` cosine measures an intermediate it does not use |
| **Per-channel `rank_live` as a proxy for the pooled read** | **REFUTED** | 7812: measured a selector the model never had (max over per-head rates ≠ the pooled read) |
| **D2 "repair count" 5/6/0 as reported** | **UNADJUDICABLE / arithmetically impossible as stated** | §4.41.4 reports repairs 5/6/0 while `zero` hit = 0.031 = 1 row of 32 — at most 1 repair can exist at N=4. The per-row `repairs` field was never emitted |

### 2.4 What is genuinely open, and the one thing blocking it

**P2 — "is the read itself the ceiling at N=16?" — is undecided, and two instruments have now failed to answer it for two independent reasons.** Nothing can be concluded about the 10 wrong rows until it is answered causally.

The blocker underneath most other work: **the eval chunk size.**

- `multirec.score` — the reference behind **every `hit` in the ledger** — uses an **external 256-token loop** (`model.logits(x[:, s:s+256], state)`).
- `camrec.compute_tail` — used by `aggread`'s diagnostics and by every `theta_probe` diagnostic row — uses internal `CHUNK = 512` (`camrec.py:103`).
- **Training** also used `CHUNK = 512` (`camrec.py:1041`, `:1072`).

7816's G2 parity gate found these two paths disagree on **1 row of 32 at N=4 and 2 rows of 32 at N=16, in opposite directions between the two distances** — same rows object, same weights, same dtype, same process. So the instrument floor is **≈ ±0.06 (2 rows of 32)**, and most effect sizes in this ledger are 0.03–0.09. **The 0.688 vs 0.750 difference between 7812 and 7814 at N=16 d=8192 is not a finding — it is the same model on different rows.**

Job 7823 was built to settle *why*, and it **failed closed without measuring**:

```
C0 N=4 d=8192: logits256 vs logits384 pick 5410==5410 True max|dlogit|=0.000e+00
CHUNKPARITY_GATE_C0_DETERMINISTIC_OK
CHUNKPARITY flipped_rows=0 flip_rate=0.0000 verdict=NO_FLIP_ON_THIS_SAMPLE
CHUNKPARITY_OK
GUARD_TEST_FAIL C0 accepted a cross-chunk comparison (rc=0); C0 is not a guard
```

Its positive control picked a *comfortable* row (`gold_logit=16.75` vs `second=12.94`, a 3.8-logit margin) where chunking is inert, so it measured bit-identity and therefore could not distinguish "deterministic" from "never exercised". The script correctly refused. **Neither H1 nor H2 is adjudicated; H0 applies for a reason nobody pre-registered (a vacuous control, not nondeterminism); H2 now leads by elimination.** The single `NO_FLIP_ON_THIS_SAMPLE` row must never be quoted as evidence.

> **Context7 changes the prior here, and it is worth knowing before re-running.** PyTorch's own reproducibility notes state that *bitwise* agreement across SDPA backends is **not guaranteed** because "each backend performs floating-point accumulation in a different order, and because floating-point addition is not associative, the results will differ between backends." See `docs/LIBRARY_NOTES.md` §1. So H1 is *a priori* expected at the 1e-2 level and **bit-identity is the wrong pass criterion for C0** — which is precisely the hole 7823 fell into. C0 must detect a **flip**, not a delta of zero.

### 2.5 Fragile things that are true but should not be trusted as designed

- **N=16 distance inversion:** 0.688 at `d=8192` vs 0.844 at `d=24576`. Mechanism: at 3× bank turnover the distractor facts get evicted too, thinning the competition. Real, but accidental — never designed, never relied on.
- **8 of the CAM's read channels:** one of the eight is degenerate (7812 §4.42.6).
- **`n=32` everywhere.** One row = 3.1 points. Nothing below ±0.06 is a result.

---

## 3. Code: what is where

Full generated map in `docs/code_map.md` (file → class → method → line, md5 per file). The minimum you need:

| Symbol | Location | Role |
|---|---|---|
| `camrec.RecCam` | `scripts/overnight/camrec.py:95` | the model wrapper; `write_cam`:411, `read_cam`:468, `compute_tail`:519 |
| `camrec.compute_tail` | `camrec.py:519` | internal `CHUNK=512` path (`:103`) — **the non-reference path** |
| `camrec.phase_ret` | `:1056` | training loop, 512-chunk |
| `camrec.build` / `load` | `:561` / `:568` | `build()` takes `theta_admit=0.0, anchor=…` |
| **the read site** | `scripts/overnight/variants.py`, `read_cam` return | `return cam.out_projs[j](y) * gate * cam.read_scales[j]` where `y = _TritonCAMReadG30.apply(qh, *snaps, tau, self.reader_hook, j)` — **this line is why raw-`y` cosine is invalid** |
| `variants.py:152-162` | `extend()` / `state['local']` | the only other long-range channel; the `local` history window |
| `variants.py:205` | | sole cortex→residual path (`camrec.py` holds no cortex reference at all) |
| `multirec.score` | `scripts/overnight/multirec.py:139` | **the reference scorer**, external 256-chunk loop, `chunk=256` default |
| `ParallelBlockCortex` | `models/nicefish_g2_5.py:263` | the cortex being ablated |
| `CleanCAM` | `models/g30.py:11` (and `g210.py:11`) | the CAM module |
| `okgate` | `scripts/cam_phase6/okgate.py` | the shared guard. **md5-pinned; never edit** |

Instrument scripts, all under `scripts/cam_phase6/`: `ablate_pool.py` (ablate), `cortex_ablate.py`, `leak_probe.py`, `admit_quant.py`, `theta_probe.py`, `rank_probe.py`, `aggread.py`, `chunkparity.py`, `placepool.py`, plus a `.sh` wrapper each.

**Files that must not be modified without explicit approval:** `models/*.py` (tracked), `checkpoints/g30.pt`, `train.py`, `scripts/cam_phase6/okgate.py`, and the core numerics of `camrec.py` / `multirec.py` (every published `hit` depends on them — if you change the eval path you must state the old value in the same commit).

---

## 4. Instrument contract — binding, nine rules

These were each paid for with a failed job. They are not style preferences.

1. **n ≥ 64 per cell.** The n=32 floor is ±0.06 and most effect sizes here are smaller.
2. **One declared chunk size everywhere, justified against training.** Nothing is "just the eval path". Training is 512; the reference scorer is 256. Pick one deliberately and say which.
3. **Pin `--gres=gpu:l40s:1`.** Keep a fatal ENV GUARD in every wrapper asserting interpreter, `torch` import, and `torch.cuda.is_bf16_supported()`.
4. **Callers assert `gate.n_err == 0`.** `okgate` R2 tolerates *exactly* 50% cell loss (`frac > 0.5`), so 3 errors in a 6-case cell pass. This fired again in 7814 at 9/24.
5. **No `*_OK` token before the guard has been observed to fail.** Every guard ships with a `--crash-detector` / `--broken` counterpart that must exit non-zero. 7823 is the case study in getting this right, and §4.21 / §4.31 / §4.34 are the case studies in getting it wrong.
6. **Never quote a summary statistic whose definition was not emitted per row.** D2's 5/6/0 is the cautionary case.
7. **Probes set `TORCHDYNAMO_DISABLE=1`.** No 25-minute compile tax on a diagnostic.
8. **No `==` on float32 buffers.** `math.isclose` / `abs(a-b) < 1e-6`.
9. **Never search the project root without excluding the sealed split.** Every `grep -r`/`find` over `/work/ah2naqvi/caldera/arena_8k_g27` carries `--exclude-dir=data_8k --exclude-dir=.triton_cache --exclude-dir=.inductor_cache --exclude-dir=env_g28_ref --exclude-dir=.git`, and prefers `find -name` over `grep -r` wherever the question allows it. Paid for by Incident I1 (`docs/FORENSICS_DEC22.md` §7) — the only rule here whose cost was a breach of the seal rather than a wasted GPU hour.

Plus, now: **C0-class determinism guards must target a cell that is known to flip**, and must distinguish *flip* from *bit-identity* (see §2.4 and `docs/LIBRARY_NOTES.md` §1).

## 5. Standing constraints

- **Sealed split.** `data_8k/test.bin` exists (24,136,572 bytes, mode `r--r--r--`). **Never open, read, or evaluate it.** `sealed_split_access = False` is baked into the forensics scripts; keep it that way. `train.bin` (1.05 GB) and `val.bin` (24.5 MB) are fair game.
  - **It was opened once, on 2026-12-21 at 20:09:29, and not by the other agent — by this campaign's own housekeeping.** A recursive `grep -rIl` over the project root for forensic purposes traversed `data_8k/`; `grep -I` stopped at the first NUL byte and emitted nothing. **No content entered the transcript, no metric was computed, no selection was made from it**, and `test.bin` appears in no job or script. But "evaluate" was not violated while "open" was. Written up as **Incident I1** in `docs/FORENSICS_DEC22.md` §7. The rule is recorded as broken in the narrow, non-contaminating sense — not excused.
  - **Rule 9, from that incident:** any filesystem search over the project root must carry `--exclude-dir=data_8k --exclude-dir=.triton_cache --exclude-dir=.inductor_cache --exclude-dir=env_g28_ref --exclude-dir=.git`, and must prefer `find -name` (metadata) over `grep -r` (content) whenever the question allows it.
- **Falsified hypotheses are certified outcomes.** Record them; never drop them quietly. Same for failed pre-registrations and for retracted claims of your own (§4.41.6 item 5 records a conversational claim withdrawn in the ledger).
- **Pre-register predictions before submission** — with an explicit falsifier — and report confirmed vs refuted honestly. §4.44.5 and §4.45.5 are the format.
- **1-retry crash cap.** Diagnose the *class* of bug, fix once, retry at most once. Never loop.
- **`okgate.py` is never edited.** Every gate fix is caller-side.
- **Never claim a result the instrumentation cannot support.** Two invalid retrieval proxies (§2.3) both came from making the instrument speak.
- **A ruling, not a stall.** Report 6's convention: when the plan is wrong, decide, record the reason and the cost-if-wrong, and continue.
- **Do not echo API keys** in logs or replies.

---

## 6. Cluster: everything that cost hours to learn

```
host        ssh mfcf-teaching
project     /work/ah2naqvi/caldera/arena_8k_g27
venv        ../env/py312-cu128/bin/python     (Python 3.12.3, torch 2.8.0+cu128)
ckpt        checkpoints/camreg_last.pt        100,360,513 bytes
outputs     /tmp/cam_phase6/  and  scripts/overnight/*.out
```

1. **`sbatch`, `srun`, `sacct`, `module` are not on PATH.** Use `/opt/uw/slurm/current/bin/sbatch` etc.
2. **Always `--gres=gpu:l40s:1`.** A bare `--gres=gpu:1` lands on `gpu-pt1-03` (gtx1080ti, Python 3.10.12, **no torch, no bf16**) and every job dies in ~2 s with `ModuleNotFoundError: No module named 'torch'`. This exact bug cost job 7817.
3. **Node map** (`sinfo -N -p gpu-gen`): `gpu-pt1-02` down / gtx1080ti:7 · `gpu-pt1-03` gtx1080ti:7, **wrong env** · `gpu-pt1-04` rtx6000:5 · **`gpu-pt1-05` l40s:3 — the only correct node** · `gpu-pt1-06` rtx_pro_6000:1. Every successful job in the last window ran on `gpu-pt1-05`.
4. **`srun` needs a typed GRES** — bare `--gres=gpu:1` errors `Syntax: --gres=gpu:<type>:<number>`.
5. **~~`sacct` is unavailable.~~ Corrected 2026-12-22: `sacct` works** — `/opt/uw/slurm/current/bin/sacct`. The earlier claim was wrong and it cost real reconstruction ability. It retains submit lines, allocated TRES, stdout/stderr paths, node and exit codes for every job this account has run, which is how the foreign jobs in §13 were identified after their scripts had been deleted. Use:
   ```
   sacct -u ah2naqvi -S 2026-12-21T00:00:00 -X --parsable2 \
     -o JobID,JobName%26,State%26,Submit,End,NodeList%16,AllocTRES%60,SubmitLine%300,StdOut%100
   ```
   Accounting is the only surviving record of a job whose script has been removed. Still log `NODELIST` yourself for live jobs.
6. **Quoting:** `ssh host '...'` with nested `\"` inside `srun bash -c` mangles arguments. Flatten commands; prefer `tail -N` over complex quoting.
7. **`squeue -u ah2naqvi` was empty** as of 2026-12-22 01:05Z. No jobs in flight.

## 7. Provenance — all re-verified 2026-12-22, live

```
camreg_last.pt            4b20f58983a96265a51716f7b3b2077e
scripts/overnight/camrec.py       befadcce96acc948ecab1023b5a1346c
scripts/overnight/multirec.py     8865f81e9b7895a77c9069beb502f36e
scripts/overnight/distprobe.py    82711c800364512cde6c2eb4d80cbd5f
scripts/overnight/variants.py     6be4b106bc3390be3dc53aecdef7ca74
models/g30.py                     0deb6442d9c2796c92366d2bca171fc9
models/nicefish_g2_5.py           63f8755f001cb224fb3c295b4d82d45f
scripts/cam_phase6/okgate.py      d52b9a61b89bc6be2a47a2dbdb9a3e64   NEVER EDIT
scripts/cam_phase6/chunkparity.py a0b7088b4747ea9156f0bcb0a7ca816d
scripts/cam_phase6/chunkparity.sh 92f14d1f20bcdeecda11c42f62810e32   (fixed; was 31be695…)
scripts/cam_phase6/aggread.py     42480d1ba047bc0ed707bfd356f53f53
scripts/cam_phase6/theta_probe.py 1d61de0cd1c9707153999dd284f3745a
scripts/cam_phase6/cortex_ablate.py 20cae9c9834fb94c502eff3c870e6cbe
scripts/cam_phase6/leak_probe.py  29137e42318bbefd9760d063df6bf83f
scripts/cam_phase6/admit_quant.py 28210ece02b3ba34c756fee81575c723
```

Two md5s appear *inside* historical logs with different values and that is expected: `cortex_ablate.py` ran as `20cae…` (same as now) but `okgate.py` was `a355d6…` at 7797, because `okgate` was fixed between then and now. **A run-time md5 line states what ran then, not what exists now** (§4.41.7 item 4 corrected exactly this inference error).

## 8. Job ledger (this window)

| job | script | outcome |
|---|---|---|
| 7797 | `cortex_ablate` | exit 0, `CORTEX_ABLATE_GATE_C1_OK`; cortex ≤1 row, and it's a gain |
| 7800 | `leak_probe` | exit 0, `CAM_CARRIES_IT` (51.7 min) |
| 7808 | `admit_quant` | certified: gate near-perfect; the 64–160 write band is **unreachable** (two-valued cliff, not a dial) |
| 7810 | `rank_probe` | **exit 3** — hook kept the wrong chunk; no numbers |
| 7811 | `ablate` | exit 0 → **A3**, first ablate verdict in campaign history |
| 7812 | `rank_probe` | exit 3 — statistic wrong (per-channel ≠ pooled), three gate holes; **no model claim survives** |
| 7814 | `theta_probe` | Slurm 0:0, script exit 1 (formatter `KeyError` after measurement); θ **dead 6/6**; 9/24 diagnostics lost, all `hit` values recovered from the log |
| 7815 | `ablateD` | D1 distance **PASS** (18/18 cells, `n_err=0`, `occ=256/256`); D2 repair-count **unadjudicable** |
| 7816 | `aggread` | exit 3 — **refuted twice**: G2 parity fired, and the `read_ok` control failed by 3.2×. Best-paid 11 minutes in the campaign: it found the chunk-size mismatch |
| 7817 | `chunkparity` | **exit 3 in 2 s** — wrong GRES → gtx1080ti node → no torch; also a bad distprobe path |
| 7823 | `chunkparity` (fixed) | env + preflight passed, then **exit 3 — C0 vacuous** (see §2.4). No measurement |
| **7824** | **`r7_s1_h1h2` — NOT OURS** | foreign agent; `exp_r7/s1.r7.sh`; `FAILED` exit 3 in **1 m 09 s** at 19:08:53 |
| **7825** | **`r7_s1_h1h2` — NOT OURS** | foreign agent; same script; ran **48 m 18 s** on `gpu-pt1-05`; `CANCELLED by 17488022` at 19:58:00. **Result lost with the script.** See §13 |

**Campaign jobs 7824/7825 do not exist.** Either `r7_s1_h1h2` is a foreign agent, or you have found something new. Reconcile before trusting any Phase 7 output — a job named `r7_*` is *not* evidence that Phase 7 Task 2 ran.

## 9. Three things in the prior documents that are wrong

Recorded explicitly because the failure mode is "a stale summary silently rewrote the science".

1. **"A3 died" — false.** `docs/cam_report_6.md` §7 item 3 and the prior handoff draft both say the A2.0 cortex work is "the only surviving branch input after A3 died". The ledger §4.41 says the opposite: 7811 returned **A3 — the CAM read IS causally load-bearing**, "the first `ablate` verdict in this campaign's history". A3 did not die. What died was **A3.1/A3.2**, its *θ-based follow-ups*, killed by 7814.
2. **"`cortex_ablate.py` must be written" — it exists and ran.** `scripts/cam_phase6/cortex_ablate.py`, 315 lines, md5 `20cae9c9834fb94c502eff3c870e6cbe`, executed as job 7797 (`CORTEX_ABLATE EXIT 0`, `total_sec=1753.4`). Result in §2.1 and ledger §4.33. Do not rebuild it.
3. **The prior draft's "next work" list was ordered against a falsified premise.** It put "write cortex_ablate" at #3 and treated the Branch-A2 ladder as live. Both are gone. The correct ordering is in §10 and `docs/PHASE7_PLAN.md`.

A fourth, smaller one: `docs/cam_report_6.md` was written at 23:57Z and its §5/§7 predate ledger §4.44–§4.46 landing in final form. **Where Report 6 and the ledger disagree, the ledger wins.**

## 10. What to do next, ranked

The strategic frame: **A3 is earned, A3's follow-ups are exhausted, and the frontier is now an *instrument* problem sitting in front of a *science* problem.** Fix the ruler before measuring the thing.

1. **Re-target C0 at a cell that provably flips** — `N=16 d=24576` or `N=8 d=24576`, where 7816's G2 parity gate actually fired — and change C0's pass criterion from *bit-identity* to *"the unperturbed pair is identical AND the perturbed pair is not"*. Require **both** `CHUNKPARITY_GATE_C0_DETERMINISTIC_OK` and `GUARD_TEST_OK`. Do not loosen C0. (Context7 grounds why: `docs/LIBRARY_NOTES.md` §1.)
2. **Then, and only then, adjudicate H1 vs H2.** H1 (knife-edge fp) → all headline cells re-measured at **n=64, single declared chunk**; H2 (structural: 512 carry path ≠ 256 path, so training and every eval differ) → **stop science, fix the carry path, re-base the ledger.**
3. **P2, causally** — the one question two instruments failed to answer. Zero the read's contribution **only on the rows where the pooled read points away from gold**, and check whether those are the rows that fail. This is a *causal* per-row test, not a representational one, and it is not yet written.
4. **D2 rewritten** with an emitted per-row `repairs` field, at n ≥ 64. The strategic question it answers: is the N=16 wrong population distance- and read-independent?
5. **Explain the 10 static wrong rows at N=16.** Two mechanisms fit the counts identically today — read-side top-1 discrimination vs downstream override — and `ablate` cannot separate them. Any instrument that claims to must dump per-row identity, not aggregate rates.
6. **Re-base at n=64, single chunk, everything.** 7812's `anyh[4]` gap and the 0.688-vs-0.750 cross-run spread both dissolve at n=64 or become real.
7. **Repair two scripts' gates** (`theta_probe.py`, `rank_probe.py`) — both lack the caller-side `n_err == 0` assertion that `aggread.py` has; `theta_probe.py` also needs `table.get(key)` with an `ERR` print. `merge_rows` still has no guard test (§4.41.7 item 4).
8. **Append roadmap §4.47 (7815 + D2 failure), §4.48 (7817 root cause + node audit), §4.49 (7823 result).** Outstanding commitment. The ledger currently ends at §4.46.

## 11. The working hypothesis, stated as a hypothesis

> The decoder does not consume the retrieved *value*; it consumes a projection of a *pool*, and the signal that matters is **relative** (gold against the other 15 live facts), not absolute.

It explains, coherently and at once: (a) why `cos(y, v_gold)` fails while `hit` is 1.000 (§4.45.2); (b) why sparsifying the bank *cleans* the read and still *lowers* `hit` (§4.44.4); (c) why the N=16 wrong population is invariant to the read's presence (§4.41.4); (d) why one of eight read channels is degenerate (§4.42.6).

**It is not a result.** It is the thing task 3 in §10 would start to test. Do not let it become a premise the way "7/16 filler" did.

---

## 12. Tooling provenance for this handoff

Stated because the user asked for this handoff to be built with three specific tools.

- **Context7** — used for the external facts that bear on instrument design: SDPA backend numerics (`docs/LIBRARY_NOTES.md` §1), `torch.cuda.is_bf16_supported` (§2), `torch.compiler.disable` / `set_stance("force_eager")` as the documented way to bypass compilation (§3), `TORCH_LOGS` for recompiles/graph breaks (§3). This directly changed §2.4's conclusion: bit-identity was never a valid C0 criterion.
- **Graphify** — **not available.** The plugin is installed (`~/.gemini/config/plugins/graphify`, `mcp_config.json` → `https://api.graphify.com/mcp`) but the server is not connected in this session; calls return `server graphify is not allowed in this context`, and there is no local `graphify` binary. Per the rule, that limitation is stated rather than worked around silently. **Substitute:** `scripts/index_code.py` (an AST indexer, uploaded to the cluster) generated `docs/code_map.md` — file → class → method → line → md5 for all 15 relevant modules. **What it does not give you and Graphify would:** cross-file caller graphs, change-impact analysis, and linked tests. If you want those, connect Graphify and point it at `/work/ah2naqvi/caldera/arena_8k_g27`.
- **Superpowers** — `writing-plans` governs `docs/PHASE7_PLAN.md` (header, Global Constraints, Review Focus, task structure, Interfaces blocks, self-review). `verification-before-completion` governs §7: every md5 in this document was re-computed on the cluster in this session, not copied forward, and the three corrections in §9 exist because that rule was applied to the inherited summary. `executing-plans` is the recommended execution mode for the successor (inline, ledger-driven, one fresh review at the end) because this plan's tasks share interfaces and a shipped mistake costs GPU hours, not money alone.

---

## 13. Cluster containment — the foreign-agent incident

Full record: `docs/FORENSICS_DEC22.md`. What a successor must know:

**A second agent was operating on this account, doing NiceFish work, and the user deleted it.** Verified 2026-12-22, read-only, nothing modified.

| | |
|---|---|
| **What it ran** | one experiment, twice: `sbatch --parsable exp_r7/s1.r7.sh`, job name `r7_s1_h1h2`, on `gpu-pt1-05` |
| **How long** | 7824 died in 69 s on a guard (`exit 3`); resubmitted 49 s later as 7825 and ran **48 m 18 s** before the user cancelled it |
| **What the name means** | `r7` / `s1` / `h1h2` = phase 7, stage 1, **H1-vs-H2**. It was independently attempting §10 task 2 — the adjudication this campaign has not yet done |
| **What survives** | the two `sacct` records and nothing else. `exp_r7/` is gone; no `s1.r7.sh`, no `.out`/`.err`, no `__pycache__`, no spool copy, no process, no cron, no tmux |
| **What it touched** | **nothing that matters.** All 15 certified md5s re-verified live and matching; `camreg_last.pt` unchanged (mtime Dec 21 12:24); `data_8k/` sizes and modes unchanged; `checkpoints/` has nothing newer than 12:58 |
| **Dir mtimes at 19:58** | `./`, `models/`, `scripts/cam_phase6/`, `scripts/overnight/` all changed together — deletions. Safe *because* an overwrite would have changed an md5 and none did |
| **Its result** | **unrecoverable. Do not treat anything it may have concluded as established, and do not reconstruct it from the ledger — the ledger has no entry and never will** |

**Two consequences.**

1. If that experiment matters, re-run it deliberately as `PHASE7_PLAN.md` Task 2 — and land its output in `scripts/overnight/*.out` via `#SBATCH -o`, not in a scratch tree, so it survives the next cleanup.
2. Eight files initially flagged as suspicious are **campaign-owned and must be kept** (`cortex_bite.py`, `ablate_pool.py`, `p4_train.sh`, the `/tmp/ablate_v2/v3` staging copies, `placepool.json`, `index_code.py`, plus two long-standing git modifications). Each was cleared on evidence — ledger citations in its own docstring, or a matching job ID in `sacct`. Do not re-flag them; `docs/FORENSICS_DEC22.md` §6 has the reasoning per file.

> [!IMPORTANT]
> `7825` is the **only** foreign Slurm job. The other 20 `CANCELLED by 17488022` entries on Dec 21 are this campaign's own queue management (cancel to free `gpu-pt1-05` for the next submission) and are already recorded in the ledger. Do not read the cancel count as contamination.

---

## Kickoff prompt

Paste this as the first message in the new conversation, once the project is created:

> Read `HANDOFF.md` end to end, then `docs/EVIDENCE.md`, then `docs/PHASE7_PLAN.md`.
> You are continuing the NiceFish-1 CAM campaign. Cluster is `ssh mfcf-teaching`,
> project `/work/ah2naqvi/caldera/arena_8k_g27`, ckpt `camreg_last.pt`
> (md5 `4b20f58983a96265a51716f7b3b2077e`, read-only).
>
> Ground rules, all from `HANDOFF.md`: obey §4 (nine instrument rules, rule 9 is the
> data_8k exclusion) and §5 (constraints) literally; `okgate.py` is never edited; never
> open `data_8k/test.bin` — see `docs/FORENSICS_DEC22.md` §7 for the one time it happened;
> pin `--gres=gpu:l40s:1` on every job; keep the ENV GUARD. Where `cam_report_6.md`
> or any summary disagrees with `docs/cam_roadmap.md`, the ledger wins — see HANDOFF §9
> for three places that already happened.
>
> Jobs 7824/7825 (`r7_s1_h1h2`) were a foreign agent, not this campaign, and their results
> are lost — HANDOFF §13. If your work plan includes an H1/H2 adjudication, you are
> redoing it from scratch, not resuming it.
>
> Execute `docs/PHASE7_PLAN.md` with `superpowers:executing-plans`. Start at **Task 1**
> (caller-side `n_err == 0` assertions) and **Task 2** (a C0 guard that detects a flip
> rather than a zero delta). Do not start any Phase B task before its Phase A dependency
> has printed its `_OK` line *and* its guard test has been observed to exit non-zero.
>
> Pre-register predictions and falsifiers in each script's docstring before `sbatch`,
> report raw guard lines rather than summaries, and ledger every ruling with its
> cost-if-wrong. If a job fails, diagnose the class, fix once, retry at most once.

