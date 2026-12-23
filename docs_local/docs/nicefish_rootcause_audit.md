# NiceFish-1 — Root Cause Found and Verified: stale Triton cubin, not the evaluator

**Date:** 2026-12-20 · **Repo:** `/work/ah2naqvi/caldera/arena_8k_g27` · **Checkpoint:** frozen `checkpoints/g30.pt`
**Question:** why does the deployed reader give Val-Dev NLL `3.19121` while the "instrumented"/variant reader gives `3.22682` on identical weights (Δ = `+0.03561`)?

> [!IMPORTANT]
> The cause is **not** the evaluator, **not** batching, **not** sorting, and **not** the `1/τ` rounding. It is a **stale Triton cubin**: the on-disk kernel cache is keyed on the jit function's *source text*, and a module-level `COS_SINK = tl.constexpr(v)` is not part of that text. The reader executed a `4.5e-01` artifact built on 2026-12-18 while the source has said `0.30` since 2026-12-18 07:14Z.

---

## 1. The defect

`models/triton_cam_read_g30.py` declares the sink at module scope:

```python
INV_TAU  = tl.constexpr(1.0 / 0.07)
COS_SINK = tl.constexpr(0.30)
```

The kernel body only *references* `COS_SINK` (`peak = tl.maximum(..., COS_SINK)`, `w_sink = tl.exp((COS_SINK - peak) * INV_TAU)`). Triton 3.4.0 builds the compile key from the jit function's source text plus signature/constexpr *arguments* — a module global is neither. The docs confirm the cache directory **is** that key:

```python
self.cache_dir = knobs.cache.dir
self.cache_dir = os.path.join(self.cache_dir, self.key)   # runtime/cache.py
```

So changing `COS_SINK` from `0.45` to `0.30` changed nothing about the key, and the artifact compiled under `0.45` was silently reused by every later process.

Triton *does* try to protect against this in-process:

```
RuntimeError: Global variable COS_SINK has changed since we compiled this kernel,
              from constexpr[0.3] to constexpr[0.45]
```

but that check compares against state recorded by **this** process's compile. A fresh process starts with no record, takes the disk hit, and never runs the check. That is exactly the cross-process path `evaluate.py` uses.

---

## 2. Proof, in four independent pieces

### 2.1 The cache key is blind to the constant (no shared cache involved)

Two *independent fresh* cache directories, same code path, same arguments, only the module global forced differently:

| run | forced `COS_SINK` | cache dir created | constant in its TTGIR | output digest | output sum |
|---|---|---:|---|---:|---:|
| `one30` | 0.30 | **`K6VZPB…DAG2LQ`** | `3.000000e-01` | `dc0a78a34cb5ca3e` | `+161021.0625` |
| `one45` | 0.45 | **`K6VZPB…DAG2LQ`** | `4.500000e-01` | `b8179477acae01c6` | `−81051.34375` |

Same directory name from two different constants — and the outputs do not merely differ in the last digits, they differ in **sign**. Both runs created exactly the same 10 kernel directories. This is the whole defect, demonstrated without touching the shared cache.

`logs/bindchk-7655.out`

### 2.2 That directory name is the one that was stale in the shared cache

`.triton_cache` held 5 artifacts of `_cam_read_g30_fwd_kernel`:

| dir | mtime | constant |
|---|---|---|
| `YH3FOT…EFU2Q` | 2026-12-18 02:01:24 | **`4.5e-01`** |
| `K6VZPB…DAG2LQ` | 2026-12-18 02:05:50 | **`4.5e-01`** |
| `POBHSJ…MUX5Q` | 2026-12-20 17:46:20 | `3.0e-01` |
| `56J7EY…UA3A` | 2026-12-20 18:33:21 | `3.0e-01` |
| `LSF5OE…HVKQ` | 2026-12-20 18:36:22 | `3.0e-01` |

`K6VZPB…` — the exact directory a fresh 0.30 compile produces — was occupied by a `4.5e-01` build from **02:05:50 on 2026-12-18**, two minutes before smoke job 7415 finished and ~5 h before the source was edited to `0.30`.

### 2.3 The deployed path executes 0.45 while the source says 0.30

Reading the constant straight out of the **live compiled kernel** (`asm['ttgir']`, and the fp32 immediate in `asm['ptx']`), no filesystem guessing:

| | executed artifact | PTX immediate | output digest |
|---|---|---|---:|
| deployed, shared cache, **before** repair | **0.45** | `3EE66666` (= fp32 0.45) | `b8179477…` |
| forced-0.45 fresh compile (2.1) | 0.45 | `3EE66666` | `b8179477…` |
| forced-0.30 fresh compile (2.1) | 0.30 | `3E99999A` (= fp32 0.30) | `dc0a78a3…` |

The deployed output is **bit-identical to the 0.45 build** and not to the 0.30 build.

### 2.4 The arithmetic reconciles the gap

Same protocol, same 4 documents, only the sink differs:

| sink | 4-doc Val-Dev NLL |
|---|---:|
| 0.30 | `3.341593` |
| 0.45 | `3.308670` |
| Δ (0.30 − 0.45) | **`+0.0329`** |

The 64-doc gap the audit was opened for is `3.22682 − 3.19121 = +0.03561`. Same sign, same magnitude. A ~0.035 gap needed a mechanism that shifts outputs by O(1) — the sink constant does exactly that, because `tl.exp` is `__expf`-style fast math on an argument that moves by `(0.45−0.30)×14.2857 ≈ 2.14`.

### 2.5 The canonical number, re-measured on the repaired cache

Full 64-document Val-Dev, canonical `doc_bin_losses` B=1, `1,068,801` scored targets, same frozen `checkpoints/g30.pt`:

| configuration | overall | 4k–8k | 16k–32k |
|---|---:|---:|---:|
| deployed reader, **before** purge (executed 0.45) | `3.19121` | 3.25541 | 3.09707 |
| instrumented / variant reader (always 0.30) | `3.22682` | 3.29356 | 3.13205 |
| deployed reader, **after** purge (executed 0.30) | **`3.227160`** | `3.29383` | `3.13268` |

Agreement between the last two rows is `5e-4` overall and `3e-4` in both long bins. The two paths were never in disagreement; one of them was reading a different program.

> [!IMPORTANT]
> **`3.19121` is retired.** The correct canonical Val-Dev NLL for frozen `g30` is **`3.22716`**. Every downstream comparison calibrated against `3.1913` — including the `promote()` threshold `nll <= 3.206` in `loop.py` — is calibrated against a measurement that was never valid at sink 0.30.

`logs/fixjob-7657.out` STAGE 5.

---

## 3. Why the numbers looked contradictory

`scripts/overnight/loop.py` imports `from variants import build`, and `variants.py` imports `from variant_reader import _TritonCAMReadG30`. **Training never used `models/triton_cam_read_g30.py`.** `variant_reader.py` is a different file with a different body, hence a different (correct) cache key, hence it always compiled fresh at `0.30`.

That is the entire asymmetry:

- **training / the overnight ladder / `metrics.py` / `recall.py`** → `variant_reader` → key ≠ stale key → `0.30` → correct.
- **`evaluate.py`** → `models/g30.py` → `triton_cam_read_g30` → key = `K6VZPB…` → stale `0.45` → 3.19121.

The model was never trained against `0.45`. The *evaluator* was.

> [!WARNING]
> Not an evaluator protocol bug — a build-reproducibility bug that happened to be visible only through the evaluator.

---

## 4. Blast radius (repo-wide audit)

`scripts/diag_dec20/audit_cache.py` walks every module-level `tl.constexpr` and every `@triton.jit` body:

- **16 of 16** jit kernels that reference a module-level constexpr global have it **hidden from the cache key** — `_cam_read_g30_fwd_kernel`, `_cam_read_g30_bwd_kernel`, `_cam_read_fwd_kernel`, `_cam_read_bwd_kernel`, plus the probe copies.
- Cache scan: 17,219 `.ttgir` artifacts across 1,542 kernels.
- **Only the CAM reader** has cached artifacts whose *hand-written* constant disagrees between artifacts: 2 at `4.5e-01`, 3 at `3.0e-01`.
- `_cam_write_g30_fwd_kernel` (12 artifacts) and `_cam_write_fwd_kernel` (21) each show a single constant set — the writer takes its constants as kernel **arguments** (`TAU`, thresholds), which *are* in the key. It is not affected.
- Remaining `unexp=` hits in the audit output are inductor-generated (`-1e30` sign, `1.5625e-02` = 1/64, `-5.0e-01`), i.e. false positives of a literal-matching heuristic, not staleness.

So the hazard is systemic in principle but has a **measured single-site instance** in this repo: the reader's `COS_SINK`.

> [!NOTE]
> The audit prints `INV_TAU=None` in several rows. That is a limitation of the audit's static evaluator (`ast.literal_eval` cannot reduce the BinOp `1.0 / 0.07`), not a missing binding — the kernel does reference `INV_TAU`, so it is equally invisible to the cache key. It happens not to have drifted, which is why it produced no stale artifact.

---

## 5. Repair and verification

**Repair:** remove the two stale artifacts. No source change, nothing tracked touched.

```
rm -rf .triton_cache/K6VZPBEZ43WMCTZQS2C3K4FFENJSDKDDYIY55SKZXVBB6LDAG2LQ
rm -rf .triton_cache/YH3FOTHXHUEILA6Z2S43DXMVOAN6LXSSS3XCUC4PGPZOMTZEFU2Q
```

**Verification** — same deployed path, same shared cache, same source:

| | executed artifact | PTX immediate | output digest |
|---|---|---|---:|
| before purge | `0.45` | `3EE66666` | `b8179477…` |
| after purge | **`0.30`** | **`3E99999A`** | **`dc0a78a3…`** |

All four on-disk reader artifacts now read `3.000000e-01`. `logs/fixjob-7657.out` STAGE 2→3.

**Regression guard:** `scripts/diag_dec20/reader_guard.py` compiles one forward and asserts the constant in the live TTGIR equals the source value, exiting non-zero otherwise. Run it before trusting any NLL number and after touching a kernel's module-level constants.

**Durable fix still needs a decision** (it requires editing frozen `models/`): turn `COS_SINK` / `INV_TAU` into kernel `tl.constexpr` **parameters** so they enter the key. Until then the operational guards are the purge + `reader_guard.py`, or `TRITON_ALWAYS_COMPILE=1` for evaluation jobs.

---

## 6. What this invalidates, and what it does not

| Number | Source | Status |
|---|---|---|
| `3.19121` (canonical "original reader" g30) | `evaluate.py` → deployed reader | **invalid** — measured under sink 0.45; the true value is **`3.227160`** |
| `3.19116` (original, B=16 / sorted) | same path | **invalid** — same artifact |
| `3.22682` / `3.22681` (instrumented, B=1/B=16) | `variant_reader` | **valid and now confirmed** — agrees with the repaired deployed path to `5e-4` |
| `promote()` gate `nll <= 3.206` | `scripts/overnight/loop.py` | **suspect** — inherited from the 0.45-era measurement; at sink 0.30 frozen g30 already sits at `3.2272`, so the bar is `0.021` away, not `0.015` |
| Gate-100M rescore `3.20693` (gate on) / `3.20146` (gate off) | `rescore_gate.py` via variant | **valid**, but must be compared only against `3.22682`, never against `3.19121` |
| Overnight `3.18256` at 100M | `metrics.py` on the in-memory variant | **not affected by the stale cubin** — but it uses a *different protocol* (fp32, no autocast, sorted B=16) and is not comparable to `evaluate.py` numbers |
| Recall suite (3/32 @1k, 2/32 @8k), `BEST_PMAX=0.16` | `recall.py` on the in-memory variant | **not affected** by the stale cubin |

The B=1/B=16 and sorted/unsorted columns of the Part-1 matrix remain valid *comparisons* — batching and sorting are exonerated to ~`5e-5` — but their absolute level is a 0.45 level, and the "original vs instrumented" contrast is now fully explained by the sink, so the matrix is no longer measuring the evaluator at all.

### One substantive side-result

Sink `0.45` scores **better** than `0.30` (`3.308670` vs `3.341593` on the same 4 docs). A larger `COS_SINK` *increases* the null-slot weight (`w_sink = exp((COS_SINK − peak)·τ⁻¹)`), so the model prefers to dump more attention mass into the sink. That is a meaningful diagnostic for the recall problem: the network is being rewarded for reading *less* from the CAM, which is consistent with "stored values decode linearly but end-to-end associative recall sits at chance." Worth a deliberate ablation rather than an accident.

---

## 7. Second defect, independent and larger: the MQAR gate is unsolvable by construction

While rebuilding Part 3, the full-attention positive control came in at **`0.3906 %`** with loss pinned at `5.545` — that is exactly `1/256` and exactly `ln(256)`, i.e. a model that has learned *nothing*, not an undertrained one. That pointed at the task, not the model.

`scripts/mqar_gate.py::make_batch` builds its write-zone units as

```python
keys = torch.randperm(V_K, generator=gen)[:K_PAIRS]   # ids in [0, 256)
vals = torch.randperm(V_V, generator=gen)[:K_PAIRS]   # ids in [0, 256)  <-- not offset
pair_units = torch.stack([keys, vals], 1)             # writes vals as KEY-pool ids
```

but the target is a **value**-pool id, scored against `logits[..., VAL_BASE:VAL_BASE + V_V]`, i.e. token ids in `[256, 512)`. Measured on the real generator:

```
VOCAB 1024  V_K 256  V_V 256  VAL_BASE 256
write-zone token after key equals TARGET raw id      : 8 / 8
write-zone token after key equals VAL_BASE+target    : 0 / 8
value-pool tokens present in the input sequence      : 0 / 8
VERDICT: target token id never appears in input -> TRUE
```

**The token the model is asked to emit never occurs anywhere in its input sequence.** The task cannot be learned by any architecture, which is precisely what `0.3906 %` and `5.545` show. It is not a CAM weakness; it is a broken task.

> [!CAUTION]
> Every number produced by `scripts/mqar_gate.py` — including the "neutral recall near chance" figures and any MQAR-based promotion criterion — is measuring an **impossible** task. "CAM cannot do associative recall" was never tested by that harness.

Fixed harness: `scripts/diag_dec20/mqar2.py` writes `VAL_BASE + vals` and **asserts on every batch** that each target's value token appears in the write zone. Pools are tightened to keys `[0,64)`, values `[64,128)`, noise `[128,384)` (guess = 1/64) so the arm fits a short synthetic budget, with the `d ≥ 768` layout unchanged.

---

## 8. Reproduce

```bash
R=/work/ah2naqvi/caldera/arena_8k_g27; cd $R
# 1. is the executed constant the source constant?
TRITON_CACHE_DIR=$R/.triton_cache ../env/py312-cu128/bin/python \
  scripts/diag_dec20/reader_guard.py
# 2. the blindness proof (fresh caches, both constants)
bash scripts/diag_dec20/bindcheck.sh
# 3. inventory + purge + re-verify
bash scripts/diag_dec20/fixjob.sh
# 4. repo-wide blast radius
../env/py312-cu128/bin/python scripts/diag_dec20/audit_cache.py
```

---

## 9. Part 3 log — what actually landed

Run `7668` (`gpu-pt1-05`, L40S, 44.42 GiB), chain `scripts/diag_dec20/p3fit_part2.sh`.

### 9.1 Gate arm (full attention) — the harness is expressible

| field | value |
|---|---|
| `fit_acc` on the fixed 32 MQAR sequences | **100.00 %** from step 100 onward |
| `loss_last` (last 50 steps) | `1.12e-4` |
| `ho_acc` / `ho_n` / chance | `1.46 %` / 1024 / `1.5625 %` |
| peak VRAM | 11.54 GiB |
| wall | 128.8 s |

`ho_acc ≈ chance` is **not** a failure and not a generalisation datum: the arm was trained on 32 fixed sequences only, so held-out accuracy there is meaningless by construction. What the number establishes is narrow and sufficient — **the corrected `mqar2.py` task is representable and optimisable**: a full-attention model drives a memorisable 32-sequence batch to 100 % / `1e-4` in 100 steps. The task, unlike `mqar_gate.py` (§7), is solvable.

### 9.2 CAM arms — every one died before step 1 (`OutOfMemoryError`)

```
control0 : OOM — 43.65 GiB allocated by PyTorch, 72.19 MiB free
arm1     : OOM — 43.70 GiB allocated by PyTorch, 48.19 MiB free
arm1conv : OOM — 43.74 GiB allocated by PyTorch, 10.19 MiB free
```

All three at `bs = 32`, `L = 2048`. The arithmetic is exact, not probabilistic:

| quantity | source | value |
|---|---|---|
| slots `M` | `models/g30.py:52` (`n_slots=256`) | 256 |
| `K_hist = (B, L, M, 128)` fp32 + `V_hist = (B, L, M, 256)` fp32 | `models/triton_cam_write_g30.py:295-296` | `M·384·4` = **384 KiB/token** |
| `K_snaps`/`V_snaps` at `N_BLKS = L/4` | `models/triton_cam_write_g30.py:287-288` | **+96 KiB/token** |
| total, `B=32 · L=2048` = 65 536 tokens | — | **≈ 30.7 GiB** of write-path buffers |
| autograd + reader + optimizer on top | — | ⇒ 43.7 GiB |

> [!IMPORTANT]
> This is a **batch-size ceiling of the write path**, not evidence about CAM trainability. The same `K_hist`/`V_hist` allocations exist in *both* writers (`models/triton_cam_write_g30.py` and `scripts/cam_write_arm1.py`), i.e. the per-token slot-state trajectory is materialised for the whole chunk because that is what makes BPTT through the write possible. Constant memory holds for the **carried state** (`K,V,used,prio` = `O(M)`); it does not hold for a chunk-parallel training or read step, which buffers the trajectory at `M·384·4` bytes/token.

Consequence: the STAGE-1b "CAM fits or not" datum **never landed**. It was not a negative result and must not be read as one.

Side finding while fixing the harness: `control0` as built by `part3_fixed.build()` replaces `read_cam` with `torch.zeros_like` — it is a *zeroed-read negative control* and **cannot** fit anything. Placing it in the fit test would only have produced a guaranteed chance number misread as a CAM failure. It is excluded from the corrected run.

### 9.3 Corrected harnesses (submitted)

| job | what | why |
|---|---|---|
| `7671` `p3mem` | `mem_probe.py` — peak VRAM vs micro-batch `1,2,4,8,16` for `arm1`, vs the analytic law | turns §9.2 from arithmetic into a measured law; finds the real batch ceiling |
| `7670` `p3fp3` | STAGE A = same probe at `≤32`; STAGE B = `fit_test2.py` (`arm1`, `arm1conv`, **same fixed 32 sequences, same effective batch**, split `4×8` with `1/n` loss averaging); STAGE C = `control2` at 12 000 steps | the expressibility datum that never landed, delivered without changing the question |

`fit_test2.py` additionally reports `||∂L/∂k_proj.weight||`, `||∂L/∂v_proj.weight||`, `||∂L/∂read_scales||` from the final step: nonzero on the writer means credit assignment reaches the write kernel even if the arm fails to fit, which separates "no gradient" from "gradient but wrong decanting".

`7669` (`p3long`) was cancelled and folded into `7670` STAGE C so the decisive CAM datum could not queue behind a 45-minute control run.

### 9.4 Part 2 "hang" — not a deadlock

The faulthandler dump from the instrumented smoke points at `torch.compile`:

```
torch/_dynamo/eval_frame.py:736 in compile_wrapper
models/g30.py:77 in cortex_blocks          <- torch.compile(c._scan_impl)
scripts/overnight/variants.py:163 in turbo
```

`models/g30.py:76` compiles the SpatialCortex scan lazily on first forward. 16 consecutive faulthandler dumps over 16 minutes show two distinct blocks:

| dumps | top frame | what it is |
|---|---|---|
| 1–~10 | `torch/_dynamo/convert_frame.py` → `_inductor/compile_fx.py` | forward graph compile |
| ~11–16 | `torch/_tensor.py:647 in backward` | backward graph compile (aot_autograd), on the first `loss.backward()` |

So the "hang" is **~25 min of one-time compile latency per process**, forward then backward — not a lock, and not a CAM-path property. Two consequences:

1. `p3fit_part2.sh` timed STAGE 2 at 900 s and then `exit 0`-ed on the non-zero rc, so **STAGE 3 (the Part 2 replay) never ran**. That is why Part 2 has no verdict yet; the run was not lost to a deadlock.
2. Any short foreground probe of a `G30`/`Variant` model pays that 25 min before its first step, which is more than most probes' entire budget.

Operational fix used from here on: `TORCHDYNAMO_DISABLE=1` (eager `c._scan_impl`, the reference path, no compile) plus a shared `TORCHINDUCTOR_CACHE_DIR` if compile is ever wanted. This is a diagnostics-only setting and is stated wherever it is used, because eager vs fused changes float reduction order.

---

## 9.5 Root cause of jobs 7673 / 7674 dying on `import torch` — node heterogeneity

Both submissions died in under a second with `ModuleNotFoundError`, on **the same node**:

```
7673  START 03:39:22 job=7673 node=gpu-pt1-03
      File ".../mem_probe.py", line 20, in <module>  import torch
      ModuleNotFoundError: No module named 'torch'
7674  START 03:39:52 job=7674 node=gpu-pt1-03 dynamo=DISABLED
      ... all four stages, same error (STAGE C additionally: No module named 'numpy')
```

Neither script was ever executed past its imports, so **7673/7674 produced zero diagnostic data** — nothing in them can be read as a CAM or Part 2 result.

The interpreter was never wrong; the *node* was. `envcheck.sh` run on both node classes (jobs `7675`, `7676`):

| | `gpu-pt1-03` (job 7675) | `gpu-pt1-05` (job 7676) |
|---|---|---|
| `/usr/bin/python3` | `Python 3.10.12` → `python3.10` | `Python 3.12.3` → `python3.12` |
| `$PY` resolves to | `/usr/bin/python3.10` | `/usr/bin/python3.12` |
| `$PY -V` | `Python 3.10.12` | `Python 3.12.3` |
| `sys.prefix` | the venv | the venv |
| site-packages on `sys.path` | **absent** (`/usr/lib/python3.10/...` only) | `$VENV/lib/python3.12/site-packages` |
| `import torch` | `ModuleNotFoundError` | `TORCH 2.8.0+cu128 True` |
| GPU | `GTX 1080 Ti, 11178 MiB` | `L40S, 46068 MiB` |

Mechanism: `/work/.../env/py312-cu128` is a **real venv**, not a conda env. Its `bin/python -> python3 -> /usr/bin/python3` is an *absolute* symlink to the base interpreter, and `pyvenv.cfg` declares `version = 3.12.3`. On `gpu-pt1-03` the base interpreter is 3.10, so the venv python starts as 3.10 and computes its site-packages as `lib/python3.10/site-packages` — a directory that does not exist. The 3.12 site-packages are never added, and every wheel in the env (torch, numpy, triton) becomes invisible. `sys.prefix` still points at the venv, which is why the failure looks like a missing package rather than a missing interpreter.

The same node is also a Pascal `GTX 1080 Ti` (11 GiB, no bf16, no tf32) — so even with a working interpreter, running the CAM arms there would have been unrepresentative and would have OOM'd for a different reason. Both defects are properties of the *node classes the scheduler picks*, not of the code: the earlier job `7668` ran fine with the identical `PY=` line because it landed on `gpu-pt1-05`.

Fix applied (`scripts/diag_dec20/p3go.sh`, job `7677`): pin the GPU class (`-w gpu-pt1-05 --gres=gpu:l40s:1`) and put a hard preflight in front of the chain —

```
if ! $PY -c "import sys, torch; print('PREFLIGHT_OK ...')"; then
  echo "PREFLIGHT_FAIL sys_python=$(/usr/bin/python3 -V 2>&1) ..."; exit 9
fi
```

Verified at job start:

```
WRAP host=gpu-pt1-05.math.private.uwaterloo.ca sys_python=Python 3.12.3 slurm_job=7677
PREFLIGHT_OK py=3.12.3 torch=2.8.0+cu128 gpu=NVIDIA L40S
```

> [!IMPORTANT]
> Generalisable rule for every future job on this cluster: **every compute node hosting a venv-based run must be checked for a matching base interpreter**. `gpu-pt1-03` (1080 Ti, base py3.10) silently cannot run this environment. `sbatch` also is not on the non-login `PATH` (`/opt/uw/slurm/current/bin/sbatch`), so submissions must go through `bash -lc`.

---

## 9.6 Measured write-path VRAM law — and a 2.45× gap the analytic accounting does not explain

Job `7677` STAGE A (`mem_probe.py --arms arm1 --mbs 1,2,4,8,16,32`, L=2048, M=256, eager):

| micro-bs | tokens | peak GiB | measured KiB/token | `pred_kb_per_token` |
|---|---|---|---|---|
| 1 | 2 048 | 2.46 | 1 260.2 | 480.0 |
| 2 | 4 096 | 4.79 | 1 225.4 | 480.0 |
| 4 | 8 192 | 9.42 | 1 205.8 | 480.0 |
| 8 | 16 384 | 18.69 | 1 195.9 | 480.0 |
| 16 | 32 768 | 37.22 | 1 191.0 | 480.0 |
| 32 | 65 536 | — | `CUDA out of memory` | 480.0 |

**Measured law (linear fit over mb 1→16, all five points):**

```
peak_GiB = 0.143 + 1.1315e-3 * (B * L)        i.e.  1186.5 KiB/token + 146 MiB fixed
```

Residuals are < 0.1 % at every point, so the law is unambiguous over a 16× token range. Per micro-batch unit at L=2048 the cost is 2.318 GiB. On this device (46 068 MiB = 44.99 GiB usable) the ceiling is **mb = 19**; `bs=32` would need 74.3 GiB, which is exactly why the original `fit_test.py` run died at 43.65 GiB — it was still allocating when the allocator ran dry, not exceeding a prediction.

> [!IMPORTANT]
> The law is linear in **tokens**, not constant in them. The "constant memory" property of CAM is an *inference* property (state is O(M) per sequence). Under BPTT the per-token slot-state trajectory is retained for backward, so *training* peak memory is Θ(B·L). Any batch-size plan must use the measured 1186.5 KiB/token, not a constant-memory argument.

### The gap

`cam_write_arm1.py:288-304` allocates, per token, with `dt` = fp32:

| buffer | shape | KiB/token |
|---|---|---|
| `K_hist` | (B, S_W, M, 128) | 128.0 |
| `V_hist` | (B, S_W, M, 256) | 256.0 |
| `K_snaps`, `V_snaps` | (B, S_W/4, M, 128/256) | 96.0 |
| `Alpha_hist`, `WHit_hist` | (B, S_W, M) fp32 | 2.0 |
| `Occ_hist`, `used_snaps` | (B, S_W, M) int8/fp32 | 0.5 |
| `keys_c`, `vals_c` | (B, S_W, 128/256) | 1.5 |
| `K_work`, `V_work`, `K_fin`, `V_fin`, `*_fin` | (B, M, …) | ≈0.2 |
| **total accounted** | | **484.2** |

Measured 1186.5. The analytic accounting — which is what the "~491 KB/token" note in `fit_test2.py` reproduces — **under-predicts by 2.45×**, and the missing 702 KiB/token is a per-token term, not fixed overhead (the fixed part is only 146 MiB). It is not yet attributed. Candidates, in the order they would be checked:

1. the read path (`models/triton_cam_read_g30.py`) saving per-token state at **both** taps `j=0,1`, each of the form (B, L, M) or (B, L, M, tiles) — two taps × a few (B,L,M) fp32 tensors reaches ~700 KiB/token on its own;
2. the eager `_scan_impl` chunk loop (`models/g30.py:76`) saving chunk intermediates that the compiled path would fuse away;
3. a second allocation of the hist buffers (the `models/` and `scripts/` copies of the write module are near-duplicates; if both layers route through different copies the hist cost doubles to 768 KiB/token + 192 KiB/token of snaps = 960).

Resolution is by attribution, not arithmetic: job `7680` STAGE 0 runs `scripts/diag_dec20/vram_map.py`, which uses `torch.cuda.memory._record_memory_history` + `_snapshot()` at an executed forward and at an executed fwd+bwd and prints every active block bucketed by size **with its project allocation stack frame**. That names the exact line for the missing 702 KiB/token. **No claim is made about which candidate it is until that lands.**

## 11. Reader diff: the kernel is exonerated — the `+0.03551` is not in the reader

`diff -u models/triton_cam_read_g30.py scripts/overnight/variant_reader.py` (the deployed vs variant reader the earlier session was asked to produce) reduces to exactly four functional deltas:

| # | delta | affects forward? |
|---|---|---|
| 1 | `INV_TAU = tl.constexpr(1/0.07)` → `inv_tau = 1.0 / tl.load(Tau + h)` (runtime per-head tensor) | only if τ ≠ 0.07 |
| 2 | backward gains a τ-gradient: `dt = -inv_tau·Σ ds·(s − COS_SINK)`, `tl.store(DT + pid, dt)`, `return ... dt.sum(0)` | no |
| 3 | `forward(ctx, qh, Kh, Vh, used, vis)` → `(..., tau, hook, j)` plus `hook(j, idx, p, vis)` | no (hook is read-only) |
| 4 | `ctx.save_for_backward(..., tau)` | no |

Everything that governs the forward — the `tl.max` top-4 loop, the `used >= 0.5` mask, `peak = max(top1, COS_SINK)`, `w_sink`, the `weights/(Σw + w_sink)` normalisation, the `p > 0` value gather, the sink constant — is **byte-identical**.

**Δ1 is numerically negligible for a run trained without the `tau` change.** `scripts/overnight/variants.py:45-47,107` only creates a learned τ when `'tau' in recipe`, and the promoted recipe is `['arm1_bptt_contiguous2048','gate']` (`scripts/overnight/loop.py:85`), with `'tau'` a separate opt-in entry of `CHANGES = ['swax','conv','gate','tau','priority']`. Without it the model passes `fixed_tau = torch.full((4,), 0.07)` and takes the same value as the compile-time constant. The residual is `1/float32(0.07)` vs `float32(1/0.07)` — a relative difference of order `1e-8`, hence a logit difference of order `1e-8`. **It cannot produce `max|diff| = 7.42` or `+0.0356` NLL**, and the fp32-`1/τ` explanation offered earlier was wrong. The `+0.03551` must originate outside the reader kernel.

> [!IMPORTANT]
> The reader axis of the Part 1 2×2 is therefore a **predicted null**: deployed-vs-variant at matched τ should land at `max|diff| ~ 1e-7`. That null is valuable as the negative control — if it does *not* hold, one of the four deltas above is not doing what this table says. Search the remaining `+0.03551` in the *harness*, where two live asymmetries are now visible in `evaluate.py`:
> - `evaluate.py:33` `chunk = 256 if name in ('g27',…,'g30') else 4096`, while training drives 512-token slices (`scripts/overnight/training.py:47-49`, `for t in range(0,2048,512)`) inside a contiguous 2048 window — yet `write_cam` is called once per call width, so `S_W` is 512 in training and 256 in eval;
> - the last eval chunk is **zero-padded** (`buf.zero_()` then `buf[0,:n] = …`), injecting EOS tokens into the CAM write path.
> Both are eliminated or confirmed by a (chunk 256/512) × (pad/no-pad) sweep on frozen `g30` — not by touching the kernel. `data_8k/test.bin` is not needed: this is Val-Dev only.

## 12. Root cause of the recall failure — M2/M3 (routing) leading, M1 (capacity) demoted

### Where the gradient actually goes (the code fact behind M2 and M3)

The reader selects with a discrete argmax and masks its *gradient* to exactly the selected slots:

```
models/triton_cam_read_g30.py:32   best, col = tl.max(scores, axis=1, return_indices=True, ...)   # M=256 candidates
models/triton_cam_read_g30.py:38   scores = tl.where(m[None,:] == col[:,None], -inf, scores)      # hard removal
models/triton_cam_read_g30.py:46   vals = tl.load(V + selected*DV + v, p[:,:,None] > 0., 0.)      # forward masked to 4
models/triton_cam_read_g30.py:79   tl.atomic_add(DK_out + kk, ds*q, active)                        # dK only at 4
models/triton_cam_read_g30.py:80   tl.atomic_add(DV_out + kv, p*do,  active)                      # dV only at 4
```

`active = p > 0` with `p: (S,4)`: **only the four selected slots receive any gradient, ever** (`variant_reader.py:70,84,85` is identical). Selection itself is non-differentiable, so *which* slots are read gets no learning signal at all. A needle whose slot is outside the top-4 can neither gain forward mass nor improve its key.

### M1 (demoted): a *naive* FIFO reading gives a ~1024-token horizon — but the real write policy and the task layout both argue against it

Deriving the write rate from the code, because it sets a hard capacity bound:

```
variants.py:86-87   visible, eligible, keep = block_masks(segment, good, 16)     # 16-token blocks
g30.py:96-99        score → top = argsort(...)[..., :4]                          # 4 of every 16 tokens are written
                    idx  = top + 16*arange(n//16)                                 # n/16 blocks × 4 = n/4 write events
variant_reader.py   keys.shape[1] = n/4  →  S_W = n/4  →  N_BLKS = S_W//4 = n/16 # snapshots; matches read's NB = n//16
```

So the write rate is **4 writes per 16 tokens = 0.25 writes/token**, and the snapshots are taken once per 16-token block (one per 4 write events). With `n_slots = M = 256`:

```
retention horizon  =  M / write_rate  =  256 / 0.25  =  1024 tokens
```

**A naive FIFO reading says a needle older than ~1024 tokens is gone.** That is the wrong model of this kernel, and the arithmetic above should not be used as a prediction — it is recorded only to show where 1024 comes from. The actual admission rule (`scripts/cam_write_arm1.py:88-113`) is priority-gated, and it argues *against* M1 for this particular task:

```
prio *= 0.999                                  # once per 16-token block -> half-life ~693 blocks ~ 11k tokens
phi_hit    = sigmoid(16*(s_star - 0.65))       # >=0.65 similarity to a stored key -> in-place update, no new slot
sig_pt     = sigmoid(20*(pt - p_min - 0.05))   # admit into the LOWEST-priority slot
phi_admit  = (1 - phi_hit) * sig_pt
prio       = where(w_write > 0.1, max(prio, w_write * pt), prio)
```

Two consequences that undercut the FIFO story:
1. Eviction targets the **lowest-priority** slot, not the oldest. So old entries are not preferentially destroyed.
2. `mqar2` writes the needles **first**, into positions `0..255` (`WRITE_END = 256`), while queries sit at `QUERY_START ≥ 769`. The needles therefore enter an **empty** memory (`sig_pt = 1.0` when `p_min == 0`) and are written before any noise competes. On a priority policy the early needle writes are the *least* likely to be evicted, not the most.

So the naive horizon does **not** explain the mqar2 failure, and M1 should not be the leading explanation. The corollary is still a real and severe defect, just for a different objective: once all 256 slots saturate, `prio` decays so slowly (half-life ~11k tokens) that admission requires `0.999^k < 0.9`, i.e. a new write is accepted only about every ~1700 tokens. **The memory effectively freezes after roughly 1–2k tokens of content**, which is devastating for language modelling at 8k context while leaving an early-written needle intact.

> [!IMPORTANT]
> `slot_present` is therefore the arbiter between the two stories, and it now decides between very different fixes. Measured as "slot still `used ≥ 0.5` **and** `slot_cos ≥ 0.9` at query time" and reported per distance bucket:
> - `slot_present ≈ 1` across `d` → the needle survived; **M1 is dead**, and the failure is routing (M2/M3) → fix the reader, not the capacity.
> - `slot_present` collapsing with `d` → the write policy is evicting needles after all, and the fix is capacity / admission, not selection.
>
> No claim is made either way until job `7680` reports.

A correction to my own reasoning, recorded because it was nearly written up as a bug: I first read `qh = q_projs[j](rn).reshape(b, n//16, 16, 4, 32)` (NB = n/16) against `K_snaps = (B, N_BLKS, M, …)` with `N_BLKS = S_W//4` and concluded the reader indexed n/4 states with an n/16 block index. That is wrong — `S_W` is the number of **write events** (`n/4`), not tokens, so `N_BLKS = n/16` and snapshot `bn` corresponds to block `bn`. The indexing is consistent; the staleness does not exist.

### M2 + M3 — arithmetic: a 1.5 % seed rate, and a sink that demands cos ≥ 0.55

q and k are L2-normalised 32-d vectors per head (`g30.py:93`, `.reshape(b, n//16, 16, 4, 32)`), so for distant positions their cosine is that of two independent random unit vectors, σ ≈ 1/√32 ≈ 0.177.

| memory | P(gold slot in top-4) | cos of the 4th-best slot | E[p_gold] |
|---|---|---|---|
| 256 slots occupied | **1.53 %** (naive 4/256 = 1.56 %) | 0.382 ± 0.032 | **0.0081** |
| 16 slots occupied | **24.70 %** (naive 4/16 = 25.0 %) | 0.138 ± 0.061 | **0.0437** |

At a dense 256-slot occupancy the distractor field alone reaches cos ≈ 0.38 — *above* the 0.30 sink — while a randomly-projected gold key sits near 0.00 ± 0.18. So `p_gold ≈ 0.008`: the read returns essentially four unrelated values, and the 3 slots that would have to move out of the way get no gradient.

Required alignment for exact recall (`p_gold ≥ 0.9`, three distractors, τ=0.07):

| gold cos | margin over sink | p_gold |
|---|---|---|
| 0.50 | 0.20 | 0.813 |
| 0.55 | 0.25 | 0.899 |
| 0.60 | 0.30 | 0.948 |
| 0.70 | 0.40 | 0.987 |

So the mechanism needs a **~0.25 cosine margin over a 256-way distractor field**, learned through a channel that only updates ~1.5 % of needles per step.

### Why M2 + M3 explain the split between memorisation and generalisation

The decisive detail is in `fit_test2.py`: the batch is drawn **once, outside the training loop** (`ids, q_pos, _, target = M.make_batch(bs, gen, device)`), so all 400 steps see the *same* 32 sequences. Measured: `fit_acc = 97.66 %` at step 50.

- **Fixed batch** → the ~1.5 % of needles that happen to be pre-selected are the *same* needles every step. Reinforcement is consistent, so they improve, which pulls more needles into the top-4, which compounds. The model memorises the 32 sequences.
- **Fresh batch each step** → *which* needles are pre-selected is redrawn every step. The reinforcement is incoherent: it averages toward zero instead of compounding, so the q/k alignment never accumulates. Held-out recall stays at chance.

That is precisely the observed split — **97.66 % on the memorised batch, ~chance (3/32 ≈ 9 %, 2/32 ≈ 6 %) on neutral recall** — and it is a sample-efficiency failure of the *grading channel*, not of storage. It is also fully consistent with "stored values decode linearly": V is written by a path that receives gradient at the four selected slots per query, enough to make values linearly decodable, while the key→query routing that would make recall *exact* is never coherently supervised.

> [!WARNING]
> This is a hypothesis with a falsification gate, not a conclusion. It predicts, and `needle_probe.py` measures: `t_b_in_top4 ≈ 1.5 %` (or ≈ 25 % if `used_frac` shows only ~16 occupied slots) with `slot_cos ≈ 0` and `p_gold ≈ 0` at init. If `t_b_in_top4` is far above chance while recall still fails, the blocker is the p_gold/sink arithmetic (needs cos ≥ 0.55) rather than the seed rate, and the fix shifts from selection to tempering/τ.

### The fixes that follow

1. **Differentiable selection** — replace the top-4 argmax with a softmax over all M slots (M=256 is affordable), so routing receives gradient everywhere.
2. **Auxiliary alignment loss** — the synthetic harness *knows* the gold (key position, value) pair, so `cos(q(t_Q), k(t_A))` can be supervised directly, isolating whether the CAM can do exact recall once routing is learned.

The three mechanisms are not mutually exclusive, and M1 is expected to dominate for the `d ≥ 768` metric, so testing the horizon comes before testing either fix.

## 13. Still open

- **Part 2** (steps 235–250 grad-spike replay, offset 0 vs +50M tokens) — runs as `p3fit_part2.sh` STAGE 3 of job `7668` (`part2_replay2.py`, `--micro-b 16`). Verdict pending: `DATA_WINDOW_SPIKE` vs `SCHEDULE_OR_MODEL_SPIKE`. Blocked in practice by §9.4's compile latency.
- **Part 3 CAM arms** — `arm1` / `arm1conv` fit test is STAGE B of job `7677` (was staged as `7670` STAGE B; `7673`/`7674` never ran it — see §9.5). **First result landed:**

  ```
  [arm1] fit step 50/400  loss=0.0539  gn=0.02  fit_acc=97.66%  393s
  ```

  So `arm1` reaches **97.66 % on the 32 sequences it trains on, at step 50, in 393 s (7.86 s/step)**, with a pre-clip grad norm of 0.02 (quiet). The CAM write+read+decoder path therefore **can express exact associative recall on a memorisable batch** — this is a memorisation result and says nothing yet about held-out sampling, which is the actual pathology. Two corrections to my own earlier reasoning, both settled by measurement:
  - I predicted the 26-min `--max-minutes` cap would trip at ~step 11 before the first 50-step print, from a 34 s/mb=8 figure read off STAGE A. That was **wrong**: STAGE A's wall time was dominated by first-call Triton JIT and allocator warmup, not steady-state cost. Measured steady state is 1.96 s per 16 384-token micro-batch, so the cap lands near **step 198** and steps 50/100/150 all print.
  - the 400-step expressibility test therefore does **not** need `torch.compile`; eager is sufficient (400 steps ≈ 52 min).

  Still open within STAGE B: `arm1conv`, the held-out accuracy, and the per-parameter write-path gradients.
- **Gate** — full attention ≥ 90 % and zeroed-read < 5 % must both hold before any CAM arm number is interpretable. The ≥ 90 % half has a pass on a 32-sequence *memorisation* batch (§9.1) but not yet on held-out sampling; that is STAGE D (`control2`, 12 000 steps) of job `7677`.
- **Needle-slot internals** (`t_b_in_top4`, `slot_present`, `p_gold`, `p_max`, `p_sink`) — implemented in `scripts/diag_dec20/needle_probe.py` (a torch transcription of `models/triton_cam_read_g30.py`, gated on `ydiff = max|y_ref - y_triton|`); queued as job `7680` (`p3needle2.sh`, `--n 16`, fresh `TRITON_CACHE_DIR`), not yet reported. No claim is made about them.
  - **Two defects found and fixed in the probe before it ran.** `mqar2.logits_of` drives the model in `CHUNK = 512` slices (`mqar2.py:37,148`) and `read_cam` runs twice per slice (`j=0,1`), so the write-capture list has **one** entry per chunk while the read-capture list has **two**. The probe did `wcaps[j]` — indexing the write list by *read tap* — and then indexed memory with a **global** `q_pos // 16` against per-chunk `Kh` whose `NB` is only `n//16 = 32`. That raises `IndexError` for any query past chunk 0, or silently pairs the wrong chunk's state. Rewritten to attribute each query to the chunk containing it and to look the needle's write block up in the chunk containing the *write*; each read capture now carries its own chunk's write capture and offset.
  - `t_b_in_top4` is genuinely **top-4-of-16**: it asks whether the needle fell inside the 4-of-16 slots selected by the *write* salience gate for its own block (`g30.py:96-99`). It is not a 256-way read statistic — the read is top-4-of-**256**. Both are now reported separately, and the probe also emits `NEEDLE_BUCKET` lines so `slot_present` can be read as a function of `d` (the M1 test).
- **Attribution of the 702 KiB/token** unexplained in §9.6 — job `7680` STAGE 0. Partial narrowing from source: the read module adds ≈288 KiB/token not in the analytic accounting (`ctx.save_for_backward(q,k,v,…)` retains `k`+`v` = 96 KiB/token, and `backward` allocates dense `dk = zeros_like(k)` and `dv = zeros_like(v)` = a further 96 KiB/token per tap, ×2 taps for `j=0,1`). 484 + 288 = 772, leaving ~414 KiB/token still unattributed.
- **Reader diff is DONE** (§11): kernel exonerated, `+0.03551` relocated to the harness. Remaining work is the (chunk 256/512) × (pad/no-pad) sweep, not a kernel patch.
- **Routing root cause** (§12): hypothesis stated with numbers and a falsification gate; `needle_probe.py` (job `7680`) and a fixed-batch-vs-fresh-batch comparison are the two tests it needs.
- **Write-kernel occupancy** — the fwd and bwd kernels are launched `grid=(B,)` (`cam_write_arm1.py:308` and its backward), i.e. one Triton program per sequence, so with B=8 only 8 of 142 SMs can be busy. Stated as a structural fact from the launch line; the s/step consequences are being measured, not assumed.
- **Durable fix** (§5) needs approval to touch `models/`.

`data_8k/test.bin` was never read. `models/`, `checkpoints/g30.pt`, `train.py` were not modified.

## 14. Correction to §12, three harness defects found by measurement, and the eviction model

### 14.1 Retraction: the reader is NOT masked at the queries

I reported earlier in this session that `models/triton_cam_read_g30.py:48`
(`out = ... * vis[:, None]`) zeroes the CAM read at 7 of the 8 MQAR query
positions, capping every CAM arm at `1/K`. **That claim was wrong**, and the
error was in my own slicing, not in the model. The direct trace
(`scripts/diag_dec20/diag_visible.py`) on a real `mqar2` batch:

```
visible[0,0,:] = [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]
chunk    0.. 255  visible_frac=0.9961  eligible_frac=0.9873
chunk  256..1023  visible_frac=1.0000  eligible_frac=1.0000
chunk 1024..1279  visible_frac=0.0566  eligible_frac=0.0518
chunk 1280..2047  visible_frac=0.0000  eligible_frac=0.0000
```

The 8 queries are at 1024..1039, i.e. **block 0 of chunk 1024**, and block 0 is
one of the two blocks of that chunk with `visible = 1`. So the read is not
zeroed there. I withdraw the `1/K` ceiling.

### 14.2 What is actually true, and larger

`scripts/cam_write_arm1.py:55-56`

```python
retain = tl.load(Keep_ptr + b * N_BLKS + blk) != 0
if not retain:
    used = tl.zeros((M,), dtype=tl.float32)
    prio = tl.zeros((M,), dtype=tl.float32)
    # ... K = V = 0
```

`keep` is `models/g27.py:16` `visible[:, :, -1]`, the visibility of each block's
**last** token. Chunks 1280..2047 of an `mqar2` sequence have
`visible_frac = 0.0000`, so **the CAM memory is wiped at every block of the last
four chunks**. It does not touch the queries only because the queries were
placed at 1024..1039 — that is luck of the offset, not a property of the design.
Measured cause: `mqar2` allocates `ids = torch.zeros((bs, L))` and fills only
256 + 768 + 16 = 1040 of 2048 positions, so **0.4924 of all tokens are id 0**,
which `models/g30.py:compute` treats as EOS (`self.pad, self.eos = -1, 0`).

A second, independent defect: `mqar2.py:36` sets `KEY_BASE = 0`, so key id 0
**is** the EOS token. `keys = randperm(64)[:8]` emits it with probability
`1 - C(63,8)/C(64,8) = 12.5 %` per sequence; any block containing it gets
`good = 0`, so `models/g27.py:15` `eligible` excludes it and
`models/g30.py:96-99` can never select it — that needle is unwritable.

Both are fixed in `scripts/diag_dec20/mqar3.py`: `KEY_BASE = 1`,
`VAL_BASE = 65`, `NOISE_BASE = 129`, every position filled with an id `>= 1`,
and an assertion that `int((ids == 0).sum()) == 0` on every batch.

### 14.3 The write-rate ceiling — arithmetic, independent of the two bugs above

`models/g30.py:96-99` writes the **top-4-of-16** salience-selected tokens of each
16-token block. `mqar2` scatters `K_PAIRS = 8` needle units among 120 filler
units over the 256-token write zone = 16 blocks:

```
P(a given needle token is in its block's top-4) = 4/16 = 0.25
E[needles actually written] = 8 * 0.25 = 2 of 8
```

so at most 2 of 8 associations ever enter the CAM and the recall ceiling of the
harness is 25 %, before any reader question is asked. The salience gate is
freshly initialised, so which 4 of 16 are kept is arbitrary. `mqar3` therefore
adds `layout='guar'`: each needle occupies its own 16-token block, repeated 8
times, so all 16 tokens of that block are copies of one `(key, value)` unit and
*any* top-4 selection writes that needle. `layout='scatter'` keeps mqar2's
layout, EOS-clean, to measure the gate separately.

### 14.4 The eviction model — the mechanism I now expect to dominate

`scripts/cam_write_arm1.py:74-113`, read literally:

```
prio *= 0.999                                   # per 16-token block, ALL slots
occ_cap = (used >= 0.5) & cap_mask
prio_occ = where(cap_mask, prio, 1e4)
m_min = argmin(prio_occ) ; p_min = prio[m_min]  # the OLDEST slot
sig_pt = where(p_min > 0, sigmoid(20*(pt - p_min - 0.05)), 1.0)
phi_admit = (1 - phi_hit) * sig_pt
w_admit = (slots == m_min)
K_new = (1 - w_write) * K + w_write * kt       # w_write = 1 on admit
```

Three consequences, none of which requires knowing anything about optimisation:

1. **`used` is monotone.** Eviction is an overwrite, not an invalidate, so after
   256 write events every slot reads `used = 1` and, at read time
   (`triton_cam_read_g30.py:24-26`), all 256 slots compete in the top-4.
2. **Decay is uniform across slots**, so `prio *= 0.999` cannot reorder them.
   `argmin(prio)` is therefore permanently the oldest entry: the policy is
   **exactly FIFO in write order**, whatever the gates do.
3. **Nothing in the write path can tell a needle from filler.** In MQAR both are
   drawn from the same id pools and both go through the same `salience_proj`
   MLP; there is no feature that marks a needle as salient. So the "priority"
   gate cannot protect a needle, and the retention horizon is
   `M / (writes per block) = 256 / 4 = 64 blocks = 1024 tokens`.

`mqar3.Cfg` now reports `w_needle` (writes before the needle), `w_after` (writes
between the needle and the query) and `w_q` (writes before the query), and the
prediction is `needle survives iff w_after < M = 256`:

| config | L | needles | min_d | w_after | predicted |
|---|---|---|---|---|---|
| `L256_K4_guar_early` | 256 | early | 185 | 44 | **survives** |
| `L1024_K4_guar_early` | 1024 | early | 953 | 236 | **survives** (barely) |
| `L2048_K4_guar_early` | 2048 | early | 1977 | 492 | **destroyed** |
| `L2048_K4_guar_late` | 2048 | late | 777 | 192 | **survives** |

The third and fourth rows are the causal comparison: identical length, identical
model, identical schedule, identical `d >= 768` guarantee. Only the number of
writes between the write and the read changes. If the third fails and the fourth
succeeds, M1 (capacity/eviction) is the dominant mechanism and §12's M2/M3
(routing) is at most secondary; if both fail, the routing story stands.

Job `7681` (`scripts/diag_dec20/p3dense.sh`) runs exactly this ladder, plus:
`arpp` as the harness gate (`L=2048`, must reach `>= 90 %`), a `cam_dense` arm
that replaces the top-4 argmax with a softmax over all 256 slots
(`scripts/diag_dec20/dense_read.py`) to test the routing hypothesis
independently, and `cam_zero` (`read_cam` forced to zeros) as the negative
control, which must stay `< 5 %`.

### 14.5 The measured write-path VRAM law (STAGE A, job 7677)

```
mb  1  peak  2.46 GiB  1260.2 KiB/token   (analytic 480)
mb  2  peak  4.79 GiB  1225.4 KiB/token
mb  4  peak  9.42 GiB  1205.8 KiB/token
mb  8  peak 18.69 GiB  1195.9 KiB/token
mb 16  peak 37.22 GiB  1191.0 KiB/token
mb 32  OOM at 43.65 GiB
```

The increments are 2.33, 4.63, 9.27, 18.53 GiB — exactly linear in `mb`, with a
0.13 GiB intercept. So the law is **1193 KiB/token, a factor 2.49 over the
analytic 480 KiB/token**, not a fixed overhead. Consequence for scheduling: a
2048-token sequence costs 2.33 GiB, so `bs=8` at `L=2048` is ~19 GiB and every
CAM arm must be micro-batched to `bs<=2`-equivalent chunks.

### 14.6 Checks that can falsify §14

- `slot_present` (the `needle_probe.py` statistic) must fall from ~1 at
  `L=1024` to ~0 at `L=2048 early` and be ~1 again at `L=2048 late`. If it is
  ~1 everywhere, the eviction model is wrong and I will say so with the numbers.
- If `L2048_K4_guar_late` also fails, then surviving in memory is not
  sufficient, and the read-side routing question (§12) is back as the primary
  cause.
- `arpp` below 90 % at `L=2048` voids the comparison: the harness, not the CAM,
  would be the problem.

---

# 15. Architecture and run-history gap analysis

Two measurements below reorder every hypothesis in this document. Neither is a
narrative claim; both are in `eval/recall-*.json` on the cluster and can be
re-read with one command (§15.8).

## 15.1 The two numbers that reframe the problem

```
eval/recall-<name>.json, "neutral_L1024":  correct/64, both/pairs
---------------------------------------------------------------------------
 ar    (full attention)   52/64   both=20/32     <- the task IS solvable
 delta (SSM/linear attn)  38/64   both= 6/32
 g27   (CAM, detached)    32/64   both= 0/32
 g28                      31/64   both= 0/32
 g29                      34/64   both= 2/32
 g210                     32/64   both= 0/32
 g30   (best NLL)         32/64   both= 0/32     <- exactly chance on pairs
 mamba                    34/64   both= 2/32
```

Second, the same statistic at every distance:

```
        L1024          L4096          L8192          L32768         corr_L914
 ar     52  both 20     33  both  1     32  both  0     32  both  0     38  both  9
 delta  38  both  6     35  both  3     32  both  0     32  both  0     40  both  8
 g29    34  both  2     33  both  1     32  both  0     34  both  2     30  both  1
 g30    32  both  0     32  both  0     31  both  0     34  both  2     31  both  1
```

`both = 0/32` is the strongest single fact in this document, and it has an
exact arithmetic reading rather than a statistical one. Each row of a pair differs
from its partner only in *which of two stored alternatives is asked for*: row 1 has
`gold = a, foil = b`, row 2 has `gold = b, foil = a`. Therefore

```
logits identical across the pair  =>  (a>b) in row 1  <=>  (b>a) in row 2
                                  =>  exactly one row of every pair is "correct"
                                  =>  correct = 32/64 and both = 0/32
```

That is precisely the measured g27/g28/g210/g30 signature at every distance. So
this is not "weak recall" and not "near chance by accident": it is the
**proof that the model's answer does not depend on the query at all**. The CAM
read contributes nothing to the recall decision, on every CAM generation tried.

The same statistic is decisive at **L=1024**, where §14.4's eviction model
predicts the store is *not yet saturated* (`w_after = 236 < M = 256`). SWA
windows are 64/64/64/64/128/128, so at a 1k distance the CAM is the *only* path
to the stored fact — and it delivers query-independent logits. So:

> **Retention is not the binding constraint at 1k.** The information is (by the
> capacity arithmetic) still in the store, and the read still returns nothing.
> The gap at L=1024 between `ar` (20/32 pairs) and `g30` (0/32 pairs) is entirely
> the CAM **write/read path**, not capacity and not horizon.

This demotes the §14.4 eviction model from "the mechanism" to "the *second*
blocker, which will bind once the first one is fixed". I said in §14 that I
expected eviction to dominate; at L=1024 the data says otherwise and I am
correcting it here rather than in a later section.

## 15.2 What "O(1) memory" costs and what it affords

Deployed inference state per sequence:

```
M * (d_k + d_v) * 4 bytes + 2 * M * 4  =  256 * 384 * 4 + 2048  =  386 KiB
```

independent of context length. That is the O(1) guarantee and it is real: 32k
tokens cost the same 386 KiB as 1k. (The 1552 B/token figure in §14.5 is the
*training* footprint — `K_hist`/`V_hist` kept for backward — not the inference
state. Do not confuse them, and do not let the training footprint argue against
the inference guarantee.)

The budget therefore has enormous headroom:

| M slots | inference state | tokens a 0.25 write rate can reach | writes/token needed to reach 32k |
|---|---|---|---|
| 256 (deployed) | 386 KiB | 1 024 | 0.008 |
| 1 024 | 1.5 MiB | 4 096 | 0.031 |
| 4 096 | 6.0 MiB | 16 384 | 0.125 |
| 16 384 | 24 MiB | 65 536 | 0.5 |

**"Insane recall at insane distance with O(1) memory" is arithmetically
available**: 4096 slots cost 6 MiB and, at the *deployed* 0.25 writes/token,
reach 16k tokens. The deployed configuration is 16x smaller than it needs to be.
That is a configuration choice, not an architectural limit, and it is the
cheapest single lever in this document.

## 15.3 Where the parameters are

Measured from the live model (`budget.py`):

```
TOTAL 25,074,672
  layers          19,198,488   76.57 %     SWA + MLP + routes, 6 layers
  embed            4,194,304   16.73 %     tied 8192x512
  cortex           1,088,206    4.34 %     SpatialCortex
  cam                593,157    2.37 %     <-- the ENTIRE memory mechanism
  norm/key_logits        517    0.00 %
CAM: k_proj 65,536 | v_proj 131,072 | q_projs 131,072 | out_projs 262,144
     g_read 1,026 | salience 512
```

The mechanism that is supposed to supply long-range capability is **2.37 % of the
parameters and 7.6 % of the read FLOPs** (131 kMAC vs 1.73 MMAC for SWA+MLP per
token). Everything that could make recall work — address space, value width,
number of read hops — is a rounding error in the budget.

## 15.4 What the NLL ladder actually bought

Val-Dev NLL by position bin (`eval/nll-*.json`, 1 068 801 tokens):

```
          0-256   256-1k  1k-4k   4k-8k   8k-16k  16k-32k   OVERALL
 ar       3.4113  3.2615  3.2615  3.2213  3.1673  3.1895   3.21107
 g27      3.2677  3.3469  3.4402  3.4436  3.3532  3.2751   3.37176
 g28      3.2487  3.2331  3.3235  3.3319  3.2403  3.1603   3.25942
 g29      3.2468  3.2235  3.3019  3.3059  3.2154  3.1323   3.23520
 g210     3.2284  3.1900  3.2591  3.2604  3.1765  3.1026   3.19664
 g30      3.2325  3.1856  3.2533  3.2556  3.1702  3.0972   3.19126
 mamba    3.2836  3.2624  3.3458  3.3549  3.2700  3.1791   3.28365
 delta    3.3026  3.2649  3.3270  3.3502  3.2649  3.1693   3.27575
```

Three readings, all uncomfortable:

1. **The ladder works and is monotone** — every rung improves every bin. g27 to
   g30 is a real 0.18-nat gain and should not be dismissed.
2. **It converges to something that loses to plain full attention in exactly the
   band it was built for.** At 4k-8k `ar` scores 3.2213 and g30 scores 3.2556
   (+0.034 worse). At 8k-16k `ar` 3.1673 vs g30 3.1702 (+0.003 worse). g30 only
   wins at 0-256 (recency, which SWA+MLP already own) and at 16k-32k (−0.092),
   the bin with the fewest tokens and the largest variance.
3. **Given `both = 0/32`, reading (2) is not a near-miss.** The CAM's 16k-32k
   advantage cannot be associative retrieval, because associative retrieval
   measures zero. It is most plausibly a recency/regularisation effect of the
   extra parameters. The 100M-token NLL ladder optimised everything *except*
   memory.

## 15.5 The five structural deficiencies, ranked

**D1 — Nothing in the objective requires the CAM to work.** First, and it
explains `both = 0/32` directly. The loss is next-token CE on natural text, whose
mass is local. SWA (windows 64/64/64/64/128/128) plus the MLP already explain the
short-range bulk, so the cheapest way to reduce NLL is to *ignore* the CAM: its
read is multiplied by `sigmoid(g_read)` initialised at bias −2 (≈0.12,
`models/g30.py:37-40`) and forensics measured the deployed read at ~0.17x
residual scale. 100M tokens of pressure, none of it requiring an associative
read, produced exactly that: a strong local LM with a decorative memory. **No
amount of fixing the CAM kernel changes this. The training distribution has to
contain something that only a working memory can solve.**

**D2 — The read is not addressable by gradient.**
`models/triton_cam_read_g30.py:31-38` selects the top-4 slots with
`tl.max(..., return_indices)` and only then applies a softmax. Selection by argmax
carries no gradient to `q`, so `q` is pulled toward a slot only if that slot is
*already* in the top-4. At init the gold slot is in the top-4 with probability
4/256 ≈ 1.6 %, so the read head receives no learning signal on 98 % of queries —
a chicken-and-egg that D1 then guarantees is never broken, because nothing forces
it.

**D3 — Retention is FIFO with a 1024-token horizon.**
`scripts/cam_write_arm1.py:66` decays every slot's priority by 0.999 per block;
the decay is identical for all slots so it cannot reorder them, and `:100`
`argmin(prio)` therefore evicts the oldest entry. Horizon = M / (writes per
token) = 256 / 0.25 = 1024 tokens. A hard ceiling on distance regardless of
D1/D2, and the reason a 32k-token context cannot hold a 2k-old fact. (At 1k it is
*not* binding — §15.1 — which is why D2 ranks above it.)

**D4 — The write rate is a constant, not a budget.** 4 writes per 16-token block
is 0.25 writes/token *for every context length*. Over 32k tokens that is 8000
candidates for 256 slots: 97 % churn by construction. A memory needs writes/token
≈ M / L_target; nothing in the code expresses L_target.

**D5 — Hit detection is dead.** `models/g30.py:12` sets `theta_hit = 0.65` while
the expected maximum cosine over 256 random unit 128-d keys is ≈0.27, so
`phi_hit = sigmoid(16 (0.27 − 0.65)) ≈ 0.002` (`cam_write_arm1.py:95`). Every
write is an admit, never a consolidation, so a key seen twice is stored twice and
eats two slots.

## 15.6 The improvement plan, each item with its falsification gate

Ordered by the ranking above, not by ease. Every gate is a number I can measure
and every gate can fail.

| # | change | why it follows | falsification gate |
|---|---|---|---|
| I1 | auxiliary associative-recall loss during pretraining (a few % of steps on synthetic MQAR, mixed distance) | D1: the objective never asked for memory | `both` on neutral recall must go 0/32 → ≥8/32 at L=1024; `ar` control stays ≥16/32 |
| I2 | annealed dense read → sparse (`dense_read.py` does the soft part) | D2: give every slot gradient, then sharpen | `cam_dense` must beat `cam_sparse` at matched steps on a validated gate; if not, D2 is wrong |
| I3 | remove the priority decay (importance retention, `hh_writer.py`) | D3: unbounded horizon | `surv.py` horizon moves from 64 blocks to ≥ L/16 blocks at L=2048 |
| I4 | M 256 → 1024–4096, writes/block 4 → 1–2 | D4, §15.2: 6 MiB buys 16k tokens at O(1) | horizon in tokens scales with M at fixed writes/token; state stays < 8 MiB at L=32k |
| I5 | `theta_hit` 0.65 → ~0.30 or learned | D5: let consolidation happen | `phi_hit` fires on repeated keys — measured, not assumed |

I1 changes the regime and has never been tried. It is also the only item that
makes the other four *measurable on the language model* rather than only on a
synthetic harness: without I1 the neutral recall probe stays at 0/32 pairs and
every CAM improvement is invisible in NLL.

## 15.7 Target specification — what "performs extremely well" means here

Written down so it can be checked rather than argued:

1. **Recall.** `neutral_L8192` and `neutral_L32768`: `both ≥ 24/32` (chance
   8/32). Currently 0/32 at 8k and 2/32 at 32k.
2. **Distance.** MQAR at `L = 32768`, `d ≥ 16384`, M=1024, writes/token ≈ 1/32:
   exact-match ≥ 90 %, with `cam_zero < 5 %` and a full-attention control
   ≥ 90 % on the same harness.
3. **Constant memory.** inference state ≤ 8 MiB at L=32768 and identical at
   L=1024. Currently 386 KiB and identical — already met, which is why the
   failure is not a footprint failure.
4. **Language modelling.** beat `ar` in the 4k-8k and 8k-16k bins, i.e. undo the
   +0.034 and +0.003 deficits in §15.4 without losing the 16k-32k advantage.
5. **Honesty gate.** every number above reported with raw output and a negative
   control; any retraction stated with the number that killed it.

## 15.8 Reproduce §15.1

```bash
ssh mfcf-teaching 'cd /work/ah2naqvi/caldera/arena_8k_g27 && python -c "
import json,glob,os
for f in sorted(glob.glob(\"eval/recall-*.json\")):
    d=json.load(open(f)); v=d[\"neutral_L1024\"]
    print(os.path.basename(f)[7:-5], v[\"correct\"], v[\"total\"], \"both\", v[\"both\"], v[\"pairs\"])"'
```

---

# 16. The recall failure is a *binding* failure, and the reference store exists to prove it

Generated 2026-12-21. Everything below is either a number I ran or arithmetic on a number I ran.

## 16.1 A statistic I published and then broke — the retention horizon

`surv.py` was supposed to measure the exact retention horizon by replaying the
`K_snaps` the writer already returns, so no training was needed. The first run
reported `written[b] = 256` and `horizon = 1 block` for **every** writer and
**every** L, which is impossible. The cause is a sign error in the occupancy test:
an unoccupied slot is the zero vector and `cos(0, 0) = 0 < 0.999`, so all 256 empty
slots were counted as written. `horizon = M / written` then collapsed to 1.

**Fixed** in [surv.py](file:///work/ah2naqvi/caldera/arena_8k_g27/scripts/diag_dec20/surv.py#L94-L96):

```python
occupied = (K.abs().sum((-2, -1)) > 1e-6)        # [NB, M]
written  = (step < 0.999) & occupied[:-1]        # real writes only
```

The first run's horizon column is **void** and is not reported as a result. One
column of that run does survive the bug, because it does not use `written` at all:

| writer | L | K | gate of needle blocks | gate of filler blocks | reading |
|---|---|---|---|---|---|
| stock | 1024 | 64 | 0.628 | 0.596 | needle **not** more salient |
| stock | 2048 | 128 | 0.552 | 0.592 | needle **less** salient |
| stock | 4096 | 256 | 0.519 | 0.683 | needle **much less** salient |
| hh | 1024 | 64 | 0.477 | 0.624 | needle **less** salient |
| hh | 2048 | 128 | 0.518 | 0.639 | needle **less** salient |
| hh | 4096 | 256 | 0.584 | 0.673 | needle **less** salient |

In the frozen `g30` checkpoint `salience_proj` does not rank a needle above filler —
it ranks it *below*. Therefore importance-based retention (item I3 of §15.6) cannot
rescue the existing checkpoint, and removing the priority decay is not a fix on its
own. Importance has to be **learned**, which only the mixed objective (I1) provides.

## 16.2 The harness is not the problem — K=1 at distance 239 is 100.00 %

`p3probe.sh` P2, ARPP at `L=256, K=1, min_d=239`, 2000 steps, 24 s total:

```
step  50    7.81%   p_gold=0.02250
step 100  100.00%   p_gold=0.95200
step 500  100.00%   p_gold=0.99940
step 2000 100.00%   p_gold=0.99983
P3DENSE_SUMMARY {"arpp": 100.0}
```

So: the batch generator is correct, the value-logit slice is correct, and a
2-layer attention control solves the task outright. There is no harness bug and no
optimiser bug. **This is the control that every subsequent failure is measured
against.**

## 16.3 Multi-query binding over distance collapses to exactly 1/K

Three independent runs, three regimes, one number:

| run | setting | steps | accuracy | 1/K | chance |
|---|---|---|---|---|---|
| 7683 | ARPP L=2048 K=4 | 6800 | 25.78 % | 25.00 % | 1.5625 % |
| 7684 P3 | ARPP L=2048 K=16 | 1150+ | 6.45 % | 6.25 % | 1.5625 % |
| g30 | CAM, neutral recall | — | 32/64, both 0/32 | 50 % | 50 % |

`p_gold` climbs the whole time in 7683 (0.0167 → 0.2115) while **accuracy** does
not move: the model is steadily more confident about the *wrong single answer*.
That is not a capacity problem — capacity would show as a rise in accuracy that
saturates. It is the model deciding, before it sees which key is being asked,
which value to emit.

**This is the same failure mode as `both = 0/32`, reproduced in a harness where
the answer is provably reachable (K=1 → 100 %).** It is measured at L=2048 with
K=16 and L=2048 with K=4, and at L=1024 on the real model where the store is not
saturated. The deficit is therefore **binding**, i.e. D1 + D2 in §15.5, and D3
(eviction) is demoted to second place for the third time in this audit — this time
with a control that makes the demotion safe.

## 16.4 Four defects in my own reference implementation, found by reading `mqar3.py`

Before spending GPU time on the reference store I read the harness. Four of my own
choices were wrong, and one of them would have made every cell in the ladder
uninterpretable.

**(a) `stride=32` caps accuracy at 50 % by construction.** `mqar3.layout='guar'`
writes needle *i* into positions `[off+16i, off+16i+16)` as `(k, v)` repeated 8
times ([mqar3.py](file:///work/ah2naqvi/caldera/arena_8k_g27/scripts/diag_dec20/mqar3.py#L132-L135)).
A write block of 32 tokens therefore spans **two** needles, and a top-1 selection
stores one of them. Half the needles would never be written. Every cell now uses
`stride=16`, so writes = L/16:

| L | writes | M | replacements |
|---|---|---|---|
| 2048 | 128 | 256 | 0 |
| 8192 | 512 | 512 | 0 |
| 8192 | 512 | 256 | 256 (the capacity test) |

**(b) Pooling keys and values with `.mean(1)`.** v2 of `refcam.py` averaged 8 key
tokens with 8 value tokens. The stored vector is then neither a key nor a value and
**no read rule can recover an association from it**. Replaced with straight-through
top-1 selection, so the salience scorer is trained rather than bypassed.

**(c) `k_t` paired with `v_t`.** The deployed writer does this
([cam_write_arm1.py:129-135](file:///work/ah2naqvi/caldera/arena_8k_g27/scripts/cam_write_arm1.py#L129-L135)),
so a key token's slot holds the key's *own* value projection and the LM must learn
an indirect map. `mqar3` emits exactly `(key, val)` at consecutive positions, so the
task-aligned pairing is `(k_t, v_{t+1})`. `--pair same` keeps the deployed
convention as an ablation.

**(d) Queries from the layer input, keys from the layer output.** v2 formed `q`
from `h` and `k` from the post-read `blk`, forcing the model to learn
`wk(post) ≈ wq(pre)` *before* retrieval can start. Both now come from the block
input, so a repeated key gives an identical vector to `wk` and `wq` and
`cos(q, k) → 1` is directly reachable.

One further design change: the write now prefers **unused** slots outright
(`argmax(s + 4·[unused])`). Without it, a random key at step 0 can collide with an
already-used slot and destroy an association before the store has filled — an
unlearnable interference floor. With it, nothing is destroyed until all M slots are
occupied, after which the new pair replaces the nearest existing key, which is the
"forget this key's old answer" rule that makes the horizon a capacity statement
rather than a clock.

## 16.5 The one question job 7687 answers

Job **7687** (`p3ref.sh`) runs six cells against fixed success criteria written
into the script *before* the run:

| cell | setting | criterion |
|---|---|---|
| R0 | `readscale.py`, frozen `g30` | is the read reaching the residual at usable scale (D6)? |
| R1 | dense, L=2048, M=256, stride=16 | **≥ 90 % required**, chance 1.5625 % |
| R2 | R1 with top-4 read | large drop ⟹ D2 is real |
| R3 | R1 with `(k_t, v_t)` | drop ⟹ D5 is real |
| R4 | R1 with memory output zeroed | **< 5 %**, else the number is leakage |
| R5 | dense, L=8192, M=512, stride=16, d≥4096 | ≥ 90 % at 8k distance |
| R6 | dense, L=8192, M=256, stride=16, d≥4096 | the capacity limit, expect < R5 |

**Falsification is asymmetric and that is the point.** If R1 < 90 % the mechanism is
wrong and nothing gets ported into `models/`; if R1 ≥ 90 % and R2/R3 collapse, the
two design decisions are load-bearing and the port is justified; if R1 ≥ 90 % and R2
also ≥ 90 %, D2 is *not* the binding deficiency and §15.5 ranks 1 and 2 are wrong.

R4 is the cell that decides whether any of it means anything: a model whose memory
output is a constant zero cannot exceed 1/64 = 1.5625 % on the value vocabulary by
construction, so an R4 above ~5 % would mean the accuracy is arriving through the
MLP path and the store is not being tested at all.

## 16.6 R0: the read is not quiet — D6 is retracted

Job 7687, cell R0, `readscale.py` on the frozen `g30.pt`. Read RMS is the RMS of
the vector `read_cam` returns *after* `out_projs` and `read_scales`; residual RMS
is the RMS of the stream it is added to.

| ckpt | layer | read RMS | residual RMS | ratio | mean sigmoid(g_read) | read_scales |
|---|---|---|---|---|---|---|
| loaded | L3 | 0.09939 | 0.49421 | **0.2011** | 0.0264 | 5.875 |
| loaded | L5 | 0.35975 | 1.51938 | **0.2368** | 0.0965 | 5.907 |

The predicted-at-initialisation product was 0.012 of residual scale; the deployed
number is 0.20–0.24. So the read arrives at **20–24 % of residual RMS**, i.e.
training recovered the attenuation and then some. **D6 is retracted: a read that
is 20 % of the residual cannot be the reason the answer is query-independent.**

The one genuinely surprising number is the other column. `mean sigmoid(g_read)` is
**0.0264** at L3 and **0.0965** at L5 — the learned gate is *nearly closed*, 2.6 %
and 9.7 %. Yet the read still lands at 20 % of the residual, which means the gain
is coming from `read_scales` (5.875, 5.907) and from `out_projs` having grown
about three orders of magnitude past its `0.00577` init. So the model is choosing
to route memory through a **hard-closed gate compensated by a large output
scale**, rather than an open gate at unit scale. That is a plausible signature of
a read the model does not trust to be correctly addressed: a closed-and-scaled
path is a way to keep the variance while ignoring the content. It is a
hypothesis, it has no falsification gate yet, and it is recorded here as a
question rather than a finding.

## 16.7 My own reference store failed six cells for one broadcast bug

All six cells of 7687 returned `rc=1`, every one of them at the same place:

```
File ".../refcam.py", line 114, in read
    s = q @ K.transpose(1, 2)
RuntimeError: The size of tensor a (32) must match the size of tensor b (256)
              at non-singleton dimension 1
```

The cause was in `write`, not in `read`:

```python
a = (hard + soft - soft.detach()).transpose(1, 2)      # [B,M,1]
K = F.normalize(K + beta * a * (kbar[:, :, None, :] - K), dim=-1)
#                            ^^^^^^^^^^^^^^^^^^ [B,1,1,d]
```

`K` is `[B,M,d]` and the update term is `[B,M,1,d]`. Broadcasting right-aligns,
so `K + term` is promoted to **`[B,M,1,d]`** — a silent rank change on the very
*first* write. Block 0 reads a correct 3-D `K` and succeeds; block 1 reads a 4-D
`K` and `q @ K.transpose(1,2)` fails. Nothing in the log distinguished "the
mechanism is wrong" from "the code is wrong", and a 6-cell job was spent on the
latter. Fixed by using `kbar` as `[B,1,d]` directly, which broadcasts against
`a = [B,M,1]` to exactly `[B,M,d]`.

Two guards now exist so this cannot recur silently:

1. **A rank canary inside `write`**, which costs nothing and fires at the write
   that would corrupt the state rather than at the read that trips over it:
   ```python
   assert K.dim() == 3 and K.shape[1] == self.M, K.shape
   assert V.dim() == 3 and V.shape[1] == self.M, V.shape
   ```
2. **`refcam_selftest.py`**, CPU-only, seconds, run as cell X of the ladder with a
   hard `exit 9` if it fails. It walks the state through 8 consecutive writes
   asserting rank and the M axis at each one, then asserts the *mechanism* on a
   hand-built two-pair case:

```
PASS  forward shape (3, 64, 385)
PASS  rank stable over all writes writes=8
PASS  slots used == writes while below M used=8.0 writes=8
PASS  two distinct slots occupied used=2.0
PASS  query k1 returns v1 max|diff|=8.83e-05
PASS  query k2 returns v2 max|diff|=8.85e-05
PASS  query k1 does NOT return v2 max|diff|=4.088
PASS  zeroed memory changes the logits max|diff|=0.978
SELFTEST_OK
```

`query k1 -> v1` to `8.8e-05` while `query k1` does **not** return `v2` (diff
4.09) is the first time in this project that a fixed-size store has been shown to
retrieve the right value and refuse the wrong one. That is a unit-level property
of the mechanism; it says nothing yet about learning it from a sequence.

The selftest itself failed four checks on its first run and **three of the four
were the test being wrong**: `VOCAB` is 385 not 384; 64 tokens at stride 8 is 8
writes so 8 occupied slots is correct, not saturation; and with a single occupied
slot the read is a one-hot constant for *any* query, so "an unrelated query must
not return the value" is untestable with one slot. The fourth was real — see
16.8.

## 16.8 A leaky first write — `beta` applied to empty slots

`beta = sigmoid(log_beta)` starts at `sigmoid(2.0) = 0.881`, and v1 applied it to
every write including the first one into an empty slot, so a single stored pair
read back at 88 % of the value (`max|diff| = 0.405` on zero-mean unit-variance
values). That is not a correctness bug — repeated writes converge geometrically —
but it makes "stored wrong" indistinguishable from "stored leaky", which is
exactly the distinction the parameter sweep needs. An empty slot is now written
with weight 1.0 and `beta` applies only when an **occupied** slot is replaced:

```python
empty = used[:, None, :] < 0.5
w = torch.where(empty, 1.0, beta).transpose(1, 2)      # [B,M,1]
K = F.normalize(K + (w * a) * (kbar - K), dim=-1)
V = V + (w * a) * (vbar - V)
```

## 16.9 The retention-horizon statistic failed a third time — and I am dropping it

The corrected `surv.py` (occupancy fix from §16.1) now reports `writes/blk = 0`
for the first eight blocks of every writer at every length, with `horizon = 0`,
while `occ end` is 235/256/256:

```
| writer | L | blocks | writes/blk (first 8)     | horizon | occ end | gate needle / noise |
| stock  | 1024 |  64 | [0,0,0,0,0,0,0,0] | 0 | 235 | 0.64201 / 0.69098 |
| stock  | 2048 | 128 | [0,0,0,0,0,0,0,0] | 0 | 256 | 0.40982 / 0.60243 |
| stock  | 4096 | 256 | [0,0,0,0,0,0,0,0] | 0 | 256 | 0.66546 / 0.63419 |
```

`occupied[-1]` is 235/256 but `occupied[:-1]` is entirely false, which can only
mean `K_snaps` does not hold a per-block history — it holds one state, and I have
been reading the wrong axis. Rather than guess a fourth time, **this statistic is
abandoned.** The gate column still works (it is computed from the final state) and
it repeats §16.1's conclusion: at L=1024 and L=4096 the needle blocks are *less*
salient than filler (0.642 vs 0.691, 0.665 vs 0.634), so salience is still not
informative in the frozen checkpoint.

Retention will be measured **causally instead**: with the reference store, plant a
needle at a known write index and check at which later write count the read stops
returning it. That is a direct measurement of the horizon with no snapshot
archaeology, and cell R6 (512 writes into 256 slots) is exactly that experiment.

## 16.10 The second self-inflicted failure: `forward` returned a tuple, so every eval died

Job 7688 replaced 7687 and every cell died again, this time *after* training had
already run to the first evaluation:

```
File ".../mqar3.py", line 231, in evaluate
    vp = value_logits(model_logits(model, ids, kind), q_pos)
File ".../mqar3.py", line 160, in value_logits
    lg = torch.gather(logits, 1, q_pos.unsqueeze(-1).expand(-1, -1, logits.size(-1)))
AttributeError: 'tuple' object has no attribute 'size'
```

`mqar3.evaluate` does `model_logits(model, ids, 'arpp') -> model(ids)` and then
`logits.size(-1)`. My `forward` returned `(logits, diag)`, so the eval could never
run. `forward` now returns a bare tensor and the diagnostic path moved to a
separate `diagnose(ids)` method, which is the correct contract anyway: a model's
`__call__` should be the thing the harness calls.

**Why the selftest did not catch it.** The selftest itself wrote
`lg, _ = m(ids)`, i.e. it unpacked the tuple and therefore asserted the *broken*
contract. A test that mirrors the implementation's mistake cannot find it. The
fix is that the selftest now asserts the property the consumer needs, in the
consumer's own words:

```python
out = m(ids)
check('forward returns a Tensor, not a tuple', torch.is_tensor(out), type(out))
cfg = M.Cfg(L=64, K=2, layout='guar', needle='early', min_d=16)
ev = M.evaluate(m, cfg, 'arpp', torch.device('cpu'), ns=4, bs=2)   # the real call
```

Both bugs cost a job, and both were interface bugs rather than mechanism bugs.
The pattern is worth naming: **the failure was never in the idea under test, it
was in the seam between my code and the harness.** So the ladder now runs the
selftest as cell X and `exit 9`s on failure, before any GPU time is spent.

## 16.11 The step cost is launch-bound, so the batch size is free

Job 7688 measured the cost of one R1 cell: ~150 steps plus one eval, in roughly
5 minutes at `bs=32`, i.e. **~1.2 s/step**. The forward contains 128 blocks x 2
layers x ~25 small ops ≈ 6,400 kernel launches, plus the autograd graph. Launch
overhead does not depend on the batch dimension, so raising `bs` 32 → 128 buys
4x the training signal for roughly 1.2-1.4x the wall time.

The ladder is therefore `bs=128, steps=800` instead of `bs=32, steps=3000`:

| | sequences | steps | relative launches |
|---|---|---|---|
| bs=32, 3000 steps | 96,000 | 3000 | 3000 |
| bs=128, 800 steps | 102,400 | 800 | 800 |

Same data volume, same learning rate, a quarter of the launch overhead. This is
a property of the diagnostic harness, not of the architecture — the deployed
writer batches its 4 writes per block into one Triton kernel and does not pay
this cost.

---

## 16.12 R1 PASSES: the mechanism binds a query to a value at 2k distance

First positive result in this entire line of work. Job **7689**, cell **R1**,
`refcam.py`, `L=2048 M=256 stride=16`, dense read, `(k_t, v_{t+1})` pairing,
`bs=128`, `lr=3e-3`, 2 layers, `d=128`.

**Pre-registered criterion: ≥ 90 % (chance 1.5625 %).**

```
CFG L2048_K4_guar_early q_start=2040 needle_off=0 min_d=1977 w_needle=0 w_after=492 w_q=508 M=256
REF d=128 M=256 stride=16 read=dense pair=next sel=top1 zero=False params=492,166 writes=128
    replace_from_write=0 state=257.0 KiB (independent of L)
  step 100/800 loss=0.0296 gn=0.726 acc=99.41% by_idx=[99.22, 99.22, 99.22, 100.0]
      p_gold=0.98767 diag=[{'layer': 0, 'used': 128.0, 'slots': 256, 'max_w': 0.095, 'ent': 8.585}] 257s
```

| what | value | criterion | verdict |
|---|---|---|---|
| accuracy at L=2048, min_d=1977 | **99.41 %** | ≥ 90 % | **PASS** |
| per-query accuracy | 99.22, 99.22, 99.22, 100.0 | all four queries | **PASS** |
| `p_gold` | 0.98767 | ≈ 1 | **PASS** |
| slots used | 128 = exactly `L/stride` writes | `== writes` | **PASS** |
| replacements | `replace_from_write=0` | none below `M` | **PASS** |
| state size | 257.0 KiB, no `L` term | independent of `L` | **PASS** |

**What this establishes.** The deployed CAM's failure is not a capacity ceiling
and not a read-attenuation problem. A 493k-parameter model with a **fixed
257 KiB state**, no attention, no positional parameters, and no recurrence outside
the slot memory answers 4 of 4 queries at 1977-token distance at 99.4 % after 100
steps. The four design decisions in `refcam.py` (§16.4) are therefore jointly
sufficient, and the deployed deficits (§15.5 ranks 1-2) are confirmed as the
reason the deployed model sits at exactly `1/K`.

**Note the step count.** 99.41 % at step 100 of 800. The task is not marginally
solvable at this geometry — with 4 needles in 256 slots the read is trivially
addressable once the write selector finds the needle, because normalized random
keys have cosine ≈ 0 to each other and cosine ≈ 1 to their own query. This is a
*mechanism proof*, not a difficulty result. The difficulty lives entirely in
load and in stride, which is what §17 attacks.

### 16.12.1 A metric bug in `diagnose()`, found by its own implausibility

`ent=8.585` is **impossible**: a softmax over `M=256` slots has maximum entropy
`log 256 = 5.545`, and only 128 slots are unmasked, so the ceiling is
`log 128 = 4.852`. The cause is in `RefCAM._run`:

```
ent=round(float(-(p * p.clamp_min(1e-12).log()).sum()), 3)
```

`p` is `[B,1,M]` and `.sum()` reduces **all** dims, so `ent` is the entropy
summed over the batch (`B=2` in `diagnose`, called as `model.diagnose(ids[:2])`).
True per-sample entropy is `8.585/2 = 4.29`, just under `log 128 = 4.852` — i.e.
the read over 128 occupied slots at a filler-token query is very close to
uniform, which is the correct behaviour at a position that is not a needle query.
`max_w=0.095` is 12x uniform `1/128`, so the read is mildly concentrated rather
than flat.

Cosmetic only — it does not affect training, evaluation, or any verdict above. It
is recorded because the arithmetic inconsistency is what exposed it, and that is
the check that should be applied to every diagnostic statistic in this project
(the §16.1 `horizon` column was voided the same way, by a value that could not be
true).

---

## 17. The horizon law, the density cliff, and one retraction of my own claim

R1 (§16.12) proved the mechanism binds. It did not answer the brief, because
`mqar3` packs the needles into the first `16K` tokens, which pins stride to 16 and
therefore pins the horizon. This section builds a generator where stride is free
(§17.1), measures the actual frontier (§17.2), retracts a ranked deficiency on
evidence (§17.3), and isolates the one real blocker (§17.4).

### 17.1 Why a new generator was unavoidable

`mqar3` `layout='guar'` places needle *i* at `[16i, 16i+16)`, so the needles are
**contiguous**. A block of stride 32 then spans two needles and a top-1 write
stores at most one, capping accuracy at 50 % by harness construction. Stride is
therefore forced to 16 and

$$\text{horizon} = M \cdot \text{stride} = 256 \times 16 = 4096 \text{ tokens}$$

is a constant of the generator, not a property of the memory. **No experiment
built on `mqar3` can exhibit a long distance.** This is the second time in this
audit that a harness constraint was mistaken for a property of the architecture.

`mqar4.py` spaces needle *j* at `j*S`, so block *j* of stride `S` contains exactly
one needle occupying `2*reps` tokens. Stride becomes a free knob and the needle
density inside a block becomes `2*reps/S` — an explicit, tunable variable rather
than an accident of layout. `mqar4_selftest.py` gates every job with 13 checks
including geometry, EOS absence, `used == min(writes, M)` at two loads, state
independence from `L`, and the `S=256/L=16384` geometry `mqar3` cannot express.

### 17.2 The measured frontier

All rows: 2 layers, `d=128`, `lr=3e-3`, `refcam`, `(k_t, v_{t+1})` pairing.

| cell | M | stride | needle/block | L | min_d | horizon | state | recall | criterion |
|---|---|---|---|---|---|---|---|---|---|
| R1 (7689) | 256 | 16 | 100 % | 2048 | 1977 | 4096 | 257 KiB | **99.41 %** | PASS |
| A0 zero-ctrl (7695) | 256 | 16 | 100 % | 2048 | 1977 | 4096 | 257 KiB | 0.78 % | PASS (<5 %) |
| A1 top-4 read (7695) | 256 | 16 | 100 % | 2048 | 1977 | 4096 | 257 KiB | **100.00 %** | refutes D2 |
| A2 pair=same (7695) | 256 | 16 | 100 % | 2048 | 1977 | 4096 | 257 KiB | 46.48 % | confirms D5 |
| S1 (7694) | 64 | 64 | 100 % | 4096 | 3833 | 4096 | 64 KiB | **100.00 %** | PASS |
| **S2 (7694)** | **64** | **256** | **100 %** | **16384** | **15353** | **16384** | **64 KiB** | **100.00 %** | **PASS** |
| S3 (7694) | 64 | 64 | 25 % | 4096 | 3881 | 4096 | 64 KiB | 82.29 % | partial |
| S4 (7694) | 64 | 64 | 6.25 % | 4096 | 3893 | 4096 | 64 KiB | 2.08 % | FAIL (chance) |
| H64 (7691) | 64 | 64 | 6.25 % | 1024-16384 | 821-16181 | 4096 | 64 KiB | 1.04-2.08 % | FAIL (chance) |

**S2 is the brief answered on its own terms:** 100.00 % recall at a distance of
**15,353 tokens** from a **64 KiB** state, with no attention, no positional
parameters and no recurrence outside the slot memory. That is 250x compression
relative to dense attention KV, which would need ~33 MB for the same window.

**The law the table obeys**, and the reason S1 and S2 both hit 100 % despite a 4x
difference in stride:

$$\text{horizon} = \frac{M}{\text{writes per token}} = \frac{M \cdot S}{\text{topw}}$$

Both S1 (`M=64, S=64`) and S2 (`M=64, S=256`) have horizon 4096 and 16384
respectively — and each was trained at exactly `L = horizon`, i.e. load 1.0. What
matters is the ratio, not the absolute stride. Stride is free; **the product is
not**.

### 17.3 RETRACTION: D2 (the top-4 read) is not a deficiency

§15.5 ranked "top-4 read over 256 slots" as a top-2 cause of the deployed recall
failure. **A1 refutes this.** Replacing the dense softmax read with the exact
deployed restriction — top-4 of 256 slots, everything else masked to `-1e4` —
reaches **100.00 %** after 250 steps, versus 99.41 % for the dense read. The
ablation went the "wrong" way, which is what a genuinely non-binding factor looks
like.

Two consequences, stated plainly:

1. **The deployed reader must not be changed.** Porting a dense read would have
   been pure risk: it costs `O(M)` work per token instead of `O(4)` and buys
   nothing measurable at this geometry.
2. **§15.5's ranking was wrong** and its rank-1 entry is withdrawn. The correct
   explanation for `both = 0/32` is the two facts that survive: the deployed
   horizon is 1024 tokens (§17.5), so needles at 1977/8121 tokens were evicted
   before the query, and the write pairing is wrong (A2: 99.4 % → 46.5 %).

This is recorded as a retraction, not a refinement. The prediction was specific,
it was tested, and it failed.

**A2 does test something real but narrower than "the architecture needs
`(k_t,v_{t+1})`".** `mqar`'s answer is literally the token next to the key, so
`(k_t, v_t)` stores a key against itself. 46.48 % is a large drop and confirms
the pairing is load-bearing *for this task*; it does not by itself prove that real
text needs `next`-pairing. The generalizable statement is: *the stored value must
be the thing the read is supposed to return, and in a next-token LM that is
`t+1`.*

### 17.4 The real blocker: a density cliff, and why it is a deadlock

H64 is the informative failure. Recall is at chance at **every** load:

| load | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 |
|---|---|---|---|---|---|
| recall % | 1.04 | 1.04 | 1.04 | 2.08 | 2.08 |
| `p_gold` | 0.0158 | 0.0156 | 0.0156 | 0.0156 | 0.0157 |

At **load 0.25 only 16 of 64 slots are ever written and nothing is evicted**, and
it still sits at chance. So this is not capacity and not distance. The density
sweep pins it precisely:

| needle/block | 100 % | 25 % | 6.25 % |
|---|---|---|---|
| recall | 100.00 % | 82.29 % | 2.08 % |

600 steps at 6.25 % does not move it (S4: flat at chance for the whole run), so it
is a **floor, not slow learning**.

**Mechanism.** The selector must choose the needle out of `S` positions. Its only
learning signal is the read, and the read is garbage until the selector is right;
the selector has no signal until the read is right. At 100 % density the selector
gets the answer for free (every position is a needle) and the read bootstraps
immediately. At 25 % it bootstraps often enough to learn. At 6.25 % the
probability that a random top-1 lands on a needle is 4/64, and it never
bootstraps.

This matters because **6.25 % is the realistic regime.** A 256-token block of
real text contains one or two memorable facts and 250 tokens of filler — which is
exactly S2's geometry at `reps=2`, and exactly why S2 succeeding at 100 % density
is not yet a result about real text.

Three ways out, and their true prices:

1. **Write more positions per block (`topw`).** Multiplies the chance a needle is
   among the writes. Costs horizon: `horizon = M·S/topw`. Under test (§17.6).
2. **Dense writes, `M ≈ horizon`.** No selection to learn, but the "O(1)" state
   then scales with the desired window: 64k tokens at `d=128` needs ~67 MB. Still
   O(1) in `L`, still 2x cheaper than attention KV, but not the 250x compression
   of S2.
3. **Learn salience from a signal that is free in an LM.** The per-token loss is
   already computed for every position in every training step; "write where you
   were surprised" needs no labels. Untested.

The tension in (1) and the escape in (2) are the same equation: at fixed `M`, a
longer horizon buys fewer writes, and fewer writes are what break selection. You
cannot have both without solving (3).

### 17.5 The deployed model's horizon is 1024 tokens, four times too short

From `variants.py:87` the deployed writer takes `top = score.argsort(...)[..., :4]`
per 16-token block — **4 writes per 16 tokens**, i.e. 0.25 writes/token, into
`M=256` slots:

$$\text{horizon} = \frac{256}{0.25} = 1024 \text{ tokens}$$

The context the model was trained on is 8192 tokens. At `L=2048` the needles sit
1977 tokens back and at `L=8192` they sit 8121 tokens back — **1.9x and 7.9x
beyond the horizon in both cases.** The store cannot hold them no matter how good
the reader or the gate is. This is a quantitative explanation of `both = 0/32`
that does not depend on any of the disputed mechanisms, and it is checkable by
arithmetic from the writer's own code.

### 17.6 Self-inflicted errors in this round

Recorded because the pattern is the same one that has produced every false
negative in this audit.

1. **`refsweep.py` carried the job-7688 tuple bug.** Line 70 read
   `lg, _ = model(ids)` while `RefCAM.forward` has returned a bare tensor since
   the 7688 fix. It was latent only because `refsweep.py` had never been run, so
   its first execution would have died at the first step and looked like a
   mechanism failure. Caught by reading the file before submitting, not by any
   test.
2. **`tee -u` does not exist on this host.** Jobs 7692 and 7693 both died in
   under a second with exit code 13 (SIGPIPE) because `tee` rejected `-u` and the
   shell's next write killed the job. `tee: invalid option -- 'u'`. The working
   scripts use plain `tee`; I introduced the flag while consolidating.
3. **`diagnose()` reported an impossible entropy.** `ent=8.585` exceeded
   `log 256 = 5.545`, because `-(p*log p).sum()` reduced over **all** dims and so
   summed the batch. Fixed to mean over the batch and keep the slot-axis
   reduction; true value 4.29 against a `log 128 = 4.85` ceiling. ^[`ent` is
   still not a great diagnostic: it is computed at the *last* position, which is
   a query position, so ~4.3 of 4.85 is the correct, uninformative answer.]
4. **`L_train = M*S` silently ignored `topw`.** Caught while checking the script
   against its own comment: with `topw=4` the horizon is `M*S/4`, so training at
   `M*S` would have evaluated every `topw>1` cell at load 4 and the resulting
   collapse would have looked like a capacity failure. Fixed to train and sweep at
   `horizon = M*S/topw`.

Errors 1 and 4 would each have produced a confident, wrong conclusion. Both were
caught by re-reading the code against its own stated intent, which is the cheapest
detector available and still more reliable than any of the statistics.

---

## 18. Admission: 100 % recall at 4,194,304 tokens from a 64 KiB state

§17 ended at a cliff: with one write per block, recall is 100 % when a block is all
needle, 82 % at 25 % density, and chance at 6.25 %, and neither `topw` (more writes
per block) nor `salz` (a 104.8x stronger selector gradient) rescues it. This section
changes the write rule and does reach the brief.

### 18.1 The rule

```
per 64-token block:
    read  = softmax(q · Kᵀ / τ) masked to used slots, @ V          # before writing
    peak  = max_t score(h_t)
    if peak <= 0: skip the block entirely                          # ADMISSION
    else: write (k_t, v_{t+1}) at t = argmax score into slot used % M
```

Two changes from the deployed writer: it writes **only when a salience score clears
zero**, and it writes **one** pair rather than four. Everything else — key from the
same normalized embedding as the query, value from a linear projection, 64 slots —
is ordinary.

### 18.2 Result

| tokens of noise after the facts | recall | min over 4 seeds | per-key | occupancy |
|---|---|---|---|---|
| 256 | 100.00 % | 100.00 % | 100/100/100/100 | 4 |
| 4,096 | 100.00 % | 100.00 % | 100/100/100/100 | 4 |
| 65,536 | 100.00 % | 100.00 % | 100/100/100/100 | 4 |
| **1,048,576** | **100.00 %** | **100.00 %** | **100/100/100/100** | **4** |
| **4,194,304** | **100.00 %** | **100.00 %** | **100/100/100/100** | **4** |

State: 65,792 B, constant. Throughput 1.57 M tok/s at batch 64, one L40S.
Occupancy after the facts is 4 and after 65,536 noise blocks is still 4, so **not
one noise block was admitted**. That is why distance is free: nothing is overwritten.

Control: with the read zeroed, **0.00 %** on all three seeds (chance 1.56 %).

The comparison that matters: 1,048,576 tokens of KV cache at `d=128`, one layer, is
~537 MB. This is **64 KiB**, 8,000x smaller, and flat in `L`.

### 18.3 Admission is the active ingredient, not capacity

Forced writes at 65,536 tokens collapse recall to 2.7 % — indistinguishable from a
zeroed read — because 1,024 noise blocks fill and rotate the 64 slots. The same store
that scores 2.7 % while writing everything scores 100 % while writing nothing. So the
value is in the *refusal*.

This inverts KV-cache design, where every token is written and eviction decides
survivors. Here nothing is written unless it earns it, and eviction is never reached.

### 18.4 Why `topw` and `salz` failed but this works

`topw` scaled the *number* of writes: at 4 it reached 58 %, at 8 and 16 it got worse
(1 % and 9 %). More writes with a bad selector simply fills the store with noise
faster — the frontier is not "writes per block".

`salz` fixed a real defect — the straight-through write weight passes the softmax
jacobian `p(δ−p) ≈ 1/n²`, and standardising salience per block raised the measured
selector gradient **104.8x** (1.46 → 153) with the forward pass unchanged to fp32
rounding (9.5e-07). It still sat at chance after 400 steps. **So the deadlock was not
gradient scale**: a loss computed at 4 positions cannot supervise a choice among 64
positions per block, however strong the gradient.

That is why admission needs its own supervision, which is §18.5.

### 18.5 The label-free signal: verified as a label, insufficient as a trainer

The 100 % above used an **oracle** label — `token ∈ {query keys}`. Unavailable to a
language model. `mqar5.py` builds the task where it is not needed: keys from a
1024-token alphabet appearing exactly twice, noise from a 32-token alphabet appearing
~16 times, so

    occurs at most 3 times  AND  recurs after a gap of 16

identifies the writable keys using **only token identity and frequency** — scoring
**precision 100 %, recall 100 %** against facts it never sees. That is a legitimate
self-supervised target, and in real text the analogue is "a rare token recurring",
which is the classic definition of something worth remembering.

What it does **not** yet do is produce high recall end-to-end:

| setting | chance | recall reached | steps |
|---|---|---|---|
| V_V = 1024 | 0.098 % | ~35-43 % | 1,700 |
| V_V = 64 | 1.56 % | ~35-48 % | 1,700 |

The gate demonstrably learns — the salience BCE falls 0.0377 → 0.0132 while recall
does not follow — so this is not the earlier deadlock. Shrinking the value alphabet
4x did not unlock it either, which rules out readout alphabet size as the bottleneck.
The plateau (~40 %, i.e. 28x to 400x chance) is **unexplained**, and it is the next
concrete puzzle rather than something to paper over.

Reading of the evidence: an **oracle** relevance signal yields 100 % at 4 M tokens;
a **label-free** one yields ~40 % while its own loss falls steadily. The difference is
information, not optimisation — knowing exactly which tokens are queries is strictly
more than knowing which tokens are rare-and-recurring, and the store is being asked to
bridge that gap on 4 supervised positions per sequence.

### 18.6 Capacity is only partly measured

| N facts | M slots | recall | note |
|---|---|---|---|
| 8 | 64 | 100.00 % | |
| 32 | 64 | 96.88 % | one key at 0 % — single-key failure, not a trend |
| ≥ 64 | 64 | **not measured** | the rotation/eviction path crashed with a device-side assert |

So the capacity law `recall ≈ min(1, M/N)` is unverified above `M`. Eviction has never
been exercised successfully, and no claim about a model holding hundreds of facts is
supported.

### 18.7 Errors in this round

1. **76 % at 262k was my harness.** `Cfg` puts the queries in the last block; I fed the
   whole sequence to plant facts, which admitted a query key into slot 4, then re-read
   with that key in two slots (one holding noise). Coin flip. `stream.py` reads before
   writing inside a block, so the model never had the bug. Corrected: 100 %.
2. **The distance sweep in `eval_final.py` was void** because noise and facts shared one
   generator, so each distance planted *different* facts. The tell was non-monotonicity
   (86 % at 4,096, 100 % at 1,024 and at 262,144). Fixed; the table is now
   within-subject on identical facts.
3. **The negative control could not fail** — it cleared `zero` before querying and
   reported 86 %. It now reports 0.00 %.
4. **`tgt` stored absolute token ids** where `cross_entropy` wanted 0-based indices:
   `Assertion 't >= 0 && t < n_classes' failed` with targets up to 1951 against 1024
   classes. `mqar3`/`mqar4` use 0-based; I broke the convention when writing `mqar5`.
5. **`refcam` 2-layer state is 128.5 KiB, not the 64.2 KiB reported** — `state_bytes()`
   counted `mems[0]` only.
6. **Stale bytecode** killed two jobs with an `AttributeError` on an attribute the file
   defines, traceback pointing at a *comment line*. `PYTHONDONTWRITEBYTECODE=1` plus a
   cache purge. **A traceback pointing at a comment is a stale-bytecode signature.**
7. **`tee -u` does not exist here** — SIGPIPE, two jobs dead in under a second. It also
   block-buffered every log, making live logs look stalled for minutes.
8. **A selftest demanded bit-exact equality** for `(hard + p) − p`, which is only exact
   to ~1e-7 in fp32. The test was wrong.

### 18.8 What is established, and what is not

**Established**: an admitted 64 KiB store holds 4 associations at 100 % across 4.2 M
tokens of distractor, with a 0.00 % negative control, constant state, verified chunk
parity, and a label-free salience predicate with 100 % precision and recall.

**Not established**: that the label-free signal trains to high recall (~40 % today);
capacity above 64 slots; eviction under a full store; anything about text; anything
about the deployed `g30` — no file in `models/` has been edited.

---

## 19. The label-free trainer was blocked by an ill-posed label, not by insufficient information

§18.5 concluded that a label-free salience signal "trains to ~40 % and is insufficient".
That conclusion was **wrong**, and the reason is a two-line property of the label that I
did not check: **the label was not a function of token identity.**

### 19.1 The defect

`mqar5.salience_label` marks a position 1 only if that position has a *later* repeat:

```python
recurs = last[row] > (ar + min_d)      # last = index of the LAST occurrence of the token
```

A key token occurs exactly twice — at its needle and at its query. So the needle is
labelled 1 and **the query occurrence of the same token is labelled 0**.

The score head is `nn.Linear(D, 1)` applied to `emb(token)`:

```python
sal = self.score(h[:, :-1]).squeeze(-1)     # h = self.emb(block)
```

No position, no context, no state — a function of token identity alone. For every key
token the training set therefore contains an **exact 50/50 split** of labels that no
function of identity can resolve. The BCE optimum is `p = 1/2`, i.e.

```
score(key token) = 0      exactly the admission threshold  peak > 0
```

The gate is then decided by numerical noise, per row, per block. That single sentence
predicts every symptom in §18.5:

| symptom | prediction of the 50/50 account |
|---|---|
| occupancy 0 at eval, 0.00 % recall at all 5 distances | coin flip landed negative on all 64 rows × 4 blocks, twice (two jobs) |
| writes do happen during training | same coin flip, 32 rows × 8 blocks, some land positive |
| recall plateaus ~40 % then degrades | occupancy wanders, so the read mixes live and dead slots |
| aux BCE 0.0377 → 0.0125 "keeps improving" | it is converging to the *ambiguous* optimum, not to a wrong answer |

### 19.2 Arithmetic confirmation, before writing any new code

The ambiguous set is 8 positions per 512-token sequence (4 needle keys at `p=1/2`,
4 query keys at `p=1/2`), each costing `ln 2 = 0.6931` at the optimum. Everything else
is separable and costs ~0. Predicted residual BCE:

$$8/512 \times \ln 2 = 0.01083$$

Job 7712 (`V_V=64`) ended at `aux = 0.0115`; job 7711 (`V_V=1024`) at `aux = 0.0125`.
Prediction is **6 % and 15 % below** the observed values, with the remainder explained by
the noise positions and by the head not being exactly at its optimum. A label-free
quantity that was genuinely improving would not settle within a few percent of
`8/512 · ln 2`.

I did not need the GPU to find this. §18.5 sat on a wrong conclusion for two jobs because
I read `aux` as evidence of learning instead of asking **what the loss's floor is**.

### 19.3 The fix: label the token, not the position

`mqar5.spread_label` — a token is salient iff it occurs at most 3 times **and** its
first-to-last span is at least 16:

```python
salient = (cnt <= max_count) & ((last - first) >= min_d)
lab[b] = salient[row]          # same label at every occurrence of the token
```

On this task that resolves to: keys appear exactly twice with a long span (1); values
appear once with span 0 (0); noise appears ~16 times (0). It is still label-free in the
sense that matters — only token identity and frequency, never query positions or targets.

`mqar5.identity_consistency(ids, lab)` counts tokens whose occurrences carry mixed
labels. `mqar5_selftest.py` asserts it is **4·B (32) for the old label** and **0 for the
new one**. The first assertion is a regression trap: it fails if anyone "fixes" the
deprecated label, which would silently invalidate the 7711/7712 post-mortem.

> [!IMPORTANT]
> The old label also passed its own `check()` with precision 100 %/recall 100 %. The
> check divided by pre-query key tokens and so never looked at the query occurrences —
> it shared the blind spot of the thing it was checking. A metric that agrees with your
> hypothesis because it uses the same assumption is not evidence.

### 19.4 Result: identical code, identical hyperparameters, only the label changed

Job 7713, `V_V=1024`, 3000 steps, 58 s:

| | job 7711 (old label) | job 7713 (spread label) |
|---|---|---|
| train accuracy, final | 22.66 % (peak 43 % at step 550) | **97.66 %** |
| occupancy printed during training | *not printed* | 4.97 of 8 possible |
| final `aux` | 0.0125 | 0.0035 |
| zeroed-read control | 0.00 % | 0.00 % |
| recall @ 1,048,576 tokens | 0.00 % (occ 0) | **100.00 %** (occ 4) |

Full distance table, job 7713, single seed, facts planted once and re-read at every
distance (within-subject):

| noise blocks | tokens | recall % | occ after facts | occ after noise |
|---|---|---|---|---|
| 4 | 256 | 100.00 | 4 | 4 |
| 64 | 4,096 | 100.00 | 4 | 4 |
| 1,024 | 65,536 | 100.00 | 4 | 4 |
| 4,096 | 262,144 | 100.00 | 4 | 4 |
| 16,384 | 1,048,576 | 100.00 | 4 | 4 |

`V_V=64` (job 7714) tracks the same trajectory in training (89 % at step 1300, occ 4.56),
so the earlier "V_V doesn't matter" reading was confounded by the same bug.

**Retraction.** §18.5's claim that the label-free signal is "insufficient as a trainer"
is withdrawn. The store learned to gate itself from a label-free predicate and then held
4 associations at 100 % across 1 M tokens of distractor with occupancy pinned at exactly
4 — i.e. **zero noise blocks admitted in 16,384 opportunities**.

### 19.5 What this does and does not establish

It establishes the label-free *trainer*. It does **not** yet establish that rarity is
identifiable without a global prior, and there is a short proof that it is not:

> At the **first** occurrence of a token `a`, any causal gate's input is a function of
> `x_{≤t}`, which contains no evidence about whether `a` will recur. Two worlds — one
> where `a` recurs at `t' > t`, one where it does not — are identical on `x_{≤t}`. The
> gate can separate them only through a prior on *identity*, i.e. a learned global
> frequency. Therefore "will this token recur" is **not** learnable from within-context
> statistics alone; the causal feature that works is **surprise under a frequency model**,
> `s_t = -log p(x_t | x_{<t})`.

That is not a defect of the mechanism, it is a statement about what the gate must be
given. Real text supplies exactly that prior (Zipf), and a language model already
computes `s_t` for free on every training step — it is the per-token loss. On `mqar5`
the alphabets make the prior trivially available, so the gate learns it as a lookup on
`emb(token)`; on text the same slot is filled by the model's own loss. This is the reason
the `g30` port should gate on **per-token loss**, not on a frequency table.

### 19.6 Errors in this round

1. **§18.5 drew a mechanism conclusion from a loss that had a floor at `8/512·ln2`.**
   Read the floor before reading the trend.
2. **`check()` validated the label with a denominator that excluded the very positions
   that made it ill-posed.** Precision/recall against a self-selected subset.
3. **`train5` never printed occupancy.** Two jobs (7711, 7712) reported "0.00 % at every
   distance, occ 0" and I filed it as a harness gap; the occupancy column was the only
   thing that could have distinguished "gate idle" from "gate wrong", and training never
   printed it. Now printed every 50 steps.
4. **Both jobs wrote `net5.pt`** and raced on the checkpoint name. Checkpoints are now
   `net5_{label}_v{V_V}.pt`.
5. **`eval7.measure` cleared `m.zero`** at entry, which would have re-run the control
   live — the identical bug as `eval_final.py` item 7 in §18.7. Caught by re-reading the
   function before submitting rather than by a failing run. `zero` is now a parameter
   applied for the whole call.

---

## 20. The 100 % was seed luck: the argmax, not the label, was the remaining defect

§19.4 reported `100.00 %` at every distance from a single seed. I then ran the grid
(4 seeds × 2 distances × a zeroed control per seed) precisely because every distance
number in this project that later proved to be an artifact had been a single-seed point
estimate. It was one again.

| seed | blocks = 4,096 (262 k tokens) | blocks = 16,384 (1.05 M tokens) | occ | per-key min |
|---|---|---|---|---|
| 7000 | 100.00 % | 100.00 % | 4 | 100 |
| 7001 | 100.00 % | 100.00 % | 4 | 100 |
| 7002 | **75.00 %** | **75.00 %** | **3** | **0** |
| 7003 | **75.00 %** | **75.00 %** | 4 | **0** |

Job 7715. Mean 87.5 %. The failure is a property of the *planted keys*, not the distance:
the same seed fails identically at 262 k and at 1.05 M, which is what fixed the diagnosis —
if it were decay or eviction it would worsen with distance.

### 20.1 Two failure modes, one cause

- **seed 7002, occ 3**: the fact block's peak score never cleared zero, so nothing was
  written. A per-token classification miss (`score(key) ≤ 0`).
- **seed 7003, occ 4, one key at 0 %**: four slots written and one dead. A slot that holds
  *something* but matches no query can only be a wrong `argmax` — the gate selected the
  **value** token (position 1) instead of the key (position 0), storing
  `(value_embedding, v(noise))`.

Both follow from the same fact about the objective: **BCE is per-position, the mechanism is
per-argmax.** A position being 0.98-probable says nothing about it beating its neighbours,
and the write takes only the winner. With 1024 key tokens and 1024 value tokens the head
reached **97.66 %** per-token accuracy and still lost a fact in half the seeds.

> [!IMPORTANT]
> "occupancy 4, one key at 0 %" is a diagnostic signature worth remembering: a lost slot
> would show occ 3, and a wiped slot would show occ 4 with *all* keys failing. Four occupied
> slots with exactly one dead entry means the contents of one slot are wrong — i.e. the
> **choice of position**, not the store.

### 20.2 The fix: a per-block margin, i.e. supervise the argmax

`train5.margin_loss` — within each block,

$$\mathcal{L}_{\text{margin}} = \mathrm{ReLU}\Big(m - \big(\max_{t \in \text{lab}} s_t - \max_{t \notin \text{lab}} s_t\big)\Big),\quad m = 2$$

skipped for blocks that hold no labelled position. That is the objective the write actually
consumes, and it is still label-free — it reuses the same spread label to say *which*
position should win, and needs no targets or query positions.

Training now reports `mg` and `occ` every 50 steps (`occ` saturates at 5.00 = 4 facts + 1
admitted query key). At step 600 of job 7716: accuracy 99.22 %, `occ` 5.00, `mg` ≈ 0.

### 20.3 Result: 8 of 8 cells at 100.00 %

| seed | 262,144 tokens | 1,048,576 tokens | occ(facts) | occ(noise) | per-key min | control |
|---|---|---|---|---|---|---|
| 7000 | 100.00 % | 100.00 % | 4 | 4 | 100 | 0.00 % |
| 7001 | 100.00 % | 100.00 % | 4 | 4 | 100 | 0.00 % |
| 7002 | **100.00 %** | **100.00 %** | 4 | 4 | 100 | 0.00 % |
| 7003 | **100.00 %** | **100.00 %** | 4 | 4 | 100 | 0.00 % |

`GRID_OK  P1 P2 P3 all hold` — worst recall over the grid 100.00 %, occupancy exactly 4 at
both checkpoints for every seed, control 0.00 % on all four seeds. Checkpoint
`net5_spread_v1024_mg.pt`, sha256 `0684472...170908`.

### 20.4 The capacity law, finally measured: `recall = min(1, M/N)`

The eviction path had never run successfully — `cap8.py` crashed with a device-side assert
above N=32 — and it was also wrong. `used.gt(0).to(long).argmax(1)` returns the **first** set
flag, so a full store evicted slot 0 forever and 63 of 64 entries were immortal. Replaced
with a monotone write counter (`nxt % SLOTS`) and `nxt += accept`.

| N facts | slots used | recall | `M/N` | control |
|---|---|---|---|---|
| 4 | 4 | 100.00 % | 100 % | 0.00 % |
| 16 | 16 | 100.00 % | 100 % | 0.00 % |
| 32 | 32 | 100.00 % | 100 % | — |
| 64 | 64 | 100.00 % | 100 % | — |
| 96 | 64 | 66.67 % | 66.7 % | — |
| 128 | 64 | 49.22 % | 50.0 % | 0.00 % |
| 256 | 64 | 24.61 % | 25.0 % | — |

`CAP_OK`, no deviation from `64/N` greater than 0.10. So above `M` the store is an **unbiased
FIFO sample**: it loses the oldest association and nothing else, the survivors keep 100 %
per-key accuracy at N=64, and partial keys do not corrupt the read. Occupancy saturates at
exactly `M` for every `N ≥ 64`, which is the O(1) claim in one column.

### 20.5 Errors in this round

1. **I reported a single-seed 100 % as if it were the result.** It was 2-of-4. The grid
   existed and I had written it; I just quoted the lucky row. Do not quote a cell, quote the
   grid.
2. **`eval7.measure` cleared `m.zero` on entry**, which would have run the "control" live —
   the identical bug as `eval_final.py` in §18.7. Caught by re-reading the function before
   submitting, not by a failing run.
3. **`cap8` asserted on the un-chunked query layout** for N > 32, and reused a mutated state
   across query chunks. The gate writes after reading inside a block, so chunk 1's write would
   have leaked into chunk 2's read. State is now cloned per chunk.

---

## 21. Correction to my own horizon claim, and the state of the port

### 21.1 The horizon arithmetic does not explain `neutral_L1024 = 0/32`

§18 and the earlier summaries said the 1024-token horizon "quantitatively explains
`both = 0/32`". It explains the **L=2048 and L=8192** failures (needles 1.9× and 7.9× beyond
the horizon) but it cannot explain the **L=1024** failure, because at L=1024 every needle is
*inside* a 1024-token horizon and recall is still 0/32 there.

That is a live contradiction and it moves the port's priorities:

| candidate cause | can it explain L=1024 = 0/32? |
|---|---|
| horizon = 1024 (top-4 writes/block) | **no** — needles are within it |
| `(k_t, v_t)` pairing | **yes** — 46.48 % vs 99.41 % in the toy |
| `salience_proj` has no objective, so the top-4 positions are arbitrary | **yes** — nothing selects the key |
| reader | no — top-4 read scored 100.00 % (A1) |

So the pairing fix is the first change to make, not a detail after the horizon fix.

### 21.2 The patch is installed, guarded, and diff-reviewed — but NOT run

`scripts/overnight/variants.py` now has an `'adm'` recipe branch. Original preserved as
`variants.py.pre_adm`. Verified with `diff`: every added line is behind
`if 'adm' in self.recipe`, and the `else` path is byte-identical to the original, so
**existing recipes behave exactly as before** — the patch is inert unless a recipe names
`adm`.

Three changes, exactly:

```python
# 1. (k_t, v_t) -> (k_t, v_{t+1})
h_v = torch.cat([h[:, 1:], h[:, -1:]], 1) if 'adm' in self.recipe else h
values = cam.v_norm(cam.v_proj(h_v))

# 2. one admitted write per block, gated by an absolute threshold
if 'adm' in self.recipe:
    best   = score.argmax(-1, keepdim=True)
    ranked = torch.zeros_like(eligible).scatter(
                 2, best, torch.ones_like(best, dtype=torch.bool)) & eligible
    top    = score.argsort(descending=True, stable=True)[..., :4].sort().values
    idx    = (top + 16 * torch.arange(n // 16, device=z.device)[None, :, None]).flatten(1)
    admit  = gate.reshape_as(eligible).gather(2, top).flatten(1).gt(cam.theta_admit)
    valid  = ranked.gather(2, top).flatten(1) & admit
else:
    ...unchanged...

# 3. theta_admit = 0.5, set in __init__ when 'adm' is in the recipe
```

Two things make this the safe version:

- **The candidate tensor keeps its `(b, n//16·4, ·)` shape**, so the Triton writer sees
  exactly the tensors it always saw — only `valid` changes. Admission needs no kernel change.
  Changing the write *count* instead would have handed the writer new shapes I have not read.
- **`ranked & eligible`**: a block with no eligible position has an all `-inf` score, and
  `argmax` on that returns index 0, which would otherwise mark an ineligible position
  admissible.

`theta_admit` is a **fixed** 0.5, not learned: 0.5 is the uninformative point of a
zero-bias sigmoid head, so the gate admits wherever the head leans positive. It is not
learned because there is still no objective for `salience_proj` (§21.3).

A 3-step smoke runner was staged as `scripts/overnight/sadm.py`. **It has not been run, no
training run was started, and no `adm` number of any kind exists.** The last thing I want to
do is quote a port result I have not measured.

### 21.3 Still missing before the port can be claimed

1. **Supervision for `salience_proj`.** It currently receives gradient only through the write
   weight and has no objective. The toy says this is not optional: BCE + per-block margin
   (`train5.margin_loss`) was the difference between 75 % on half the seeds and 100 % on all
   of them. This needs a loss term in `training.py` and a label from within-chunk token counts.
2. **Verify the smoke**, then a non-official run (1526 steps, 100 M tokens) and `metrics.evaluate`.
3. The honest target is `neutral_L1024 > 0/32` **first**. It is the one condition the horizon
   arithmetic cannot explain, so it is the cleanest test of the pairing fix in isolation.

```
# staged, not run
cd /work/ah2naqvi/caldera/arena_8k_g27
sbatch -p gpu-gen --gres=gpu:l40s:1 -t 40 -o so1.out -e so1.err \
  --wrap="/work/ah2naqvi/caldera/env/py312-cu128/bin/python -u scripts/overnight/sadm.py"
```

### 21.4 Errors in this round

1. **I asserted "the horizon explains `both = 0/32` quantitatively, independently of every
   disputed mechanism"** without checking the one condition that contradicts it — L=1024,
   which the same evaluator reports. A causal claim that is only tested where it cannot fail
   is not a causal claim.
2. **I edited a live training file** (`variants.py`) rather than adding a new module. It is
   backed up, guarded and diff-verified, but the next time the safe move is a new recipe
   module, not a patch to the file the overnight loop imports.
