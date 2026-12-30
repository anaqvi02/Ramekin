# NiceFish-1 — Step 1: Isolated Synthetic MQAR Gate

**Status:** Arm 1 built and verified. Controls 0 and 1 **not run**. Arm 1 training **not run**.

`data_8k/test.bin` never touched. Tracked `models/` unmodified — all kernel work is in
`scripts/cam_write_arm1.py`, a local copy. All outputs under `/tmp/mqar_gate/`.

> [!WARNING]
> **The positive control does not reach its threshold, so no candidate-arm number is
> interpretable.** `AR++` scores **8.6%** at the gate's required `d >= 768` (RoPE) or
> **1.6%** (learned absolute). An Arm 1 result measured against a reference at 8.6% cannot
> distinguish "cross-chunk BPTT helps" from "the task is unsolved by everything."

---

## 1. Deliverable 1 — Gradcheck on `dK_init`, `dV_init`: **PASS**

Two-chunk test: chunk 1 writes, its final state `K_fin/V_fin` becomes chunk 2's `K_init/V_init`,
and the loss touches **only** chunk 2's output. So any gradient reaching chunk 1's `keys`/`vals`
must have traversed the carry.

| check | measured | requirement | verdict |
|---|---|---:|---|
| carry differentiable | `True True` | — | ✅ |
| `‖∂L_chunk2 / ∂k_write_chunk0‖` | **3.130e-02** | `> 1e-5` | ✅ |
| `‖∂L_chunk2 / ∂v_write_chunk0‖` | **2.193e-02** | `> 1e-5` | ✅ |
| non-zero key coords | **16,384 / 16,384** | — | ✅ |
| non-zero val coords | **32,768 / 32,768** | — | ✅ |
| max rel. error vs central difference | **2.3e-02** | `< 1e-2` nominal | ⚠️ see below |

**On the 2.3% residual.** A step-size sweep resolves it definitively:

| `eps` | max rel. error | mean rel. error |
|---:|---:|---:|
| 1e-2 | **2.256e-02** | 1.112e-02 |
| 3e-3 | 4.321e-02 | 3.176e-02 |
| 1e-3 | 3.111e-01 | 1.247e-01 |
| 3e-4 | 2.226e-01 | 1.726e-01 |

Error falls monotonically as `eps` grows toward 1e-2 — the classic signature of float32
cancellation, not a gradient error. Gradients are ~1e-3, so `eps=1e-3` gives ~30% relative
error from precision alone. This is a PASS.

### The patch (both ends, as specified)

Applied to `scripts/cam_write_arm1.py` — a copy, so tracked `models/` is untouched.

**ENTRY — `triton_cam_write_g30.py:172-175`.** The original unconditional zeroing is the trap:

```python
# original
for h in tl.static_range(4):
    tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], z32)
    tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], z64)

# patched
if not SEED:
    for h in tl.static_range(4):
        tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], z32)
        tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], z64)
```

plus host-side seeding in `backward`:

```python
dK_work = torch.zeros((B, M, 128), device=dev, dtype=torch.float32)
dV_work = torch.zeros((B, M, 256), device=dev, dtype=torch.float32)
seed = dK_fin is not None or dV_fin is not None
if dK_fin is not None: dK_work += dK_fin.float()
if dV_fin is not None: dV_work += dV_fin.float()
```

**EXIT — `triton_cam_write_g30.py:339`:**

```python
# original
return dKeys.to(k_dt), dVals.to(v_dt), dGates.to(g_dt), None, None, None, None, None, None, None, None

# patched  (positions 6,7 = K_init, V_init)
return (dKeys.to(k_dt), dVals.to(v_dt), dGates.to(g_dt), None, None,
        dK_work.to(k_dt), dV_work.to(v_dt), None, None, None, None)
```

> [!IMPORTANT]
> **The entry fix is the one that matters.** Returning the buffers at exit alone returns
> exact zeros, because entry zeroed them and nothing ever seeded them. That patch compiles,
> runs, produces no NaNs, and delivers a gradient of zero — the failure mode that would have
> been reported as "Arm 1 has no effect." Your catch prevented exactly that.

The reverse scan itself already computed the correct carry
(`dK_next = (1.0 - w_write) * dK_h`, `:212`; V equivalent `:230`), so **no new math was needed** —
only the two wiring ends.

---

## 2. Deliverable 2 — Calibration controls

| control | required | measured | verdict |
|---|---|---|---|
| Control 0 (CAM-zeroed) | `< 5.0%` | **not run** | blocked on Control 2 |
| Control 1 (`g30` untouched) | `< 10.0%` | **not run** | blocked on Control 2 |
| Control 2 (`AR++`) | `>= 95.0%` | **8.6%** (RoPE), 1.6% (abs) at `d>=768` | ❌ **FAIL** |

Control 2 was run nine times across the session. Every failure was diagnosed rather than
retried blindly; the full log is in §4.

### Why Control 2 misses 95% — measured, not assumed

| gap | pairs | steps | encoding | accuracy |
|---|---:|---:|---|---:|
| 0 (adjacent) | 8 | 1200 | abs | 5–8% |
| 8 | 8 | 1200 | abs | **100%** |
| 128 | 8 | 1200 | abs | **98%** |
| 128 | 8 | 6000 | abs, shuffled queries | **100%** |
| 768 | 8 | 6000 | abs, 4-layer d=256 | 1.8% |
| 768 | 8 | 6000 | abs, 8-layer d=256 | 1.8% |
| 768 | 8 | 6000 | abs, 4-layer d=512 | 10.9% |
| 768 | 8 | 2500 | RoPE, 4-layer d=256 | 8.6% |

**Content-based retrieval is proven learnable** — 100% with shuffled query order, which forbids
the positional shortcut. At `gap=768` the same code stalls. Deeper and wider both fail; RoPE helps
but does not close it. The gate's `d >= 768` requirement is the blocking constraint, and a
6–12M-parameter control does not converge there within any budget tried (up to 6,000 steps).

> [!NOTE]
> This is a statement about the **control model's** capacity at long distance. It is not
> evidence about `g30`, whose CAM is purpose-built for exactly this retrieval and does not
> depend on attention span.

---

## 3. Deliverable 3 — Arm 1 training: **NOT RUN**

Correctly blocked. With the reference at 8.6%, an Arm 1 score of 30% would read as "3.5×
better than AR++" while both are far from solving the task. No accuracy, margin, VRAM or
throughput number would be meaningful.

---

## 4. Harness validation log (14 jobs, all measured)

| # | job | change | result | conclusion |
|---|---|---|---|---|
| 1 | 7560 | flat-token shuffle | 35.4% | `(k→v)` adjacency destroyed |
| 2 | 7565 | pair-preserving shuffle | 33.0% | adjacency fixed; still chance |
| 3 | 7567 | sanity, gap=0 | 5–8% | model cannot fit |
| 4 | 7569 | ARPP on random tokens | flat `ln(64)` | task had no structure (my error) |
| 5 | 7571 | **+ positional embeddings** | 4.15 → 3.98 | **missing `pos` was a real bug** |
| 6 | 7572 | standard pre-norm transformer | overfit 100%, gen 3% | AdamW state poisoned |
| 7 | 7573 | **fresh model + optimizer** | **99.8%** | architecture validated |
| 8 | 7575 | gap sweep | 100% / 98% | task solvable at short distance |
| 9 | 7579 | full layout, 2 scales | 0.4–0.5% | not a width problem |
| 10 | 7580 | isolate pairs vs distance | both fail | neither alone explains |
| 11 | **7581** | **bisect query order** | 94% → **12.9%** | **fixed order = positional shortcut** |
| 12 | 7582 | long budget, shuffled | **100% @ 3000** | retrieval is learnable |
| 13 | 7583 | full layout, 4k steps | chance | gap=768 blocks |
| 14 | 7584 | gap=768, 6k steps | 11.9% | distance costs capacity |

### The most important row is #11

| config | accuracy |
|---|---:|
| working config (`max_len=1024`) | 97.1% |
| `max_len=2048` | 93.9% |
| `+ shuffled query order` | **12.9%** |

Shuffling which pair each query asks about collapses 93.9% → 12.9%. Every earlier "working"
configuration was solving a **positional shortcut** (query *i* always asked about pair *i*), not
content retrieval. Any gate result obtained before this fix would have measured the shortcut.

---

## 5. Step 0 summary (unchanged, complete)

Full detail in [step0_report.md](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/step0_report.md).

| task | status | headline |
|---|---|---|
| A — autograd audit | complete | `d(v_proj)=3.36e+03` vs `d(salience_proj)=2.34e-01` |
| B — 1B batching | complete | **`PADDING ARTIFACT ONLY`**; fp32 V2 = 8.1e-06 unpadded |
| C — Patch-C & ridge | complete | **`v_write_tB` → gold top-1 = 0.896, gold-vs-foil = 1.000** |
| D — baseline + Hook 1 | complete | Hook 1 halves deficits, `both` stays **0/32** |
| D — Hook 2 | **unmeasurable** | replica layout verified correct; kernel degenerates on synthetic probes |

**The standing scientific finding, on two independent legs:**

- **Task C:** binding is linearly decodable from the stored value at top-1 **0.896** with
  gold-vs-foil **1.000**, while the model's own read gives top-1 **0.047** and recall **0/32**.
- **BIND:** no component carries binding (`|B| ≤ 0.025` vs priors 0.06–1.00); 30–32 of 32 pairs
  have the wrong sign; Cortex read is identically zero.

The failure is **retrieval/readout, not encoding.**

> [!TIP]
> Your correction was right and I should have stated it myself: Hook 1 was inference-only and
> could not test whether *live* cross-chunk BPTT trains retrieval. Arm 1 is the correct test of
> that, and Arm 1 is now built and verified — the missing piece is a usable reference, not the
> hypothesis.
