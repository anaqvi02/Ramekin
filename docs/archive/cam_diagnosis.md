# Why CAM Died & How G2.8 Works at Long Context

This diagnosis synthesizes direct checkpoint audits, step-by-step training gradient traces, and controlled long-context ablations on `g27.pt` and `g28.pt` (`jobs 7394, 7396, 7397`).

---

## 1. Why CAM Died: A 4-Step Absorbing Collapse

In both `g27.pt` and `g28.pt`, CAM converged to a **zero-occupancy dead-memory fixed point**:

| Parameter | Init (step 0) | Trained `g27.pt` | Trained `g28.pt` | Effect |
|---|---:|---:|---:|---|
| `cam.theta_novel` | `0.3500` | `1.0226` | `1.0152` | Novelty gate capped at `<= 0.43` even for `err_t = 1` |
| `cam.salience_proj.bias` | `-4.500` | `-4.595` | `-4.596` | Max `gate ≈ 0.014` (needs `> 0.040` to admit) |
| `cam.r_gates` | `[0.0, 0.0]` | `[+0.125, -0.064]` | `[-1.131, -1.208]` | Read gate pushed shut (`sigmoid ≈ 0.23–0.24` in G2.8) |
| Readable slots (`used >= 0.5`) | `175.4 / 256` (step 1) | **`0.00 / 256`** | **`0.00 / 256`** | Reader masks all slots; CAM output = `0` |
| All CAM parameter grads | nonzero | **`0.0` exact** | **`0.0` exact** | Permanent dead zone — cannot self-recover |

### Exact causal chain observed in `cam_traj` (`job 7396`) and `cam_diag` (`job 7394`)

1. **Step 0 blasts untrained noise into the residual stream (`r_gates = 0.0 → sigmoid = 0.5`):**
   - At step 1, `175.4 / 256` slots are admitted (`249.7 / 256` by step 20), and `triton_cam_read` injects `read_rms = 0.169 → 0.372` of random `v_proj` + `out_projs` noise into layers 2–5.
2. **Short-term gradient immediately punishes admission and reading (`steps 5–75`):**
   - Because random reads hurt cross-entropy (`CE`), `dL/d(w_write) > 0` at every step.
   - In `_cam_write_bwd_kernel`, `dL/d(theta_novel) = -d_err_t < 0` (`-0.00015` at step 5, `-0.00150` at step 20), so AdamW monotonically pushes `theta_novel` **up** (`0.3500 → 0.3537` by step 75, eventually `> 1.015`).
   - Simultaneously, `dL/d(r_gates) > 0` (`+0.0193, +0.0223` at step 10), pushing `r_gates` **down**.
   - Meanwhile, the auxiliary penalty `.05 * relu(mean(gate) - 0.008)^2` keeps `salience_proj.bias` pinned near `-4.5` (`gate ≈ 0.011`).
3. **Once `theta_novel > 1.0` and `gate < 0.04`, `sel = phi_admit < 0.1` everywhere:**
   - In `triton_cam_write.py`, `used = min(used + (sel > 0.1), 1.0)` **never flips from `0` to `1`**.
   - In `triton_cam_read.py`, `used < 0.5` masks all slots to `-inf` and returns `0.0`.
   - Even when `theta_novel` is forced back to `0.35` on `g28.pt`, `1k` NLL worsens (`3.2867 → 3.3051`), `r_gates` gets pushed shut (`+0.0170`), and `theta_novel` gets a `65×` stronger gradient (`-0.01525`) to re-close.
4. **Even if admission stayed open, three structural flaws block associative recall:**
   - **85% write attenuation on admission:** `V_new = w_write * vt` where `w_write = sig_pt * sig_nov`. At `gate ≈ 0.014`, `sig_pt = sigmoid(20 * (0.014 - 0.10)) = 0.152`, shrinking stored values by `~7×` (and keys are L2-normalized while values are not).
   - **Hard `used >= 0.5` step threshold:** `used` is non-differentiable (`(sel > 0.1)`). Once below `0.1`, zero gradient reaches `v_proj`, `w_lex`, `k_ctx_proj`, `q_ctx_projs`, `out_projs`, or `r_gates`.
   - **Cross-chunk `detach()`:** In `g27.py`, `cam` state is detached every `256` tokens, so any retrieval beyond `256` tokens receives **zero** direct gradient to the writer's keys, values, or salience gate.

---

## 2. How G2.8 Performed at Long Distances Without CAM (`job 7397`)

On 8 long Val-Dev documents (`>= 32,768` tokens, `g28_long_ablation.py`), removing each state component isolates where G2.8's `16k–32k` NLL (`3.1603` overall vs AR++ `3.1895`) actually comes from:

| Position | Intact G2.8 | Reset Cortex (`no_cort`) | Swap Cortex (`swap_cort_16k`) | Reset Local (`no_local`) |
|---|---:|---:|---:|---:|
| `0–4k` | `3.0369` | `+0.0091` | `+0.0000` | **`+0.1718`** |
| `4k–8k` | `3.0900` | `+0.0123` | `+0.0000` | **`+0.1987`** |
| `8k–16k` | `3.1170` | `+0.0097` | `+0.0000` | **`+0.1944`** |
| `16k–32k` | `3.0321` | `+0.0088` | **`+0.0445`** | **`+0.2203`** |

**What this proves:**
1. **Local SWA + Canon (`144` tokens) does the heavy lifting (`+0.2203` NLL when removed at `16k–32k`):** Most predictable prose structure sits inside `128` tokens, and unlike AR++ (whose global RoPE was only trained to `8,192` and degrades past `16k`), G2.8's local SWA never extrapolates out of distribution.
2. **SpatialCortex genuinely carries document-specific state at `16k–32k`:** Resetting Cortex costs `+0.0088` NLL, and swapping it with another document's Cortex costs **`+0.0445` NLL**. However, Cortex is an 8-token pooled fast-weight summary (`64` neurons) — it captures **smooth document topic/register**, not **exact entity-value bindings** (`0/32` on associative recall).

---

## 3. How We Want CAM to Work Instead (Targeted Fixes)

To turn CAM from a dead module into a genuine long-range associative memory without breaking NLL:

1. **Zero-init read projection / tiny `r_gates` (`-4.0` instead of `0.0`):** Start `sigmoid(r_gates) ≈ 0.018` (or zero-init `out_projs`) so random early CAM reads do not corrupt early-training NLL and trigger the panic shutdown of `theta_novel`.
2. **Fix or bound `theta_novel` + remove the `sel > 0.1` dead zone:**
   - Clamp `theta_novel <= 0.65` (or keep it fixed at `0.35`) so the optimizer cannot permanently seal the bank.
   - Replace the hard `(sel > 0.1)` binary `used` flag with either soft `used = min(used + sel, 1.0)` (or admit top-`k` slots unconditionally when free slots exist) so `used` never collapses to zero everywhere.
3. **Eliminate admission attenuation on `V`:** When writing to an **empty** slot (`used < 0.5`), write `V_new = vt` directly (full value, gated by read/salience rather than attenuating `V` by `0.15×` on write).
4. **Give the writer cross-chunk gradient signal:** Detaching `K, V` every `256` tokens starves long-range key/value alignment; either train with longer chunks / occasional `1k–2k` unrolled BPTT windows for CAM writes, or add a small auxiliary self-supervised key-value reconstruction / contrastive loss on distant repeated entities inside the chunk/document.
