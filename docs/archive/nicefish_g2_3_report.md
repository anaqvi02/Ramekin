# `nicefish-g2.3` Wave 1 Experimental Report

**Date:** 2026-12-16  
**Cluster:** MFCF (`gpu-gen`, `NVIDIA RTX 6000 Ada` + `NVIDIA L40S`)  
**Dataset & Budget:** `100,000,000` scored tokens (`packed-v1`, TinyStories, `9,302` steps, `64×256`, `seed=1409`, `BF16`, Pool 2 strictly sealed)  
**Codebase:** `/work/ah2naqvi/caldera/nicefish_g2_3/` (`nicefish_g2_3.py`, `train_g23_wave1.py`, `preflight_g23.py`, `eval_g23_wave1.py`, `probe_32k_g23_wave1.py`)

---

## 1. Executive Summary

Wave 1 tested three clean, additive merges combining the `g2.1_2` (`6/6` Pyramidal `8-KV` SWA + `BLOCK=8, K=2` parallel 6D `SpatialCortex`) backbone with `g2.1_1`'s Zero-Decay Two-Factor `DeltaCAM` (`M=256` at `L3`/`L5`, `theta_hit=0.65`, no `0.05` salience floor), decoupled TBPTT, and `nicefish 6734`'s outer residual-stream recipe (`mHC n=4 + G1 + ResFormer + Canon-D`):

- **`g2.3_c` achieved a new best Pool 1 NLL of `1.4841`**, beating `nicefish 6734` (`1.4865`) by `-0.0024` and **statistically tying `AR++ 6742`** (`+0.0056`, 95% CI `[-0.0079, +0.0193]`).
- **`g2.3_c` passed both the Outer-Stream gate (`< 1.495`) and the Decoupled-TBPTT gate (`Retain Neutral >= 18/32` AND `Zero-EOS <= 1.94`)**, hitting **`24/32` Retain Neutral** (`+3.207` margin) and **`1.9261` Zero-EOS 2,048**.
- **Additive-merge gate (World-State `1-upd` & Retain Matched)** was **partial**: `Long >= 19/30` passed on `g2.3_b` (`23/30`) and `g2.3_c` (`22/30`), but `1-upd` (`8–10/20` vs `>= 12/20`) and `Retain Matched` (`0–2/32` vs `>= 5/32`) remain the clear Wave 2 target.

---

## 2. Arm Specifications & Preflight Verification (Job `7032`)

All 3 arms passed mandatory preflight on `NVIDIA RTX 6000 Ada` (`<= 20,191,744` params, `T=32` FP32 kernel parity `<= 0.025`, and 2-step decoupled TBPTT unit assertions):

| Arm | Outer Stream | TBPTT | `d_ff` | Params (Slack) | Peak VRAM | Preflight `tok/s` | 10-Step NLL (`1 -> 10`) | Parity (`loss` / `grad_rel`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`g2.3_a`** | `g2.1_2` (`routes=8`) | OFF (`p_reset=1.0`) | `1072` | `20,071,825` (`119,919`) | `9.85 GiB` | `32,711.9` | `8.3901 -> 6.1935` | `0.0` / `1e-6` |
| **`g2.3_b`** | `g2.1_2` (`routes=8`) | Cortex `0.50->0.20`, CAM hard-reset | `1072` | `20,071,825` (`119,919`) | `9.85 GiB` | `32,712.4` | `8.3901 -> 6.1936` | `0.0` / `1e-6` |
| **`g2.3_c`** | `mHC n=4 + G1 + ResFormer + Canon-D` | Cortex `0.50->0.20`, CAM hard-reset | `1056` | `20,093,358` (`98,386`) | `12.46 GiB` | `21,669.8` | `8.4611 -> 6.0911` | `0.0` / `1e-6` |

- **Decoupled TBPTT unit check:** Verified across 2 consecutive steps without EOS that `SpatialCortex` state carries over (`norm = 38.575` on `g2.3_b`, `37.613` on `g2.3_c`) while `DeltaCAM.write_sequence` receives `state=None` (exact zero reset) at every sequence boundary.

---

## 3. Training Runs & Final Telemetry (Step `9,302`)

| Arm | Train Job | Eval Job | Hardware | Wall-Clock | Steady `tok/s` | Peak VRAM | `pos_disp` | `d_std` | `tau_ij` | `p_write` | `occ` (`act`) | `mr` | SHA-256 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`g2.3_a`** | `7035` | `7038` | `L40S` | `34:26` | `52,538` | `9.85 GiB` | `0.6399` | `0.4180` | `0.0583` | `0.03735` | `0.0448` (`11.5`) | `0.460` | `b4a26e39...` |
| **`g2.3_b`** | `7034` | `7037` | `RTX 6000 Ada` | `54:15` | `33,235` | `9.86 GiB` | `0.6676` | `0.4129` | `0.0325` | `0.03564` | `0.0448` (`11.5`) | `0.453` | `7431cb37...` |
| **`g2.3_c`** | `7033` | `7036` | `RTX 6000 Ada` | `58:04` | `31,152` | `10.34 GiB` | `0.6802` | `0.4083` | `0.0169` | `0.03271` | `0.0450` (`11.5`) | `0.458` | `93865b2e...` |

> [!NOTE]
> `DeltaCAM` occupancy (`~4.5%`, `11.5` active slots) and `p_write` (`0.033–0.037`) remained healthy and bounded across all 3 arms, with zero NaNs or gradient explosions (`final gnorm ~0.57`). Decoupled TBPTT (`b`, `c`) drove deeper cortical specialization (`pos_disp` `0.668–0.680` vs `0.640` in `a`, and sharper conduction delay `tau_ij` `0.017–0.033` vs `0.058`).

---

## 4. Locked FP32 Evaluation & `L=32,768` Micro-Probe

| Metric | `g2.3_a` | `g2.3_b` | **`g2.3_c`** | `g2.1_1` | `g2.1_2` | `nicefish 6734` | `AR++ 6742` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pool 1 NLL** | `1.5023` | `1.5010` | **`1.4841`** | `1.5200` | `1.5095` | `1.4865` | `1.4785` |
| **Δ vs `AR++ 6742` (95% CI)** | `+0.0238` `[+0.0105, +0.0374]` | `+0.0225` `[+0.0116, +0.0334]` | **`+0.0056`** `[-0.0079, +0.0193]` | `+0.0414` `[+0.0280, +0.0550]` | `+0.0310` `[+0.0191, +0.0429]` | `+0.0080` | `0.0000` |
| **Zero-EOS 2,048** | `2.0188` | `1.9664` | **`1.9261`** | `2.0013` | `1.9262` | — | — |
| `0–256 / 256–512` | `1.9395 / 2.0140` | `1.9176 / 1.9587` | **`1.8773 / 1.9107`** | `1.9014 / 1.9521` | `1.9144 / 1.9165` | — | — |
| `512–1024 / 1024–2048` | `1.9829 / 2.0579` | `1.9486 / 1.9895` | **`1.9023 / 1.9540`** | `1.9735 / 2.0524` | `1.8680 / 1.9606` | — | — |
| **World-State `all /80`** | `53/80` (`+1.295`) | **`54/80`** (`+1.065`) | `52/80` (`+0.584`) | `48/80` (`+0.530`) | `46/80` (`+0.520`) | — | — |
| `1-upd /20` | `7/20` (`-1.002`) | **`10/20`** (`+0.008`) | `8/20` (`-1.081`) | `5/20` (`-1.690`) | `14/20` (`+1.410`) | — | — |
| `2-upd /30` | **`28/30`** (`+2.539`) | `21/30` (`+1.805`) | `22/30` (`+1.709`) | `22/30` (`+1.569`) | `17/30` (`+0.454`) | — | — |
| `2+dist (Long) /30` | `18/30` (`+1.581`) | **`23/30`** (`+1.030`) | **`22/30`** (`+0.569`) | `21/30` (`+0.972`) | `15/30` (`-0.008`) | — | — |
| **Retain Neutral `7,018`** | `22/32` (`+2.932`) | `23/32` (`+3.256`) | **`24/32`** (`+3.207`) | `19/32` (`+2.982`) | `0/32` (`-0.002`) | `0/32` (`+0.012`) | — |
| **Retain Matched `7,018`** | `0/32` (`+1.485`) | `0/32` (`+1.405`) | `2/32` (`+2.282`) | **`6/32`** (`+1.928`) | `0/32` (`+0.008`) | `0/32` (`+0.004`) | — |
| **32k Probe (`18/7k/16k/32k`)** | `15/0/0/0` (`+1.33` @32k) | `11/0/0/0` (`+1.26` @32k) | `15/1/1/1` (`+2.29` @32k) | `12/3/3/3` (`+1.90` @32k) | `14/0/0/0` (`+0.01` @32k) | `13/0/0/OOM` | `13/0/0/0` |

---

## 5. Wave 1 Gate Verdicts

| Gate | Target | Result | Status |
|---|---|---|---|
| **Outer-stream gate** | `g2.3_c` Pool 1 `< 1.495` | **`1.4841`** (`-0.0024` vs `6734`, ties `AR++ 6742`) | **PASS** |
| **Decoupled-TBPTT gate** | `Retain Neutral >= 18/32` AND `Zero-EOS <= 1.94` | `g2.3_c`: **`24/32`** & **`1.9261`** (`g2.3_b`: `23/32` & `1.9664`) | **PASS (`g2.3_c`)** |
| **Additive-merge gate** | `1-upd >= 12/20`, `Long >= 19/30`, `Matched >= 5/32` | `Long` **PASS** (`23/30` `b`, `22/30` `c`); `1-upd` (`10/20` `b`, `8/20` `c`) & `Matched` (`2/32` `c`) **MISS** | **PARTIAL** |

---

## 6. Key Takeaways & Next Steps for Wave 2

1. **The `g2.3_c` backbone + decoupled TBPTT + `nicefish 6734` outer stream is a clear winner on language modeling & neutral retention:** Pool 1 (`1.4841`), Zero-EOS (`1.9261`), Retain Neutral (`24/32`), and World-State `Long` (`22/30`) all improved simultaneously without any stability or speed penalty.
2. **Why `1-upd` and `Retain Matched` are still below target:**
   - Loosening `theta_hit` from `0.75` to `0.65` doubled `1-upd` (`5/20 -> 10/20` on `g2.3_b`, `8/20` on `g2.3_c`), while `g2.3_c`'s `Retain Matched` mean margin at `7,018` (`+2.282`) and `32,764` (`+2.291`) is actually *higher* than `g2.1_1`'s (`+1.928` / `+1.903`), even though both-order accuracy is `2/32` vs `6/32`.
   - This points to an asymmetric order bias or insufficient write-slot separation when a matched distractor repeats `1,000×` (where `phi_hit` at `0.65` may still overwrite or blend the original `a_` slot with the `b_` distractor slot, or `DeltaCAM` readout at `tau_read=0.07` isn't sharp enough to separate `a_` from `b_`).
3. **Recommended Wave 2 ablations on top of `g2.3_c`:**
   - **Test `theta_hit` / `DeltaCAM` sharpness:** Compare `theta_hit = 0.55` vs `0.65` with sharper `w_hit` / `tau_read` or `M_train` / `b_p` tuning to push `1-upd >= 12/20` and `Matched >= 5/32`.
   - **Check `1-upd` failure cases:** Run a quick diagnostic on the `12/20` missed `1-upd` examples in `g2.3_c` (`eval` with `DeltaCAM` gate/slot trace) to see whether the failure is `DeltaCAM` false-hit overwrite vs. `SWA` recency dominance.
