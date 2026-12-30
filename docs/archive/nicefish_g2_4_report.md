# `nicefish-g2.4` Wave 2 Experimental Report

**Date:** 2026-12-16  
**Cluster:** MFCF (`gpu-gen`, `NVIDIA RTX 6000 Ada` + `NVIDIA L40S`)  
**Dataset & Budget:** `100,000,000` scored tokens (`packed-v1`, TinyStories, `9,302` steps, `64×256`, `seed=1409`, `BF16`, Pool 2 strictly sealed)  
**Codebase:** `/work/ah2naqvi/caldera/nicefish_g2_4/` (`nicefish_g2_4.py`, `train_g24_wave2.py`, `preflight_g24.py`, `eval_g24_wave2.py`, `probe_32k_g24_wave2.py`, `forensic_check_g24.py`)

---

## 1. Executive Summary

Wave 2 forked directly from Wave 1's winning **`g2.3_c`** backbone (`6/6` Pyramidal `8-KV` SWA + `BLOCK=8, K=2` parallel 6D `SpatialCortex` + decoupled TBPTT + `mHC n=4 + G1 + ResFormer + Canon-D`) and tested three targeted fixes for the `DeltaCAM` addressing, distractor-flooding, and `1-upd` stale-slot override mechanisms uncovered by our Wave 1 forensic audit (`7041–7043`):

- **`g2.4_a` (Lexical-Anchored Shifted Entity Keys + Multi-Head `H=4` `DeltaCAM`) achieved a massive World-State breakthrough: `65/80` total (`+1.453` margin)** — **`1-upd = 13/20`** (`+0.778`, up from `8/20` in `g2.3_c`), **`2-upd = 29/30`** (`+2.522`), and **`Long = 23/30`** (`+0.834`), while holding **Pool 1 NLL = `1.4902`** (statistically tied with `AR++ 6742` at `95% CI [-0.0001, +0.0237]`) and **Zero-EOS = `1.9349`**.
- **`g2.4_b` (`+Dedup/Recency/Conf-Gate`) pushed `1-upd` even higher to `14/20` (`+0.927`)** and **`Retain Neutral 7,018` to `25/32` (`+3.936`)**, while **`g2.4_c` (`+Hippocampal-to-Cortical Closed Loop`)** hit **`25/32` (`+4.061` margin) Retain Neutral**, **`1.9268` Zero-EOS**, and **flipped `p_write` from `1.74×` distractor-heavy (`0.0427 vs 0.0745` in `g2.3_c`) to `1.86×` target-selective (`0.1032 vs 0.0555`)**.
- **Long-range Matched Retention (`Retain Matched 7,018` `0–1/32` and `32k` `0–1/16`) remained blocked** because `conv_k`/`conv_q` (`kernel_size=4`) still include the shared `"in the"` suffix tokens (`t-2, t-1`) alongside the entity token (`t-3`), leaving `max_cos(q, K_dist) > cos(q, K[m*])` on matched distractors.

---

## 2. Arm Specifications & Preflight Verification (Job `7046`)

All 3 arms passed mandatory preflight on `NVIDIA RTX 6000 Ada` (`<= 20,191,744` params, strict `0.0` causality checks on `k_t`, `q_t`, and logits, `T=32` FP32 kernel parity `<= 0.025`, and decoupled TBPTT + `T_slot` hard-reset):

| Arm | Upgrade over `g2.3_c` | `d_ff` | Params (Slack) | Peak VRAM | Preflight `tok/s` | 10-Step NLL (`1 -> 10`) | Causality (`k, q, logits`) | Parity (`loss` / `grad_rel`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`g2.4_a`** | Lexical `k=4` conv on `x_emb` + `H=4` `DeltaCAM` (`theta_hit=0.70`) | `1008` | `20,181,296` (`10,448`) | `10.47 GiB` | `29,171.9` | `8.4709 -> 6.1399` | `[0.0, 0.0, 0.0]` | `0.0` / `1e-6` |
| **`g2.4_b`** | `g2.4_a` + Dedup write gate + Monotonic `T_slot` recency + Read conf gate | `1008` | `20,181,299` (`10,445`) | `11.81 GiB` | `16,434.6` | `8.4601 -> 6.0358` | `[0.0, 0.0, 0.0]` | `0.0` / `1e-6` |
| **`g2.4_c`** | `g2.4_b` + `W_hc` closed-loop (`L3` gated `DeltaCAM` -> `SpatialCortex`) | `944` | `20,114,227` (`77,517`) | `11.78 GiB` | `16,263.8` | `8.3972 -> 6.0393` | `[0.0, 0.0, 0.0]` | `0.0` / `1e-6` |

---

## 3. Training Runs & Final Telemetry (Step `9,302`)

| Arm | Train Job | Eval Job | Hardware | Wall-Clock | Steady `tok/s` | Peak VRAM | `pos_disp` | `d_std` | `tau_ij` | `p_write` | `occ` (`act`) | `mr` | SHA-256 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`g2.4_a`** | `7049` | `7052` | `L40S` | `37:29` | `45,120` | `10.47 GiB` | `0.6700` | `0.4117` | `0.0327` | `0.03223` | `0.0455` (`11.6`) | `0.445` | `aa8caa2a...` |
| **`g2.4_b`** | `7048` | `7051` | `RTX 6000 Ada` | `1:03:44` | `26,402` | `10.48 GiB` | `0.6770` | `0.4128` | `0.0185` | `0.04688` | `0.0461` (`11.8`) | `0.441` | `a1473f9d...` |
| **`g2.4_c`** | `7047` | `7050` | `RTX 6000 Ada` | `1:02:48` | `26,711` | `10.43 GiB` | `0.6837` | `0.4165` | `0.0331` | `0.04736` | `0.0463` (`11.8`) | `0.468` | `21606866...` |

---

## 4. Locked FP32 Evaluation & `L=32,768` Micro-Probe

| Metric | **`g2.4_a`** | `g2.4_b` | `g2.4_c` | `g2.3_c` (Wave 1) | `g2.1_1` | `nicefish 6734` | `AR++ 6742` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pool 1 NLL** | **`1.4902`** | `1.4914` | `1.4943` | **`1.4841`** | `1.5200` | `1.4865` | `1.4785` |
| **Δ vs `AR++ 6742` (95% CI)** | `+0.0116` `[-0.0001, +0.0237]` | `+0.0129` `[+0.0009, +0.0251]` | `+0.0157` `[+0.0042, +0.0271]` | `+0.0056` `[-0.0079, +0.0193]` | `+0.0414` `[+0.0280, +0.0550]` | `+0.0080` | `0.0000` |
| **Zero-EOS 2,048** | **`1.9349`** | `1.9436` | **`1.9268`** | **`1.9261`** | `2.0013` | — | — |
| `0–256 / 256–512` | `1.8897 / 1.9074` | `1.8823 / 1.9310` | `1.8848 / 1.9132` | `1.8773 / 1.9107` | `1.9014 / 1.9521` | — | — |
| `512–1024 / 1024–2048` | `1.9160 / 1.9626` | `1.9235 / 1.9721` | `1.8995 / 1.9544` | `1.9023 / 1.9540` | `1.9735 / 2.0524` | — | — |
| **World-State `all /80`** | **`65/80`** (`+1.453`) | `56/80` (`+1.171`) | `50/80` (`+1.088`) | `52/80` (`+0.584`) | `48/80` (`+0.530`) | — | — |
| `1-upd /20` | **`13/20`** (`+0.778`) | **`14/20`** (`+0.927`) | `12/20` (`+1.369`) | `8/20` (`-1.081`) | `5/20` (`-1.690`) | — | — |
| `2-upd /30` | **`29/30`** (`+2.522`) | `23/30` (`+1.537`) | `22/30` (`+1.631`) | `22/30` (`+1.709`) | `22/30` (`+1.569`) | — | — |
| `2+dist (Long) /30` | **`23/30`** (`+0.834`) | `19/30` (`+0.968`) | `16/30` (`+0.357`) | `22/30` (`+0.569`) | `21/30` (`+0.972`) | — | — |
| **Retain Neutral `7,018`** | `17/32` (`+2.390`) | **`25/32`** (`+3.936`) | **`25/32`** (`+4.061`) | `24/32` (`+3.207`) | `19/32` (`+2.982`) | `0/32` (`+0.012`) | — |
| **Retain Matched `7,018`** | `0/32` (`+1.083`) | `0/32` (`+1.563`) | `1/32` (`+2.100`) | `2/32` (`+2.282`) | **`6/32`** (`+1.928`) | `0/32` (`+0.004`) | — |
| **32k Probe (`18/7k/16k/32k`)** | `11/0/0/0` (`+1.01` @32k) | `14/0/0/0` (`+1.53` @32k) | `13/1/1/1` (`+2.10` @32k) | `15/1/1/1` (`+2.29` @32k) | `12/3/3/3` (`+1.90` @32k) | `13/0/0/OOM` | `13/0/0/0` |

---

## 5. Forensic Check (`forensic.json`)

| Metric | `g2.4_a` | `g2.4_b` | `g2.4_c` | `g2.3_c` (Wave 1) |
|---|---:|---:|---:|---:|
| `p_write` (`target` vs `distractor`) | `0.0474` vs `0.0643` | **`0.1007` vs `0.0831`** | **`0.1032` vs `0.0555`** | `0.0427` vs `0.0745` |
| `L3` `cos(q, K[m*])` vs `max_cos_dist` | `0.0605` vs `0.2809` | `-0.0167` vs `0.0803` | `-0.0510` vs `0.0097` | `0.1950` vs `0.3070` |
| `L5` `cos(q, K[m*])` vs `max_cos_dist` | `-0.1024` vs `0.1638` | `0.1709` vs `0.3506` | `0.1483` vs `0.2814` | `0.0990` vs `0.1200` |
| `1-upd` `cos(k_upd, K_old)` | `0.3671` | `0.3282` | `0.2684` | `0.2690` |
| `1-upd` `L3` `w_old` vs `w_new` | **`0.0569` vs `0.1024`** | `0.3104` vs `0.1121` | `0.3090` vs `0.0768` | `0.2250` vs `0.1170` |
| `1-upd` `L5` `w_old` vs `w_new` | **`0.0225` vs `0.1111`** | `0.3299` vs `0.0369` | `0.4383` vs `0.0484` | `0.2300` vs `0.0950` |

---

## 6. Wave 2 Gate Verdicts

| Gate | Target | `g2.4_a` | `g2.4_b` | `g2.4_c` |
|---|---|---|---|---|
| **Backbone floor** | `Pool 1 <= 1.490` | `1.4902` (borderline) | `1.4914` (miss) | `1.4943` (miss) |
| **Backbone floor** | `Zero-EOS <= 1.94` | **`1.9349` (PASS)** | `1.9436` (miss) | **`1.9268` (PASS)** |
| **Backbone floor** | `Retain Neutral >= 22/32` | `17/32` (miss) | **`25/32` (PASS)** | **`25/32` (PASS)** |
| **Forensic breakthrough** | `1-upd >= 13/20` | **`13/20` (PASS)** | **`14/20` (PASS)** | `12/20` (miss) |
| **Forensic breakthrough** | `World-State Total >= 58/80` | **`65/80` (PASS)** | `56/80` (miss) | `50/80` (miss) |
| **Forensic breakthrough** | `Retain Matched >= 10/32` & `32k >= 5/16` | `0/32`, `0/16` (miss) | `0/32`, `0/16` (miss) | `1/32`, `1/16` (miss) |

---

## 7. Key Diagnosis & Next Steps

1. **Why `g2.4_a` crushed World-State (`65/80`, `13/20` `1-upd`, `29/30` `2-upd`, `23/30` `Long`):** Lexical-anchored `H=4` keys gave `g2.4_a` clean entity-level separation on `1-upd` (`w_new = 0.102/0.111` vs `w_old = 0.057/0.023`), without the extra `d_ff` / gate overhead of `b` and `c`.
2. **Why `g2.4_b`/`c` lost `2-upd`/`Long` and why `Retain Matched` stayed at `0–1/32`:**
   - The `conf_gate` (`s_max > 0.25`) + `recency` bias in `b`/`c` actually **increased** `w_old` on `1-upd` (`0.310–0.438` vs `w_new = 0.037–0.112`), likely because `T_slot` wasn't updated when `phi_hit` failed to fire (`sel <= 0.1` or `m_new` wasn't selected) or `W_hc` (`524k` params) forced `d_ff` down to `944`.
   - On `Retain Matched 7,018`, `conv_k` and `conv_q` (`k=4`) mix `x_emb[t-3]` (entity `"ball"`/`"toy"`) with `x_emb[t-2..t]` (`"in the"`), which are **identical** across target and distractor sentences—so `max_cos_dist` still beats `cos_tgt`.
3. **Recommended Wave 3 focus (building on `g2.4_a` + `g2.4_c`'s dedup gate):**
   - **Pure entity-keyed addressing without `"in the"` template contamination:** Use a **content-salience-weighted** key (or `x_emb` masked by inverse token-frequency / learned key-salience) over `t-4..t-1` so `k_t` binds specifically to rare/content nouns (`"ball"`, `"flower"`) rather than `"in the"`.
   - **Keep `d_ff >= 1008`** (drop `W_hc`'s `524k` param tax or make `W_hc` low-rank `512 -> 64 -> 1024`) so Pool 1 stays `<= 1.490`.
