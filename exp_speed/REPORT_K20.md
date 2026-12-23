# Kernel 2.0 — Verified Optimization Report (NiceFish-1 / G30)

All measurements taken verbatim on **`mfcf-teaching`** (`B=64, 4×256 = 65,536 tok/step`, `AdamW(fused=True)`). Zero edits to tracked `models/*.py`, `train.py`, `checkpoints/g30.pt`, or `checkpoints/camreg_last.pt`.

## 1. End-to-End Progression (NVIDIA RTX 6000 Ada, `gpu-pt1-04`)

| Job | Config | `ms/step` | `tok/s` | Peak VRAM | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `7865` | **A) Baseline compiled G30 + AdamW** | `743.8` | **`88,108`** | `10.98 GiB` | `1.00×` |
| `7865` | **B) + Triton `ParallelBlockCortex` + static `block_mask`** | `479.0` | **`136,824`** | `9.52 GiB` | `1.55×` |
| `7872` | **C) + skip `safe_l2_norm(K_snaps)` + `TF32`** | `466.7` | **`140,426`** | `9.39 GiB` | `1.59×` |
| `7872` | **D) + `BF16 K_snaps/V_snaps`** | `458.6` | **`142,920`** | `8.56 GiB` | `1.62×` |
| `7876` | **E) + `BF16 mHC` (1-step approx, zero `Sums_ptr`)** | `432.1` | `151,661` | `8.55 GiB` | `1.72×` |
| `7880` | **F) + `Exact BF16 mHC` (Sinkhorn-15 VJP, `bwd_lg=0.999998`)** | **`431.4`** | **`151,921`** | **`8.54 GiB`** | **`1.72×`** |

### L40S Check (`gpu-pt1-05`, Job `7867`)
| Config | `ms/step` | `tok/s` | Peak VRAM | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| Baseline compiled G30 | `622.2` | `105,325` | `10.97 GiB` | `1.00×` |
| Kernel 2.0 clean (orig CAM + skipN + TF32) | `529.8` | **`123,696`** | **`9.39 GiB`** | **`1.17×`** |
| No-cortex ceiling | `443.5` | `147,777` | `9.25 GiB` | — |

## 2. Exact Per-Op Accounting (`458.6 ms/step`, Jobs `7872` & `7874`)

| Component | `ms/step` | `% of 458.6 ms` |
| :--- | ---: | ---: |
| `SWA` (6L × 4C, `flex_attention`) | `126.9` | `27.7%` |
| `Triton cortex_blocks` (fwd+bwd, **was `324.9 ms`**) | `70.4` | `15.4%` |
| `mix` (`proj + triton_mix_and_mhc`, 44×/step) | `66.9` | `14.6%` |
| `MLP` (6L × 4C) | `63.7` | `13.9%` |
| `CAM write + 2× read` (BF16 snaps, **was `81.1 ms`**) | `57.9` | `12.6%` |
| `lm_head` (`norm + F.linear 512→8192`) | `25.4` | `5.5%` |
| `triton_ce` (fwd+bwd) | `4.0` | `0.9%` |
| `precompute_canon_masks` + `extend` (`cat+clone`) | `1.4` | `0.3%` |
| `AdamW` + residual overhead | `~42.0` | `9.2%` |

## 3. Standalone Kernel Parity & Benchmarks

### `exp_speed/fast_cortex_autograd.py` (Jobs `7860` & `7864`)
- **Forward (`num_warps=8`):** `40.18 ms/chunk` → **`3.11 ms/chunk`** (**`12.90×`** speedup), `out_cos=0.999991`, `h_cos=0.999983`, `F_cos=0.999984`.
- **Full fwd+bwd (`num_warps=4`):** `439.2 ms/step` standalone → **`71.20 ms/step`** (**`6.17×`** speedup).
- **18/18 gradient parity:** all `cos` in **`0.999860 – 0.999982`** (`inp_blk=0.999971`, `h_prev=0.999977`, `F_prev=0.999973`, `q_proj=0.999941`, `k_proj=0.999933`, `v_drive=0.999930`, `v_nmda=0.999874`, `w_nmda=0.999921`, `gate_proj=0.999947`, `fk_proj=0.999933`, `fv_proj=0.999921`, `fq_proj=0.999940`, `f_out=0.999941`, `col_norm=0.999982`, `tau=0.999860`, `geom=0.999940`, `I_ij=0.999981`).

### `exp_speed/fast_mix_mhc.py` (Job `7876`, superseded)
- **Parity:** `fwd_sn=0.999998`, `fwd_xn=0.999998`, `fwd_pn=1.000000`, `bwd_sp=0.999997`, `bwd_pp=0.999999`, `bwd_dl=0.999997`, **`bwd_lg=0.954887`** *(1-step Sinkhorn Jacobian approx — superseded by `fast_mix_mhc_exact.py`)*.
- **E2E delta:** `-26.5 ms/step` (`458.6 → 432.1 ms/step`, `142,920 → 151,661 tok/s`).

### `exp_speed/fast_mix_mhc_exact.py` (Job `7880`, **PRODUCTION**)
- **Parity (7/7 exact):** `fwd_sn=0.999998`, `fwd_xn=0.999998`, `fwd_pn=1.000000`, `bwd_sp=0.999997`, `bwd_pp=0.999999`, `bwd_dl=0.999997`, **`bwd_lg=0.999998`**.
- **E2E:** **`431.4 ms/step | 151,921 tok/s | 8.54 GiB`** (`-2.44 GiB` VRAM vs baseline `10.98 GiB`, **`1.72×`** speedup).

### SWA Showdown (`exp_speed/bench_k20_v6.py`, Job `7879`, 6L × 4C)
- `flex_attention`: `130.8 ms`
- `SDPA` with bool mask: `125.0 ms` (`-5.8 ms` next clean drop-in win)
- Flash `SDPA` `is_causal` ceiling: `111.0 ms` (`-19.8 ms`)

## 4. Dead Ends Falsified (Saved Future Time)
- **`CHUNK=512` (`2×512`) vs `4×256` (`7855`):** `423.0 ms` (`17.22 GiB`) vs `404.8 ms` (`9.34 GiB`) — slower and ~2× VRAM.
- **`fused_lm_head_ce` (`7853`):** `34.5 ms` vs `17.4 ms` (`2×` slower).
- **`triton_cam_write_fast` (`7866`):** saved `-1.50 GiB` VRAM, but `+5.2 ms` slower than orig `triton_cam_write_g30`.
- **`triton_cam_read_fast` (`7866`):** `+2.1 ms` slower in E2E.
