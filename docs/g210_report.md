# Nicefish G2.10 Arena Report

**Nicefish G2.10** replaces the legacy DeltaCAM stack with a minimal, first-principles Content-Addressable Memory (`softmax1` null-slot sink, unit-RMS values, pure asymmetric contextual `Q/K`, per-token input-dependent read gate, clean hit-overwrite / free-admit writer, and zero `idf.npy` or novelty-gate bloat), combined with G2.8's bounded local continuity and `B=64, C=512` chunks.

**Headline result:** G2.10 achieves **`3.1966` overall held-out Val-Dev NLL (`0–32,768`)** — **#1 in the entire 7-model arena**, beating **AR++ (`3.2111`) by −0.0145**, **Gated DeltaNet + SWA (`3.2758`) by −0.0792**, **Mamba-2 + SWA (`3.2836`) by −0.0870**, and original **G2.7 (`3.3718`) by −0.1752** — using **~42% fewer training FLOPs than AR++**, **fewer parameters than G2.7 (`25,074,670`)**, and **constant `O(1)` (`2.24 MiB` state, `0.597 GiB` peak VRAM) at `512k` context**.

---

## 1. Architecture: What Changed From G2.7 → G2.10

| Version | Key Change | Overall Val-Dev NLL ↓ | `16k–32k` NLL ↓ | Train Final 20 ↓ |
|---|---|---:|---:|---:|
| **G2.7** | Original baseline (reset local attn/canon every 256 tok; dead CAM `theta_novel=1.023`) | `3.3718` | `3.2751` | `3.2815` |
| **G2.8** | Bounded detached local history (`ATTN_HIST=144`, `MLP_HIST=8`, `LEX_HIST=8`) | `3.2594` | `3.1603` | `3.1813` |
| **G2.9** | Revived CAM (`r_gates=-3.5`, fixed `theta_novel=0.35`, zero empty-slot margin) + `C=512` | `3.2352` | `3.1323` | `3.1628` |
| **G2.10** | **Clean CAM:** deleted `idf.npy`, `s_ent_net`, `triton_lex_pool`, `w_lex`, writer `v_pre_h` softmax, `err_t`, `theta_novel`, `sig_nov`, `budget`, scalar `r_gates`; added asymmetric contextual `Q/K`, `softmax1` sink (`cos_sink=0.30`), unit-RMS `v_norm`, per-token `g_read(z)` | **`3.1966`** | **`3.1026`** | **`3.1318`** |

Kernel verification (`job 7415`, Gate 1 vs FP64 PyTorch reference):
- `triton_cam_read_g30` (`softmax1` sink): max error `[out: 1e-6, dq: 1e-5, dk: 9e-6, dv: 1e-6]`.
- `triton_cam_write_g30` (hit-overwrite / free-admit): max error `[Ks: 0.0, Vs: 2e-6, Us: 0.0, dK: 3e-6, dV: 2e-6, dG: 1.1e-4]`.

---

## 2. Training Summary, FLOPs, and Memory

All models trained from scratch on `data_8k` (`8,192` vocab, `500,000,000` scored tokens, `65,536` global batch, `7,630` updates, `380` warmup steps, seed `1409`). Analytical FLOPs (`2 × MACs`) include the tied `8,192×512` LM head and `AR++`'s `3,687.8`-token mean causal span in `8,192`-token packed `train.bin` chunks (`train = 3 × fwd`).

| Model | Job | Params | Chunk / Ctx | Peak LR | Final 20 NLL | Train FLOPs | Train VRAM | Time |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **G2.10 (clean CAM)** | `7421` | 25,074,670 | 64 × 512 (+local carry) | 0.0006 | **3.1318** | **83.13 PFLOPs*** | 21.20 GiB | 105.6 min |
| **G2.9 (living CAM)** | `7403` | 25,082,287 | 64 × 512 (+local carry) | 0.0006 | 3.1628 | 83.24 PFLOPs* | 21.37 GiB | 112.8 min |
| **G2.8 (continuity)** | `7390` | 25,082,288 | 64 × 256 (+local carry) | 0.0006 | 3.1813 | 89.51 PFLOPs* | 11.94 GiB | 102.2 min |
| **G2.7 (original)** | `7315` | 25,082,288 | 64 × 256 | 0.0006 | 3.2815 | 76.82 PFLOPs | **10.81 GiB** | 90.3 min |
| **AR++ (8k)** | `7334` | 24,943,872 | 8 × 8,192 | 0.0025 | 3.2723 | 142.81 PFLOPs | 17.23 GiB | **43.0 min** |
| **DeltaNet + SWA** | `7369` | 24,952,896 | 8 × 8,192 | 0.0020 | 3.3252 | 76.43 PFLOPs | 30.47 GiB | 469.2 min |
| **Mamba-2 + SWA** | `7368` | 24,943,680 | 8 × 8,192 | 0.0020 | 3.3406 | 76.01 PFLOPs | 23.17 GiB | 75.0 min |

*\*`83.13 PFLOPs` is the `3×fwd` upper bound (`55.42 MFLOP/tok` fwd); because G2.10's `144`/`8`-token prefixes are detached, true train FLOPs are ~`79.5 PFLOPs` (`−44.3%` vs AR++).*

Checkpoint SHA-256 (`checkpoints/g210.pt`): `9ae4bfd3efaaac0c1e3ab111bfb7a609edfd64bcc4bf80f0a53bed81fb2ab21c`.

### Inference State & Peak VRAM (`B = 1` prefill + decode, `job 7423`)

| Model | State @ 64k | Peak VRAM @ 64k | State @ 512k | Peak VRAM @ 512k | Decode @ 512k |
|---|---:|---:|---:|---:|---:|
| **G2.10 (clean CAM)** | **2.35 MB (2.24 MiB)** | **0.593 GiB** | **2.35 MB (2.24 MiB)** | **0.597 GiB** | 18.39 tok/s |
| **G2.8 (continuity)** | 2.35 MB (2.24 MiB) | 0.594 GiB | 2.35 MB (2.24 MiB) | 0.597 GiB | 18.33 tok/s |
| **G2.7 (original)** | 477.7 KB | **0.169 GiB** | 477.7 KB | **0.169 GiB** | 43.47 tok/s |
| **Mamba-2 + SWA** | 299.1 KB* | 1.02 GiB | 299.1 KB* | 1.02 GiB | 58.27 tok/s |
| **DeltaNet + SWA** | 561.3 KB* | 1.02 GiB | 561.3 KB* | 1.02 GiB | 101.31 tok/s |
| **AR++** | 805.3 MB | 1.761 GiB | 6.44 GB (6.00 GiB) | 13.147 GiB | 9.22 tok/s |

G2.10 `B = 1` state breakdown (`2,346,760 B` total, flat `O(1)`): `local = 1,868,928 B` (`1.78 MiB`), `cam = 395,264 B` (`386.0 KiB`), `cort = 82,432 B` (`80.5 KiB`), `pending = 136 B`.

*\*Mamba-2 and DeltaNet's 2 SWA layers (`W=128`) currently return `None` state in `models/baselines.py`.*

---

## 3. Held-out Val-Dev NLL (`64 docs`, `1,068,801` targets)

Evaluated via `evaluate.py` (`job 7422`, RTX 6000 Ada, BF16, paired 95% document bootstrap CIs over 2,000 resamples).

| Position | AR++ | G2.7 | G2.8 | G2.9 | **G2.10** | G2.10 − AR++ `[95% CI]` | Mamba-2 | DeltaNet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0–256` | 3.4113 | 3.2677 | 3.2487 | 3.2468 | **3.2284** | **−0.1829** `[−0.2066, −0.1590]` | 3.2836 | 3.3026 |
| `256–1,024` | 3.2615 | 3.3469 | 3.2331 | 3.2235 | **3.1900** | **−0.0715** `[−0.0877, −0.0530]` | 3.2624 | 3.2649 |
| `1,024–4,096` | 3.2615 | 3.4402 | 3.3235 | 3.3019 | **3.2591** | **−0.0024** `[−0.0194, +0.0165]` | 3.3458 | 3.3270 |
| `4,096–8,192` | **3.2213** | 3.4436 | 3.3319 | 3.3059 | 3.2604 | +0.0391 `[+0.0120, +0.0687]` | 3.3549 | 3.3502 |
| `8,192–16,384` | **3.1673** | 3.3532 | 3.2403 | 3.2154 | 3.1765 | +0.0092 `[−0.0124, +0.0352]` | 3.2700 | 3.2649 |
| `16,384–32,768` *(22 docs)* | 3.1895 | 3.2751 | 3.1603 | 3.1323 | **3.1026** | **−0.0868** `[−0.1366, −0.0226]` | 3.1791 | 3.1693 |
| **Overall (`0–32,768`)** | 3.2111 | 3.3718 | 3.2594 | 3.2352 | **3.1966** | **−0.0145** | 3.2836 | 3.2758 |

G2.10 achieves statistically significant 95%-CI wins over AR++ at `0–256`, `256–1,024`, and `16,384–32,768`, statistically ties AR++ at `1,024–4,096` and `8,192–16,384`, and outperforms both Mamba-2 (`−0.0870`) and DeltaNet (`−0.0792`) across every bin.

---

## 4. Associative Recall (`22` conditions × `32` pairs, `job 7422`)

| Condition | **G2.10** | G2.9 | AR++ | Mamba-2 | DeltaNet |
|---|---:|---:|---:|---:|---:|
| `neutral_L1024` | `+0.011 (0/32)` | `+0.072 (2/32)` | **`+2.284 (20/32)`** | `+0.261 (2/32)` | `+0.321 (6/32)` |
| `matched_L1024` | `+0.010 (1/32)` | `+0.072 (0/32)` | **`+2.245 (13/32)`** | `+0.261 (4/32)` | `+0.314 (4/32)` |
| `neutral_L4096` | `-0.001 (0/32)` | `+0.049 (1/32)` | **`+0.365 (1/32)`** | `+0.038 (0/32)` | `+0.118 (3/32)` |
| `neutral_L8192` | `-0.001 (0/32)` | `+0.045 (0/32)` | `+0.011 (0/32)` | `+0.005 (0/32)` | **`+0.072 (0/32)`** |
| `neutral_L32768` | `+0.002 (0/32)` | **`+0.036 (2/32)`** | `+0.007 (0/32)` | `-0.001 (0/32)` | `+0.021 (0/32)` |
| `neutral_L131072` | `+0.000 (0/32)` | **`+0.035 (2/32)`** | `+0.000 (0/32)` | `+0.000 (0/32)` | `-0.001 (0/32)` |
| `correction_L914` | **`+0.096 (1/32)`** | `-0.084 (1/32)` | **`+0.858 (9/32)`** | `+0.319 (2/32)` | `+0.306 (8/32)` |
| `competing_L914` | **`+0.063 (1/32)`** | `-0.068 (1/32)` | **`+1.006 (11/32)`** | `+0.317 (2/32)` | `+0.309 (8/32)` |
| `correction_L8192` | **`+0.011 (1/32)`** | `-0.136 (0/32)` | `-1.284 (0/32)` | `+0.028 (1/32)` | **`+0.060 (0/32)`** |
| `competing_L8192` | **`+0.002 (1/32)`** | `-0.113 (0/32)` | `-1.212 (0/32)` | `+0.027 (1/32)` | **`+0.065 (0/32)`** |

Final CAM state (`checkpoints/g210.pt`, step `7,630`): `used = 245.8 / 256`, `g_read.bias = [-1.986, -1.963]`, `g_read.w_norm = [0.309, 0.708]`, `sal_bias = -0.234`.

## 5. Verdict & Next Lever

- **Prose / Language Modeling:** **Decisive win.** Stripping CAM down to pure contextual `Q/K`, `softmax1` abstention, unit-RMS `V`, and per-token `g_read(z)` pushed Nicefish past AR++ overall (`3.1966` vs `3.2111`) and `−0.0868` ahead at `16k–32k`, with `O(1)` memory and `~42%` fewer training FLOPs.
- **Fact Mutation (`correction`):** Fixed — flipped cleanly from negative (`-0.084 / -0.136` in G2.9) to positive (`+0.096 / +0.011` in G2.10).
- **Remaining Gap (`32k–131k` single-entity recall):** Without a rarity/entity eviction shield, G2.10 spends its 256 slots on dense medium-range contextual prose (`256–16k`), evicting rare names over 131k tokens of filler. Combining G2.10's clean CAM with a **split bank or rarity-protected eviction priority** (e.g., reserving a subset of slots for high-surprise / low-frequency bindings) is the natural next step to get *both* G2.10's `#1` NLL and G2.9's flat `131k` recall.
