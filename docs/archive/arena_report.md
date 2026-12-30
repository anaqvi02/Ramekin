# `nicefish-g2.7` & 4-Model Real-Text `8k` Chinchilla Arena (`25M` Params · `500M` Tokens)

> [!IMPORTANT]
> **Sealed Test Status:** `/work/ah2naqvi/caldera/arena_8k_g27/data_8k/test.bin` (`12,068,286` tokens, `417` docs, `chmod 444`, `sha256: c4b32c8dbddfef3f25bf50e8281c600112d94aa1a24fd410926ee02fd939d1ec`) was **strictly untouched** throughout training and evaluation. All evaluations below are **Val-Dev only**.

---

## 1. Protocol & Corpus Provenance

### Non-Negotiable Fairness Contract
- **Parameter band (`25.0M ± 125k`):** All 4 models share the exact same tied `8,192`-vocab byte-level BPE embedding (`4,194,304` params; `d=512`; `~20.8M` non-embedding backbone).
- **Exact token budget:** **`500,000,000`** scored tokens (`1×` Chinchilla), single epoch, zero repeats, `seed=1409`, global optimizer batch = `65,536` tokens/step (`7,629` full updates + `1` partial update of `25,856` tokens = `7,630` updates identically across all 4 models), AdamW (`betas=(0.9, 0.95)`, `wd=0.1` on non-embedding 2D weights), cosine LR schedule (`380`-step linear warmup, `0.1×` floor), `clip_grad_norm_(1.0)`.
- **Workspace isolation:** All code, data, logs, and checkpoints live exclusively in `/work/ah2naqvi/caldera/arena_8k_g27/`. Prior workspaces (`nicefish_g2_5`, `nicefish_g2_6`, `nicefish_g25b_turbo`) were never modified.

### Real Non-TinyStories `>= 8,192`-Token Corpus (`data_8k/`)
- **Sources (0% TinyStories):**
  - `emozilla/pg19` (books), pinned rev `d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4`
  - `HuggingFaceFW/fineweb-edu` (`sample/10BT`, long articles), pinned rev `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- **Global deduplication:** Deduplicated before splitting across all `79,069` raw documents (`70,500` unique) by normalized text SHA-256, normalized title SHA-256, and URL key. Every accepted document has `≥ 8,192` tokens after tokenization; explicit `<|eos|>` (`id=0`) boundaries.
- **Tokenizer & IDF:** Fresh `8,192`-vocab byte-level BPE (`data_8k/tokenizer.json`) trained on a `50M`-token equal-source Train-only slice (`25M` books / `25M` web). Exact Train-split document-frequency IDF prior (`data_8k/idf.npy`, `8,192` FP32, `idf[0]=0.0`) computed over all `19,784` Train documents.

| Split | Tokens | Docs | PG-19 Books | FineWeb-Edu | Docs `≥ 32k` | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| **Train** | `525,014,836` | 19,784 | `264,996,130` (50.5%) | `260,018,706` (49.5%) | — | `33e457d40e40...` |
| **Val-Dev** | `12,246,462` | 378 | `7,096,395` (57.9%) | `5,150,067` (42.1%) | 72 (max `353,526`) | `1925bb9b3db2...` |
| **Sealed Test** | `12,068,286` | 417 | `6,751,773` (55.9%) | `5,316,513` (44.1%) | — | `c4b32c8dbddf...` *(locked `444`)* |
| `tokenizer.json` | 8,192 vocab | — | — | — | — | `2f86a47b5962...` |
| `idf.npy` | 8,192 FP32 | 19,784 | — | — | — | `108c268c9710...` |

---

## 2. Models, Preflight Gates & Training Summary

### `nicefish-g2.7` Preflight Gates (All Passed Fail-Closed)
Forked from `TurboV7` (`6/6` `8-KV` SWA with `0%` clamping, `mHC n=4` Sinkhorn-15, all 8 `SpatialCortex` mechanisms `N=64, D=6, BLOCK=8, K=2`, full `DeltaCAM M=256`, `d=512, d_ff=1376`) with all 5 forensic upgrades (entity-aware `top-4` write ranking `salience + s_ent`, 2-head lexical-only hit check, novelty-protected hit blend `raw * sig_nov`, `prio *= 0.999` per 16-token block, and per-head global `top-4` sparse read softmax at `tau=0.07`):
- **FP32 `B=4, T=32` unclipped parity (`jobs 7146, 7186`):** `loss_abs = 5.7e-13 ≤ 1e-4`, `global_grad_rel = 1.32e-6 ≤ 1e-4`, worst parameter `4.49e-5 ≤ 5e-4` (`cam.theta_novel`), zero missing/zero gradients.
- **Multi-chunk carried-state parity (`job 7172`, `B=4, C=256`, 3 chunks):** CE rel `0.0, 1.0e-7, 1.0e-7`; aux rel `≤ 3.6e-7`.
- **EOS isolation & strict suffix causality (`job 7166`, `B=8, C=256`):** `0.0` state diff across offsets `0, 15, 16, 127, 255`; bitwise-exact suffix causality across all tested offsets including `128`.

### Baseline Engineering Verification
- **`AR++` (`job 7289`):** 6 layers, full causal FlashAttention (`8-KV`), RoPE `base=100,000`, QK-Norm, RMSNorm, SwiGLU (`d_ff=1568`). Exact CE match, finite grads, exact EOS isolation, cached decode match.
- **`Mamba-2 + SWA` (`jobs 7301, 7352, 7355, 7357`):** 6 layers (`Mamba-2` SSD via exact `fla.ops.simple_gla.chunk_simple_gla` on `L0, L1, L3, L4` verified to `1.39e-3` vs FP64 scan + compiled `flex_attention` `W=128` SWA on `L2, L5`, `d_ff=1312`).
- **`Gated DeltaNet + SWA` (`jobs 7355, 7357`, `gdn_check.py`):** 6 layers (chunked WY Gated DeltaNet on `L0, L1, L3, L4`, `37/37` oracle cases incl. document-boundary resets to `1e-6` relative vs FP64 per-step scan + compiled `flex_attention` `W=128` SWA on `L2, L5`, `d_ff=1104`).
  - *Key infrastructure catch:* PyTorch 2.8's `aten._flash_attention_backward` with `window_size_left=127` was both NaN-gradding (`dk`) and numerically wrong (`max |flash - exact| = 1.645`). Switching `W=128` SWA layers to `@torch.compile flex_attention` matched exact masked SDPA to `0.007` (1 BF16 ULP) with zero NaN grads.

### Training Runs (Exact `500,000,000` Scored Tokens Each)

| Model | Params (`±0.5%`) | Peak LR (200-step smoke) | Slurm Job(s) | GPU | Wall Time | Steady `tok/s` | Peak VRAM | Final-20 Train NLL | Checkpoint SHA-256 |
|---|---:|---:|---|---|---:|---:|---:|---:|---|
| **`AR++`** | `24,943,872` | `2.5e-3` (`5.85` vs `5.96` @ `1.5e-3`) | `7316` → `7334` | RTX 6000 Ada | 43.0 min | `196–202k` | `17.23 GiB` | **3.2723** | `78ba544021ae...` |
| **`nicefish-g2.7`** | `25,082,288` | `6.0e-4` (`5.59`) | `7315` | RTX 6000 Ada | 90.3 min | `93.5k` | **`10.81 GiB`** | 3.2815 | `17d2271f7f0c...` |
| **`Gated DeltaNet + SWA`** | `24,952,896` | `2.0e-3` (`5.90`) | `7369` | RTX 6000 Ada | 469.2 min | `17.8k` | `30.47 GiB` | 3.3252 | `cbd57220bb19...` |
| **`Mamba-2 + SWA`** | `24,943,680` | `2.0e-3` (`5.41`) | `7368` | L40S | 75.0 min | `111.8k` | `23.17 GiB` | 3.3406 | `e91ec34276e9...` |

---

## 3. Unified Val-Dev Evaluation

### A. Real-Text NLL by Position Bin (`0 → 32,768`, 64 Held-Out Val-Dev Docs; Paired 95% Bootstrap CIs vs `AR++`)

| Position Bin (Tokens, Docs) | `AR++` NLL | `nicefish-g2.7` (`Δ vs AR++` `[95% CI]`) | `Mamba-2 + SWA` (`Δ vs AR++` `[95% CI]`) | `Gated DeltaNet + SWA` (`Δ vs AR++` `[95% CI]`) |
|---|---:|---:|---:|---:|
| **`0–256`** (`16k`, 64) | 3.4113 | **3.2677** (**−0.1436** `[−0.172, −0.117]`) | 3.2836 (−0.1278 `[−0.153, −0.104]`) | 3.3026 (−0.1087 `[−0.133, −0.087]`) |
| `256–1,024` (`49k`, 64) | **3.2615** | 3.3469 (+0.0854 `[+0.054, +0.121]`) | 3.2624 (+0.0010 `[−0.016, +0.019]`) | 3.2649 (+0.0034 `[−0.012, +0.021]`) |
| `1,024–4,096` (`197k`, 64) | **3.2615** | 3.4402 (+0.1787 `[+0.147, +0.216]`) | 3.3458 (+0.0843 `[+0.063, +0.108]`) | 3.3270 (+0.0655 `[+0.046, +0.086]`) |
| `4,096–8,192` (`262k`, 64) | **3.2213** | 3.4436 (+0.2222 `[+0.178, +0.270]`) | 3.3549 (+0.1335 `[+0.099, +0.174]`) | 3.3502 (+0.1288 `[+0.097, +0.165]`) |
| **`8,192–16,384`** *(2×)* (`298k`, 64) | **3.1673** | 3.3532 (+0.1859 `[+0.147, +0.227]`) | 3.2700 (+0.1027 `[+0.074, +0.137]`) | 3.2649 (+0.0976 `[+0.069, +0.131]`) |
| **`16,384–32,768`** *(4×)* (`247k`, 22) | 3.1895 | 3.2751 (+0.0856 `[+0.015, +0.178]`) | 3.1791 (−0.0104 `[−0.061, +0.054]`) | **3.1693** (**−0.0202** `[−0.067, +0.043]`) |

### B. Extreme-Length Extrapolation (`32k → 353k` Real-Book NLL & `64k → 512k` Decode/VRAM)
Evaluated on the **5 longest held-out PG-19 books in `val.bin`** (`353,526`, `331,288`, `308,184`, `305,286`, `303,538` tokens) plus steady-state `B=1` decode at `64k, 128k, 256k, 512k`:

| Position Bin | `AR++` (RoPE 100k) | `nicefish-g2.7` | `Mamba-2 + SWA` | `Gated DeltaNet + SWA` |
|---|---:|---:|---:|---:|
| `0–8k` | **2.994** | 3.122 | 3.042 | 3.035 |
| `8k–32k` | 3.187 | 3.274 | 3.189 | **3.183** |
| **`32k–64k`** *(8×)* | 4.865 *(collapsing)* | 3.328 | 3.246 | **3.229** |
| **`64k–128k`** *(16×)* | 6.853 *(collapsed)* | 3.339 | 3.245 | **3.231** |
| **`128k–256k`** *(32×)* | 7.344 *(collapsed)* | 3.239 | 3.127 | **3.117** |
| **`256k–353k`** *(44×)* | 7.104 *(collapsed)* | 3.309 | 3.222 | **3.210** |

| Context `L` | `AR++` State / Peak / Decode | `nicefish-g2.7` State / Peak / Decode | `Mamba-2 + SWA` State / Peak / Decode | `Gated DeltaNet + SWA` State / Peak / Decode |
|---:|---|---|---|---|
| **65,536** | 805.3 MB / 1.76 GiB / 66.2 tok/s | **478 KiB** / **0.169 GiB** / 44.3 tok/s | **292 KiB** / 1.02 GiB / 9.3* tok/s | 548 KiB / 1.02 GiB / 34.6* tok/s |
| **131,072** | 1.61 GB / 3.39 GiB / 34.5 tok/s | **478 KiB** / **0.169 GiB** / 43.7 tok/s | **292 KiB** / 1.02 GiB / 58.6 tok/s | 548 KiB / 1.02 GiB / **100.7 tok/s** |
| **262,144** | 3.22 GB / 6.64 GiB / 18.2 tok/s | **478 KiB** / **0.169 GiB** / 43.6 tok/s | **292 KiB** / 1.02 GiB / 58.4 tok/s | 548 KiB / 1.02 GiB / **100.5 tok/s** |
| **524,288** | 6.44 GB / 13.15 GiB / 9.2 tok/s | **478 KiB** / **0.169 GiB** / 43.5 tok/s | **292 KiB** / 1.02 GiB / 58.3 tok/s | 548 KiB / 1.02 GiB / **101.3 tok/s** |

*\*`L=65,536` for `Mamba-2` and `Gated DeltaNet` includes one-time `T=1` Triton/Inductor compile overhead; steady-state decode is flat at `58.3–58.6 tok/s` (`Mamba-2`) and `100.5–101.3 tok/s` (`DeltaNet`) across `128k–512k`.*

### C. Strict Memory Accounting (`B=1` & `B=8` at `8k / 32k / 131k`, `eval/mem/memory.json`)
Model weights: `g2.7` `0.110 GiB`, `AR++` `0.093 GiB`, `Mamba-2` `0.093 GiB`, `DeltaNet` `0.093 GiB`.

| Model | Persistent State / Seq | `B=1` Peak (`8k / 32k / 131k`) | `B=8` Peak (`8k / 32k / 131k`) |
|---|---:|---|---|
| **`nicefish-g2.7`** *(chunk=256)* | **`478,208 B` (467 KiB)** | **`0.22 / 0.16 / 0.16 GiB`** | **`0.48 / 0.48 / 0.49 GiB`** |
| **`AR++`** *(full causal)* | `100.7M / 402.7M / 1,610.6M B` | `0.63 / 2.23 / 8.60 GiB` | `4.35 / 17.10 /` **OOM (>44.8 GiB)** |
| **`Mamba-2 + SWA`** *(unchunked / chunked)* | **`299,112 B` (292 KiB)** | `0.93 / 10.80 / OOM*` *(1.02 GiB chunked)* | `6.46 / OOM* / OOM*` |
| **`Gated DeltaNet + SWA`** *(unchunked / chunked)* | `561,256 B` (548 KiB) | `0.93 / 10.80 / OOM*` *(1.02 GiB chunked)* | `6.46 / OOM* / OOM*` |

*\*Unchunked single-call `evaluate_mem.py` OOMs on `Mamba-2`/`DeltaNet` at `L ≥ 32k` (`B=8`) and `131k` (`B=1`) due to `flex_attention` block-mask materialization over the full unchunked `L`; when streamed in `8k` chunks (`extrap_512k.py`), both run `B=1` up to `524,288` tokens at a flat `1.02 GiB` peak VRAM.*

### D. Real-Wording Long-Distance Recall & Interference (`22` Conditions, `64` Prompts Each = `1,408` Prompts)

| Condition | `AR++` (`S`, `\|B\|`, `both/32`) | `nicefish-g2.7` (`S`, `\|B\|`, `both/32`) | `Mamba-2 + SWA` (`S`, `\|B\|`, `both/32`) | `Gated DeltaNet + SWA` (`S`, `\|B\|`, `both/32`) |
|---|---|---|---|---|
| `neutral_L1024` | **+2.284**, 1.66, **20/32** | +0.007, 1.40, 0/32 | +0.261, 1.73, 2/32 | +0.321, 1.60, 6/32 |
| `matched_L1024` | **+2.245**, 3.25, **13/32** | +0.004, 1.40, 0/32 | +0.261, 1.76, 4/32 | +0.314, 1.76, 4/32 |
| `neutral_L4096` | **+0.365**, 2.28, 1/32 | +0.001, 1.58, 0/32 | +0.038, 1.85, 0/32 | +0.118, 1.77, **3/32** |
| `matched_L4096` | **+0.373**, 4.51, 2/32 | +0.001, 1.62, 0/32 | +0.036, 1.87, 0/32 | +0.117, 1.86, 2/32 |
| `neutral_L8192` | +0.011, 2.34, 0/32 | +0.000, 1.66, 0/32 | +0.005, 1.90, 0/32 | **+0.072**, 1.82, 0/32 |
| `matched_L8192` | +0.013, 4.56, 0/32 | +0.001, 1.69, 0/32 | +0.004, 1.93, 0/32 | **+0.068**, 1.92, 0/32 |
| `neutral_L32768` | +0.007, 2.64, 0/32 | +0.001, 1.51, 0/32 | −0.001, 1.85, 0/32 | **+0.021**, 1.95, 0/32 |
| `matched_L32768` | −0.000, 4.09, 0/32 | +0.001, 1.54, 0/32 | −0.001, 1.89, 0/32 | **+0.019**, 2.03, 0/32 |
| `neutral_L131072` | +0.000, 1.19, 0/32 | +0.000, 1.65, 0/32 | +0.000, 1.82, 0/32 | −0.001, 2.03, 0/32 |
| `matched_L131072` | −0.000, 1.19, 0/32 | −0.001, 1.69, 0/32 | +0.000, 1.86, 0/32 | −0.000, 2.13, 0/32 |
| `capacity_L1024_N2` | **+2.219**, 2.56, **13/32** | +0.005, 1.64, 0/32 | +0.258, 1.83, 1/32 | +0.226, 1.78, 6/32 |
| `capacity_L1024_N8` | **+1.469**, 2.04, **11/32** | +0.005, 1.69, 0/32 | +0.230, 1.84, 3/32 | +0.147, 1.79, 2/32 |
| `capacity_L1024_N32` | **+0.798**, 2.00, **6/32** | +0.003, 1.60, 0/32 | +0.202, 1.69, 4/32 | +0.093, 1.75, 0/32 |
| `capacity_L1024_N64` | **+0.485**, 1.97, **5/32** | +0.002, 1.42, 0/32 | +0.173, 1.95, 1/32 | +0.083, 1.67, 3/32 |
| `capacity_L8192_N2` | +0.017, 2.36, 0/32 | −0.001, 1.63, 0/32 | +0.006, 1.85, 0/32 | **+0.053**, 1.96, 0/32 |
| `capacity_L8192_N8` | +0.016, 2.44, 0/32 | +0.001, 1.59, 0/32 | +0.002, 1.97, 0/32 | **+0.041**, 1.95, 0/32 |
| `capacity_L8192_N32` | +0.015, 2.39, 0/32 | +0.002, 1.55, 0/32 | +0.003, 1.83, **1/32** | **+0.030**, 1.98, 0/32 |
| `capacity_L8192_N64` | +0.017, 2.34, 0/32 | −0.001, 1.58, 0/32 | +0.004, 2.02, 0/32 | **+0.024**, 1.97, 0/32 |
| `correction_L914` | **+0.858**, 2.04, **9/32** | +0.006, 1.57, 0/32 | +0.319, 1.69, 2/32 | +0.306, 1.63, 8/32 |
| `competing_L914` | **+1.006**, 1.97, **11/32** | +0.007, 1.57, 0/32 | +0.317, 1.69, 2/32 | +0.309, 1.63, 8/32 |
| `correction_L8192` | −1.284, 2.12, 0/32 | −0.001, 1.73, 0/32 | +0.028, 1.95, **1/32** | **+0.060**, 1.87, 0/32 |
| `competing_L8192` | −1.212, 2.18, 0/32 | −0.001, 1.73, 0/32 | +0.027, 1.95, **1/32** | **+0.065**, 1.87, 0/32 |

---

## 4. Key Findings & Next Steps for `nicefish-g2.8`

1. **Local modeling & extreme-length stability are strong:** `nicefish-g2.7` beats all 3 baselines in `0–256` (`3.2677`, `−0.144` vs `AR++`), uses the **lowest training VRAM (`10.81 GiB`) and lowest inference VRAM (`0.169 GiB` at `B=1, 512k`, `0.490 GiB` at `B=8, 131k`)**, and stays completely flat out to `353k` tokens (`3.24–3.34` NLL) where `AR++` collapses (`+3.5` to `+4.1` nats).
2. **Why `g2.7` trailed `Mamba-2`/`DeltaNet` on `1k–32k` NLL and scored `~0` on long-distance recall:**
   - **TBPTT truncation at `C=256`:** `g2.7` detached `DeltaCAM` and `SpatialCortex` state every `256` tokens (`B=64, C=256, grad_accum=4`), whereas `AR++`, `Mamba-2`, and `Gated DeltaNet` all backpropagated end-to-end through full `T=8,192` sequences! Consequently, `g2.7`'s `DeltaCAM` write keys/gates **never received a single gradient from any retrieval target `> 256` tokens away**!
   - **Zero SWA clamping (`0%`):** Inside `C=256`, `W=64/128` local SWA handled short-range dependencies, leaving `DeltaCAM` starved of gradient signal on real prose.
3. **Decisive next experiment for `g2.8`:** Train `DeltaCAM` with **longer BPTT (`C=1024–4096`) or gradient-carrying cross-chunk CAM state** (without detaching `K, V, used, prio` across the 4 chunks of each optimizer step, giving a `1,024`-token BPTT horizon for free at `~16 GiB` VRAM!), plus light curriculum SWA clamping (`10–20%`) during the first half of training so `DeltaCAM` is forced to learn real-text associative writes.
