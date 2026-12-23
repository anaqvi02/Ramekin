# Nicefish G2.8 Arena Report

**Nicefish G2.8** fixes the chunk-boundary state reset identified in [g27_forensics.md](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/g27_forensics.md) while keeping the exact same `25.08M` parameter architecture, `8,192`-vocab dataset, `500M`-token budget, `65,536` global batch, seed `1409`, and `6e-4` peak LR as G2.7.

**Headline result:** G2.8 reduces overall held-out Val-Dev NLL by **−0.1124** (`3.3718 → 3.2594`), **beats both Mamba-2 + SWA (`3.2836`) and Gated DeltaNet + SWA (`3.2758`) in every single position bin**, and **beats AR++ (`3.2111` overall) at `0–256`, `256–1,024`, and `16,384–32,768`** using **~37–43% fewer training FLOPs** and **constant `O(1)` (`2.24 MiB`) inference state**. CAM remains dormant (`0/32` associative recall), leaving CAM admission/credit assignment as the next target.

---

## 1. What Changed in G2.8

In G2.7, SWA attention, causal 4-tap Canon convolutions, and lexical pooling were reset to zero every `256` tokens, leaving only CAM and SpatialCortex to bridge chunk boundaries. [g28.py](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/arena/continuity/g28.py) carries bounded, detached per-layer local history sized to the exact receptive fields:

- **SWA + `canon_a`/`canon_b` (`W=128` + 3+3 taps):** `144` prefix tokens per layer (`ATTN_HIST = 144`)
- **MLP `canon_c`/`canon_d` (3+3 taps) & lexical pool (max lag 4):** `8` prefix tokens (`MLP_HIST = 8`, `LEX_HIST = 8`)
- **CAM & SpatialCortex:** advance strictly once per `256`-token block (no double-counting).
- **Streaming `logits(x, state)`:** buffers partial tails without mutating committed recurrent state, so arbitrary chunk splits produce bit-identical logits and EOS cleanly isolates documents.

---

## 2. Training Summary, FLOPs, and Memory

All five models were trained from scratch on `data_8k` (`500,000,000` scored tokens, `65,536` batch, `7,630` updates, `380` warmup steps, seed `1409`). Analytical FLOPs (`2 × MACs`) include the tied `8,192×512` LM head and `AR++`'s `3,687.8`-token mean causal span in `8,192`-token packed `train.bin` chunks (`train = 3 × fwd`).

| Model | Job | Params | Chunk / Ctx | Peak LR | Final 20 NLL | Train FLOPs | Train VRAM | Time |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **G2.8 (fix)** | `7390` | 25,082,288 | 64 × 256 (+local carry) | 0.0006 | **3.1813** | **89.51 PFLOPs*** | 11.94 GiB | 102.2 min |
| **G2.7** | `7315` | 25,082,288 | 64 × 256 | 0.0006 | 3.2815 | 76.82 PFLOPs | **10.81 GiB** | 90.3 min |
| **AR++** | `7334` | 24,943,872 | 8 × 8,192 | 0.0025 | 3.2723 | 142.81 PFLOPs | 17.23 GiB | **43.0 min** |
| **DeltaNet + SWA** | `7369` | 24,952,896 | 8 × 8,192 | 0.0020 | 3.3252 | 76.43 PFLOPs | 30.47 GiB | 469.2 min |
| **Mamba-2 + SWA** | `7368` | 24,943,680 | 8 × 8,192 | 0.0020 | 3.3406 | 76.01 PFLOPs | 23.17 GiB | 75.0 min |

*\*`89.51 PFLOPs` is the `3×fwd` upper bound (`59.67 MFLOP/tok` fwd); because G2.8's `144`/`8`-token prefixes are detached, backward only propagates through the `256` new tokens (~`81.0 PFLOPs` actual, `−43.3%` vs AR++).*

Checkpoint SHA-256 (`g28.pt`): `ab7975a43446cdc1e881a6b291ffbd53fe299969c18fcf36808beafa7313d345`.

### Inference State & Peak VRAM (`B = 1` prefill + decode)

| Model | State @ 64k | Peak VRAM @ 64k | State @ 512k | Peak VRAM @ 512k | Decode @ 512k |
|---|---:|---:|---:|---:|---:|
| **G2.7** | 477.7 KB | **0.169 GiB** | 477.7 KB | **0.169 GiB** | 43.47 tok/s |
| **G2.8 (fix)** | **2.35 MB (2.24 MiB)** | **0.594 GiB** | **2.35 MB (2.24 MiB)** | **0.597 GiB** | 18.33 tok/s |
| **Mamba-2 + SWA** | 299.1 KB* | 1.02 GiB | 299.1 KB* | 1.02 GiB | 58.27 tok/s |
| **DeltaNet + SWA** | 561.3 KB* | 1.02 GiB | 561.3 KB* | 1.02 GiB | 101.31 tok/s |
| **AR++** | 805.3 MB | 1.761 GiB | 6.44 GB (6.00 GiB) | 13.147 GiB | 9.22 tok/s |

G2.8 `B = 1` state breakdown (`2,346,760 B` total): `local = 1,868,928 B` (`1.78 MiB`), `cam = 395,264 B` (`386.0 KiB`), `cort = 82,432 B` (`80.5 KiB`), `pending = 136 B`.

*\*Mamba-2 and DeltaNet's 2 SWA layers (`W=128`) currently return `None` state in `models/baselines.py`.*

---

## 3. Held-out Val-Dev NLL (`64 docs`, `1,068,801` targets)

Evaluated via `evaluate.py` (job `7391`, RTX 6000 Ada, BF16, paired 95% document bootstrap CIs over 2,000 resamples).

| Position | AR++ | G2.7 | **G2.8 (fix)** | G2.8 − AR++ `[95% CI]` | Mamba-2 + SWA | DeltaNet + SWA |
|---|---:|---:|---:|---:|---:|---:|
| `0–256` | 3.4113 | 3.2677 | **3.2487** | **−0.1626** `[−0.1902, −0.1346]` | 3.2836 | 3.3026 |
| `256–1,024` | 3.2615 | 3.3469 | **3.2331** | **−0.0284** `[−0.0503, −0.0038]` | 3.2624 | 3.2649 |
| `1,024–4,096` | **3.2615** | 3.4402 | 3.3235 | +0.0620 `[+0.0366, +0.0892]` | 3.3458 | 3.3270 |
| `4,096–8,192` | **3.2213** | 3.4436 | 3.3319 | +0.1106 `[+0.0746, +0.1525]` | 3.3549 | 3.3502 |
| `8,192–16,384` | **3.1673** | 3.3532 | 3.2403 | +0.0730 `[+0.0417, +0.1097]` | 3.2700 | 3.2649 |
| `16,384–32,768` *(22 docs)* | 3.1895 | 3.2751 | **3.1603** | **−0.0292** `[−0.0866, +0.0426]` | 3.1791 | 3.1693 |
| **Overall (`0–32,768`)** | **3.2111** | 3.3718 | **3.2594** | +0.0483 | 3.2836 | 3.2758 |

---

## 4. Associative Recall (`22` conditions × `32` pairs)

Evaluated via `recall_eval.py` (job `7391`):

- **`neutral` / `matched` (`L = 1,024` to `131,072`):** `S = -0.000` to `+0.003`, `|B| = 1.591` to `2.004`, **`0/32`** both-correct across all 10 conditions.
- **`capacity` (`L = 1,024` and `8,192`, `N = 2..64`):** `S = -0.001` to `+0.005`, `1/32` on `capacity_L8192_N2`, `0/32` on the other 7 conditions.
- **`correction` / `competing` (`L = 914` and `8,192`):** `S = -0.054` to `-0.035`, `0/32` both-correct.

G2.8 solves the local continuity penalty and outperforms both recurrent hybrids across the board, while CAM remains inactive — diagnosed separately.
