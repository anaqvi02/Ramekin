# Ramekin (`Ramekin-1` / `G30`)

> **A strictly `O(1)`-state, three-timescale memory-augmented language model that beats matched Transformers on long-context NLL, avoids Mamba-2's exponential forgetting, and scales flat to `512K` tokens in `2.24 MiB` of state.**

*(Formerly developed under codename `NiceFish-1`; historical logs and charts under `docs/` and `assets/` reflect the original codename.)*

---

## Why Ramekin Exists

Every sequence architecture hits one of two walls at long context:

- **Standard Transformers (`AR++`)** keep an exact token-by-token KV cache — great for local copying, but state grows **`O(L)`** (`6.0 GiB` KV cache / `13.15 GiB` peak VRAM at `512K`, decode slowing `66 → 9 tok/s`, and RoPE perplexity collapsing past `32K`).
- **SSMs & Linear RNNs (`Mamba-2`, `Gated DeltaNet`)** compress history into a fixed **`O(1)`** matrix — flat VRAM and flat `353K` NLL, **but** uniform exponential decay smears distant entities together (`0/32` exact recall at `L ≥ 8,192`).

**Ramekin-1 (`G30`, `25.07M` params)** splits memory across **three specialized timescales** using only **`6.7%`** of parameters for non-local memory, keeping total persistent state strictly **`O(1)` (`2.24 MiB`)**:

![How Ramekin-1 Compares to Standard Transformers and Mamba-2 Hybrids](assets/architecture_comparison.png)

### Headline Results (Verified on `PG-19` + `FineWeb-Edu`, `0%` TinyStories)

- **#1 Overall & #1 Long-Context NLL in the `2.0B` Arena (`~25M` params, 8/8 certified):** **`2.9966`** overall vs `AR++` `3.0156` (`-0.0190`), and **`2.9098`** at `16k–32k` vs `AR++` `3.1671` (**`-0.2573` nats/token**). Crosses below `AR++ 2.0B` at `16k–32k` in just **`~650M` tokens** (<1/3 compute).
- **`80.7×` smaller VRAM & `2.0×` faster decode at `512K`:** Flat **`0.163 GiB`** peak VRAM (`2.24 MiB` state) vs `AR++`'s `13.15 GiB` (`6.00 GiB` state), with flat real-book NLL out to **`353,526` tokens** where `AR++` collapses to `7.1–7.3`.
- **Certified `O(1)` causal recall `32×` past training length (`500M` Phase 2 `s2_arm2.pt`):** **`80/80 (100%)`** on `N=1` and **`76/80 (95.0%)`** on `N=16` across `64K → 128K → 262K` — including **`16/16 (100%)` at `d = 262,144`** for both `N=1` and `N=16` (`0/16` under zero-ablation, `0.000` absent) — and **`32/32, 32/32, 31/32, 28/32`** on natural-text `recall.py` (`camreg_last.pt`).
- **`1.72×` faster training via Kernel 2.0 (`RTX 6000 Ada`):** **`151,921 tok/s`** (`431.4 ms/step`, `8.54 GiB` peak VRAM, `-2.44 GiB`) with **`7/7` exact Sinkhorn-15 autograd parity (`bwd_lg = 0.999998`)**.

> **Sealed Test Integrity:** `data_8k/test.bin` (`12,068,286` tokens, `417` docs, `chmod 444`) has **never** been opened, read, or evaluated. All metrics below are Val-Dev / diagnostic splits only.

---

## Architecture Deep Dive

```mermaid
flowchart LR
    IN["Tokens (V=8192)<br/>Embed D=512 (tied)"] --> MHC["4-Stream mHC Highway<br/>(Sinkhorn-15 routing)"]
    MHC --> L02["L0–L2: Local SWA (W=64)<br/>+ Canon-A/B/C/D + SwiGLU"]
    L02 -->|"after L2 attn (8-tok blocks)"| Q6["Q6 ParallelBlockCortex<br/>64 cols (6D) + 16×16 fast weights F<br/>(4.3% params)"]
    L02 --> L3["L3: Local SWA (W=64)"]
    L3 -->|"z = a + delta"| CAMW["CleanCAM Write<br/>M=256 slots, top-4/block<br/>(2.4% params)"]
    CAMW --> CAMR0["CleanCAM Read #0<br/>4h sparse top-4 + softmax1 sink"]
    Q6 -->|"causal shifted codes"| L3ADD["L3 Residual Inject + SwiGLU"]
    CAMR0 --> L3ADD
    L3ADD --> L4["L4: Local SWA (W=128) + SwiGLU"]
    L4 --> L5["L5: Local SWA (W=128)"]
    CAMW -.->|"same L3 bank snaps"| CAMR1["CleanCAM Read #1"]
    Q6 -.->|"causal shifted codes"| L5ADD["L5 Residual Inject + SwiGLU"]
    CAMR1 --> L5ADD
    L5ADD --> OUT["RMSNorm(mean)<br/>Tied LM Head (8192)"]
```

### Parameter & `O(1)` Persistent-State Budget (`25,074,672` Params)

| Tier / Module | Params | Share | Key Design & Constant Streaming State |
| :--- | ---: | ---: | :--- |
| **Tier 1: Local Chassis (`L0–L5`)** | `19,198,488` | `76.57%` | 6L `8-KV` SWA (`W=64×4, 128×2`), RoPE, attention sink, `Canon-A/B/C/D` (`k=4`), SwiGLU (`d_ff=1368`), 4-stream **mHC** Sinkhorn-15. Bounded detached history: `ATTN_HIST=144`, `MLP_HIST=8`. |
| **Embeddings + Final Norm** | `4,194,816` | `16.73%` | Tied `8,192 × 512` byte-level BPE + `RMSNorm`. |
| **Tier 2: `Q6 ParallelBlockCortex`** | `1,088,206` | `4.34%` | `64` spatial columns on a 6D hypercube (`d_c=64`, `k_ticks=2`, `8`-tok blocks), lateral shunting inhibition, NMDA gating, and per-column **`16×16` delta-rule fast weights `F`**. State: `h:(64,64), F:(64,16,16), c:(256)`. |
| **Tier 3: `CleanCAM`** | `593,229` | `2.37%` | `M=256` episodic slots, `4` heads (`d_k=32`, `d_v=64`/head), salience-gated top-4/block writer (`L3`) + asymmetric sparse top-4 `softmax1` sink reader (`L3` & `L5`). State: `K:(256,128), V:(256,256), used/prio:(256)`. |
| **Total** | **`25,074,672`** | **`100.00%`** | **`2.24 MiB` total state at `524,288` tokens (`O(1)` in `L`)** |

---

## Benchmark Results

![Ramekin-1 Headline Benchmarks: 2.0B NLL, 512K O(1) Memory, and 262K Causal Recall](assets/extrap_and_memory.png)

### 1. Final `2.0B` Multi-Architecture Arena (8/8 Certified, `~25M` Params)

All models trained on identical **`2,050,031,680` unique tokens** (`PG-19` + `FineWeb-Edu`, `30,518` steps, `batch=65,536`) and evaluated on the exact same **Track A 64-doc Val-Dev NLL** split (`0 → 32,768`, `CHUNK=512`) + **`recall.py`** (`32` swapped pairs each):

| Model (`~25M`) | Job(s) | `overall` NLL | `4k–8k` | **`16k–32k`** | `L1024` | `L4096` | `L8192` | `corr_L914` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Ramekin-1 (G30)`** (raw, seed 1409) | `7847` | **`2.9966`** | `3.0691` | **`2.9098`** | `1/32 (+0.03)` | `0/32 (+0.03)` | `1/32 (+0.03)` | `0/32 (-0.72)` |
| **`Ramekin-1 (G30)`** (raw, seed 1410) | `7900` | `3.0094` | `3.0824` | **`2.9173`** | `1/32 (+0.17)` | `2/32 (+0.24)` | `4/32 (+0.41)` | `2/32 (-0.06)` |
| **`AR++`** (full FlashAttention Transformer) | `7848` | `3.0156` | **`2.9590`** | `3.1671` | **`26/32 (+4.50)`** | **`27/32 (+3.32)`** | **`8/32 (+0.67)`** | **`17/32 (+1.35)`** |
| **`NF2-Wide`** (raw) | `815279`+`7882` | `3.0347` | `3.1292` | `2.9719` | `3/32 (+0.13)` | `1/32 (+0.07)` | `2/32 (+0.07)` | `3/32 (+0.14)` |
| **`NF2-512`** (raw) | `815278`+`7881` | `3.0373` | `3.1342` | `2.9708` | `1/32 (+0.13)` | `1/32 (+0.04)` | `0/32 (+0.02)` | `2/32 (+0.10)` |
| **`Dual-CAM`** (raw) | `815280`+`7885` | `3.0425` | `3.1212` | `2.9779` | `3/32 (+0.17)` | `0/32 (+0.10)` | `3/32 (+0.09)` | `2/32 (+0.18)` |
| **`Delta-CAM`** (raw) | `7868`+`7877` | `3.0434` | `3.1367` | `2.9775` | `2/32 (+0.23)` | `0/32 (+0.08)` | `0/32 (+0.04)` | `3/32 (+0.22)` |
| **`NoPE-Evict-256`** (capped-KV baseline) | `7869`+`7870` | `3.0809` | `3.1433` | `3.0278` | `12/32 (+0.80)` | `0/32 (+0.02)` | `0/32 (+0.01)` | `1/32 (-0.25)` |

![2.0B Multi-Architecture Training NLL Overlay](assets/nll_scaling_overlay.png)

---

### 2. `500M` Chinchilla Arena: `353K` Real-Book Extrapolation & `512K` Decode

Exact `500M`-token (`1×` Chinchilla) comparison against `AR++`, `Mamba-2 + SWA`, and `Gated DeltaNet + SWA` on the **5 longest held-out PG-19 books in `val.bin`** (up to `353,526` tokens) and `B=1` decode up to `524,288` tokens ([`docs/archive/arena_report.md`](docs/archive/arena_report.md), [`experiments/r8_extrap/report_8.md`](experiments/r8_extrap/report_8.md)):

| Position Bin | `AR++` (RoPE 100k) | `nicefish-g2.7` | `Mamba-2 + SWA` | `Gated DeltaNet + SWA` |
| :--- | ---: | ---: | ---: | ---: |
| `0–8k` | **`2.994`** | `3.122` | `3.042` | `3.035` |
| `8k–32k` | `3.187` | `3.274` | `3.189` | **`3.183`** |
| **`32k–64k`** *(8×)* | `4.865` *(collapsing)* | `3.328` | `3.246` | **`3.229`** |
| **`64k–128k`** *(16×)* | `6.853` *(collapsed)* | `3.339` | `3.245` | **`3.231`** |
| **`128k–256k`** *(32×)* | `7.344` *(collapsed)* | `3.239` | `3.127` | **`3.117`** |
| **`256k–353k`** *(44×)* | `7.104` *(collapsed)* | `3.309` | `3.222` | **`3.210`** |

| Context `L` | `Ramekin-1 (G30)` State / Peak / Decode | `AR++` State / Peak / Decode | **VRAM Savings** |
| ---: | :--- | :--- | ---: |
| `65,536` | `2.24 MiB` / **`0.163 GiB`** / `18.59 tok/s` | `768 MiB` / `1.761 GiB` / `66.17 tok/s` | **`10.8×`** |
| `131,072` | `2.24 MiB` / **`0.163 GiB`** / `18.58 tok/s` | `1.50 GiB` / `3.388 GiB` / `34.48 tok/s` | **`20.8×`** |
| `262,144` | `2.24 MiB` / **`0.163 GiB`** / `18.63 tok/s` | `3.00 GiB` / `6.641 GiB` / `18.19 tok/s` | **`40.7×`** |
| **`524,288`** | **`2.24 MiB` / `0.163 GiB` / `18.61 tok/s`** | `6.00 GiB` / `13.147 GiB` / `9.22 tok/s` | **`80.7×` (`2.0×` faster)** |

---

### 3. Certified `O(1)` Causal Recall (`500M` Phase 2 `s2_arm2.pt` & `camreg_last.pt`)

| Benchmark (`compute_tail@512`, `occ = 256/256`) | Result | Causal Control / Notes |
| :--- | :--- | :--- |
| **`64K / 128K / 262K` Extrapolation (`N=1`)** | **`32/32 (100%)` · `32/32 (100%)` · `16/16 (100%)`** | `zero@262K`: **`0/16 (0.0%)`**, `0.000` absent, `0.97 GiB` peak VRAM |
| **`64K / 128K / 262K` Extrapolation (`N=16`)** | **`31/32 (96.9%)` · `29/32 (90.6%)` · `16/16 (100%)`** | `zero@262K`: **`0/16 (0.0%)`**, `0.000` absent, `0.98 GiB` peak VRAM |
| **Multiplicity Sweep (`d=8,192`, `n=64`)** | **`N=4: 98.4%` · `N=8: 98.4%` · `N=16: 95.3%` · `N=32: 79.7%`** | `0.000` absent across all `N ≤ 32` |
| **Natural-Text `recall.py` (`camreg_last.pt`)** | **`L1k: 32/32` · `L4k: 32/32` · `L8k: 31/32` · `corr: 28/32`** | Val-Dev NLL `3.2869` (*better* than raw `g30.pt` `3.2908`) |

---

### 4. 16-Point Scaling Curve (`200M → 2.0B`) & Kernel 2.0 Speedups

From the dense `50M`-resolution checkpoint sweep (`Job 7900`, `40/40` checkpoints) + `13/13` Phase 2 evaluations (`200M → 800M` + `1.0B / 1.5B / 2.0B`):
- **Sharp `200M → 300M` emergence phase transition:** `N=16 @ 8k` climbs `34.4% → 70.3% → 93.8%`, peaking at **`64/64 (100.0%)`** at `650M`.
- **Compute efficiency:** Crosses below `AR++ 2.0B`'s `16k–32k` NLL (`3.1671`) at just **`~650M` tokens** (<1/3 of `AR++`'s token budget).

![16-Point Scaling Curve (200M to 2.0B)](assets/param_equiv_curve.png)

#### Kernel 2.0 Systems Benchmarks (`RTX 6000 Ada`, `B=64, 4×256 = 65,536 tok/step`, [`docs/REPORT_K20.md`](docs/REPORT_K20.md))

| Job | Configuration | `ms/step` | `tok/s` | Peak VRAM | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `7865` | A) Baseline compiled `G30` + `AdamW` | `743.8` | `88,108` | `10.98 GiB` | `1.00×` |
| `7865` | B) + Triton `ParallelBlockCortex` + static `block_mask` | `479.0` | `136,824` | `9.52 GiB` | `1.55×` |
| `7872` | D) + skip `safe_l2_norm` + `TF32` + `BF16` CAM snaps | `458.6` | `142,920` | `8.56 GiB` | `1.62×` |
| `7880` | **F) + Exact `BF16` mHC (`Sinkhorn-15` VJP, `bwd_lg=0.999998`)** | **`431.4`** | **`151,921`** | **`8.54 GiB`** | **`1.72×` (`-2.44 GiB`)** |

---

## Current Milestone (`exp_r10`): `2.0B` Unified Rescue & `m_min` Inversion Livelock

Applying the legacy Phase 2 recipe to `2.0B` `g30_2b.pt` produced `g30_2b_v2_arm2.pt`, which showed `+0.06` NLL drift (`3.058`) and a sharp `8k ↔ 24k` inversion when sweeping `prio_decay`. **`exp_r10` (Jobs `8025`–`8037`) diagnosed the exact root cause and isolated two clean halves ready to combine:**

1. **`m_min` Inversion Livelock (`Job 8037`, Triton-parity verified: `max_gate_err = 0.0`, `max_k_err = 6.855e-07`, `max_prio_err = 2.205e-06`):**
   - In `cam_ops_r10.py`, `prio = where(w_write > 0.1, max(prio, w_write * pt), prio)` has a fixed point at **`p* ≈ 0.859`** (`sigmoid(20 * (0.95 - p)) = p`).
   - Because `v2_arm2` had leaky filler salience (`salF_p99 = +8.63`, `fil95 = 730`), at `d=8,192` (`t_gold ≈ 24k`) `pd >= 0.9995` pushed `p_min_g > p*` (`0.875–0.920`), forcing `w_g < p_min_g`. That pinned `gold_slot` at `m_min`, causing **`214.6–256.2` consecutive overwrites** on gold's own slot (`ovw: 0 → 214.6 → 256.2`, `j0_gold = 0.0`). *(The earlier `pd(d)` hypothesis is formally retracted — see [`logs/r10_pd_crossing.md`](logs/r10_pd_crossing.md).)*
2. **Two Verified Complementary Halves (`Jobs 8031`, `8034`, `8035`, `8037`):**
   - **`step1000` (`f3542880`, `8035` + `8037`)** proves Stage 1A's filler-margin hinge (`salF_p99 = -2.344`, `fil95 = 0`) + `Arm A` (`3 Sem + 1 Ep`) + `L=2048` KL anchor achieves **zero Track A NLL regression (`2.9977`, `+0.0011`, `p_sink = 0.0621`, 3/3 `OkGate` PASS)** and **`100%` bank purity (`ovw = 0.0`, `p_min_g = 0.030–0.047 << p*`)**, limited only by `key_at_name = 0`.
   - **`v2_arm2` (`6df75149`, `8025` + `8026` + `8034`)** proves `key_at_name = 1` + `Arm 2` `hinge_cos` hits **`93.8% @ 8k` (`60/64`)** and **`100% @ 24k` (`16/16` for `N=4, 8`; `31/32` for `N=16`)** whenever gold is not livelocked.

![exp_r10 Livelock Crossing and Mechanism](assets/livelock_crossing.png)

![exp_r10 NLL vs Bank Purity and key_at_name Attribution](assets/nll_vs_purity.png)

Full per-job provenance (`8025`–`8037`, MD5s, settings, verdicts) is indexed in **[`logs/INDEX.md`](logs/INDEX.md)**, and the exact Stage 1B/1C rescue, `262K` retention, Chinchilla scaling, and FlyWire-inspired Q6 roadmap lives in **[`WIP.txt`](WIP.txt)**.

---

## Repository Layout

```text
Ramekin/
├── README.md                    # Project overview, architecture comparisons, full benchmarks & exp_r10 findings
├── WIP.txt                      # Stage 1B/1C rescue, 262K/katn-free milestones, Chinchilla & FlyWire Q6 roadmap
├── assets/                      # High-DPI README diagrams & benchmark charts (generated from logs/*.json)
├── models/                      # Core G27/G28/G29/G30 architectures & custom Triton kernels (untouched)
├── src/                         # Primary training, streaming, recall & 512K extrapolation entrypoints
├── experiments/                 # Isolated experiment suites (2b_arena, hybrids, kernel_2_0, r7..r10)
├── scripts/                     # Figure generation (make_readme_figs.py) & overnight harnesses
├── logs/                        # Verified JSON outputs (exp_r10 + arena_500m), INDEX.md & r10_pd_crossing.md
└── docs/                        # Milestone reports (REPORT_K20, HANDOFF, full reports) & historical archive/
```

### Reproducing All Custom README Figures

```bash
uv run --with matplotlib --with numpy python scripts/make_readme_figs.py
```

All four generated figures (`architecture_comparison.png`, `extrap_and_memory.png`, `livelock_crossing.png`, `nll_vs_purity.png`) load strictly from verified JSONs in [`logs/`](logs/INDEX.md).
