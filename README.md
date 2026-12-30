# Ramekin (WIP)

A strictly O(1)-state language model that beats matched Transformers on long-context NLL, avoids Mamba-2's exponential forgetting, and scales flat to 512K tokens in 2.24 MiB of state. Tl;dr, a three-staged architecture to separate information holding and reasoning across different timescales, in O(1) memory.

*(Note: This project has had several names, including Caldera and NiceFish; historical logs and charts under `docs/` and `assets/` reflect the original names.)*

---

# Why Ramekin Exists

Every sequence architecture hits one of two walls at long context:

- Standard Transformers keep an exact token-by-token KV cache — great for local copying, but state grows **O(L)** and prefill scales **O(L²)**.
- SSMs and Linear RNNs (Mamba-2, Gated DeltaNet) compress history into a fixed O(1) matrix — flat VRAM and O(1) inference, but uniform exponential decay smears distant entities together (0/32 exact recall at L ≥ 8,192).

Ramekin (25.07M params) splits memory across three timescales using only 6.7% of parameters for non-local memory, keeping total persistent state strictly **O(1)** (2.24 MiB):

![How Ramekin Compares to Standard Transformers and Mamba-2 Hybrids](assets/architecture_comparison.png)

## Headline Results

All evaluations use real text from PG-19 books and FineWeb-Edu (0% TinyStories), matched at ~25M parameters. The sealed test split (`data_8k/test.bin`, 12.1M tokens) has never been opened or evaluated; all numbers below are Val-Dev and diagnostic splits only.

- **#1 overall and #1 long-context NLL at 2.0B tokens:** 2.9966 overall vs AR++ 3.0156 (-0.0190), and 2.9098 at 16k–32k vs AR++ 3.1671 (**-0.2573 nats/token**). Crosses below AR++'s 2.0B long-context NLL after ~650M tokens (<1/3 the compute).
- **80.7× smaller VRAM and 2× faster decode at 512K:** flat 0.163 GiB peak VRAM (2.24 MiB state) vs AR++'s 13.15 GiB, with flat real-book NLL out to 353K tokens where AR++ collapses to 7.1–7.3.
- **Certified O(1) causal recall 32× past training length (500M Phase 2):** 80/80 (100%) on N=1 and 76/80 (95.0%) on N=16 across 64K–262K, including 16/16 (100%) at d=262,144 for both N=1 and N=16 (0/16 under zero-ablation), and 32/32, 32/32, 31/32, 28/32 on natural-text `recall.py`.
- **1.72× faster training via Kernel 2.0:** 151,921 tok/s (431.4 ms/step, 8.54 GiB VRAM) on an RTX 6000 Ada with exact Sinkhorn-15 autograd parity (`bwd_lg = 0.999998`).

---

# Architecture

Ramekin is a 6-layer, D=512, V=8,192 (tied embeddings) model that routes a 4-stream hyper-connection highway (mHC) across three memory tiers:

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

| Tier / Module | Params | Share | Design & Constant State |
| :--- | ---: | ---: | :--- |
| Local Chassis (L0–L5) | 19,198,488 | 76.6% | 6L SWA (W=64×4, 128×2), RoPE, attention sink, Canon-A/B/C/D (k=4), SwiGLU (d_ff=1368), 4-stream mHC. Bounded history: 144 attn / 8 MLP tokens. |
| Embeddings + Final Norm | 4,194,816 | 16.7% | Tied 8,192 × 512 byte-level BPE + RMSNorm. |
| Q6 ParallelBlockCortex | 1,088,206 | 4.3% | 64 spatial columns on a 6D hypercube (d_c=64, 2 ticks per 8-token block), lateral shunting inhibition, NMDA gating, and per-column 16×16 delta-rule fast weights F. |
| CleanCAM | 593,229 | 2.4% | 256 episodic slots, 4 heads (d_k=32, d_v=64/head), salience-gated top-4/block write at L3 + sparse top-4 `softmax1` sink read at L3 and L5. |
| **Total** | **25,074,672** | **100%** | **2.24 MiB total state at 524,288 tokens (O(1) in L)** |

---

# Benchmarks

![Ramekin Headline Benchmarks: 2.0B NLL, 512K O(1) Memory, and 262K Causal Recall](assets/extrap_and_memory.png)

## 2.0B Multi-Architecture Arena (~25M Params)

All models trained on the exact same 2.05B unique-token corpus (30,518 steps, batch 65,536) and evaluated on 64 held-out Val-Dev documents (0–32,768 tokens) plus `recall.py` (32 swapped pairs per condition):

| Model (~25M) | Overall NLL | 4k–8k | 16k–32k | L1024 | L4096 | L8192 | corr_L914 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ramekin** (raw, seed 1409) | **2.9966** | 3.0691 | **2.9098** | 1/32 (+0.03) | 0/32 (+0.03) | 1/32 (+0.03) | 0/32 (-0.72) |
| Ramekin (raw, seed 1410) | 3.0094 | 3.0824 | **2.9173** | 1/32 (+0.17) | 2/32 (+0.24) | 4/32 (+0.41) | 2/32 (-0.06) |
| AR++ (Transformer) | 3.0156 | **2.9590** | 3.1671 | **26/32 (+4.50)** | **27/32 (+3.32)** | **8/32 (+0.67)** | **17/32 (+1.35)** |
| NF2-Wide (raw) | 3.0347 | 3.1292 | 2.9719 | 3/32 (+0.13) | 1/32 (+0.07) | 2/32 (+0.07) | 3/32 (+0.14) |
| NF2-512 (raw) | 3.0373 | 3.1342 | 2.9708 | 1/32 (+0.13) | 1/32 (+0.04) | 0/32 (+0.02) | 2/32 (+0.10) |
| Dual-CAM (raw) | 3.0425 | 3.1212 | 2.9779 | 3/32 (+0.17) | 0/32 (+0.10) | 3/32 (+0.09) | 2/32 (+0.18) |
| Delta-CAM (raw) | 3.0434 | 3.1367 | 2.9775 | 2/32 (+0.23) | 0/32 (+0.08) | 0/32 (+0.04) | 3/32 (+0.22) |
| NoPE-Evict-256 (capped KV) | 3.0809 | 3.1433 | 3.0278 | 12/32 (+0.80) | 0/32 (+0.02) | 0/32 (+0.01) | 1/32 (-0.25) |

![2.0B Training NLL Overlay](assets/nll_scaling_overlay.png)

## 500M Arena: 353K Real-Book Extrapolation & 512K Memory

Evaluated on the 5 longest held-out PG-19 books in `val.bin` (up to 353,526 tokens) and B=1 decode up to 524,288 tokens ([`docs/archive/arena_report.md`](docs/archive/arena_report.md), [`experiments/r8_extrap/report_8.md`](experiments/r8_extrap/report_8.md)):

| Position Bin | AR++ (RoPE 100k) | Ramekin (g2.7) | Mamba-2 + SWA | Gated DeltaNet + SWA |
| :--- | ---: | ---: | ---: | ---: |
| 0–8k | **2.994** | 3.122 | 3.042 | 3.035 |
| 8k–32k | 3.187 | 3.274 | 3.189 | **3.183** |
| 32k–64k (8×) | 4.865 | 3.328 | 3.246 | **3.229** |
| 64k–128k (16×) | 6.853 | 3.339 | 3.245 | **3.231** |
| 128k–256k (32×) | 7.344 | 3.239 | 3.127 | **3.117** |
| 256k–353k (44×) | 7.104 | 3.309 | 3.222 | **3.210** |

| Context L | Ramekin State / Peak / Decode | AR++ State / Peak / Decode | VRAM Savings |
| ---: | :--- | :--- | ---: |
| 65,536 | 2.24 MiB / **0.163 GiB** / 18.59 tok/s | 768 MiB / 1.761 GiB / 66.17 tok/s | 10.8× |
| 131,072 | 2.24 MiB / **0.163 GiB** / 18.58 tok/s | 1.50 GiB / 3.388 GiB / 34.48 tok/s | 20.8× |
| 262,144 | 2.24 MiB / **0.163 GiB** / 18.63 tok/s | 3.00 GiB / 6.641 GiB / 18.19 tok/s | 40.7× |
| **524,288** | **2.24 MiB / 0.163 GiB / 18.61 tok/s** | 6.00 GiB / 13.147 GiB / 9.22 tok/s | **80.7× (2.0× faster)** |

## Certified O(1) Causal Recall (500M Phase 2)

After the 3-stage Phase 2 retrieval post-training (`sel` → `ret` → `Arm 2` hinge_cos), Ramekin recalls planted facts 32× past its 8K training length while holding 256/256 bank occupancy and flat ~1 GiB VRAM:

| Benchmark | Result | Causal Control / Notes |
| :--- | :--- | :--- |
| 64K / 128K / 262K Extrapolation (N=1) | **32/32 (100%) · 32/32 (100%) · 16/16 (100%)** | Zero-ablate @ 262K: **0/16 (0%)**, 0.0% absent |
| 64K / 128K / 262K Extrapolation (N=16) | **31/32 (96.9%) · 29/32 (90.6%) · 16/16 (100%)** | Zero-ablate @ 262K: **0/16 (0%)**, 0.0% absent |
| Multiplicity Sweep (d=8,192, n=64) | **N=4: 98.4% · N=8: 98.4% · N=16: 95.3% · N=32: 79.7%** | 0.0% absent across all N ≤ 32 |
| Natural-Text `recall.py` (`camreg_last`) | **L1k: 32/32 · L4k: 32/32 · L8k: 31/32 · corr: 28/32** | Val-Dev NLL 3.2869 (improves over raw 3.2908) |

## Scaling Curve (200M → 2.0B) & Kernel 2.0

A 50M-resolution checkpoint sweep from 200M to 2.0B shows a sharp emergence phase transition between 200M and 300M tokens (N=16 @ 8k jumps 34.4% → 70.3% → 93.8%, peaking at 64/64 = 100% at 650M), while crossing below AR++'s 2.0B long-context NLL (3.1671) in ~650M tokens:

![16-Point Scaling Curve (200M to 2.0B)](assets/param_equiv_curve.png)

Custom Triton kernels (`ParallelBlockCortex` + exact Sinkhorn-15 BF16 mHC) cut training step time from 743.8 ms to 431.4 ms on an RTX 6000 Ada ([`docs/REPORT_K20.md`](docs/REPORT_K20.md)):

| Configuration | ms/step | tok/s | Peak VRAM | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| Baseline compiled Ramekin + AdamW | 743.8 | 88,108 | 10.98 GiB | 1.00× |
| + Triton `ParallelBlockCortex` + static mask | 479.0 | 136,824 | 9.52 GiB | 1.55× |
| + skip `safe_l2_norm` + TF32 + BF16 CAM snaps | 458.6 | 142,920 | 8.56 GiB | 1.62× |
| **+ Exact BF16 mHC (Sinkhorn-15 VJP, cos=0.999998)** | **431.4** | **151,921** | **8.54 GiB** | **1.72× (-2.44 GiB)** |

---

# Current Milestone (`exp_r10`): Solving the 2.0B Livelock

Porting Phase 2 from 500M to the 2.0B checkpoint initially produced `v2_arm2`, which suffered +0.06 NLL drift (3.058) and a sharp inversion between d=8,192 and d=24,576 when sweeping `prio_decay`. Our Triton-parity Purity Probe (`max_k_err = 6.86e-7`, `max_prio_err = 2.21e-6`) isolated the exact mechanism:

- **`m_min` Inversion Livelock:** In `cam_ops_r10.py`, `prio = where(w_write > 0.1, max(prio, w_write * pt), prio)` has a fixed point at p* ≈ 0.859 where `sigmoid(20 * (0.95 - p)) = p`. Because `v2_arm2` had leaky filler salience (`salF_p99 = +8.63`, `fil95 = 730`), raising `prio_decay` past 0.9995 pushed `p_min(t_gold)` above p* (0.875–0.920), making `w_write < p_min`. That pinned gold's slot at `m_min`, causing 215–256 consecutive filler overwrites on the exact same slot. *(The earlier `pd(d)` hypothesis is retracted; full write-up in [`logs/r10_pd_crossing.md`](logs/r10_pd_crossing.md).)*
- **Two verified halves ready to combine:** `step1000` proves clean salience (`fil95 = 0`, `salF_p99 = -2.34`) + 3-Sem/1-Ep head freeze + KL anchor gives **zero NLL drift** (2.9977, +0.0011, `p_sink = 0.062`) and **100% bank purity** (`ovw = 0.0`, `p_min_g ≈ 0.03–0.05 << p*`), while `v2_arm2` proves `key_at_name = 1` + `hinge_cos` hits 93.8% @ 8k and 100% @ 24k whenever gold is not livelocked.

![Livelock Crossing and Mechanism](assets/livelock_crossing.png)

![NLL vs Bank Purity and key_at_name Attribution](assets/nll_vs_purity.png)

Per-job provenance, checkpoint MD5s, and JSON logs are indexed in [`logs/INDEX.md`](logs/INDEX.md). Next steps (unified Stage 1B/1C rescue, clean livelock fix, 262K retention, removing `key_at_name`, Chinchilla scaling, and FlyWire-inspired Q6 architectures) live in [`WIP.txt`](WIP.txt).

---

# Repository Layout

```text
Ramekin/
├── README.md        # Project overview, architecture comparison, and benchmarks
├── WIP.txt          # Immediate Stage 1B/1C fixes, medium-term, and long-term roadmap
├── assets/          # Diagrams and benchmark charts
├── models/          # Core model definitions and custom Triton kernels
├── src/             # Training, streaming, recall, and 512K extrapolation entrypoints
├── experiments/     # Experiment suites (2b_arena, hybrids, kernel_2_0, r7..r10)
├── scripts/         # Figure generation (make_readme_figs.py) and overnight harnesses
├── logs/            # Verified JSON outputs, INDEX.md, and diagnostic write-ups
└── docs/            # Milestone reports (REPORT_K20, HANDOFF) and historical archive
```

To regenerate all four custom README figures directly from `logs/*.json`:

```bash
uv run --with matplotlib --with numpy python scripts/make_readme_figs.py
```
