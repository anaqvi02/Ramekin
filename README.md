# Ramekin (WIP)

Tl;dr, an attempt at making an architecture that is performant at long-distance tasks, with O(1) memory and inference.

A strictly O(1)-state language model that beats matched Transformers on long-context NLL, avoids Mamba-2's exponential forgetting, and scales flat to 512K tokens in 2.24 MiB of state.

*(Note: This project has had several names, including Caldera and NiceFish; historical logs and charts under `docs/` and `assets/` reflect the original names.)*

---

# Why Ramekin Exists

At long context, existing models hit one of two walls:

- Standard Transformers keep a token-by-token KV cache — great for local copying, but memory grows **O(L)** and prefill scales **O(L²)**.
- SSMs and Linear RNNs (Mamba-2, Gated DeltaNet) compress history into one fixed O(1) matrix — flat memory and O(1) inference, but exponential decay blurs distant facts together (0/32 exact recall at 8K+).

Ramekin (25.07M params) splits memory across three timescales using only 6.7% of its parameters for long-range memory, keeping total state fixed at **2.24 MiB**:

![Ramekin vs. Standard Transformers and Mamba-2](assets/architecture_comparison.png)

---

# How It Works

Ramekin splits syntax, running context, and exact facts into three parts:

### 1. Local Chassis — Short-Range Syntax (93.3% of params)
- **What it does:** 6 layers of sliding-window attention (64–128 tokens), short causal convs (`k=4`), SwiGLU MLPs, and 4 residual streams (`mHC`) mixed between layers.
- **Why:** Most language structure is local. A fixed window handles nearby syntax cheaply, so the memory modules only have to deal with things further back.

### 2. Q6 Spatial Cortex — Running Context (4.3% of params)
- **What it does:** Compresses every 8 tokens into 64 recurrent columns on a 6D hypercube, each with its own `16×16` fast-weight matrix. Runs after layer 2 and feeds context into layers 3 and 5.
- **Why:** Long documents need a running gist (topic, plot, tone), not just raw lookup. A recurrent sheet tracks that in O(1) memory, passing signals both forward and backward across the cube.

![Q3 Spatial Cortex Demo](assets/q3_cortex_demo.gif)

### 3. CleanCAM — Exact Fact Memory (2.4% of params)
- **What it does:** A 256-slot key-value table. At layer 3, a learned gate writes the most important tokens per block. At layers 3 and 5, 4 heads read the top-4 matching slots, with a sink option so heads can abstain when nothing matches.
- **Why:** Any decaying recurrent state eventually blurs specific details over long distances. Keeping exact facts in separate slots lets the model recall them 262K+ tokens later without fading.

```mermaid
flowchart LR
    IN["Tokens"] --> L02["Local Chassis (L0–L2)<br/>Sliding-Window Attn + mHC"]
    L02 --> Q6["Q6 Spatial Cortex<br/>64 cols + fast weights (gist)"]
    L02 --> L3["L3"]
    L3 --> CAM["CleanCAM<br/>256 slots (exact facts)"]
    Q6 --> L35["Inject at L3 & L5<br/>+ Local Chassis (L4–L5)"]
    CAM --> L35
    L35 --> OUT["Next-Token Logits"]
```

---

# Benchmarks

All runs use real text from PG-19 books and FineWeb-Edu (no TinyStories), matched at ~25M parameters. The held-out test set (`data_8k/test.bin`) has never been opened or evaluated; everything below is Val-Dev or diagnostic splits.

![Ramekin Benchmarks](assets/extrap_and_memory.png)

## 2.0B Token Arena (~25M Params)

Trained on the same 2.05B unique-token corpus and evaluated on 64 Val-Dev documents (0–32,768 tokens):

| Model (~25M) | Overall NLL | 4k–8k | 16k–32k |
| :--- | ---: | ---: | ---: |
| **Ramekin** (seed 1409) | **2.9966** | 3.0691 | **2.9098** |
| Ramekin (seed 1410) | 3.0094 | 3.0824 | **2.9173** |
| AR++ (Standard Transformer) | 3.0156 | **2.9590** | 3.1671 |
| NF2-Wide | 3.0347 | 3.1292 | 2.9719 |
| Delta-CAM | 3.0434 | 3.1367 | 2.9775 |
| NoPE-Evict-256 (capped KV) | 3.0809 | 3.1433 | 3.0278 |

Ramekin takes #1 overall and beats the matched Transformer by **-0.257 nats/token** at 16k–32k — passing AR++'s 2.0B long-context NLL after ~650M tokens (<1/3 the compute).

## Long-Range Extrapolation (353K Books & 512K Memory)

On the 5 longest Val-Dev PG-19 books (up to 353K tokens, 500M runs), the Transformer's RoPE breaks down past 32K while O(1) models stay flat:

| Position | AR++ (Transformer) | Ramekin | Mamba-2 + SWA | Gated DeltaNet + SWA |
| :--- | ---: | ---: | ---: | ---: |
| 0–8k | **2.994** | 3.122 | 3.042 | 3.035 |
| 32k–64k | 4.865 | 3.328 | 3.246 | **3.229** |
| 128k–256k | 7.344 | 3.239 | 3.127 | **3.117** |
| 256k–353k | 7.104 | 3.309 | 3.222 | **3.210** |

At **524,288 tokens** (B=1 decode), Ramekin uses **0.163 GiB** peak VRAM (2.24 MiB state) at **18.6 tok/s**, vs. AR++'s **13.15 GiB** VRAM (**80.7× larger**) at **9.2 tok/s** (**2× slower**).

## Recall, Scaling & Speed

- **262K causal recall (500M retrieval-tuned):** 100% (80/80) on single facts and 95% (76/80) with 16 distractors across 64K–262K — including **16/16 at 262K** (32× past training length), dropping to **0/16** when CleanCAM is zeroed out. On natural-text `recall.py`, it scores **32/32, 32/32, 31/32, 28/32** (L1k/4k/8k/correction) while slightly improving NLL over raw pretrain.
- **Scaling:** A 50M-step sweep from 200M → 2.0B shows recall jumping sharply between 200M and 300M tokens (34% → 94%, peaking at 100% at 650M).
- **Training speed:** Custom Triton kernels for the Q6 cortex and BF16 mHC push training from **88.1k → 151.9k tok/s** (**1.72× faster**, `-2.44 GiB` VRAM) on an RTX 6000 Ada with exact backward parity. Details in [`docs/REPORT_K20.md`](docs/REPORT_K20.md).

![Scaling Curve (200M to 2.0B)](assets/param_equiv_curve.png)

---

# Current Focus: Unifying 2.0B NLL & Recall

When we moved retrieval fine-tuning from 500M to 2.0B, 8K and 24K recall flipped depending on the priority decay setting. Stepping through the CleanCAM write kernel showed why:

- **Slot livelock:** Leaky filler writes push the table's minimum priority `p_min` past `p* ≈ 0.859`, where a newly written gold fact gets a write weight `w_write < p_min`. Its slot stays stuck as the lowest-priority slot and gets overwritten **215–256 times in a row** by later filler.
- **Both halves work separately:** Tightening the salience gate stops filler leaks (`0` leaky writes, `0` overwrites, **100% intact gold**, and **2.9977 NLL — no drift** from raw pretrain), while entity-key binding gets **93.8% @ 8K** and **100% @ 24K** whenever gold isn't livelocked.

![Recall Inversion and Slot Livelock](assets/livelock_crossing.png)

![NLL, Bank Purity, and Entity-Key Binding](assets/nll_vs_purity.png)

More details in [`logs/r10_pd_crossing.md`](logs/r10_pd_crossing.md) and [`logs/INDEX.md`](logs/INDEX.md). Next steps and open questions live in [`WIP.txt`](WIP.txt).

---

# Repo Layout

```text
Ramekin/
├── README.md        # Overview, how it works, and benchmarks
├── WIP.txt          # Next steps and open research questions
├── assets/          # Diagrams, GIF, and charts
├── models/          # Model code and Triton kernels
├── src/             # Training, streaming, recall, and 512K eval scripts
├── experiments/     # Experiment suites (2b_arena, hybrids, kernel_2_0, r7..r10)
├── scripts/         # Plot/GIF generators and eval harnesses
├── logs/            # Result JSONs, INDEX.md, and notes
└── docs/            # Reports (REPORT_K20, HANDOFF) and archive
```

Regenerate the custom README plots from `logs/*.json`:

```bash
uv run --with matplotlib --with numpy python scripts/make_readme_figs.py
```
