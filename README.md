# Ramekin (WIP)

Tl;dr, an attempt at making an architecture that is performant at long-distance tasks, with O(1) memory and inference.

A strictly O(1)-state language model that beats matched Transformers on long-context NLL, avoids Mamba-2's exponential forgetting, and scales flat to 512K tokens in 2.24 MiB of state. 

*(Note: This project has had several names, including Caldera and NiceFish; historical logs and charts under `docs/` and `assets/` reflect the original names.)*

---

# Why Ramekin Exists

Every sequence architecture hits one of two walls at long context:

- Standard Transformers keep an exact token-by-token KV cache — great for local copying, but state grows **O(L)** and prefill scales **O(L²)**.
- SSMs and Linear RNNs (Mamba-2, Gated DeltaNet) compress history into a fixed O(1) matrix — flat VRAM and O(1) inference, but uniform exponential decay smears distant entities together (0/32 exact recall at L ≥ 8,192).

Ramekin (25.07M params) splits memory across three timescales using only 6.7% of parameters for non-local memory, keeping total persistent state strictly **O(1)** (2.24 MiB):

![Ramekin vs. Standard Transformers and Mamba-2](assets/architecture_comparison.png)

---

# How It Works (The 3 Parts & The Theory)

Ramekin separates **syntax**, **running context**, and **exact facts** into three dedicated components instead of forcing one attention matrix or one decaying RNN state to do everything at once.

### 1. Local Chassis — Short-Range Syntax & Routing (93.3% of params)
- **What it does:** 6 layers of sliding-window attention (64–128 tokens) with short causal convolutions (`k=4`), SwiGLU MLPs, and a 4-lane residual highway (`mHC`) that dynamically mixes streams between layers.
- **The theory:** Most language structure is local. Paying O(L²) attention across the whole document just to read 50 tokens back wastes compute and memory. Locking local syntax into a fast, fixed-window backbone frees the non-local memory modules to focus strictly on long-range information.

### 2. Q6 Spatial Cortex — Mid/Long-Range World State (4.3% of params)
- **What it does:** Compresses every 8 tokens into a 64-column recurrent sheet arranged on a 6D geometry, where each column carries its own `16×16` delta-rule fast-weight matrix. Runs after layer 2 and feeds causal context codes into layers 3 and 5.
- **The theory:** Long documents need a continuously updated *gist* — topic, narrative state, tone — not just raw token lookup. A recurrent fast-weight sheet holds compressed world state in O(1) memory without choking on individual tokens.

![Q3 Spatial Cortex Demo](assets/q3_cortex_demo.gif)

### 3. CleanCAM — Episodic Slot Memory (2.4% of params)
- **What it does:** A fixed 256-slot content-addressed key-value table. At layer 3, a learned salience gate selects the most informative tokens per block to write; at layers 3 and 5, 4 sparse top-4 attention heads read from the table with a `softmax1` sink (letting heads abstain when nothing matches).
- **The theory:** Any fading recurrent state eventually blurs specific entities together over tens of thousands of tokens. Separating **episodic storage** into discrete key-value slots lets the model hold exact facts across 262K+ tokens in O(1) memory without exponential decay.

```mermaid
flowchart LR
    IN["Tokens"] --> L02["Local Chassis (L0–L2)<br/>Sliding-Window Attn + mHC"]
    L02 --> Q6["Q6 Spatial Cortex<br/>64 cols + fast weights (gist)"]
    L02 --> L3["L3"]
    L3 --> CAM["CleanCAM<br/>256 episodic slots (exact facts)"]
    Q6 --> L35["Inject at L3 & L5<br/>+ Local Chassis (L4–L5)"]
    CAM --> L35
    L35 --> OUT["Next-Token Logits"]
```

---

# Benchmarks

All evaluations use real text from PG-19 books and FineWeb-Edu (0% TinyStories), matched at ~25M parameters. The sealed test split (`data_8k/test.bin`) has never been opened or evaluated; every number below is Val-Dev or diagnostic only.

![Ramekin Headline Benchmarks](assets/extrap_and_memory.png)

## 2.0B Token Arena (~25M Params)

Trained on the exact same 2.05B unique-token corpus and evaluated on 64 held-out Val-Dev documents (0–32,768 tokens):

| Model (~25M) | Overall NLL | 4k–8k | 16k–32k |
| :--- | ---: | ---: | ---: |
| **Ramekin** (seed 1409) | **2.9966** | 3.0691 | **2.9098** |
| Ramekin (seed 1410) | 3.0094 | 3.0824 | **2.9173** |
| AR++ (Standard Transformer) | 3.0156 | **2.9590** | 3.1671 |
| NF2-Wide | 3.0347 | 3.1292 | 2.9719 |
| Delta-CAM | 3.0434 | 3.1367 | 2.9775 |
| NoPE-Evict-256 (capped KV) | 3.0809 | 3.1433 | 3.0278 |

Ramekin wins #1 overall and beats the matched Transformer by **-0.257 nats/token** at 16k–32k — crossing below AR++'s 2.0B long-context NLL after just ~650M tokens (<1/3 the compute).

## Extreme-Length Extrapolation (353K Real Books & 512K Memory)

On the 5 longest held-out PG-19 books (up to 353K tokens, 500M arena), the standard Transformer's RoPE collapses past 32K while O(1) models stay flat:

| Position Bin | AR++ (Transformer) | Ramekin | Mamba-2 + SWA | Gated DeltaNet + SWA |
| :--- | ---: | ---: | ---: | ---: |
| 0–8k | **2.994** | 3.122 | 3.042 | 3.035 |
| 32k–64k | 4.865 | 3.328 | 3.246 | **3.229** |
| 128k–256k | 7.344 | 3.239 | 3.127 | **3.117** |
| 256k–353k | 7.104 | 3.309 | 3.222 | **3.210** |

At **524,288 tokens** (B=1 decode), Ramekin uses a flat **0.163 GiB** peak VRAM (2.24 MiB persistent state) and decodes at **18.6 tok/s**, compared to AR++'s **13.15 GiB** VRAM (**80.7× larger**) and **9.2 tok/s** (**2× slower**).

## Causal Recall & Scaling

- **Certified 262K causal recall (500M retrieval-tuned):** 100% (80/80) on single facts and 95.0% (76/80) with 16 distractors across 64K–262K — including **16/16 (100%) at 262K** (32× past training length), dropping to **0/16 (0%)** when CleanCAM is zeroed out. On natural-text `recall.py`, the retrieval-tuned model scores **32/32, 32/32, 31/32, 28/32** across L1k/4k/8k/correction while slightly improving Val-Dev NLL over raw pretrain.
- **Scaling phase transition:** A 50M-resolution sweep from 200M → 2.0B shows sharp retrieval emergence between 200M and 300M tokens (34% → 94%, peaking at 100% at 650M).
- **Training throughput (Kernel 2.0):** Custom Triton kernels (`ParallelBlockCortex` + exact Sinkhorn-15 BF16 mHC) take training from **88.1k → 151.9k tok/s** (**1.72× speedup**, `-2.44 GiB` VRAM) on an RTX 6000 Ada with exact autograd parity (`cos = 0.999998`). Full breakdown in [`docs/REPORT_K20.md`](docs/REPORT_K20.md).

![16-Point Scaling Curve (200M to 2.0B)](assets/param_equiv_curve.png)

---

# Current Focus: Unifying 2.0B NLL & Retrieval

Porting retrieval post-training from 500M to the 2.0B checkpoint initially introduced a sharp failure mode where short-distance (8K) and long-distance (24K) recall inverted depending on priority decay.

Probing the CleanCAM write kernel step-by-step isolated the exact bug:

- **Slot-Priority Livelock:** When filler tokens leak through the salience gate, table minimum priority `p_min` crosses a fixed point (`p* ≈ 0.859`) where a newly written gold fact receives a write weight `w_write < p_min`. Because the slot's priority never rises above `p_min`, it stays pinned as the lowest-priority slot and gets overwritten **215–256 times in a row** by incoming filler.
- **Two solved halves ready to combine:** Tightening the salience gate eliminates filler leakage completely (`0` leaky filler writes, `0` overwrites, **100% intact gold**, and **2.9977 NLL — zero regression** from raw pretrain), while entity-key binding delivers **93.8% @ 8K** and **100% @ 24K** whenever the slot isn't livelocked.

![Short vs. Long Recall Inversion and Slot Livelock](assets/livelock_crossing.png)

![NLL Preservation, Bank Purity, and Entity-Key Binding](assets/nll_vs_purity.png)

Full diagnostic write-up in [`logs/r10_pd_crossing.md`](logs/r10_pd_crossing.md), per-run provenance in [`logs/INDEX.md`](logs/INDEX.md), and the next-steps roadmap (unifying the 2.0B checkpoint, solving 262K retention cleanly, removing `key_at_name`, Chinchilla scaling, and FlyWire-inspired Q6 designs) in [`WIP.txt`](WIP.txt).

---

# Repo Layout

```text
Ramekin/
├── README.md        # Project overview, theory, and benchmarks
├── WIP.txt          # Next steps and long-term research roadmap
├── assets/          # Diagrams and benchmark charts
├── models/          # Core model definitions and custom Triton kernels
├── src/             # Training, streaming, recall, and 512K eval scripts
├── experiments/     # Experiment suites (2b_arena, hybrids, kernel_2_0, r7..r10)
├── scripts/         # Figure generation (make_readme_figs.py) and harnesses
├── logs/            # Verified result JSONs, INDEX.md, and diagnostic notes
└── docs/            # Milestone reports (REPORT_K20, HANDOFF) and archive
```

Regenerate all custom README figures directly from `logs/*.json`:

```bash
uv run --with matplotlib --with numpy python scripts/make_readme_figs.py
```
