# NiceFish-1 (`G30`) — Full Model Report, Phase 2 Pipeline & Upgrade Roadmap

**Status Snapshot:** `2026-12-23 03:00 EST` | All numbers below are copied verbatim from verified cluster logs & eval JSONs (`mfcf-teaching` and `watcloud`).

---

## 1. Executive Headline

For the exact same **~25M parameter budget** and identical **`2.05B` unique-token corpus** (`exp_2b/train_2b.bin`), **NiceFish-1 (`G30`, `25,074,672` params)** — replacing global attention with our **`6.7%`-parameter homebrewed non-local pair (`Q6 ParallelBlockCortex` + `CleanCAM`)**:

- **Beat `AR++` (full Transformer) on `overall` Val-Dev NLL:** **`2.9966`** vs. `3.0156` (`-0.0190`), breaking the `3.00` barrier with a 25M model.
- **Annihilated `AR++` on `16k–32k` Val-Dev NLL:** **`2.9098`** vs. `3.1671` (**`-0.2573` NLL** — over a quarter-nat!).
- **Maintained flat `O(1)` memory out to `524K` tokens:** **`2.24 MiB`** state (**`80.7×` smaller** than `AR++` at `512K`, **`2×` faster decode**).
- **Certified `O(1)` causal recall (500M `s2_arm2.pt`):** **`372/384 = 96.9%`** across `N={4,8,16} × d={8192,24576}` (`zero/shufv <= 0.062`, `0/384 absent`), and **`16/16 (100%)`** at **`d = 262,144`** for both `N=1` and `N=16` (`0/16` zero-ablate).
- **Crushed training speed via Kernel 2.0 (`RTX 6000 Ada`):** **`88,108 → 151,661 tok/s` (`1.72×`, `-2.43 GiB` VRAM)**.

---

## 2. Complete Technical Architecture of NiceFish-1 (`G30`)

### 2.1 Exact Parameter Budget (`25,074,672` trainable params)
| Component | Exact Params | Share | Key Config |
| :--- | ---: | ---: | :--- |
| **`embed` (tied LM head)** | `4,194,304` | `16.7%` | `V = 8,192`, `D = 512`, `std = 0.02` |
| **6× Local Backbone layers** | `19,198,488` | `76.6%` | SWA + Canon-A/B/C/D + mHC + SwiGLU (`d_ff = 1,368`) |
| **`Q6 ParallelBlockCortex`** | `1,088,206` | `4.3%` | `N = 64` cols, `d_c = 64`, `d_f = 16`, `k_ticks = 2`, `block = 8` |
| **`CleanCAM`** | `593,157` | `2.4%` | `M = 256` slots, `H = 4`, `d_k = 32`, `d_v = 64`, `theta_hit = 0.65` |
| **Final RMSNorm / misc** | `517` | `0.0%` | `norm(mean)` before tied `embed.weight` |

### 2.2 Layer-by-Layer Dataflow (`4` mHC Hyper-Streams)
```mermaid
flowchart TD
    IN["ids [B, T] (EOS=0, PAD=-1)"] --> EMB["embed(ids) [B, T, 512] -> 4 mHC streams"]
    EMB --> L0["L0: mHC + SWA(W=64) + Canon-A/B -> mHC + SwiGLU(1368) + Canon-C/D"]
    L0 --> L1["L1: mHC + SWA(W=64) + Canon-A/B -> mHC + SwiGLU(1368) + Canon-C/D"]
    L1 --> L2["L2: mHC + SWA(W=64) + Canon-A/B -> Q6 Cortex.write_blocks() -> SwiGLU"]
    L2 --> L3["L3: mHC + SWA(W=64) + CleanCAM.write_cam() + read(j=0) + cortex.read(j=0) -> SwiGLU"]
    L3 --> L4["L4: mHC + SWA(W=128) + Canon-A/B -> mHC + SwiGLU(1368) + Canon-C/D"]
    L4 --> L5["L5: mHC + SWA(W=128) + CleanCAM.read(j=1) + cortex.read(j=1) -> SwiGLU"]
    L5 --> OUT["RMSNorm(mean) -> tied F.linear(embed.weight) -> logits [B, T, 8192]"]
```

### 2.3 Local Chassis (Held Constant in Paper Controls)
- **Sliding-Window Attention:** `WINDOWS = (64, 64, 64, 64, 128, 128)` via `flex_attention` with RoPE, QK-gain, learned temperature (`log_temp`), attention sink, and value gate (`vgate` on L1–L5).
- **Canon Depthwise Convs (causal `k=4`, `groups=C`):** `canon_a` (pre-attn), `canon_b` (on `qkv`), `canon_c` (pre-MLP), `canon_d` (gated SwiGLU, zero-init).
- **mHC Routing (`4` streams):** `Linear(512, 24)` on the mean stream → Sinkhorn-15 doubly-stochastic mixing matrix `R`, `pre`, `post`.
- **Bounded Detached History:** `ATTN_HIST = 144`, `MLP_HIST = 8`, `LEX_HIST = 8` — exact EOS/document isolation via `seg = cumsum(ids == 0)`.

### 2.4 Non-Local Pair (`6.7%` of Params, Strictly `O(1)`)
1. **`Q6 ParallelBlockCortex` (World-State Working Memory, `1.09M` params):**
   - Pools tokens into `block_size = 8` blocks, projects `RMSNorm(512) → 16 × 64` into input columns `0..15` of a `64`-column cortical sheet.
   - Learned 6D positions initialized on hypercube `{-0.85, +0.85}^6` (squashed to radius `R=2.0`), pairwise distance `d_ij`, low-rank + sparse bias `B_ij`, sigmoid conduction delay `tau_ij = σ(α(d_ij − r) − β B_ij)^4`, and lateral shunting inhibition `I_ij`.
   - `k_ticks = 2` recurrent updates per block: dual-timescale attention (`one_m_tau` current + `tau` delayed previous), multiplicative **NMDA gating**, divisive normalization (`gamma_route`, `gamma_lat`), gated residual update.
   - **Native per-column delta-rule fast-weight matrix `F ∈ R^{64 × 16 × 16}`:**
     $$F_{\text{cur}} = a_f F_{\text{prev}} + b_f \left(v_f - F_{\text{dec}} k_f\right) k_f^\top$$
   - Reads out columns `48..63` → `codes [B, T, 256]`, shifted by 1 block (strictly causal!), injected at **L3 & L5** via `r_projs[j](r_norms[j](c_tok)) * r_gammas[j]`.
2. **`CleanCAM` (Persistent Zero-Decay Episodic Bank, `593K` params):**
   - **`M = 256` slots, `H = 4` heads, `d_k = 32`/head, `d_v = 64`/head, zero temporal decay.**
   - **Write (once at L3):** splits into `16`-token blocks; picks **top-4 highest-salience tokens** per block; writes with `safe_l2_norm` keys and unit-RMS values into `M = 256` bank (`triton_cam_write_g30`).
   - **Read (at L3 & L5):** asymmetric query `q_projs[j](r_norms[j](z))`, **softmax-1 with sink** over live slots, gated residual output `out_projs[j](y) * σ(g_read[j](rn)) * read_scales[j]` (`read_scales` init `6.0`, `wd = 0.0`).

---

## 3. Why Phase 2 Exists — The Exact 3-Stage Post-Training Pipeline

Pure LM cross-entropy on `train_2b.bin` rewards `CleanCAM` for averaging broad semantic prose (which is *why* raw `g30_2b.pt` gets **`2.9098`** at `16k–32k`), **not** for sharp `--key-at-name` slot binding. So raw pretrain checkpoints always score `0–3/32` on natural-text needle recall until Phase 2 turns `CleanCAM` into a laser-sharp associative store.

### The 3 Mandatory Sub-Stages (`--phase both` → `Arm 2`)

| Stage | Trainable Params | Objective & Data | What It Fixes |
| :--- | :--- | :--- | :--- |
| **1. `sel` (200 steps)** | `cam.salience_proj` **only** | Supervised top-1/top-4 block selection on `MultiFact` (`L=2048/4096/8192, N=1..8`) | Teaches the write gate to **admit facts and reject background filler** (`top1: 0% → 100%` in 3 steps!). |
| **2. `ret` (1,200 steps)** | `RET_PARAMS` (`salience_proj` **FROZEN**) | `key_at_name=last` hard-gather + InfoNCE + embedding cosine + **`w_nat=1.0` natural-text replay** (`L=1024`) | Teaches keys/queries to bind the entity name without hurting natural language (`32/32, 32/32, 31/32, 28/32` on 500M!). |
| **3. `Arm 2` (600 steps)** | `RET_PARAMS` (`salience_proj` **FROZEN**) | `N=16` hard-negative multiplicity (`L=4096, 8192`) + **fp32 `hinge_cos`** on L2-normed `k_write` (`margin=0.30, λ=0.10, warmup=150`) | Breaks key collapse under crowding (`ff_cos: +0.867 → +0.422`), lifting `N=16` from `71.9% → 95.3%` (`372/384 = 96.9%` certified, `16/16 @ 262K`). |

> [!CAUTION]
> **Standing Rule (Learned the Hard Way in Job `7871` → `7878`):**
> **NEVER** run `camrec.py --phase ret` directly from a raw pretraining checkpoint (`g30*.pt`).
> - `7871` skipped `sel`, leaving `cam.salience_proj` frozen at raw weights (`sal_b=-0.256, sal_wn=1.118`) vs. 500M `camdiv_d00.pt` (`sal_b=-1.541, sal_wn=4.042`). Result: bank filled with filler (`absent=0.41–0.88`, `0/32` recall).
> - Fixing it to **`--phase both --steps 200 --ret-steps 1200`** (`job 7878`, running now) nailed **`top1=1.000, top4=1.000, loss=0.0000` by step 25**, and by `ret step=600/1200` already hit **`ce=0.2585, gap=+9.44, acc=0.990, emb_cos=+0.602`!**

*(Also remember: NEVER use inline 90/10 replay with `salience_proj` unfrozen at `lr=3e-4` — Report 9 `job 7845` proved LM gradients fight the write gate and break `absent` from `0.000 → 0.297`.)*

---

## 4. What Else We Need to Make It Even Better (NiceFish-2 Upgrades)

Based strictly on measured failure modes (keeping the local chassis 100% locked per our NeurIPS/ICLR discipline rule!):

1. **Fix `CleanCAM`'s Welch / Crowding Ceiling (`4×32 → 2×64`, `M=256 → 512`):**
   - Cuts Welch bound **`0.1657 → 0.1085` (`M=256`) / `0.1170` (`M=512`)**, fixing the `N=32` dip (`79.7%`) and head 1's stuck `0.83` cosine.
2. **Add Targeted Soft Delta-Erasure + Content-Addressed Free-Slot Allocation:**
   - `V_j ← V_j + β_t g_t e_j (v_t − V_j)` on matching keys (`c_j* ≥ θ_match`) to eliminate stale duplicates on **`correction_L914`**.
   - Write novel keys to `argmin u_j` (zero discrete write collisions for `N ≤ M`).
3. **Add Explicit Learned Sink `(b_sink, v_sink)` + Higher `s_init`:**
   - Eliminates dependency on a filler baseline for abstention (`P(abstain|absent)` at `N=16` jumps `0.034 → 0.747` while keeping `P(hit|present) ≥ 0.9966`).
4. **Upgrade Kernel 2.0's `fast_mix_mhc` Sinkhorn VJP:**
   - Current BF16 `mHC` hits **`151,661 tok/s` (`1.72×`, `8.55 GiB`)** on RTX 6000 Ada, with `bwd_lg cos = 0.9549` from a 1-step Jacobian approx. Swapping in the exact Sinkhorn-15 reverse loop brings `bwd_lg` to `0.99999+` before using Kernel 2.0 for full 2.0B training runs.
5. **Phase 2 for Pure-NiceFish Hybrids (`Delta-CAM`, `NF2-512`, `NF2-Wide`, `Dual-CAM`):**
   - Our `2.0B` curves already proved the `Q6 Cortex + mHC + Canon` chassis adds `~-0.05` to `-0.10` NLL over plain SWA+Delta-CAM — keeping `Q6 Cortex` + upgrading only `CleanCAM → Delta-CAM-512` is the highest-leverage next model.

---

## 5. Live 2.0B Arena Scoreboard (`2026-12-23 03:00 EST`)

### Completed (All `2.0B` Unique Tokens, Exact Track A 64-Doc Split)
| Model (`~25.0M`) | `overall` | `4k–8k` | **`16k–32k`** | `L1024` | `L4096` | `L8192` | `corr_L914` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`NiceFish-1 (G30)`** (`7847`, raw) | **`2.9966`** | `3.0691` | **`2.9098`** | `1/32` *(P2 running)* | `0/32` | `1/32` | `0/32` |
| **`AR++`** (`7848`) | `3.0156` | **`2.9590`** | `3.1671` | `26/32 (+4.50)` | `27/32 (+3.32)` | `8/32 (+0.67)` | `17/32 (+1.35)` |
| **`Delta-CAM`** (`7868`+`7877`, raw) | `3.0434` | `3.1367` | `2.9775` | `2/32 (+0.23)` | `0/32 (+0.08)` | `0/32 (+0.04)` | `3/32 (+0.22)` |
| **`NoPE-Evict-256`** (`7869`+`7870`) | `3.0809` | `3.1433` | `3.0278` | `12/32 (+0.80)` | `0/32 (+0.02)` | `0/32 (+0.01)` | `1/32 (-0.25)` |

### Active Fleet (Zero Errors)
| Job | Model / Hardware | Progress | Key Live Metric | ETA |
| :--- | :--- | :--- | :--- | :--- |
| **`7878`** | **`NiceFish-1 (2.0B)` Phase 2** / MFCF `RTX 6000 Ada` | Stage 1 `600 / 1,200` | `acc=0.990, gap=+9.44, ce=0.259` | **`~1h45m`** |
| **`815278`** | `NF2-512` / WATcloud `RTX 4090` | `23,000 / 30,518` (`75.4%`) | `mean100=3.1047` | **`~1h40m`** |
| **`815279`** | `NF2-Wide` / WATcloud `RTX 3090` | `19,000 / 30,518` (`62.3%`) | `mean100=3.1765` | `~3h05m` |
| **`815280`** | `Dual-CAM` / WATcloud `RTX 3090` | `12,000 / 30,518` (`39.3%`) | `mean100=3.2148` | `~7h50m` |
