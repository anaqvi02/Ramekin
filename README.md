# Ramekin-1 (`G30`) — `exp_r10` Milestone Wrap-Up

**Ramekin-1 (`G30`)** is a **25.07M-parameter**, strictly **O(1)-state streaming** memory-augmented language model (`6` layers, `D=512`, `V=8192` tied embeddings) coupling three cooperating memory timescales on a 4-stream **mHC** residual highway:

1. **Local Chassis (`L0–L5`, 93.3% of params):** Sliding-Window Attention (`W=64` on `L0–L3`, `W=128` on `L4–L5`) + causal depthwise `Canon-ABCD` convs (`k=4`) + SwiGLU MLPs + bounded detached history (`ATTN_HIST=144`, `MLP_HIST=8`) for lossless 512-token chunked streaming.
2. **Q6 `ParallelBlockCortex` (4.34% of params):** `64` spatial columns (`d_c=64`, `k_ticks=2`) with lateral routing and per-column `16×16` fast-weight memory ticking once per `8` tokens (written after `L2`, read at `L3` and `L5`).
3. **`CleanCAM` (2.37% of params):** Fixed `M=256`-slot episodic content-addressed table (`4` heads, `d_k=128`, `d_v=256`) with salience-gated eviction and sparse top-4 `softmax1` sink readout (written at `L3`, read at `L3` and `L5`).

### `exp_r10` Milestone Status
`exp_r10` set out to diagnose why the `2.0B`-token pretrained checkpoint (`g30_2b.pt`, Track A `overall = 2.9966`, `16k–32k = 2.9098`) and its retrieval fine-tune (`g30_2b_v2_arm2.pt`) exhibited a sharp distance inversion between `d = 8,192` and `d = 24,576`, and to isolate the exact ingredients required for a single unified `2.0B` checkpoint.

We now have **exact Triton-parity proof** of the root cause (`m_min` Inversion Livelock) and **two verified complementary halves** on the identical `2.0B` architecture — ready for the unified Stage 1B/1C rescue run documented in [`WIP.txt`](WIP.txt).

---

## Key Findings

### 1. The `m_min` Inversion Livelock (`8037`, Triton-Parity Verified)

![Livelock Crossing](assets/livelock_crossing.png)

> **Retraction of earlier `pd(d)` framing:** An initial sweep (`8025`) suggested no single global constant `prio_decay` could pass both `d=8,192` and `d=24,576` simultaneously. **That claim is retracted.** Do **not** use or fit a distance-dependent `pd(d)`.

Our fp32 PyTorch mirror of `_cam_write_r10_fwd_kernel` (`exp_r10/probe_purity.py`, job `8037`) matched the Triton kernel to machine precision across all 12 checkpoint × cell × `pd` runs (**`max_gate_err = 0.0`**, **`max_k_err = 6.855e-07`**, **`max_prio_err = 2.205e-06`**, `OKGATE PASS n_ok=13 n_err=0`) and proved the inversion is caused by **`m_min` Inversion Livelock** in `exp_r10/cam_ops_r10.py`:

```python
sig_evict = tl.sigmoid(20.0 * (pt - p_min - 0.05))
...
prio = tl.where(w_write > 0.1, tl.maximum(prio, w_write * pt), prio)
```

For `pt ≈ 1.0`, `sigmoid(20 * (0.95 - p)) = p` has a fixed point at **`p* ≈ 0.859`** (`~0.858–0.859`):
- On **`v2_arm2`**, leaky filler salience (`salF_p95 = +4.69`, `salF_p99 = +8.63`, `fil95 = 730 > 256` before `t_gold ≈ 24k`) saturates the 256-slot bank before gold arrives at `d = 8,192`:
  - At **`pd = 0.999`**, `p_min_g = 0.8465 < p*` yields `w_g = 0.8877 > p_min_g`, lifting `gold_slot` above `m_min` → **`ovw = 0.0`**, `pres_q = 100%`, **`16/16` (`27/32` at `n=32`)**.
  - At **`pd = 0.9995` / `0.9999`**, `p_min_g = 0.8746` / `0.9205 > p*` yields `w_g = 0.8148` / `0.6284 < p_min_g`. Taking `max(prio, w_write * pt)` leaves `gold_slot` **pinned at `m_min`**, so the next **`214.6` / `256.2`** high-salience filler writes hammer that exact same slot (`j0_gold = 0.0`, `j1_gold = 0.0`) while leaving the 15 early distractors untouched (`wrg = 0.875–0.938`).
- At **`d = 24,576`** (`t_gold ≈ 8k`, `fil95 = 221 < 256`), empty slots remain (`p_min_g = 0.0`, `w_g = 0.9997`), so `pd = 0.9995 / 0.9999` retain gold untouched (`ovw = 0.0`, `pres_q = 100%`, **`31/32`** at `n=32` and **`16/16`** at `n=16`).

---

### 2. Complementary Halves: NLL & Bank Purity vs. `key_at_name` Binding

![NLL vs Purity and Attribution](assets/nll_vs_purity.png)

- **`step1000` (`r10_s1bcont_armA_step1000.pt`, job `8035` & `8037`)** proves that Stage 1A's filler-margin hinge (`salF_p99 = -2.344`, `fil95 = 0`) + `Arm A` (`3 Sem + 1 Ep` head freeze) + `L = 2048` KL anchor achieves:
  - **Zero Track A NLL regression:** `overall = 2.9977 (+0.0011)`, `16k–32k = 2.9104 (+0.0006)`, `p_sink = 0.0621` (passing all 3 `OkGate` checks in `8035`).
  - **100% memory bank purity across all `pd ∈ {0.999, 0.9995, 0.9999}`:** `p_min_g = 0.030–0.047 << p*`, `w_g = 1.0`, `pres_q = 100%`, `ovw = 0.0`, `blk = 0`.
  - Its flat `1/32` synthetic recall is purely a readout key-binding gap (`key_at_name = 0` spreads attention uniformly across all 16 stored facts: `j1_gold ≈ 0.040` vs `j1_dist/15 ≈ 0.042–0.047`).
- **`v2_arm2` (`g30_2b_v2_arm2.pt`, jobs `8025`, `8026`, `8031`, `8034`, `8037`)** proves that **`key_at_name = 1` + `Arm 2` `hinge_cos`** delivers **`93.8% @ 8k`** (`60/64` in `8034`) and **`100% @ 24k`** (`16/16` for `N=4, 8` in `8026`, `31/32` for `N=16` in `8025`) whenever gold is not livelocked — at the cost of `+0.0616` NLL drift (`p_sink = 0.4126`) and leaky `salience_proj` (`fil95 = 730`).

---

### 3. Verified `exp_r10` Run Summary (`8025`–`8037`)

| Job | Checkpoint (`MD5`) | `pd` / `katn` / `wb` | Track A `ov` (Δ) | `16k–32k` (Δ) | `p_sink` | `recall.py` (`L1k/4k/8k/corr`) | `N=16 @ 8k` | `N=16 @ 24k` | Key Result |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `8025` | `g30_2b_v2_arm2.pt` (`6df75149`) | `0.9999` / `1` / `128` | `3.0585 (+0.0619)` | `2.9701 (+0.0603)` | `0.3937` | `31/31/31/15` | `1/32 (3.1%)` | **`31/32 (96.9%)`** | Full `pd` sweep shows sharp `8k ↔ 24k` inversion |
| `8026` | `g30_2b_v2_arm2.pt` (`6df75149`) | `0.9999` / `1` / `128` | — | — | — | — | — | `N=4,8: 16/16 (100%)` | `N=1,16 @ 262k: 0/16` (`W(0.9999)≈120k`)¹ |
| `8031` | `g30_2b_v2_arm2.pt` (`6df75149`) | `0.999` / `1` / `128` | `3.0582 (+0.0616)` | `2.9684 (+0.0586)` | `0.4126` | `31/31/31/15` | **`27/32 (84.4%)`** | `2/32 (6.2%)` | Apples-to-apples NLL; `pd_sweep` matches `8025` |
| `8034` | `g30_2b.pt` (`34d413f6`) vs `v2_arm2` (`6df75149`) | `0.999` / `0↔1` / `128` | — | — | — | — | `v2: 8/64 → 60/64` | `v2(0.9999): 31/32` | `raw` stays `6/64` (`Δ=0`); verdict **`MIXED`** |
| `8035` | `r10_s1bcont_armA_step1000.pt` (`f3542880`) | `0.999` / `0` / `16` | **`2.9977 (+0.0011)`** | **`2.9104 (+0.0006)`** | **`0.0621`** | `13/13/13/4` (`+1.05`) | `1/32 (3.1%)` | `1/32 (3.1%)` | **3/3 `OkGate` PASS**; flat `1/32` across all `pd` |
| `8037` | `v2_arm2` (`6df75149`) & `step1000` (`f3542880`) | `0.999..0.9999` | — | — | — | — | `v2: 16/16→1/16` | `v2: 1/16→16/16` | **Triton parity (`kErr=6.9e-7`)**: proves `m_min` livelock (`ovw=215..256`) vs `step1000` (`fil95=0, ovw=0`) |

¹ `8026` wrote all 4 `long` cells cleanly into [`logs/results_eval_v2_arm2_long.json`](logs/results_eval_v2_arm2_long.json); its Slurm exit code `3` came solely from `OkGate` seeing 0 NLL/recall gates registered in `--mode long`.

---

## Repository Layout

```text
├── README.md                    # This milestone overview & embedded figures
├── WIP.txt                      # Immediate (Stage 1B/1C), medium-term, and long-term roadmap
├── assets/                      # High-DPI README figures generated strictly from logs/*.json
│   ├── livelock_crossing.png
│   └── nll_vs_purity.png
├── logs/                        # Verified exp_r10 result JSONs + diagnostic write-ups (no weights/raw dumps)
│   ├── INDEX.md                 # Job ID → filename → checkpoint MD5 → settings → verdict table
│   ├── r10_pd_crossing.md       # Full Purity Probe & prio_decay diagnostic report
│   └── results_*.json           # 18 verbatim JSON outputs from MFCF runs
├── exp_r10/                     # Isolated exp_r10 Python & Slurm scripts (no tracked models/*.py edits)
├── scripts/
│   ├── make_readme_figs.py      # Reproducible figure generator (reads only logs/*.json)
│   └── overnight/               # Baseline camrec / distprobe / multifact harnesses
├── models/                      # Untouched core G27/G28/G29/G30 & Triton kernel sources
├── exp_2b/, exp_r7/..exp_r9/    # Prior scaling, retrieval, and ablation experiment scripts
└── docs_local/                  # Earlier milestone reports, HANDOFF.md, and Kernel 2.0 write-ups
```

### Reproducing the Figures

```bash
uv run --with matplotlib --with numpy python scripts/make_readme_figs.py
```

All metrics in `assets/*.png` are loaded directly from `logs/*.json` with zero hardcoded values. See [`logs/INDEX.md`](logs/INDEX.md) for full run provenance and [`WIP.txt`](WIP.txt) for next steps.
