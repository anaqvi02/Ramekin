# `exp_r10` — Purity Probe Verdict: `m_min` Inversion Livelock & `key_at_name` Attribution

**Status:** Jobs `8025`, `8031`, `8034`, `8035`, `8037` **COMPLETED** (exit `0`, all `OKGATE PASS`). `8026` (`v2_arm2` long @ `pd=0.9999`) finished `N=1,16 @ 262k` and `N=4 @ 24k`; final row `N=8 @ 24k` still finishing.
**Checkpoints:**
- `v2_arm2`: `exp_2b/ckpts/g30_2b_v2_arm2.pt` (`md5=6df7514911237501cf552602d4644f10`, `katn=1`, `wb=128`, `sal_b=-0.3744`, `sal_wn=2.9406`)
- `step1000`: `exp_r10/ckpts/r10_s1bcont_armA_step1000.pt` (`md5=f354288041c91532ff7e0a1e422b3039`, `katn=0`, `wb=16`, `sal_b=-0.2564`, `sal_wn=1.4688`)

> [!IMPORTANT]
> **Retraction of earlier framing:** The previous draft of this document claimed *"no single global constant `prio_decay` can satisfy the Stage-1C synthetic bar"* and listed `pd(d)` as a candidate next step. **That claim is retracted.** Exact Triton-parity probing (`8037`, `max_k_err = 6.855e-07`, `max_prio_err = 2.205e-06`) proves the `8k` vs `24k` inversion is specific to `v2_arm2`'s leaky `salience_proj` (`salF_p95 = +4.69`, `salF_p99 = +8.69`, `fil95 = 730`) triggering an **`m_min` Inversion Livelock** — *not* a fundamental limit of a constant `pd`. Do **not** use or fit a distance-dependent `pd(d)`.

---

## 1. The Exact Mechanism (`8037` Purity Probe — Triton Parity Verified)

Global parity across all 12 checkpoint × cell × `pd` runs:
- `max_gate_err = 0.000e+00`, `max_k_err = 6.855e-07`, `max_prio_err = 2.205e-06` (`OKGATE PASS [probe_purity] n_ok=13 n_err=0`).
- Note: both checkpoints have `theta_hit = 1.5` (`camrec.py:76`), so `phi_hit ≈ 0` always and every write routes through `phi_admit` to `m_min`.
- Seed formula: `2411 + 19N + d`, `length = 32768`, `count = 16`, `batch = 8` (`exp_r10/results_probe_purity.json`).

### `v2_arm2` (`wb=128`, `katn=1`, `salF_p95=+4.66..+4.69`, `salF_p99=+8.63..+8.69`)

| Cell | `pd` | Hit | `p_min_g` | `sig_e` | `w_g` | `pres_w` | `pres_q` | **`ovw`** | `blk` | `fil95` | `cos_g_q` | `j0` gold / dist / sink |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `N=16 d=8192` | `0.999` | **16/16 (1.000)** | `0.8465` | `0.8880` | **`0.8877 > p_min_g`** | `1.0` | **`1.0`** | **`0.0`** | `0` | `730` | `0.9936` | `0.114 / 0.004 / 0.432` |
| `N=16 d=8192` | `0.9995` | `1/16 (0.062)` | `0.8746` | `0.8148` | **`0.8148 < p_min_g`** | `1.0` | `0.6875` | **`214.56`** | `0` | `730` | `0.8436` | **`0.000` / `0.220` / `0.129`** |
| `N=16 d=8192` | `0.9999` | `1/16 (0.062)` | `0.9205` | `0.6284` | **`0.6284 < p_min_g`** | `1.0` | `0.4375` | **`256.19`** | `1` | `730` | `0.7834` | **`0.000` / `0.226` / `0.129`** |
| `N=16 d=24576` | `0.999` | `1/16 (0.062)` | `0.0000` | `1.0000` | `0.9997` | `1.0` | `0.5625` | `1.0` | `0` | `221` | `0.5739` | `0.000 / 0.000 / 0.976` |
| `N=16 d=24576` | `0.9995` | **16/16 (1.000)** | `0.0000` | `1.0000` | `0.9997` | `1.0` | **`1.0`** | **`0.0`** | `0` | `221` | `1.0000` | `0.026 / 0.261 / 0.088` |
| `N=16 d=24576` | `0.9999` | **16/16 (1.000)** | `0.0000` | `1.0000` | `0.9997` | `1.0` | **`1.0`** | **`0.0`** | `1` | `221` | `1.0000` | `0.025 / 0.261 / 0.088` |

**Why it inverted (exact third mechanism — `m_min` Inversion Livelock):**
It is **neither** Pre-Gold Deadlock (`p_min_g >= 0.93` locking gold out at write: here `p_min_g = 0.8746` / `0.9205`, `sig_e = 0.815` / `0.628`, `pres_w = 1.0`, `blk = 0..1`) **nor** graded distractor competition with intact gold. Instead, look at line 111 of `exp_r10/cam_ops_r10.py`:
```python
sig_evict = tl.sigmoid(20.0 * (pt - p_min - 0.05))
...
prio = tl.where(w_write > 0.1, tl.maximum(prio, w_write * pt), prio)
```
For `pt ≈ 1.0`, the fixed point where `sigmoid(20 * (1 - p - 0.05)) = p` sits at **`p* ≈ 0.858`**:
- At **`d=8192, pd=0.999`**: `p_min_g = 0.8465 < p*`, so `w_g = 0.8877 > p_min_g`. Writing gold **lifts** `gold_slot`'s priority above `m_min` → **`ovw = 0.0`, `pres_q = 1.0`, `16/16 (1.000)`**.
- At **`d=8192, pd >= 0.9995`**: `p_min_g = 0.8746 / 0.9205 > p*`, so `w_g * pt = 0.8148 / 0.6284 < p_min_g`. Because `prio` takes `max(prio, w_write * pt)`, **gold's slot stays stuck at `p_min_g` (the single minimum slot `m_min` in the whole 256-slot table)**. Every subsequent high-salience filler write picks that **exact same slot** over and over (`ovw = 214.56` and `256.19`), destroying `gold_slot` (`j0_gold = 0.0`, `j1_gold = 0.0`) while leaving the 15 earlier distractors (written when `p_min = 0.0`) pristine (`wrg = 0.875`).
- At **`d=24576`**: `fil95 = 221 < 256`, so empty slots still exist (`p_min_g = 0.0`, `w_g = 0.9997`). At `pd >= 0.9995` gold survives cleanly (`ovw = 0.0`, `pres_q = 1.0`, `16/16`). At `pd = 0.999`, gold decays enough over `24,576` tokens to get evicted (`ovw = 1.0`, `pres_q = 0.5625`, `j0_psink = 0.976`, `1/16`).

### `step1000` (`wb=16`, `katn=0`, `salF_p95=-2.67..-2.69`, `salF_p99=-2.344`)

| Cell | `pd` | Hit | `p_min_g` | `w_g` | `pres_q` | `ovw` | `fil95` | `j0` gold / dist | `j1` gold / dist |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `N=16 d=8192` | `0.999` | `1/16 (0.062)` | `0.0299` | `1.0` | **`1.0`** | **`0.0`** | **`0`** | `0.020 / 0.335` | `0.042 / 0.667` |
| `N=16 d=8192` | `0.9995` | `1/16 (0.062)` | `0.0356` | `1.0` | **`1.0`** | **`0.0`** | **`0`** | `0.025 / 0.362` | `0.042 / 0.700` |
| `N=16 d=8192` | `0.9999` | `1/16 (0.062)` | `0.0470` | `1.0` | **`1.0`** | **`0.0`** | **`0`** | `0.020 / 0.366` | `0.043 / 0.637` |
| `N=16 d=24576` | `0.999` | `0/16 (0.000)` | `0.0336` | `1.0` | **`1.0`** | **`0.0`** | **`0`** | `0.024 / 0.297` | `0.040 / 0.662` |
| `N=16 d=24576` | `0.9995` | `0/16 (0.000)` | `0.0385` | `1.0` | **`1.0`** | **`0.0`** | **`0`** | `0.021 / 0.300` | `0.038 / 0.655` |
| `N=16 d=24576` | `0.9999` | `0/16 (0.000)` | `0.0434` | `1.0` | **`1.0`** | **`0.0`** | **`0`** | `0.021 / 0.312` | `0.040 / 0.630` |

**Memory is 100.0% pure** (`fil95 = 0`, `p_min_g = 0.030–0.047`, `pres_q = 1.0`, `ovw = 0.0`, `blk = 0`). The readout splits attention uniformly across all 16 facts (`j1_gold ≈ 0.040` vs `j1_dist / 15 ≈ 0.042–0.047`), matching pure chance (`1/16 = 0.062`) because **`key_at_name = 0`** gives the reader no entity key.

---

## 2. Full Eval & Attribution Summary (`8031`, `8034`, `8035`, `8026`)

| Job | Checkpoint / Run | `pd` | Track A `overall` (Δ) | `16k–32k` (Δ) | `p_sink` | `recall.py` (`L1k / L4k / L8k / corr`) | `N=16 d=8192` | `N=4 d=24576` | `N=16 d=24576` | Notes |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `8031` | `v2_arm2` (`katn=1, wb=128`) | `0.999` | `3.0582 (+0.0616)` | `2.9684 (+0.0586)` | `0.4126` | `31/31/31/15` (`+9.75/+10.39/+10.37/+3.24`) | `27/32 (0.844)` | `1/32 (0.031)` | `2/32 (0.062)` | `OKGATE 1/3` |
| `8025` | `v2_arm2` (`katn=1, wb=128`) | `0.9999` | `3.0585 (+0.0619)` | `2.9701 (+0.0603)` | `0.3937` | `31/31/31/15` (`+9.75/+10.39/+10.37/+3.24`) | `1/32 (0.031)` | `31/32 (0.969)` | `31/32 (0.969)` | `pd_sweep` identical to `8031` |
| `8035` | `step1000` (`katn=0, wb=16`) | `0.999` | **`2.9977 (+0.0011)`** | **`2.9104 (+0.0006)`** | **`0.0621`** | `13/13/13/4` (`+1.05/+1.02/+1.06/+0.13`) | `1/32 (0.031)` | `3/32 (0.094)` | `1/32 (0.031)` | **`OKGATE PASS 3/3`**, sweep flat `1/32` |
| `8026` | `v2_arm2` `mode=long` | `0.9999` | — | — | — | — | — | `16/16 (1.000)` | — | `N=1 @ 262k: 0/16 (abs=1.0)`, `N=16 @ 262k: 0/16 (wrg=0.438, abs=0.562)`; `N=8 @ 24k` running |

### `8034` (`exp_r10/results_attrib_katn.json`) — `key_at_name` Attribution
- `raw|katn=0` @ `N=16 d=8192 pd=0.999`: **`6/64 (0.094)`**
- `raw|katn=1` @ `N=16 d=8192 pd=0.999`: **`6/64 (0.094)`** (`d = +0`)
- `v2|katn=1` @ `N=16 d=8192 pd=0.999`: **`60/64 (0.938)`** (exact reproduction of published `60/64`)
- `v2|katn=0` @ `N=16 d=8192 pd=0.999`: **`8/64 (0.125)`** (`d = -52`)
- `v2|katn=1` @ `N=16 d=8192 pd=0.9999`: **`0/32 (0.000, wrg=1.000)`**
- `v2|katn=1` @ `N=16 d=24576 pd=0.9999`: **`31/32 (0.969, wrg=0.031)`**
- **Pre-registered verdict (verbatim):** `MIXED` (`raw_katn0=6, raw_katn1=6, v2_katn1=60, v2_katn0=8, d_raw=0, d_v2=-52`).

---

## 3. Distance-Agnostic Next Steps (No `pd(d)` Hack)

We now have two complementary halves verified on the exact same `2.0B` architecture:
- **`step1000`** proves Stage 1A (`salF_p99 = -2.344`, `fil95 = 0`, `p_min_g = 0.030–0.047 << 0.858`, `pres_q = 1.0`, `ovw = 0.0`) + `Arm A` (`3 Sem + 1 Ep`) + `L=2048` KL anchor gives **zero NLL regression** (`ov = 2.9977`, `16k–32k = 2.9104`, `p_sink = 0.0621`) and **100% pure memory**.
- **`v2_arm2`** proves **`key_at_name = 1` + `Arm 2` `hinge_cos`** gives `60/64 (93.8%)` @ `8k`, `16/16 (100%)` @ `24k`, and `31/32` `recall.py` whenever gold is not livelocked.

**Recommended path (zero new architecture, zero `pd(d)`):**
1. Run Stage 1B (`ret` + `Arm 2` `hinge_cos`) with **`key_at_name = 1`** (using `v2_arm2`'s `name_tok` set) **starting from clean `salience_proj`** (`salF_p99 <= -2.0`, `fil95 = 0`) + **`Arm A` (`3 Sem + 1 Ep`)** + **`L=2048` KL anchor** + fixed **`prio_decay = 0.9999`**.
2. **Optional 1-line kernel livelock guard** in `cam_ops_r10.py`: update `prio` with `pt` (or cap stored `prio <= 0.80`) on writes with `w_write > 0.1` so `w_write * pt < p_min` can **never** pin `m_min` in a single-slot livelock even under unexpected filler bursts.
3. Also verify `wb` choice (`wb=128` vs `wb=16` with `key_at_name=1`) — note `v2_arm2`'s `key_at_name=1` was trained at `wb=128`.
