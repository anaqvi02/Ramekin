# Maximizing DeltaCAM: G2.9 X-Ray & Survivor Design

## 1. Empirical X-Ray of G2.9's Living CAM (`job 7413`)

### A. Val-Dev Prose Attribution (`8` long docs, `0–32k`)

| Position | Intact G2.9 | Disable CAM (`no_cam`) | Swap CAM (`swap_cam`) | Disable Cortex (`no_cort`) |
|---|---:|---:|---:|---:|
| `0–4k` | `3.0290` | **`+0.0634`** | `+0.0374` | `+0.0007` |
| `4k–8k` | `3.0731` | **`+0.0800`** | `+0.0461` | `+0.0040` |
| `8k–16k` | `3.1028` | **`+0.0849`** | `+0.0422` | `+0.0034` |
| `16k–32k` | `2.9993` | **`+0.1005`** | **`+0.0462`** | `+0.0041` |

CAM is already doing **`0.1005` NLL** of real, document-specific work at `16k–32k` (`24×` larger than SpatialCortex's `0.0041`).

### B. Where `94%` of Recall Signal Is Lost (`neutral_L1024`)

| Probe | Recall `S` | Both correct | What it isolates |
|---|---:|---:|---|
| Normal G2.9 | `+0.0702` | `2 / 32` | Baseline (`r_gates = [-3.07, -2.64]`, `sigmoid ≈ 5–7%`) |
| Raise `r_gate = 0.0` (`50%`) | `+0.2329` | `4 / 32` | Prose `1k–2k` NLL explodes `3.12 → 5.09` |
| Oracle `best_v` (trained `r_gate`) | `+0.2164` | `4 / 32` | Removes query miss (`3×` jump) |
| Oracle `best_v` (`r_gate = 0.0`) | `+1.4178` | `12 / 32` | Removes query miss + gate throttle |
| Oracle `source_v` (trained `r_gate`) | `+1.2810` | `13 / 32` | Removes stored `V` norm attenuation (`6×` jump despite `final_cos = 0.994`!) |
| **Oracle `source_v` (`r_gate = 0.0`)** | **`+4.4870`** | **`30 / 32`** | **The backbone + `v_proj`/`out_projs` already solve 94% of recall!** |

**The four exact measured bottlenecks:**
1. **Static scalar `r_gate` tradeoff:** Raising `r_gate` boosts recall `6.5×`, but destroys prose NLL (`3.12 → 5.09`) because on the `~90%` of tokens with no memory hit, top-4 softmax still sums to `1.0` and blasts unrelated slots into the residual stream. The optimizer is forced to throttle `r_gate` to `~6%`.
2. **`6×` stored-value norm attenuation (`best_v` vs `source_v`):** Even though `final_cos = 0.994` (direction is almost untouched), `V` norm is shrunk during blended writes and read without normalization.
3. **Query-key addressing miss (`top4_rate = 19%–33%`, `median_rank = 15–57`):** Symmetric `w_lex` forces `q_lex` (lags `0..4`) and `k_lex` (lags `1..4`) through one shared projection, missing the true slot `67–81%` of the time.
4. **Write selection drop (`selected = 36/64 = 56%`):** `score = gate + entropy` lets raw `idf_prior` (`0..9.9`) drown out learned `gate` (`0..1`), dropping `44%` of answer tokens before they reach the bank.

---

## 2. Delusional Invention → Reality Firewall → Minimalist Survivor (`G3.0`)

### Killed / Rejected Ideas
- **Unbounded learnable sink logit:** Killed by Reality Firewall — early noisy reads can push `sink → +inf`, recreating G2.7/G2.8's dead-memory trap.
- **Raising `top-4 → top-8` writes per block:** Killed — doubles serial Triton write loop time (`~2×` slower) when the real selection bug is `idf` drowning out `gate`.
- **`B=16, C=1024` chunks:** Already killed empirically (`30k tok/s` vs `80k tok/s` at `B=64, C=512`).

### Minimalist Survivor Design (4 Surgical Primitives, `~80k tok/s`, `25.11M` params)

1. **`softmax1` Null-Slot Sink in `triton_cam_read` (2 lines of Triton):**
   - Normalize top-4 weights against a fixed/clamped null-slot cosine threshold `cos_sink = 0.45` (`p = weights / (sum(weights) + exp((cos_sink - peak) / 0.07))`).
   - **Effect:** Misses (`max_sim < 0.45`) output `~0.0` (zero prose noise); true hits (`max_sim > 0.65`) output `~1.0` mass. Breaks the prose-vs-recall scalar gate deadlock!
2. **Confidence-Weighted `RMSNorm` on Read `V` + Per-Token Gate / Stronger `r_gates` (`-1.0` init):**
   - Normalize retrieved `V` via `F.rms_norm` before `out_projs`, scaled by total non-null attention mass `conf = p.sum(-1)` (so misses stay `0.0`, hits get full unit-RMS scale).
   - **Effect:** Eliminates the `6×` norm-attenuation gap (`best_v → source_v`) with zero noise amplification on misses.
3. **Asymmetric Lexical Projections (`w_lex_q`, `w_lex_k`, `+32.8k` params) + Balanced Write Score (`4.0 * gate + 0.5 * entropy`):**
   - Decouples query lags `0..4` from key lags `1..4` and prevents raw `idf` from drowning out learned salience (`selected: 56% → 90%+`).
4. **Keep `B=64, C=512` + fixed `theta_novel = 0.35` + zero empty-slot eviction margin:**
   - Preserves `80k tok/s` speed and `21.3 GiB` VRAM while keeping CAM permanently out of the dead-memory trap.

### Falsification Gates Before Committing Full 500M Run
1. **Kernel parity gate:** `triton_cam_read` with `softmax1` sink + `conf` output matches FP64 reference forward & backward (`< 1e-4`).
2. **200-step smoke gate (`smoke_g30`):** Must beat `smoke_g29` (`5.4134`), run `>= 75k tok/s`, `<= 24 GiB` VRAM, with nonzero grads on all CAM params and `r_gates` healthy.
3. **Full 500M verdict:** Must beat G2.9 on Val-Dev NLL (`< 3.2352`) AND multiply `neutral_L1024` / `L32768` / `L131072` recall (`S > +0.30` at `1k`, `> +0.10` at `32k/131k`).
