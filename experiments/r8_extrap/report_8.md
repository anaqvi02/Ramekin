# Report 8 — Figure 1 Extrapolation, Natural-Text Bridge & 2B-Token Preflight

**Generated:** 2026-12-22
**Host / Cluster:** `mfcf-teaching` (`/work/ah2naqvi/caldera/arena_8k_g27`)
**Mode:** Purely investigative (zero training runs launched; zero tracked files modified; `data_8k/test.bin` never opened/read/statted/evaluated).

---

## 1. Provenance & Gate Check

| Job | Name | Node / GPU | Outcome | Wall Time | Key Gates / Notes |
|---|---|---|---|---:|---|
| `7833` | `r8_rtxprobe` | `gpu-pt1-04` / `NVIDIA RTX 6000 Ada Generation` (49,140 MiB, SM 8.9) | `EXIT 0` | ~0.1 min | `PYVER 3.12.3`, `TORCH 2.8.0+cu128`, `BF16_SUPPORTED True` |
| `7834` | `r8_nat` | `gpu-pt1-05` / `NVIDIA L40S` | `R8_NAT_OK` *(Track B exited 1 after Track A succeeded)* | 15.6 min | `--broken rc=3`, `READER_GUARD COS_SINK=0.3`, `GATE_CLEAN [r8_nat] n_ok=15 n_err=0` |
| `7836` | `r8_bench` | `gpu-pt1-05` / `NVIDIA L40S` | `EXIT 1` (eager OOM) | 0.5 min | Un-accumulated `lanes=32` under `TORCHDYNAMO_DISABLE=1` OOMed at `44.16 / 44.42 GiB` in `flex_attention` `sdpa_dense` |
| `7838` | `r8_bench` | `gpu-pt1-05` / `NVIDIA L40S` | `R8_BENCH_OK`, `EXIT 0` | 3.4 min | `--broken rc=3`, exact `4x(8x(4x512=2048))` BPTT + `hinge_cos` & matched AR++ |
| `7839` | `r8_extrap` | `gpu-pt1-05` / `NVIDIA L40S` | `EXIT 3` *(9/10 cells clean; `N=64` failed `ValueError` in `placepool.py`)* | 38.7 min | `--broken rc=3`, `R8_EXTRAP_A1_BITE_OK`; `OkGate` caught `ValueError: L32768: gold can appears 2x` on cell 10 (`N=64`) and refused to emit `R8_EXTRAP_OK` |

**Total GPU spend:** **`58.3 min = 0.97 / 1.50` L40S GPU-hours** (under cap).

### MD5s (verified live in job logs)
```text
caff8d704a408c1b59363f8dd11769be  exp_r7/s2_arm2.pt
4b20f58983a96265a51716f7b3b2077e  checkpoints/camreg_last.pt
7eba34e0debbd1e82f069b33d29c6fed  checkpoints/g30.pt
d52b9a61b89bc6be2a47a2dbdb9a3e64  scripts/cam_phase6/okgate.py
992f64d46b201577d56d55003f32cc99  exp_r8/audit_r8.py   (7838)
1199033e9fdb5bc2c7bfe0db27403284  exp_r8/extrap_r8.py  (7839)
```

### `git status --short` (tracked files untouched vs handoff)
```text
 M eval/nll-summary.json
 M extrap_512k.py
 M models/g30.py
 M scripts/overnight/variants.py
```

---

## 2. Track A — Natural-Text Regression & Transfer Audit (`compute_tail@512`, `7834`, `n_ok=15 n_err=0`)

Source: `exp_r8/out/r8_nat.jsonl` (`576` records; `64` Val-Dev EOS docs = `1,875,858` targets; `32` swapped pairs per recall condition, seed `1409`, `COS_SINK=0.30`).

| Model | NLL `overall` | `4k–8k` | `16k–32k` | `p_sink` (NLL) | `occ` | `neutral_L1024` | `neutral_L4096` | `neutral_L8192` | `correction_L914` |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| **`s2_arm2.pt`** | `3.3116` *(+0.0247 vs camreg, +0.0208 vs g30)* | `3.3880` | `3.2088` | `0.4023` | `256` | `+4.4390`, **`27/32`** (`59/64`), `ps=0.7522` | `+4.4907`, **`29/32`** (`61/64`), `ps=0.7098` | `+4.5704`, **`28/32`** (`60/64`), `ps=0.7008` | `+3.2972`, **`25/32`** (`57/64`), `ps=0.7209` |
| **`camreg_last.pt`** | **`3.2869`** *(-0.0039 vs g30!)* | **`3.3594`** | **`3.1870`** | `0.4033` | `256` | `+8.0447`, **`32/32`** (`64/64`), `ps=0.6686` | `+8.3533`, **`32/32`** (`64/64`), `ps=0.6196` | `+8.0015`, **`31/32`** (`63/64`), `ps=0.6091` | `+5.8080`, **`28/32`** (`60/64`), `ps=0.6478` |
| **`g30.pt`** (`wb=16`) | `3.2908` | `3.3719` | `3.1907` | `0.1210` | `256` | `+0.0694`, `0/32` (`32/64`), `ps=0.1407` | `+0.1090`, `3/32` (`35/64`), `ps=0.1126` | `+0.0098`, `0/32` (`32/64`), `ps=0.1595` | `-0.0593`, `1/32` (`32/64`), `ps=0.1495` |

**Takeaways:**
1. **Minimal NLL drift:** 600 pure-synthetic steps moved Val-Dev NLL by only **`+0.0247`** (`3.2869 → 3.3116`). `camreg_last.pt` actually **beats `g30.pt`** (`3.2869` vs `3.2908`).
2. **Massive natural-text recall transfer:** Raw `g30.pt` is at chance (`0/32, 3/32, 0/32, 1/32`). Both `camreg_last.pt` (`32/32, 32/32, 31/32, 28/32`) and `s2_arm2.pt` (`27/32, 29/32, 28/32, 25/32`) achieve strong natural-text associative recall.
3. **Clear tradeoff from pure-synthetic `hinge_cos`:** `s2_arm2.pt` pushed `N=16` synthetic recall from `0.719 → 0.953`, while trading some `neutral` margin (`+8.0 → +4.5`) and higher `p_sink` (`0.61–0.67 → 0.70–0.75`).

---

## 3. Track B — 2B-Token Data & Hardware Feasibility Preflight

- **`data_8k/train.bin`:** `dtype='<u2'` (`uint16`), `1,050,029,672` bytes = **`525,014,836` tokens**. **2.0B tokens = `3.81` epochs.**
- **`data_8k/val.bin`:** `dtype='<u2'` (`uint16`), `24,492,924` bytes = **`12,246,462` tokens**. Spot-check of 32-token spans (`val.bin` head 2M vs `train.bin` head 2M): **`0/1954` overlaps**. No `val_dev.bin` exists.
- **`train.py` resume support:** **YES.** Atomic `save()` persists `model`, `opt`, `contract`, `step`, `scored`, `state`, `elapsed`, plus Python/NumPy/CPU/CUDA RNG states; handles `SIGTERM`/`SIGUSR1` → exit `75` cleanly across `12:00:00` boundaries.
- **`rtx6000` (`gpu-pt1-04`, `qos_rtx6000_max` 24h wall):** **USABLE.** `NVIDIA RTX 6000 Ada Generation`, `49,140 MiB`, compute capability `(8, 9)`, `BF16_SUPPORTED True`, Python `3.12.3`, `torch 2.8.0+cu128`.

### Throughput Table (`65,536` tok/step, `GLOBAL=65,536`, `STEPS_2B=30,518`)

| Model / Mode | GPU | `ms/step` | `tok/s` | Peak VRAM | 50M Smoke | **2.0B Tokens** | Source |
|---|---|---:|---:|---:|---:|---:|---|
| NiceFish-1 (`4x(8x(4x512))` + `hinge_cos`, **eager**) | L40S | `7,139.2` | `9,180` | `12.62 GiB` | `1.513 h` | `60.52 h` | `exp_r8/out/r8_bench.json` (`7838`) |
| AR++ (`8x8192`, matched 25M) | L40S | `368.9` | `177,642` | `18.10 GiB` | `0.078 h` | **`3.13 h`** | `exp_r8/out/r8_bench.json` (`7838`) |
| NiceFish-1 `G30` **compiled** (`B=64, 4x256`, `triton_ce`) | L40S | `~654–657` | **`99,712–100,198`** | `21.35 GiB` | `~0.14 h` | **`~5.55 h`** | `logs/smoke_g30-7507.out` (historical ref) |
| NiceFish-1 `G30` **compiled** (500M run, 7,630 steps) | RTX 6000 Ada | `~800–818` | **`80,019–81,853`** | `21.32 GiB` | `~0.17 h` | **`~7.0 h`** | `logs/train_g30-7508.out` (historical ref) |

*(Note: `r8_bench` ran under `TORCHDYNAMO_DISABLE=1`, which forced eager `sdpa_dense` / Python cortex loop. Historical compiled logs show ~10.9× speedup on the exact same L40S — and RTX 6000 Ada finishes 2B tokens in ~7.0 h inside one 24h `qos_rtx6000_max` job.)*

---

## 4. Track C — Figure 1 Distance Extrapolation & Zero-Shot Crowding Cliff (`7839`, `s2_arm2.pt`)

### 4.1 Distance Extrapolation (`O(1)` Curve, `compute_tail@512`, `occ=256/256` everywhere)

| Cell | `n` | `hit` | `wrongfact` | `absent` | `mean_rank` | `occ` | Peak VRAM (MiB) | `tok/s` | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `N=16 d=8,192 normal` *(ref)* | 64 | `61/64 (0.953)` | `0.047` | `0.000` | — | `256/256` | — | — | Report 7 (`7832`) |
| `N=16 d=24,576 normal` *(ref)* | 64 | `59/64 (0.922)` | `0.078` | `0.000` | — | `256/256` | — | — | Report 7 (`7832`) |
| **`N=1  d=65,536 normal`** | 32 | **`32/32 (1.000)`** | `0.000` | `0.000` | `1.00` | `256/256` | `1,180` *(bs=8)* | `32,508` | `7839` |
| **`N=16 d=65,536 normal`** | 32 | **`31/32 (0.969)`** | `0.031` | `0.000` | `1.03` | `256/256` | `1,180` *(bs=8)* | `37,496` | `7839` |
| **`N=1  d=131,072 normal`** | 32 | **`32/32 (1.000)`** | `0.000` | `0.000` | `1.00` | `256/256` | **`987`** *(bs=4)* | `20,330` | `7839` |
| **`N=16 d=131,072 normal`** | 32 | **`29/32 (0.906)`** | `0.094` | `0.000` | `1.25` | `256/256` | **`1,006`** *(bs=4)* | `20,313` | `7839` |
| **`N=1  d=262,144 normal`** | 16 | **`16/16 (1.000)`** | `0.000` | `0.000` | `1.00` | `256/256` | **`968`** *(bs=2)* | `10,176` | `7839` |
| **`N=1  d=262,144 zero`** | 16 | **`0/16 (0.000)`** | `0.000` | `1.000` | `12.56` | `256/256` | `969` *(bs=2)* | `10,195` | `7839` |
| **`N=16 d=262,144 normal`** | 16 | **`16/16 (1.000)`** | `0.000` | `0.000` | `1.00` | `256/256` | **`977`** *(bs=2)* | `10,188` | `7839` |
| **`N=16 d=262,144 zero`** | 16 | **`0/16 (0.000)`** | `0.562` | `0.438` | `17.62` | `256/256` | `977` *(bs=2)* | `10,193` | `7839` |

**Headline:** **`80/80 (100.0%)`** on `N=1` and **`76/80 (95.0%)`** on `N=16` across **`64K → 128K → 256K`** (**`32×` past training length `8,192`**), collapsing to **`0/16 (0.000)`** on both `zero@256k` ablations, with **`0.000` `absent`**, flat **`256/256` bank**, and flat **`~0.97–1.18 GiB` peak VRAM**.

### 4.2 Giant-Context VRAM vs. Matched Transformer (`AR++`, `eval/extrap_512k.json`, `batch=1` decode)

| Context `L` | `g30` state | `g30` peak VRAM | `g30` decode tok/s | `AR++` state | `AR++` peak VRAM | `AR++` decode tok/s | **VRAM savings** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `65,536` | `2.24 MiB` | `0.163 GiB` | `18.59` | `768 MiB` | `1.761 GiB` | `66.17` | **10.8×** |
| `131,072` | `2.24 MiB` | `0.163 GiB` | `18.58` | `1.50 GiB` | `3.388 GiB` | `34.48` | **20.8×** |
| `262,144` | `2.24 MiB` | `0.163 GiB` | `18.63` | `3.00 GiB` | `6.641 GiB` | `18.19` | **40.7×** |
| `524,288` | `2.24 MiB` | `0.163 GiB` | `18.61` | `6.00 GiB` | `13.147 GiB` | `9.22` | **80.7×** |

### 4.3 Zero-Shot Multiplicity Ceiling (`d=8,192`, `L=32,768`, `n=64`, `s2_arm2.pt`)

| `N` | `hit` | `wrongfact` | `absent` | `mean_rank` | `occ` | `ff_cos` mean (`[h0, h1, h2, h3]`) | Source |
|---:|---:|---:|---:|---:|---:|---|---|
| `4` *(ref)* | `63/64 (0.984)` | `0.016` | `0.000` | — | `256/256` | `+0.4261 [0.200, 0.828, 0.257, 0.418]` | Report 7 (`7832`) |
| `8` *(ref)* | `63/64 (0.984)` | `0.016` | `0.000` | — | `256/256` | `+0.4293 [0.215, 0.832, 0.263, 0.408]` | Report 7 (`7832`) |
| `16` *(ref)* | `61/64 (0.953)` | `0.047` | `0.000` | — | `256/256` | `+0.4303 [0.222, 0.829, 0.267, 0.404]` | Report 7 (`7832`) |
| **`32`** | **`51/64 (0.797)`** | `0.203` | `0.000` | `4.91` | `256/256` | **`+0.4314 [0.2265, 0.8282, 0.2672, 0.4037]`** | `7839` |
| `64` | *FAILED CLOSED* | — | — | — | — | `ValueError: L32768: gold can appears 2x` (`placepool.py` mined verb `"can"` collided with filler) | `7839` |

*(Note: `extrap_r8.py` did not write `r8_extrap.jsonl` because `gate.n_err == 1` on cell 10; all 9 completed cells above are verbatim from `scripts/overnight/r8_extrap-7839.out`.)*

---

## 5. Recommended 50M-Token Natural-Text Smoke-Test Spec (DO NOT LAUNCH YET)

Based strictly on Tracks A–C + the compiled speedup audit:
- **Start checkpoint:** `checkpoints/camreg_last.pt` (better starting NLL `3.2869` and natural-text recall `32/32, 32/32, 31/32, 28/32`) **or** `exp_r7/s2_arm2.pt` (stronger `N=16/32` key geometry `[0.22, 0.83, 0.27, 0.40]`).
- **Runtime (compiled!):** **Do NOT set `TORCHDYNAMO_DISABLE=1`.** Persist `TRITON_CACHE_DIR` & `TORCHINDUCTOR_CACHE_DIR`. Use `CHUNK=512` (or `1024`), `lanes=32, accum=1` (fallback `16x2`), `fused_lm_head_ce`, and `GLOBAL=65,536 tok/step` → **~`763` steps = ~`9–12 min`** on L40S / RTX 6000 Ada (`qos_rtx6000_max`).
- **Optimizer & hyperparams:** `AdamW(fused=True, betas=(0.9, 0.95))`, `lr=3e-4` (linear warmup 100 steps → cosine to `1e-4`), `wd=0.1` on Linear weights, **`wd=0.0`** on `read_scales`, norms, biases, embeddings, and `fixed_tau`.
- **Objective (natural text + light `MultiFact` replay):**
  - `90%` natural text (`train.bin`, `CHUNK=512` live cross-chunk BPTT) + **`10%` `MultiFact` replay** (`N=16`, `L=4096/8192`) — justified by Track A showing pure-synthetic training slightly degraded `neutral` margin (`+8.0 → +4.5`) and `p_sink` (`0.62 → 0.71`).
  - `hinge_cos` on `k_write` during replay batches: `margin=0.30, lambda=0.05` (half of Arm 2's `0.10` to preserve `camreg_last`'s lower `p_sink`), 150-step linear warmup.
- **Pass/Fail Gates (all on `compute_tail@512`):**
  - Val-Dev NLL `overall <= 3.25` (improves past both `g30.pt` `3.2908` and `camreg_last.pt` `3.2869`).
  - `mean p_sink` on Val-Dev NLL `<= 0.45` and on `neutral_L*` `<= 0.65`.
  - `neutral_L1024 >= 30/32`, `neutral_L8192 >= 29/32`, `correction_L914 >= 26/32`.
  - Synthetic `N=16 d=8192 >= 59/64 (0.922)` and `N=16 d=24576 >= 57/64 (0.891)`.
  - `gate.n_err == 0`, zero NaNs/grad spikes.
