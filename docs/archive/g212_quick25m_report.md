# NiceFish-1 — Quick Fix Retrain (Arm 1 BPTT, 25M tokens)

**Result: NLL got worse, recall did not improve. Do not launch the 500M run with this recipe as-is.**

All numbers below are from actual job output. Logs: `logs/camz-7590.out` (Step 1.2), `logs/g212-7603.out` (Step 2), `logs/e25m-7604.out` (Step 3), `logs/smoke-7592.out` / `logs/p8-7600.out` (kernel-swap evidence).

---

## Step 1 — 60-Second Pre-Check on Frozen `g30`

### 1.1 Does a low `gate` (`0.001`) act as a near-no-op blend?

**No — it is a hard overwrite on every `top-4` token.**

From the write law (`triton_cam_write_g30.py:95-111, :128, :133`), measured numerically:

| case | pt=0.001 | pt=0.45 | pt=1.0 |
|---|---:|---:|---:|
| HIT, occupied (good match) | 0.9500 | 0.9940 | 1.0000 |
| HIT, occupied (strong match) | 0.9990 | 0.9999 | 1.0000 |
| HIT, occupied (weak match) | 0.5005 | 0.9404 | 1.0000 |
| MISS, occupied (evict path) | 0.0009 | 0.8808 | 1.0000 |
| MISS, empty slot (admit) | 1.0000 | 1.0000 | 1.0000 |

For a HIT, `phi_admit` is multiplied by `(1 − phi_hit) ≈ 0`, so the gate **cannot reach the write**: `w_write = phi_hit ≈ 1.0` and `K_new = kt_h`. The salience gate only throttles the miss/evict path (`0.0009` vs `0.8808`). This is why resetting `salience_proj.bias` alone cannot make writes gentler — it only changes *which* slot a miss evicts.

### 1.2 CAM-zero (`read_scales := 0.0`) on Val-Dev

Protocol: `evaluate.py` verbatim (`load_val_docs` on EOS + `doc_bin_losses`, chunk 256, bf16). Sanity gate reproduced the published reference exactly (Δ −0.0001 overall), so the comparison is valid.

| bucket | CAM active | CAM zeroed | Δ (zeroed − active) |
|---|---:|---:|---:|
| 0–256 | 3.2325 | 3.2665 | +0.0340 |
| 256–1024 | 3.1856 | 3.2772 | +0.0916 |
| 1024–4096 | 3.2534 | 3.3837 | +0.1303 |
| 4096–8192 | 3.2554 | 3.3940 | +0.1386 |
| 8192–16384 | 3.1702 | 3.3025 | +0.1322 |
| **16384–32768** | **3.0971** | **3.2044** | **+0.1073** |
| **overall** | **3.1912** | **3.3155** | **+0.1243** |

CAM contributes **+0.124 NLL overall** and **+0.107 at 16k–32k**. Without it the model degrades *most* in the 1k–16k band, not at the longest range — consistent with CAM doing generic local memory work rather than long-range retrieval.

---

## Step 2 — 25M-Token Retrain

Recipe applied exactly as specified, with two forced deviations (below).

| | value |
|---|---|
| start | `checkpoints/g30.pt` (step 7630, 500M scored) |
| kernel | `scripts/cam_write_arm1.py` (gradcheck-verified, both ends patched) |
| detach | `(K, V)` live across chunks; `used`/`prio` detached |
| salience | `salience_proj.bias.zero_()` → gate 0.4487 → 0.5000 |
| read_scales | `fill_(2.0)`, `weight_decay=0.0` |
| geometry | `B=32, L=2048, 4×512` = 65,536 tok/step |
| steps | 382 = **25,034,752 tokens** |
| LR | warmup 30 → `3e-4` (CAM `6e-4`), cosine → `3e-5` |
| wall clock | **708.6 s** |
| peak VRAM | **41.88 GiB** / 44.42 GiB |

### Training log (every 50 steps)

| step | loss | grad_norm | read_scales | mean sal | std sal | tok/s |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 3.2685 | 0.505 | [2.000, 2.000] | 0.502 | 0.249 | 172 |
| 50 | 3.1480 | 0.345 | [2.005, 2.008] | 0.505 | 0.244 | 7,707 |
| 100 | 3.1664 | 0.354 | [2.007, 2.015] | 0.504 | 0.241 | 13,985 |
| 150 | 3.2723 | 0.331 | [2.008, 2.021] | 0.512 | 0.244 | 19,255 |
| 200 | 3.2373 | 0.349 | [2.010, 2.026] | 0.521 | 0.245 | 23,662 |
| 250 | 3.1882 | **2.346** | [2.011, 2.028] | 0.515 | 0.246 | 27,499 |
| 300 | 3.2036 | 0.406 | [2.011, 2.030] | 0.513 | 0.241 | 30,757 |
| 350 | 3.1721 | **5.206** | [2.011, 2.031] | 0.509 | 0.243 | 33,677 |

**Loss does not trend down.** It oscillates in a 3.15–3.27 band for the whole run. Salience is now *alive* (std ≈ 0.24, not collapsed), and the two grad_norm spikes at 250/350 show the cross-chunk path is carrying real signal — but `read_scales` moved only 2.000 → 2.031, i.e. the CAM read output is essentially pinned at its init.

### The two bugs that had to be fixed first (disclosed)

1. **`state` dict was built from the wrong tuple slots.** My first patch wrote `new = {"K": k, "V": v, ...}`, but `k`/`v` are the per-block **snapshots** (4-D `[B, n/16, M, D]`), while `K_init` needs the 3-D **final bank** `final[0]`. This produced `got [64,32,128], expected [64,32,256,128]`. Fixed to `final[0]`/`final[1]` (and `final[2]`/`final[3]` for `used`/`prio`, which were also shifted by two). Proven by `logs/p8-7600.out`: chunk 1 received `stateK(64, 32, 256, 128)` before the fix.
2. **Cross-chunk BPTT forbids per-chunk `backward()`.** With `K`/`V` live, chunk 1's backward frees chunk 0's saved tensors, so chunk 0's own call dies with *"Trying to backward through the graph a second time"*. Fixed by accumulating `loss_all` and doing **one** backward at the end.

### Deviations from the request (must not be hidden)

- **`B=32 × L=2048` was only possible by re-laying out the stream.** The verified `ContiguousChunkStream` emits **64 lanes × 1024**. I kept the exact same token multiset and the same 65,536 tok/step, but reshape `(64,1024) → (32,2048)` by concatenating adjacent lanes along time. The join position (`y[:, CW-1]`) is set to `-100` so the joined token is never scored. `NCHUNK=4`, matching the request.
- **A single-graph backward at `B=64 × L=1024` OOMs** (43.44 GiB of 44.42). The `B=32` layout was required to fit, not a preference.
- **`salience_proj.bias` was −0.2061, giving initial gate 0.4487, not the 0.061 stated in the request.** Reported as measured.
- **`data_8k/val_dev.bin` does not exist.** "Val-Dev" = EOS-segmented docs from `val.bin`, via `evaluate.py`.
- **No pre-existing CAM-zero baseline existed**; Step 1.2 produced it.
- **Arm 1 was applied on `g30`'s 2-chunk stream in the smoke test, and on 4 chunks in the real run** — the real run is what the numbers come from.

---

## Step 3 — Eval on `ckpt_25m.pt`

### 3.1 Val-Dev NLL

| bucket | g30 (ref) | **g212 25M** | Δ |
|---|---:|---:|---:|
| overall | 3.1913 | **3.2187** | **+0.0274** |
| 4096–8192 | 3.2556 | **3.2806** | **+0.0250** |
| 16384–32768 | 3.0972 | **3.1293** | **+0.0321** |

**All three buckets got worse.** 25M tokens of Arm 1 + the salience/read_scale reset cost ≈0.03 NLL, roughly a quarter of the entire gap CAM-zero opens (+0.124). At 33.7k tok/s the model was still mid-cosine and nowhere near converged, so this is a *damaged* checkpoint rather than a converged negative result — but it is not an improvement at any budget.

### 3.2 Recall suite (seed 1409)

| condition | margin | both | correct |
|---|---:|---:|---:|
| neutral_L1024 | +0.1366 | **2/32** | 34/64 |
| neutral_L4096 | +0.1339 | **4/32** | 36/64 |
| neutral_L8192 | +0.1500 | **3/32** | 35/64 |
| correction_L914 | −0.0964 | **1/32** | 26/64 |
| competing_L8192 | −0.0294 | **0/32** | 28/64 |

Recall is **at chance**. `both/32` of 2–4 is indistinguishable from noise, and the two correction conditions are *negative* (below random). Positive mean margins with 34/64 correct means the model prefers gold on average but flips on individual pairs — it has a global preference, not a retrieval mechanism.

### 3.3 CAM internals (`neutral_L1024`, 32 pairs)

| | L3 | L5 |
|---|---:|---:|
| `read_norm` (mean) | 182.90 | 672.34 |
| `p_max` (top-1 attention mass) | 0.1627 | 0.1424 |
| `p_sink` (mass on the sink slot) | 0.0122 | 0.0179 |

- `used_frac = 0.322` → only ~82 of 256 slots occupied; the bank is not saturating.
- `p_max ≈ 0.14–0.16` → the reader is **diffuse**, spreading mass over ~6–7 slots. It is not selecting a single needle; this is the same degenerate regime the earlier 1G/1E probes identified.
- `p_sink ≈ 0.01–0.02` → the model is *not* hiding in the attention sink, so the failure is not sink capture.
- Learned `read_scales = [2.011, 2.031]` — pinned to init (2.0), confirming the read-output scale is not being driven by gradient.

---

## Verdict

| question | answer |
|---|---|
| Does a low gate act as a no-op? | **No** — hard overwrite on every `top-4` HIT. Only miss/evict is throttled. |
| Does CAM matter for NLL? | **Yes** — +0.1243 overall, +0.1073 at 16k–32k without it. |
| Did Arm 1 BPTT + salience reset help at 25M? | **No** — NLL +0.027, recall at chance, `read_scales` pinned. |
| Was cross-chunk BPTT actually wired? | **Yes** — verified by gradcheck, by the step-1 non-zero grads, and by grad_norm spikes at 250/350. |
| Launch 500M with this recipe? | **Not recommended.** |

The diagnostic that matters: `read_scales` and `p_max` both sit at their initial values after 25M tokens, while `std_salience` did move (0.24). So the write path is now live and variable, but **the read path still receives almost no learning signal** — the gradients that reach `K`/`V` are not reaching `W_Q`/`out_proj` with enough coherence to sharpen `p_max`. Fixing the read path is a separate problem from severing/detaching the carry, and Arm 1 alone does not fix it.

### Reproduce

```bash
ssh mfcf-teaching
cd /work/ah2naqvi/caldera/arena_8k_g27
bash -lc "sbatch --export=ALL -p gpu-gen --gres=gpu:l40s:1 -c 4 --mem=28G -t 60 \
  -J g212 -o logs/%x-%j.out -e logs/%x-%j.err job.sh scripts/g212_quick25m.py"
```

Scripts: `scripts/g212_quick25m.py` (train), `scripts/g212_eval25m.py` (eval), `scripts/cam_write_arm1.py` (kernel). Outputs: `/tmp/g212_quick25m/{ckpt_25m.pt,train_log.json,eval_25m.json}`.

### Guardrails held

- `data_8k/test.bin` never opened.
- `models/`, `checkpoints/g30.pt`, `train.py` unmodified — all changes applied at runtime by monkeypatch.
- Natural text only (`data_8k/train.bin`); zero synthetic data.
- Stopped after Step 3; no 500M run launched.
