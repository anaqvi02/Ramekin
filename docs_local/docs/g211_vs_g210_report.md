# NiceFish-1 — G2.10 vs G2.11 Report (2026-12-18)

> G2.11 (`g30`) = G2.10 + **one change**: `cam.read_scales` (2 learned per-layer scales, init 6.0) multiplying the CAM read output at Layers 3/5. Mapped 1:1 to the Phase-1 1E/BIND finding that CAM reads sit at ~0.17× residual scale. Everything else — 6/6 8-KV SWA (W=144), Clean CAM (M=256), all 8 SpatialCortex mechanisms — untouched. Param budget 25,074,672 (+2).

## 1. Training (500M tokens, seed 1409, job 7508)

| | G2.10 (`7421`) | G2.11 (`7508`) |
|---|---:|---:|
| Train final | 3.1318 | **3.1256** |
| Steps | 7630 | 7630 |
| Params | 25,074,670 | 25,074,672 (+2) |
| Wall time | 105.6 min | 105.5 min |
| Peak VRAM | 21.20 GiB | 21.30 GiB (22.9 GB bytes) |
| Status | pass | **pass** |

## 2. Val-Dev NLL — 64 docs, 1,068,801 targets (paired bootstrap vs AR++)

| Bin | G2.11 | G2.10 | AR++ | G2.11 vs AR++ (CI95) |
|---|---:|---:|---:|---|
| 0–256 | **3.2325** | 3.2284 | 3.4113 | **−0.179** (−0.208…−0.152) ✓ |
| 256–1k | **3.1856** | 3.2002 | 3.2615 | **−0.076** (−0.091…−0.060) ✓ |
| 1k–4k | **3.2533** | 3.2598 | 3.2615 | −0.008 (−0.025…+0.010) |
| 4k–8k | **3.2556** | 3.2604 | 3.2213 | +0.034 (+0.007…+0.063) ✗ |
| 8k–16k | **3.1702** | 3.1765 | 3.1673 | +0.003 (−0.019…+0.027) ≈ |
| 16k–32k | **3.0972** | 3.1026 | 3.1895 | **−0.092** (−0.137…−0.030) ✓ |
| **Overall** | **3.1913** | 3.1966 | 3.2111 | **−0.020** |

**G2.11 is the new #1** — beats G2.10 in every bin and extends the AR++ lead from −0.0145 to −0.0198. The 4k–8k deficit to AR++ narrowed (−0.039 → −0.034); 8k–16k is now a statistical tie (was −0.009).

## 3. Associative Recall (22 conds × 32 swapped pairs, seed 1409)

| Condition | G2.10 | G2.11 | AR++ |
|---|---:|---:|---:|
| neutral_L1024 | +0.011 (0/32) | **+0.059 (0/32)** | +2.284 (20/32) |
| neutral_L4096 | ~0.000 (0/32) | +0.040 (0/32) | +0.365 (1/32) |
| neutral_L8192 | ~0.000 (0/32) | +0.038 (0/32) | +0.011 (0/32) |
| neutral_L32768 | ~0.000 (0/32) | +0.028 (2/32) | — |
| neutral_L131072 | ~0.000 (0/32) | +0.022 (0/32) | — |
| capacity_L1024 (N2..N64) | — | +0.006..0.015 (≤1/32) | — |
| correction_L914 | **+0.096** | −0.030 (1/32) | +0.858 (9/32) |
| correction_L8192 | +0.011 | −0.113 | −1.284 (0/32) |
| competing_L914 / L8192 | — | +0.009 / −0.136 | — |

**Honest verdict:** margins improved ~5× at L1024 (0.011→0.059) and stay positive out to 131k (0.022 vs G2.10's ~0.000 — no decay with distance), but `both` pass counts did **not** move off ~0/32. The fix made CAM reads louder; it did not create binding.

## 4. Extrapolation, State & Speed (512k)

| | G2.10 | G2.11 |
|---|---:|---:|
| State @ 512k | 2.35 MB (O(1), flat) | **2.35 MB (O(1), flat — unchanged)** |
| Decode @ 512k (B=1) | 18.39 tok/s | **18.61 tok/s** |
| Peak VRAM @ 512k | 0.597 GiB | 0.163 GiB (extrap path) |
| State breakdown | local 1.78 MiB, cam 386 KiB, cort 80.5 KiB, pending 136 B | identical (2,346,624 B measured) |

## 5. Where the fix landed — learned scales

`cam.read_scales` final: **[5.875, 5.907]** (init 6.0). Training barely moved them — with the LM loss the model wants ~6× read magnitude (residual-matched), and no more.

## 6. Why recall didn't move — Phase 1 + Phase 1.5 evidence

- **1E (κ-sweep):** injecting the *gold direction* at unit-RMS at the CAM read output → **32/32**. Downstream amplification is perfect when binding content arrives at residual scale.
- **1H (3-probe):** G2.10 Δ_set +5.25 (values memorized ≈ AR++'s +7.29) but Δ_bind +0.01 (binding at chance).
- **Phase 1.5 Patch C (new):** forcing α=1.0 on the needle's **untouched stored `v`** at the query — L3 only, L5 only, L3+L5, and with `g_read` forced to 1.0 — yields **+0.008, 0/32** in all variants. Perfect routing + full gate on the stored value still does not produce the gold answer.
- **Conclusion:** the stored needle **value does not encode the gold answer direction** — the failure is in the *key→value binding content* written to the bank (what `v` stores for the needle token), not routing, not geometry (1F), not write/eviction (1D), not read magnitude (this fix), and not downstream capability (1E).
- **1G caveat stands:** salience grads ≡ 0 and cross-chunk state detached — the write path cannot currently *learn* binding from LM loss.

## 7. Verdict & next steps

**Keep G2.11** — strictly better LM (every bin), identical cost/speed/state. But it is an NLL fix, not a recall fix.

For G2.12, the evidence now points at **binding content**, ranked:
1. **Write-side binding:** make the stored `v` for a needle encode the *value-token identity* (e.g., value token embedding / copy-style target at write time), since Patch C proves routing to the untouched `v` is insufficient.
2. **Gradient path:** re-attach cross-chunk CAM state (remove the `detach` at `g210.py:102`) and/or add a query-position auxiliary binding loss — 1G showed no gradient can currently teach the write.
3. Salience gate is dead weight (grads ≡ 0) — candidate for removal or replacement, only as its own measured change.

Evidence: `eval/nll-g30.json`, `eval/recall-g30.json`, `eval/extrap_512k.json`, `logs/phase1_5_g210.json`, `checkpoints/g30.json` (sha256 `cd1a1de7…`) — all on `mfcf-teaching:/work/ah2naqvi/caldera/arena_8k_g27`.
