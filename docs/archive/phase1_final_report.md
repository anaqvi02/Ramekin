# G2.10 Phase 1 Forensic Report — FINAL (2026-12-18)

> [!IMPORTANT]
> **Phase 1 is COMPLETE.** All tests 1A–1H have measured results (1C at the designed 18/22-condition cap; 4 long conditions explicitly `NOT_MEASURED` by runtime cap). A dedicated binding-localization probe (BIND) was added per user request. **No training was run, no model source or checkpoint was modified, and the sealed `test.bin` was never accessed.**

## Forensic Scorecard

| Test | Status | Key measured numbers | One-line diagnosis |
|---|---|---|---|
| 1A | **PASS** (fixed slices) | G2.10 train 3.3003 / val 3.2551; AR++ train 3.3122 / val 3.2596; AR++ dyn-NTK 16k–32k: 3.3426 vs base 3.3338 | No train/val sign-flip on fixed slices; NTK doesn't rescue AR++; G2.10's #1 NLL is real on these slices. |
| 1B | **FAIL** (constructional) | Chunk equivalence diffs 0.148–0.156 logits; batch-8 diffs 0.19–1.69; CAM V diff up to 4.79; 6/8 sub-checks pass (pending tails, history-prefix, causality, empty-CAM, BPE all clean) | `compute`/`logits` APIs are not position/state-equivalent by construction (RoPE restarts, padded commits); batching is a material eval confound but does not explain 0/32. |
| 1C | **MEASURED_PARTIAL** (18/22 conds + 16 val docs × both models) | g210: corr_L914 +0.104→−0.036 (Δ+0.140), val NLL Δ −0.111; g29: corr_L914 −0.086→−0.182 (Δ+0.096), val NLL Δ −0.101; g29 neutral_L1024 +0.070 (2/32)→−0.002 lesioned | CAM contributes ~0.10–0.14 NLL and all correction-margin signal; **CAM reads are NOT the neutral-recall failure** (lesion leaves 0/32 unchanged). |
| BIND | **MEASURED** (32 pairs, per-component) | Final gap: binding 0.016 vs prior 1.91. cam_read_L5 binding 0.006; mlp_Δ_L5 0.0085; swa_Δ_L5 0.0069; SWA/MLP L0–L3 exactly 0; bank: 67/256 used, best cos 0.38/0.35 | **Exact localization:** every retrieval pathway's binding signal is ~100× smaller than the place-prior it competes with; failure is read-output magnitude. |
| 1D | **MEASURED_PARTIAL_PATCHES** (4 lengths + patch A; B/C/D explicit) | L64: +5.03 (32/32); L1024/4096/16384: ~+0.01 (0/32); slots used 43/45/42 of 256; needle best-cos 0.41–0.53; Patch A (force-retain): no rescue | **Write path healthy** — needle survives, no eviction pressure, retrievable; failure is NOT write/eviction. Local-window recall is perfect. |
| 1E | **MEASURED** (κ sweep, both layers) | Baseline +0.013 (0/32); **L5 κ=1 → +12.12 (32/32)**; L3 κ=1 → +13.62 (32/32); κ=16 → +25.7; gate=1 ≈ κ=1; g_read query p50 0.20, RMS: L3 0.45, L5 1.53 | **Decisive calibration:** unit-RMS gold-direction CAM output at κ=1 flips recall to 32/32 — downstream network fully uses CAM evidence; only magnitude is missing. |
| 1F | **MEASURED** (8 docs + centering) | c_QQ 0.444, c_KK 0.101, c_QK 0.071, dead-sink 0.117, hit-rate 0.463, erank raw 4.50 ≈ centered 4.52; centering hotfix: +0.013 → +0.005 (0/32) | Q/K anisotropy and θ_hit collisions are NOT the cause; centering slightly hurts. Geometry is fine. |
| 1G | **MEASURED_PARTIAL** (grads 10+2 batches; jacobians 8/32 pairs bounded) | Salience grads **exactly 0** (zero_frac 1.0, all batches); causal Jacobians to needle writes **exactly 0** at d=256 and d=600 (16/16 rows); W_K val-vs-recall cosine −0.056; W_K/W_V grads ~0.45 (alive) | **G2.10 cannot train its way out:** no gradient path from far-away losses to needle writes (top-4 hard selection + detached cross-chunk state); salience gate architecturally dead; LM gradient orthogonal to binding. |
| 1H | **MEASURED** (4 cortex modes + 3-probe × 3 models) | Cortex lesions move margins ≤0.005; alias gap intra 0.99 vs cross 0.98; **Δ_set: AR++ +7.29 / G2.10 +5.25 / G2.9 +5.04; Δ_bind: AR++ +2.28 / G2.10 +0.01 / G2.9 +0.07** | Cortex exonerated. **G2.10 memorizes values (Δ_set ≈ AR++) but binds at chance (Δ_bind ≈ 0)** — the smoking gun: value memory intact, KV binding absent. |

## The binding failure — exact, measured, complete causal chain

1. **Not write** (1D): needle admitted at step 3, survives at all lengths (43/256 slots), force-retention changes nothing.
2. **Not geometry** (1F): queries find slots (best cos 0.41–0.53), anisotropy benign, centering hurts.
3. **Not downstream capability** (1E): injecting unit-RMS gold direction at the CAM read output yields **32/32 recall at κ=1** — final norm + unembedding amplify CAM evidence perfectly when it arrives at residual scale.
4. **Not Cortex** (1H): lesion modes move margins ≤0.005.
5. **The failure is exactly:** the CAM read output's needle-binding component is ~0.006 in logit units against a ~1.9 place-prior (300× ratio), because (a) V is unit-RMS and the softmax1 top-4 mixture dilutes the needle slot's value, (b) `g_read` (bias ≈ −2, p50 0.20 at query) attenuates further, and (c) **training can never fix it**: zero causal gradient from query-position losses to needle writes (1G), dead salience gate (1G), and LM-vs-binding gradient orthogonality (1G, cos −0.056).
6. **Δ_set/Δ_bind decomposition** (1H) states it in one line: value memorization is intact (94% positive, on par with AR++); KV binding is at chance (50%).

## Phase 2 implications (for review — no changes made)

The evidence supports an architectural read-magnitude fix, not training harder:
- **Primary candidate:** scale the CAM read residual contribution to residual-stream magnitude at L3/L5 (e.g., per-layer learned RMS scale on `out_projs[j](y)`, init ≈ the residual RMS 0.45/1.53), preserving Clean CAM mechanics.
- **Secondary:** re-attach cross-chunk CAM state for gradient flow (deployed detach severs the only long-range supervision path), or add a recall-style auxiliary loss on query positions to create the missing gradient.
- Salience/eviction machinery is inactive at current scale (dead gate) — safe to leave unchanged per "one change at a time."
- Any fix must be validated against the NLL budget: CAM currently contributes −0.111 NLL; read-magnitude scaling must not degrade it.

## Evidence files

- Canonical 1A/1B/1C: [forensics_g210_after_1c.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_after_1c.json)
- BIND localization: [forensics_g210_bind_results.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_bind_results.json)
- 1D: [forensics_g210_1d_results.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_1d_results.json)
- 1E: [forensics_g210_1e_results.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_1e_results.json)
- 1F: [forensics_g210_1f_results.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_1f_results.json)
- 1G: [forensics_g210_1g_results.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_1g_results.json)
- 1H: [forensics_g210_1h_results.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_1h_results.json)
- Machine-readable scorecard: [phase1_final_scorecard.md](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/phase1_final_scorecard.md)

## Runtime limitations (explicit)

- All diagnostic forwards use the eager SWA/MLP/Cortex backbone with the deployed Triton CAM/mix kernels retained (Inductor crash workaround); **not deployed-full-kernel parity**. Deployed-writer invariance and shadow-writer validation (K diff 1.7e-5, used diff 0.0) bound this gap.
- 1C long conditions (L32768/L131072) and 1G jacobians beyond 8/32 pairs are `NOT_MEASURED` by explicit runtime caps — no numbers fabricated.
- 1G gradients flow through the exact custom autograd of the deployed Triton CAM writer/reader on the eager backbone (labeled `EAGER_BACKBONE_GRADIENT_APPROXIMATION`).
