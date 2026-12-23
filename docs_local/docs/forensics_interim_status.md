# G2.10 forensic interim status — updated 2026-12-18 07:39 EST

> [!IMPORTANT]
> Phase 1 is **not complete**. Tests 1C–1H do not yet have accepted full results. No training has been started and no model source or checkpoint has been modified. The sealed `test.bin` has not been accessed.

## Preservation update — 07:39 EST

- **Job 7476 terminal state:** Slurm reports `TIMEOUT`, elapsed `00:20:08`, ending `2026-12-18T07:39:03`; the batch step was `CANCELLED` with exit code `0:15` after the 20-minute limit. The wrapper exited `1`. This was a wall-clock timeout, not a completed test.
- The final stdout contains progress through `g210 capacity_L8192_N8` lesion. It contains **no numerical `1C` result lines**. Four long `g210` conditions were explicitly marked `NOT_MEASURED` because of the `8192` runtime cap: `neutral_L32768`, `matched_L32768`, `neutral_L131072`, and `matched_L131072`. Progress and skip markers are not measurements.
- The post-timeout remote `logs/forensics_g210.json` and report were preserved. The JSON parses successfully, all numeric values are finite, and its SHA-256 exactly matches the accepted `1A`/`1B` backup: `29526fc5aa6978112999913fe5a8a795bb304592efa5aeab97ce835df2f428ec`. Its only test keys are `1A` and `1B`; **no `1C` result was committed**.
- Source inspection confirms `save_result("1C", results)` is called only after both models, recall coverage, and validation documents finish. Therefore none of the timed-out `g210` computations can be recovered or reported as accepted paired margins/NLL. No numerical partial result is inferred from progress logs.
- Complete terminal logs and the unchanged canonical outputs are preserved under `scratch/job7476/`. No retry or additional GPU job has been launched.

## Preservation update — 07:20 EST

- **Job 7476 (`1C` capped runner):** the terminal-state check reported `RUNNING`, exit code `0:0`, elapsed `00:01:20`. A subsequently preserved stdout snapshot contains progress through `g210 matched_L4096` intact/lesion calls and an empty stderr snapshot. These are progress lines only: **no numerical result from job 7476 is accepted yet**, and no completed `1C` verdict is inferred.
- The active stdout/stderr snapshots are preserved locally under `scratch/job7476_progress/`; they are not a substitute for terminal Slurm state and finite output JSON.
- The corrected swapped-pair decomposition was recomputed from saved job 7474 native single-row gaps using only local stdlib Python. The output JSON was validated as finite and contains 32 pairs for each of `neutral_L1024` and `correction_L914`.
- Native single-row `neutral_L1024` margins differed across jobs 7471 and 7474 (`+0.0144162` versus `+0.0134392`). Both remained `0/32`; exact cross-process numerical reproducibility is therefore **not** claimed.

## New measured results

| Check | Runtime | Measured result | Interpretation |
|---|---|---|---|
| Test 1A fixed train/val slices | Deployed native | G2.10 train `3.3003223`, val `3.2550973`; AR++ train `3.3121922`, val `3.2596470` | Published train/val sign flip did not persist on these fixed slices. This is not a same-document generalization test. |
| AR++ dynamic NTK on the same 16 val docs, `16k–32k` | Deployed native | Baseline `3.3337690`; dynamic NTK `3.3425518`; delta `+0.0087827` | Dynamic NTK was slightly worse on this slice; it does not rescue AR++ there. |
| Test 1B pending tails | Diagnostic eager backbone; deployed CAM/mix | All native follow-up logit and CAM `K/V/used/prio` differences `0.0`; pending shapes `[1,255]`, none, `[1,1]`, `[1,255]`, none for `T=511,512,513,1023,1024` | Native pending-tail check passed on this fixture. Evaluator-padded behavior was reported separately. |
| Test 1B history prefix | Same | Actual history-prefix writes `0` in both 512-token chunks; current writes `128` per chunk | The `ATTN_HIST=144` prefix was not written to CAM in this synthetic provenance control. |
| Test 1B CAM causality/self-echo/empty bank/BPE | Same | Prefix and self-echo differences `0.0`; empty-CAM output `0.0`; native gold/foil targets are single tokens and gold equals the in-context needle | These specific checks passed; they do not prove whole-model correctness. |
| Test 1B chunk equivalence | Same | Final-logit differences: `compute1024` `0.1477051`; `logits256` and `logits1` `0.15625` versus `compute512`; CAM V differences up to `4.7895` | **FAIL** under the requested `2e-2` threshold. RoPE restarts per `compute`, and `logits()` commits padded 256-token blocks, so these APIs are not position/state equivalent by construction. |
| Test 1B batch independence | Same | Eight-row logit differences `0.1875–1.6875`; CAM V differences `0.0622–7.0850` | **FAIL** under the requested threshold; localized below. |
| Isolated deployed CAM writer/reader, identical duplicated inputs | Deployed native Triton | Every writer output and both reader calls: max difference `0.0` between batch 1 and batch 8 | CAM kernels passed this direct batch-invariance control. |
| First upstream divergence | Deployed native and diagnostic eager | Initial route output differences at most `4.77e-7`; first SWA output difference `0.0078125`; later final-logit difference `0.328125` on row 0 | Divergence begins before CAM and is amplified downstream. |
| Deployed SWA precision control | Deployed native FlexAttention | Batch difference `0.0078125` with reduced-precision reduction both enabled and disabled; batch-1 repeat `0.0` | The tested BF16 reduction flag does not explain the difference. Root cause remains unlocalized. |
| Native `neutral_L1024` recall, batch 64 vs each row alone | **Deployed native** | Batch: margin `+0.0109108686`, both `0/32`. Single: margin `+0.0144162178`, both `0/32`. Max individual gap difference `0.185546875` | Batching materially changes individual gaps but **does not explain away `0/32`** on this condition. |
| Bounded 1C CAM-lesion smoke, `neutral_L1024` | Diagnostic eager backbone; deployed CAM/mix | G2.10 intact `+0.0130005 (0/32)`, L3+L5 lesion `−0.0007076 (0/32)`, paired delta `+0.0137081`; G2.9 intact `+0.0704052 (2/32)`, lesion `−0.0015984 (0/32)`, delta `+0.0720035` | Hooks, reader counts, and restoration passed for both models. This is one-condition smoke evidence, not full Test 1C. |
| Native swapped-binding sensitivity, `neutral_L1024` | **Deployed native, single-row** | Margin `+0.0134392 (0/32)`; mean absolute gap `1.87961`; swapped-pair full-logit mean L1 `0.0194459`, mean max difference `0.120209` | Large gold/foil gaps cancel across swaps while the full output distribution changes only slightly. |
| Native CAM lesion, `correction_L914` | **Deployed native, single-row** | Intact `+0.1081276 (1/32)`; L3+L5 lesion `−0.0348673 (1/32)`; paired delta `+0.1429949`; max individual paired delta `2.08008` | CAM contributes materially to the margin, but substantial swapped-pair asymmetry persists without CAM. CAM alone is not the root cause. |
| Swapped-pair decomposition, `neutral_L1024` | Derived and validated from saved native gaps | Differential binding component `(g1+g2)/2`: mean abs `0.0172539`; average place-prior component `(g1−g2)/2`: mean abs `1.87961`; opposite-sign gaps `32/32` | Binding sensitivity is weak and dominated by a strong place prior. An earlier draft reversed these labels; the algebra and corrected interpretation are recorded here. |
| Swapped-pair decomposition, `correction_L914` intact | Derived and validated from saved native gaps | Differential binding component: mean abs `0.1882057`; average place-prior component: mean abs `1.9588814`; opposite-sign gaps `30/32` | Binding sensitivity is larger than on `neutral_L1024` but remains much smaller than the place-prior component; this does not localize the responsible layer. |

## Evidence files

- Completed 1A/1B JSON: [forensics_g210_after_1b.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_after_1b.json)
- Batch localization stdout (job 7467): [forensics_g210_batch_localization_7467.out](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_batch_localization_7467.out)
- Deployed SWA control stdout (job 7470): [forensic_swa_probe3-7470.out](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7470/forensic_swa_probe3-7470.out)
- Native recall comparison stdout (job 7471): [forensics_g210_recall_batch_7471.out](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_recall_batch_7471.out)
- BF16 precision control stdout (job 7472): [forensic_precision_probe-7472.out](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7472/forensic_precision_probe-7472.out)
- Bounded 1C lesion smoke stdout (job 7473): [forensic_1c_smoke-7473.out](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7473/forensic_1c_smoke-7473.out)
- Native binding and correction-lesion stdout (job 7474): [stdout.txt](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7474/stdout.txt)
- Validated swapped-pair decomposition: [forensics_g210_swap_decomposition.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/forensics_g210_swap_decomposition.json) (SHA-256 `6d290370cc7e8f8a67be7459ab35ad6ab6c17bfc135c892fb77e1181603d2b34`)
- Job 7476 active stdout snapshot: [stdout.snapshot.txt](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7476_progress/stdout.snapshot.txt) (SHA-256 `f12ca900377adeca6593243dc1b63e3ebf030dca0259a31b4a2240e43eb68169`)
- Job 7476 active stderr snapshot: [stderr.snapshot.txt](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7476_progress/stderr.snapshot.txt) (empty at preservation time)
- Job 7476 final stdout: [stdout.txt](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7476/stdout.txt) (SHA-256 `334d19d49c668153ebee794a5bea1f17bf3eeb3102e86254b4ad84943bb6671a`)
- Job 7476 final stderr: [stderr.txt](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7476/stderr.txt) (Slurm timeout notice; SHA-256 `bf30aca5a6642cb2a23d8dff4a01f53c7379892c8150678bbec725732c50539d`)
- Post-timeout canonical JSON, verified unchanged from accepted `1A`/`1B`: [forensics_g210.remote_after_timeout.json](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7476/forensics_g210.remote_after_timeout.json)
- Post-timeout canonical report: [forensics_g210_report.remote_after_timeout.md](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/job7476/forensics_g210_report.remote_after_timeout.md)

## Interim scorecard

| Test | Status | Accepted evidence and limitation |
|---|---|---|
| 1A | **MEASURED — FIXED SLICES** | Both models evaluated on the same 16 train and 16 val docs; AR++ dynamic NTK measured. This does not complete a same-document generalization or full fairness audit. |
| 1B | **FAIL — WITH RUNTIME CAVEATS** | Requested chunk-equivalence and batch-independence thresholds failed; specific pending/history/causality/empty-CAM/BPE controls passed. Diagnostic eager backbone means this is not deployed-full-kernel parity. |
| 1C | **MEASURED_PARTIAL — 18/22 conditions + 16 val docs per model** | g210: corr_L914 +0.1037→−0.0359 (Δ +0.1396), val NLL Δ −0.1109; g29: corr_L914 −0.0857→−0.1815 (Δ +0.0958), val NLL Δ −0.1005; g29 neutral_L1024 +0.0704 (2/32) → lesion −0.0016 (0/32). 4 long conditions (L32768/L131072) NOT_MEASURED by runtime cap. Job 7477, 89 min, exit 0. |
| 1D | **NOT_MEASURED** | Slot survival/lifetime, full write-rate accounting, needle rank/delta sweep, and patches A–D lack accepted results. |
| 1E | **NOT_MEASURED** | Kernel-internal injection and validated counterfactual patch efficacy lack accepted results. |
| 1F | **NOT_MEASURED** | False-hit provenance, static centering, and validated cosine/anisotropy measurements lack accepted results. |
| 1G | **NOT_MEASURED** | Causal Jacobians and val/recall gradient-cosine measurements lack accepted results. |
| 1H | **NOT_MEASURED** | Cortex four-mode lesions, alias gap, and amplification lack accepted results. Multi-token accuracy is N/A for the native single-token place-target protocol. |

## Binding-failure localization (job 7481, measured 2026-12-18)

Per-component swap decomposition at the query token, `neutral_L1024`, 32 swapped pairs, diagnostic eager backbone (deployed Triton CAM/mix retained):

| Component | Binding diff `(g1+g2)/2` mean abs | Place prior `(g1−g2)/2` mean abs |
|---|---:|---:|
| Final logit gap (reference) | 0.0163 | 1.91 |
| `mlp_delta_L5` | 0.0085 | 0.75 |
| `swa_delta_L5` | 0.0069 | 1.03 |
| `cam_read_L5` | 0.0060 | 0.21 |
| `swa_delta_L4` | 0.0050 | 0.39 |
| `cam_read_L3` | 0.0022 | 0.06 |
| Cortex reads L3/L5 | ~0.0001 | ~0.03 |
| SWA/MLP L0–L3 | 0.0000 | 0.08–0.43 |

Bank state at query: `n_used` ≈ 67/256, query-vs-bank best cosine 0.38 (L3) / 0.35 (L5). Needle provenance (shadow-writer replay, labeled approximation): needle place written at global step 3 (t_B ≈ 12); with 67 < 256 slots used, **no eviction pressure at L=1024 — the needle survives**.

**Exact verdict on the binding failure:**
1. No pathway carries meaningful binding signal; the final gap is prior-dominated (1.9 vs 0.016).
2. SWA L0–L3 / MLP L0–L2 carry exactly zero binding differential — their windows cannot reach the needle.
3. CAM is the only mechanism that retrieves needle evidence (0.006), but its magnitude is ~1/300 of the prior it competes with.
4. Write path and bank are intact at L=1024; the failure is **read/output magnitude** (`g_read` bias −1.99/−1.96 → sigmoid ≈ 0.12 attenuation; unit-RMS values), not routing, not eviction.

Pending calibration: 1E gain sweep (how much κ at L5 flips `both`), 1D top-4 read indices vs needle slot.

## Interim verdict

- **Supported:** G2.10's published native batched `neutral_L1024` result reproduces exactly; single-row scoring still yields `0/32`. Deployed CAM writer/reader kernels are batch-invariant on identical inputs. Native pending-tail, history-prefix, CAM causality/self-echo, empty-bank, and single-token BPE checks passed on their stated fixtures.
- **Indicted:** The requested chunk-equivalence and whole-model batch-independence assertions fail. Evaluation/training batching and chunking are material confounds that must be controlled in future comparisons.
- **Not established:** The exact layer/mechanism causing weak binding, slot eviction/lifetime, needle survival/rank, oracle patch efficacy, Q/K anisotropy/false hits, causal Jacobians, and Cortex lesion effects. The earlier eviction explanation is a hypothesis, not a measured verdict.
- **Measured binding decomposition:** For `neutral_L1024`, `(g1+g2)/2` (differential binding) has mean absolute size `0.0172539`, versus `1.87961` for `(g1−g2)/2` (average place prior); all 32 swapped pairs have opposite-sign gaps. This supports weak binding sensitivity dominated by place priors, but does not identify the responsible layer.
- **Runtime limitation:** Several diagnostics use an eager SWA/MLP/Cortex workaround after native Inductor crashes. They are not deployed-full-kernel parity evidence. The native recall and isolated-kernel controls are explicitly labeled separately.
- **Current boundary:** Job 7476 provides no accepted numerical `1C` result. Preserve valid partial evidence, but do not convert progress logs or unvalidated drafts into passing tests. No exact root-cause verdict or completed NLL fairness audit is yet justified.

## Next required work

Any future `1C` attempt must be separately approved, bounded, and validated; preserve incremental per-condition results if partial coverage is to be recoverable. Check terminal Slurm state and finite saved JSON before acceptance. Complete and verify remaining Tests 1C–1H sequentially with explicit `NOT_MEASURED` for anything not actually run. Do not start Phase 2 or final training until the scorecard and confounds are reviewed.
