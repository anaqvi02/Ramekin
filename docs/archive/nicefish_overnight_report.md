# NiceFish-1 | Overnight associative recall report

**19 December 2026 · MFCF · NVIDIA L40S · Slurm 7606 · 5h 46m 14s · exit 0**

## Decision

**Keep the post-read gate as a research candidate. Do not launch the official 500M run.** It was the only candidate to pass the promotion rule, but it solved just **3/32** swapped pairs at 1,024 tokens and **2/32** at 8,192. The launch thresholds were 16/32 and 10/32. It also failed all 32 correction pairs. The run did not demonstrate reliable long-range recall or establish a new Val-Dev record.

**Selected recipe:** `['arm1_bptt_contiguous2048', 'gate']`  
**Selected checkpoint:** [r3_0/1526.pt](file:///tmp/overnight_loop/r3_0/1526.pt) on `gpu-pt1-05`. Storage is node-local and temporary. The controller recorded the path; continued availability has not been verified.

## 1. Complete leaderboard

Each recall cell shows **mean gold-minus-foil logit margin / pairs passed out of 32**. A pair passes only if the model prefers the correct value in both swapped prompts. Ties fail. Seed 1409. NLL is lower-is-better. Only endpoints were eligible for promotion.

| Candidate | Parent | Val NLL | 4k–8k | 16k–32k | Neutral 1k | Neutral 4k | Neutral 8k | Correction 914 | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Frozen g30 | — | 3.22681 | 3.29394 | 3.13214 | +.080 / 0 | +.059 / 0 | +.050 / 0 | −.038 / 1 | Reference |
| 1 · SWAX 50M | g30 | 3.24554 | 3.30835 | 3.15589 | +.109 / 2 | +.118 / 1 | +.090 / 1 | +.185 / 3 | Retry midpoint |
| 1 · SWAX 100M | g30 | 3.18529 | 3.24891 | 3.09339 | +.076 / 0 | +.079 / 0 | +.057 / 0 | −.009 / 2 | Reverted |
| 2 · Q/K convolution | g30 | — | — | — | — | — | — | — | Failed twice |
| 3 · Gate 50M | g30 | 3.24337 | 3.30743 | 3.15354 | +.244 / 4 | +.172 / 3 | +.135 / 4 | −.072 / 0 | Midpoint |
| **3 · Gate 100M** | **g30** | **3.18256** | **3.24738** | **3.09110** | **+.143 / 3** | **+.134 / 2** | **+.135 / 2** | **−.171 / 0** | **Promoted** |
| 4 · Temperature 50M | Gate | 3.23819 | 3.30287 | 3.14820 | +.108 / 1 | +.120 / 1 | +.123 / 2 | +.133 / 2 | Retry midpoint |
| 4 · Temperature 100M | Gate | 3.18037 | 3.24562 | 3.08931 | +.143 / 1 | +.139 / 2 | +.148 / 2 | +.237 / 2 | Reverted |
| 5 · Protected eviction | Gate | — | — | — | — | — | — | — | Skipped: 1k below 10/32 |

**Why the gate won.** Promotion required NLL ≤ 3.206 and either two additional 1k pairs or gains of ≥0.15 margin and ≥0.08 mean peak attention. The gate qualified through pair count alone. Its 1k margin improved by 0.0628, the largest endpoint gain, but its peak attention fell. SWAX lost its midpoint recall gains by 100M. Temperature reduced NLL by 0.00220 relative to the gate but lost two 1k pairs. It also received another 100M tokens of training, so the NLL difference cannot be attributed to temperature alone.

The gate’s best observed neutral recall was at **50M**, when it missed the NLL cutoff. By 100M its NLL had improved by 0.0608 while its 8k pass count fell from four to two. With one seed and 32 pairs, these small count differences are descriptive, not evidence of a reproducible effect. The summary did not include 32k scores, and the victory-only full suite through 131k did not run.

## 2. What CAM retrieved

Final-query measurements on neutral 1k. Each L3/L5 pair averages across examples and heads. `p_max` is the largest actual top-four slot probability; `p_sink` is one minus the sum of the four probabilities. Occupancy is measured after the final chunk.

| Checkpoint | p_max L3 / L5 | p_sink L3 / L5 | Occupied |
|---|---:|---:|---:|
| Frozen g30 | .460 / .353 | .037 / .171 | 32.71% |
| SWAX 50M | .281 / .224 | .332 / .514 | 33.79% |
| SWAX 100M | .306 / .222 | .328 / .507 | 32.72% |
| Gate 50M | .350 / .264 | .266 / .524 | 33.79% |
| Gate 100M | .295 / .253 | .350 / .520 | 35.11% |
| Temperature 50M | .241 / .165 | .395 / .637 | 37.89% |
| Temperature 100M | .240 / .155 | .397 / .670 | 38.89% |

**No completed rung increased mean peak attention relative to its parent.** SWAX moved it most (−0.1424), followed by the gate (−0.1323) and temperature (−0.0765). At L5 the gate assigned 52% of attention to the null option; temperature raised that to 67%. This measures how much the reader abstained, not whether the correct value was present or selected. Occupancy below 40% does not rule out overwriting particular needles.

The historical 0.16 reference averaged top-four weights from a different softmax. It is not comparable to the measured frozen mean of 0.4064. The controller used 0.16 as instructed; this did not decide any promotion because no candidate met the margin branch.

## 3. Validation and stability risks

> [!WARNING]
> The overnight evaluator scored frozen g30 at **3.22681**, versus **3.1913** in the established protocol. The 0.03551 discrepancy exceeds the entire 0.0147 allowance between the established baseline and the promotion cutoff. The gate passed the automated rule, but its canonical NLL and ranking remain unverified.

The overnight evaluation batched 16 documents rather than one and used an instrumented reader. Earlier [batching diagnostics](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/step0_report.md) found bf16 batch sensitivity. Neither batching nor the new reader has been isolated as the cause. Do not subtract a fixed offset from candidate scores.

| Attempt stopped | Step | Pre-clip gradient norm | Outcome |
|---|---:|---:|---|
| SWAX | 243 | 821.88 | Retry completed |
| Q/K convolution | 241 | 88.13 | Retried |
| Q/K convolution retry | 241 | 222.18 | Failed; no efficacy result |
| Temperature | 245 | 96.68 | Retry completed |

All four stops occurred around **15.8–16.1M tokens**. Each run started at the same stream offset. This makes the data window worth replaying, but the same learning-rate schedule and recurrent backward path are also shared. The retry changed microbatch size from 16 to 8 and accumulation from two to four, not the learning rate. The convolution result is unresolved, not a negative recall result.

## 4. Next decisions, in order

1. **Verify the evaluator before claiming an NLL win.** Score frozen g30 with the original and instrumented readers at batches 1 and 16 on identical documents. Then score the gate with batch 1 and the original reader while retaining the gate. Use the canonical result against 3.206.
2. **Replay steps 235–250.** Record the input offsets, EOS density, SWAX flag, per-module pre-clip norms and K/V gradients at all boundaries. Change only the data window in a matched replay to test whether failures follow the tokens.
3. **Isolate the gate effect.** Compare against 100M of contiguous Arm-1-only training from the same g30 weights. Match the stream, schedule and evaluation; repeat the paired recall test with fresh seeds. Track needle selection, survival and final-query probability on the correct slot before changing the architecture again.

## 5. Run record and reproduction

Natural-text training only; no sealed-split evaluation. Each completed diagnostic rung used 1,526 updates × 65,536 targets = **100,007,936 targets**. Training used contiguous 2,048-token rows, four 512-token chunks, live K/V and one backward per microbatch. The preflight verified the seam and nonzero K/V gradients across all three boundaries. State measured **2,346,624 bytes per lane** at each of four chunks; peak preflight allocation was **21.05 GiB**. This was not a fresh 512k state test for every variant.

**Sources:** MFCF `gpu-pt1-05`, [preflight log](file:///tmp/overnight_loop/7605.log), [training log](file:///tmp/overnight_loop/7606.log), [error log](file:///tmp/overnight_loop/7606.err), [leaderboard](file:///tmp/overnight_loop/leaderboard.md), [controller report](file:///tmp/overnight_loop/MORNING_REPORT.md). These links refer to compute-node paths, not the login node or local Mac. Git commit `6590eb8` saved the ladder and runbook, not the weights or the pre-existing uncommitted G2.11 model change. Reproduction requires that working-tree change and the original g30 checkpoint.

For a new run on MFCF with fresh node-local storage:

```bash
cd /work/ah2naqvi/caldera/arena_8k_g27
git show --stat 6590eb8
srun -p gpu-gen --gres=gpu:l40s:1 -c4 --mem=28G -t 25 bash scripts/overnight/job.sh --smoke
# Only after SMOKE_PASS:
sbatch -w gpu-pt1-05 scripts/overnight/job.sh
```
