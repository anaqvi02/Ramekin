# Why G2.7 lost: checkpoint interventions

## Real prose: a repeated boundary penalty

Same 64 Val-Dev documents as the [arena benchmark](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/arena_report.md), positions 4,096–8,191, 262,144 matched targets. Lower is better. Each intervention starts from the unmodified history, not a recursively altered rollout. Intervals are paired 95% document bootstrap, 5,000 draws, seed 1409.

| Intervention | Δ NLL | 95% interval | First 8 tokens Δ | Last 128 Δ |
|---|---:|---:|---:|---:|
| Replay previous and current chunks together | −0.08279 | −0.09019 to −0.07552 | −0.86538 | −0.00098 |
| Recompute first half with 128 prior tokens, no incoming state | −0.07614 | −0.08356 to −0.06891 | −0.84530 | 0 by design |
| Substitute another document’s CAM | 0 | 0 to 0 | 0 | 0 |
| Substitute another document’s Cortex | +0.10350 | +0.08475 to +0.12358 | +0.42078 | +0.05562 |
| Substitute both | +0.10350 | +0.08475 to +0.12358 | +0.42078 | +0.05562 |
| Reset both | +0.04256 | +0.03878 to +0.04678 | +0.33362 | +0.01118 |

Joined replay starts from state immediately before the previous chunk and scores only the second half of a 512-token call. NLL moves from 3.44361 to 3.36081 versus AR++ 3.2213: about 37% of the observed gap recovered, 0.1395 remaining. This is a chunk-continuity intervention, not a pure attention ablation: local filters, lexical context and positions can change too. State-probe baseline 3.44355. Cortex helps prose; deleting it is counterproductive. Neither test establishes long-distance factual recall from Cortex.

## Recall: same facts, different boundaries

32 neutral pairs, one changed place token per pair. Short versions retain the first 24 and final L−24 tokens. Splitting after 32 tokens with left EOS padding in the first call reduces both-correct from 30 to 0 pairs at L=48 and 28 to 1 at L=96. All 32 paired signals decline at each length. At L=192 even uninterrupted recall gets only 1/32, so boundaries cannot explain all failures.

At L=1024, exchanging CAM between counterparts preserves every margin exactly; exchanging Cortex produces the negative of the counterpart’s margin. Original mean gold-minus-foil margin 0.00677, 0/32 correct on both. Differences in stored tensors do not imply readable information.

## CAM: writes without readable slots

On 64 prompts and 64 prose prefixes of 1,024 tokens each, all 8,192 block snapshots were empty and peak raw CAM read was zero. With an empty bank, normalized novelty error is at most 1. At trained threshold 1.02265, novelty multiplier is at most 0.43248. Even with zero minimum priority, admission must exceed 0.1, requiring salience above 0.03993. Observed maxima: 0.00858 (prompts), 0.01406 (prose). Soft writes still change values, but the occupancy flag stays off and the reader masks them.

| Threshold only | Peak readable prose slots | Prefix NLL | Recall signal | Both correct |
|---|---:|---:|---:|---:|
| trained | 0 | 3.32715 | +0.00677 | 0/32 |
| 0.90 | 1 | 3.39270 | −0.00232 | 0/32 |
| 0.35 | 10 | 3.43585 | +0.00227 | 0/32 |

Only 15/64 source tokens were directly selected as write candidates. Replacing both final-query reads with the closest stored value gave +0.01492, 0/32; its swapped counterpart −0.00825, 0/32. Injecting the original projected source value gave +0.42885, 6/32. This oracle changes both content and scale and bypasses selection; it does **not** isolate attenuation alone. Apparent rank 1 in the trace is an all-masked tie, not a retrieval hit.

## Evidence and next test

Frozen BF16 inference, no Test access or training updates. Slurm jobs 7381/7382/7383 (RTX 6000 Ada, 3:10/9:54/1:47) and 7385 (L40S, 0:33) exited 0:0, empty stderr. Scripts: [paired and prose probes](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/arena/forensics/probe.py), [admission](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/arena/forensics/admission.py), [oracle trace](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/arena/forensics/trace.py). Run the first with pairs, window and state separately under the arena job wrapper; run the others in fresh processes.

First test cached local continuity against joined replay without double-counting recurrent updates. Separately, compare matched training runs with and without a viable admission path, tracking occupancy, read magnitude and delayed recall throughout. Detaching recurrent state blocks direct cross-chunk gradients, but these checkpoint probes do not establish why training converged to the closed gate.