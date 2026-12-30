# Why long recall fails in nicefish g2.5 B/C

**The model follows the recently mentioned location even when it belongs to a different object.** It does this at 25 tokens, well inside the smallest attention window. The bank carries some correct evidence but often cannot reverse the answer. This is a short-range entity assignment problem as well as a long-range retrieval problem. It is not evidence that 256 slots are sufficient for arbitrary long documents.

## 1. Where it breaks

Each pair has identical filler and question. Only the original object's location changes. In one order the repeated location is right; in the other it is the foil. Both must pass. Neutral replaces the repeated location with a third option. Margins below are target minus foil logits on the conflict order only.

|Length|Repeats|B both /32|C both /32|B conflict margin|C conflict margin|Mean occupied B/C at query|
|---:|---:|---:|---:|---:|---:|---:|
|18|0|27|28|4.53|4.18|4 / 4|
|25|1|14|15|0.36|−0.05|4 / 4|
|46|4|7|4|−2.60|−2.37|4.81 / 4.95|
|74|8|5|1|−4.12|−3.68|4.81 / 4.95|
|130|16|2|1|−4.63|−4.73|6.81 / 6.95|
|242|32|2|0|−5.39|−5.29|6.81 / 6.95|
|466|64|1|0|−5.44|−5.30|6.81 / 6.95|
|914|128|2|0|−5.47|−5.79|6.81 / 6.95|

Distance and repetitions co-vary here. The critical counterexample is **neutral at identical length**: B/C score 29/24 at 25, 24/12 at 130, 23/9 at 914. C also has a substantial neutral deficit; competition alone does not explain it. Occupancy is from the bank visible to the final token, not after padding. Free slots disfavor global saturation, not collisions, missed admissions or destructive blending. A plausible structural contributor: the initial fact and first distractor compete for four write candidates in the same 16-token block. But B/C with CAM off already score only 11/12 pairs respectively out of 32 at 25 tokens, so that cannot be the entire cause.

## 2. Same count, same distance, different order

At 914 tokens: 20 competing and 108 neutral sentences about the other object. Move the competing block from first to last, holding total counts fixed. The last 20 sentences span 140 tokens, covering every direct local window at the question.

|Condition|B both|C both|B conflict margin|C conflict margin|
|---|---:|---:|---:|---:|
|Competing early|22|9|+1.99|+1.49|
|Competing late|2|0|−4.83|−5.62|
|All competing|2|0|−5.47|−5.79|
|All neutral|23|9|+2.68|+1.63|

B lost 21 pairs and gained one, C lost nine and gained none. Late minus early margin: B −6.82 [−7.88,−5.76], C −7.11 [−8.38,−5.84]. Ordering affects all pathways, including the first write block. This test identifies sensitivity to order, not a layer by itself.

## 3. Which pathway changes the decision?

At 914 tokens, all competing. Cut masks direct attention from question positions to pre-question tokens in all six layers. It does not reset convolutions or cortex. Swap exchanges L3 and L5 CAM outputs across orders at question positions, with L5 recomputed after the L3 intervention. Off zeros both reads everywhere.

|Condition|B both /32|C both /32|B conflict margin|C conflict margin|
|---|---:|---:|---:|---:|
|Normal|2|0|−5.47|−5.79|
|Cut|7|6|−1.52|−1.51|
|CAM off|0|0|−8.10|−7.78|
|Cut + CAM off|0|0|−0.27|+0.03|
|Swap|0|0|−8.66|−8.31|

- Cutting direct history recovered five B and six C pairs, no losses. Margin gains +3.95 [3.33,4.59] and +4.28 [3.68,4.90]. With CAM off the same cut moves margins by +7.82 and +7.81 but recovers zero pairs. Removing the competing signal does not supply the missing answer.
- Swapping worsens conflict margins by −3.19 [−4.27,−2.19] and −2.52 [−2.97,−2.09]. Reads carry order-specific information; this does not prove general binding. At 914 C gets 32/32 aligned and 0/32 conflicting. Its average margin is positive because +8.43 outweighs −5.79.
- **7,018-token replication, first four pairs only:** normal B/C 0/0, neutral 3/2, early 2/2, late 0/0, cut 1/0, swap 0/0. Cut improves conflict margins +3.31/+4.15. The [target injection audit](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/g25c_audit.md) rescued 3/4 B but 0/4 C on those same pairs. C's raw target value at normal read strength is not sufficient. These are not 32-pair intervention estimates.

## 4. Memory budget

One live FP32 CAM bank: 256 × (128 key + 256 value + occupancy + priority) × 4 = **386 KiB per sequence**, shared by both readers. Cortex h, fast matrices and code add about 81 KiB. A hypothetical ring of BF16 SWA K/V across all six windows costs 2 × 512 × 512 × 2 = 1 MiB. These are state estimates, not a working streaming decoder; exclude weights, scratch, convolution buffers and routing.

[Current forward](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/nicefish_g2_5.py#L176-L260) stacks K/V snapshots every 16 tokens. At 32,768, those alone require 768 MiB per sequence FP32 or 384 MiB BF16. The reference attention also materializes quadratic scores. Job 7063 measured ~0.33 GiB at 18 and 2.82 GiB at 914 (batch 16), 10.49 GiB at 7,018 (batch 2, unmodified). Do not extrapolate these as a single scaling curve. The separate Flex probe avoids dense attention scores but still stacks bank snapshots. No constant-VRAM streaming result yet.

## 5. Decision before another wave

1. **Keep local attention.** Test selective suppression only when the recent location belongs to a different entity. Include the inverse control: same entity genuinely moved, and the latest location must win. Global suppression would risk breaking exactly that. Compare matched, neutral, one-update, ordinary short Pool 1 and no-conflict 18-token cases together.
2. **Separate lookup from evidence strength.** On all 32 pairs compare correct vs wrong value injections at identical norms and gains, by layer, with and without attention cut. Track true write coefficients from target occurrence to query. If wrong values help equally, reject a binding interpretation. If only correct values help with cut, focus on competition before enlarging the bank.
3. **Test capacity separately.** Cross distance with the number of unique facts, holding the last 128 tokens fixed. This two-object test cannot establish a capacity ceiling. Require streamed-vs-reference logit parity at block boundaries before measuring peak memory and tokens/s at 8k/32k/128k. Keep 64×256 for any future training comparison. No new training authorized.

## Reproducibility

[Diagnostic](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/distance.py) · [All pair margins and hashes](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/distance-7063.out) · [Paired analysis](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/summarize_distance.py). MFCF job 7063, RTX 6000 Ada gpu-pt1-04, 5:55 exit 0. Frozen FP32; seed 1000 scenes. Run `python summarize_distance.py distance-7063.out` for pointwise 95% paired percentile intervals (10,000 resamples, seed 17). Single training seed; intervals describe scenes, not retraining. Exploratory 1072-width checkpoints, not the requested 1040–1056. No Pool 2, no training.