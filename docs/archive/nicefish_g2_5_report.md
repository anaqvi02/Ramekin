# nicefish g2.5 · Wave 3 research report

**16 December 2026 · MFCF · TinyStories · Exploratory, single seed · Pool 2 sealed**

**Decision:** Keep A as the Wave 3 language-model control and B as the World-State control. Do not carry C’s auxiliary objective forward unchanged. B got 67/80 on World-State, but it answered both orders of only 2/32 matched pairs at 7,018 tokens. Its strength on the World-State long subset (28/30) therefore does not establish reliable long-context retrieval. The clearest failure is following a recent location that belongs to the wrong object.

> [!WARNING]
> **Protocol correction.** I launched the runs without satisfying the required Step-0 slot test. After job 7053 failed a proxy check, I changed the test. Job 7054 compared two raw projected token keys, not an admitted target slot against all occupied distractors. Its +0.9943 versus −0.0496 result does not certify memory alignment. I also let the width search choose 1072 instead of the requested 1040–1056. The runs fit the parameter cap but cannot be presented as the exact requested recipe.

## 1. What the three runs tested

|Arm|Difference from preceding arm|Question|
|---|---|---|
|A|Tied lexical addressing, IDF-seeded entity scoring, two lexical and two contextual heads, independent reads, reconstruction-error admission gate|Does shared addressing preserve the relevant fact?|
|B|Clamp all SWA windows to 16 on 20% of training steps; normal windows at evaluation|Does occasionally reducing local context make memory more useful?|
|C|Add 0.1 × next-token cross-entropy on the normalized L5 CAM read, through the shared final norm and tied vocabulary|Does making memory directly predict tokens improve the full model?|

All three retain the six-layer, width-512 backbone, tied 4,096-token embedding, eight KV heads and windows 64/64/64/64/128/128, four-stream mHC, G1, ResFormer, Canon-D and parallel six-dimensional SpatialCortex (eight-token blocks, two ticks). Cortex carry resets with scheduled probability 0.50→0.20; CAM starts empty each training chunk. No confidence gate, explicit timestamp bias or heavy cortical feedback projection. The sampled IDF prior was estimated from input entries in the first 10M scored training tokens, not a deduplicated histogram of the entire training split.

**Memory mechanics.** A shared 512→64 projection pools embeddings at write lags 1–4 and read lags 0–4. Two lexical and two contextual heads each have 32 key dimensions and 64 value dimensions. L3 writes one shared 256-slot bank; L3 and L5 each read it. Four candidates compete per 16-token block. Writes average head similarities (hit threshold 0.65); the novelty gate attenuates new admissions, not hit updates. Each read head independently softmaxes over slots at temperature 0.07. Training limits available slots to a sampled 16–64. More slots at evaluation do not automatically improve entity binding.

## 2. Training and reproducibility

Each run used 100,000,000 scored tokens, 9,302 optimizer updates, seed 1409, the 64×256 stream configuration, BF16, peak LR 0.0006, 500 warmup steps and gradient clipping at 1.0. No 32×512 substitution. Width 1072 yields **20,176,176 parameters**, 15,568 below the 20,191,744 ceiling. All started from step zero. The trainer requests batch 64 but does not assert the full tensor shape on every draw.

|Arm|Train → eval|GPU / node|Train elapsed|Eval elapsed|Final interval scored tok/s|Peak allocated GiB|Final batch NLL|SHA-256 prefix|
|---|---|---|---:|---:|---:|---:|---:|---|
|A|7057 → 7060|L40S / gpu-pt1-05|39:46|7:17|42,055|11.04|1.51898|`0b0cf1dd`|
|B|7056 → 7059|RTX 6000 Ada / gpu-pt1-04|1:02:51|17:37|26,847|11.04|1.52217|`1df5bd84`|
|C|7055 → 7058|RTX 6000 Ada / gpu-pt1-04|1:03:33|17:34|26,461|11.28|1.54094|`806efb08`|

All six training and evaluation jobs exited 0. [Final evaluation records](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/final-wave3.txt). Queue memory restrictions staggered jobs. Throughput is the final logging interval, not end-to-end; A used different hardware. The final batch is not validation. Preflight 7054 reported zero causal logit difference and relative gradient discrepancies around 10⁻⁶ on the checked path. That does not establish auxiliary-loss parity or independent TBPTT isolation. B logged a pre-clip gradient peak around 340 near step 8,000; successful completion does not imply uniformly stable gradients. The same RNG supplies reset and clamp decisions, and A skips the clamp draw. A versus B is not a perfectly matched reset schedule. B versus C is the cleaner training comparison.

## 3. Scorecard against earlier runs

Lower NLL is better. World-State columns are counts out of 20/30/30 and 80. Retention requires **both orders** correct; neutral and matched use 32 pairs at 7,018, the last column uses a separate 16-pair probe at 32,764. Dashes indicate unreported values, not zeros.

|Checkpoint|Pool 1|Zero-EOS 2048|One / two / long|Total|Neutral|Matched|32k|
|---|---:|---:|---:|---:|---:|---:|---:|
|AR++ 6742|1.47853|—|—|—|—|—|0|
|nicefish 6734|1.48649|—|—|—|0|0|OOM|
|g2.1_1|1.51997|2.00125|5 / 22 / 21|48|19|6|3|
|g2.3_c|1.48411|1.92606|8 / 22 / 22|52|24|2|1|
|g2.4_a|1.49018|1.93492|13 / 29 / 23|65|17|0|0|
|g2.4_b|1.49140|1.94360|14 / 23 / 19|56|25|0|0|
|g2.4_c|1.49425|1.92682|12 / 22 / 16|50|25|1|1|
|**g2.5_a**|**1.48676**|1.93879|14 / 24 / 16|54|0|0|0|
|**g2.5_b**|1.50085|**1.93541**|13 / 26 / 28|**67**|23|2|2|
|**g2.5_c**|1.51225|1.99174|8 / 26 / 20|54|12|0|0|

### Language quality and uncertainty

Pool 1 uses 128 locked rows and 8,891 targets. Intervals are paired 95% group bootstrap intervals against AR++ (20,000 draws, seed 17). They describe evaluation sample uncertainty, not variation over retraining. No equivalence margin was set.

|Arm|Pool 1 Δ vs AR++ [95% CI]|Zero-EOS NLL by successive 512-token quarters|
|---|---|---|
|A|+0.00823 [−0.00477, +0.02121]|1.8926 / 1.9195 / 1.9501 / 1.9929|
|B|+0.02232 [+0.01109, +0.03326]|1.9079 / 1.8734 / 1.9854 / 1.9750|
|C|+0.03372 [+0.01974, +0.04799]|1.9430 / 1.9653 / 2.0159 / 2.0427|

A is 0.00265 NLL behind g2.3_c and 0.00027 behind nicefish 6734. A’s interval versus AR++ includes zero; that is not evidence of equality. B costs 0.01409 versus A on Pool 1 but improves Zero-EOS by 0.00338. C minus B on Pool 1 is +0.01141 [−0.00224, +0.02498]. The point estimate is worse; this comparison alone cannot establish a general penalty.

### World-State: correct count and mean answer margin

|Arm|One update /20|Two updates /30|Long /30|Total /80|
|---|---:|---:|---:|---:|
|A|14 (+1.549)|24 (+1.663)|16 (+0.167)|54 (+1.074)|
|B|13 (+0.380)|26 (+2.442)|28 (+2.304)|67 (+1.875)|
|C|8 (−0.744)|26 (+2.560)|20 (+1.100)|54 (+1.186)|

B’s 13-answer gain over A decomposes into −1 one-update, +2 two-update and +12 long. Relative to g2.4_a it is tied on one-update, down three on two-update and up five on long. The two-answer total advantage over g2.4_a is descriptive, not a demonstrated general win. C loses five one-update and eight long answers relative to B.

## 4. Retention and reference thresholds

### Locked FP32 retention

Each cell gives **individual correct /64 · both orders /32 · mean signed margin**. The 18-token prompt contains no filler and is shared across conditions.

|Arm|18 tokens|Neutral 7,018|Matched 7,018|Exactly one matched order correct|
|---|---|---|---|---:|
|A|59 · 27 · +5.047|31 · 0 · +0.243|32 · 0 · +0.247|32/32|
|B|59 · 27 · +4.426|55 · 23 · +3.255|34 · 2 · +1.681|30/32|
|C|60 · 28 · +4.426|44 · 12 · +1.975|32 · 0 · +1.439|32/32|

B versus A is the most informative contrast: short paired accuracy is identical, but B recovers 23 neutral pairs and only two matched pairs. This supports a benefit from the clamped training recipe for distant recall without establishing why it worked. A’s failure even with neutral filler means its problem cannot be explained solely by a competing answer. A positive margin does not guarantee paired accuracy: one strongly correct order can outweigh a wrong one.

### BF16 Flex micro-probe

Each cell gives individual correct /32 · both /16 · mean margin. The sample and precision differ from the locked suite; do not pool their denominators.

|Arm|18|7,018|16,384|32,764|
|---|---|---|---|---|
|A|29 · 13 · +4.931|16 · 0 · +0.154|16 · 0 · +0.143|16 · 0 · +0.122|
|B|28 · 12 · +4.811|18 · 2 · +1.787|18 · 2 · +1.814|18 · 2 · +1.771|
|C|29 · 13 · +4.545|16 · 0 · +1.362|16 · 0 · +1.361|16 · 0 · +1.426|

All three arms show flat aggregate counts from 7k onward, not high accuracy. Equal counts do not prove the same pairs survived. These tests repeat one fact; they do not demonstrate high capacity for distinct facts.

### Reference thresholds

Using the seven earlier Wave 2 thresholds as retrospective screens, not a new preregistered test: Pool 1 ≤1.490, Zero-EOS ≤1.94, neutral ≥22, matched ≥10, 32k ≥5, one-update ≥13 and World-State ≥58. B passes four (Zero-EOS, neutral, one-update and total), C passes none. A passes Pool 1, Zero-EOS and one-update but misses neutral, matched, 32k and total. **A passes 3/7, B 4/7, C 0/7.** No arm clears the combined screen.

### Diagnostic proxies

|Arm|Target / filler salience|Lexical target / strongest other cosine|L3 target / other|L5 target / other|One-update L5 old / new weight|
|---|---:|---:|---:|---:|---:|
|A|.0266 / .0347|.3488 / .9491|.1627 / .5687|.2067 / .5547|.1896 / .0364|
|B|.0439 / .0501|.2421 / .8816|.1390 / .5685|.1439 / .5644|.1083 / .1133|
|C|.0706 / .0695|.7912 / .7591|.4672 / .4531|.4419 / .4645|.0265 / .2300|

These are not actual write rates or proof of slot identity. The proxy selects candidate tokens and assigns slots using the bank after the query and padding, not tracked write provenance. C has the best apparent lexical alignment but loses every matched pair at 7k. Use the frozen interventions below for causal claims.

## 5. What the frozen tests established

### The auxiliary loss made the L5 read easier to decode, not more useful to the full model

Job 7061 reloaded B and C, matched their training hashes, checked finite parameters and evaluated all 20 one-update questions and locked Pool 1. The inference interventions zeroed the indicated residual reads without retraining.

|Reads kept|B NLL|C NLL|B one-update|C one-update|
|---|---:|---:|---:|---:|
|Both|1.50085|1.51225|13|8|
|L3 only|1.54395|1.51480|12|9|
|L5 only|1.53001|1.55428|14|14|
|Neither|1.57645|1.56269|14|15|

The normalized L5 read alone scored **2.686 CE in C versus 9.995 in B**. But removing L5 with L3 intact cost C just 0.00254 NLL versus 0.04310 for B. C’s learned L5 sigmoid gate is 0.493 versus B’s 0.678; L5 read RMS falls from 0.228 to 0.163, while L3 rises from 0.145 to 0.224. C’s learned novelty threshold is 0.498 versus B’s 0.223. These are measured changes, not proof that any individual weight caused the regression. The auxiliary objective can reward a normalized read direction without requiring useful additional evidence in the main residual stream.

On C, removing L3 corrected six one-update questions and broke none. Removing both corrected seven and broke none. This implicates the L3 pathway, including downstream changes to L5; it does not identify a particular stale slot. Both reads still help language modeling. A global switch-off sacrifices ordinary prediction quality.

### The competing location matters more than distance alone

Job 7063 used both orders of 32 scenes through 914 tokens. Each matched distractor describes a different object but repeats one candidate answer. Neutral uses a third location. Scores below are pairs correct in both orders.

|Length or condition|B|C|
|---|---:|---:|
|18, no distractor|27|28|
|25, one matched sentence|14|15|
|25, one neutral sentence|29|24|
|46, four matched sentences|7|4|
|130, matched|2|1|
|130, neutral|24|12|
|914, all matched|2|0|
|914, all neutral|23|9|
|914, same 20 competing sentences early vs late|22 → 2|9 → 0|
|914, matched with direct pre-question SWA blocked|7|6|
|914, matched with CAM reads exchanged across orders|0|0|

The decline starts **inside the shortest 64-token window**. Moving the same 20 competing sentences to the end at fixed length and counts lowers conflict-order margins by 6.82 logits in B and 7.11 in C. Blocking direct attention to preceding text during the question restores 3.95 and 4.28 logits, respectively. Swapping memory reads worsens them by 3.19 and 2.52. These effects show both interference from local history and useful order-specific information in memory. The cut changes downstream queries, so it is not a clean decomposition of every pathway. C’s weak neutral scores also need a separate explanation.

Job 7062 directly supplied the original location’s unmixed value to both final-token readers on the first four 7,018-token pairs. B went from 0/4 to 3/4, C from 0/4 to 0/4. C’s mean conflict margin improved from −6.85 to −1.60. The value contains useful information, but this injection at the learned output strength was insufficient. This is an oracle intervention on four pairs, not a benchmark score.

### What this means for memory cost

Only about seven of 256 slots were occupied at 914 tokens on repeated filler. Global saturation is unlikely here; collisions, missed writes, and mixed values remain possible. This does not test hundreds of distinct entities. A live FP32 CAM bank requires about 386 KiB per sequence; cortical state adds roughly 81 KiB. A hypothetical bounded BF16 SWA KV cache adds about 1 MiB. **The current evaluator is not a constant-memory streaming decoder.** It stacks bank snapshots every 16 tokens, costing 768 MiB per sequence in FP32 at 32,768 tokens for K/V snapshots alone. Reference FP32 inference peaked near 10.49 GiB at 7,018, batch two. The separate Flex probe avoids dense attention scores but retains bank snapshots.

## 6. Decision and next tests

1. **Retain separate controls.** Use A for language-quality comparisons and B for World-State and memory interventions. Keep g2.3_c and g2.1_1 as historical language and matched-recall references. Do not infer that B’s clamp has solved entity binding or that SWA gradient starvation was measured.
2. **Test the competing hypotheses before training.** On all 32 pairs compare correct versus wrong injected values at matched norms across layers and strengths, with and without an attention cut. Track admissions and effective updates through the causal query snapshot. Include genuine same-entity updates where the newest statement must win. Require that an improvement preserves short-range judgments rather than merely suppressing recent words.
3. **Separate capacity from context length.** Vary unique entities while holding the last 128 tokens fixed. Establish block-boundary logit parity for streaming inference before claiming bounded memory at 8k, 32k or 128k. Do not expand the bank based only on the two-object probe.
4. **Before a new training wave**, lock width to 1056 or another explicitly approved value, build a full training-only prior, assert 64×256, isolate RNG streams, and fail closed on the real occupied-slot comparison at the identical training initialization. Verify auxiliary gradients and cortex/CAM reset behavior separately. No additional training was launched for this report.

## 7. Evidence and reproduction

- [Model and memory implementation](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/nicefish_g2_5.py) · [Training objective](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/train_g25_wave3.py#L114-L148) · [Preflight](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/preflight_g25.py)
- [Locked evaluation](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/eval_g25_wave3.py) · [32k micro-probe](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/probe_32k_g25_wave3.py) · [Proxy diagnostics](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/forensic_check_g25.py)
- [B/C weight and intervention audit, 7061–7062](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/g25c_audit.md) · [Distance and recency study, 7063](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/long_context_7063.md)
- [Wave 1](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/nicefish_g2_3_report.md) · [Wave 2](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/nicefish_g2_4_report.md) · [Earlier architecture evidence](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/nicefish_history.md)
