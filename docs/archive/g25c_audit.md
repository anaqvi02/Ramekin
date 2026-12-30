# Why g2.5_c underperformed | Frozen checkpoint audit

**C learned the auxiliary task. The change in its usefulness to the complete model went the other way.** B and C both trained with the same stochastic window clamp. C additionally asks the normalized L5 read alone to predict every scored next token, using the main model's final norm and tied embedding. It never requires identifying the correct record. The L5 query already contains local context, so a correct next token need not come from a distant fact. [Loss](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/train_g25_wave3.py#L126-L148) · [read and residual path](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/nicefish_g2_5.py#L621-L640)

## Frozen intervention, not a training comparison alone

|Reads retained|B Pool 1|C Pool 1|B one-update (margin)|C one-update (margin)|
|---|---:|---:|---:|---:|
|Both|1.50085|1.51225|13 (+0.380)|8 (−0.744)|
|L3 only|1.54395|1.51480|12 (+1.316)|9 (−0.160)|
|L5 only|1.53001|1.55428|14 (+1.331)|14 (+1.515)|
|Neither|1.57645|1.56269|14 (+2.186)|15 (+2.344)|

**One update:** On the same 20 questions, removing C's L3 read corrected six, broke none. Removing both corrected seven and broke none. The B–C accuracy gap disappears without L3. This localizes the harm to the L3 pathway including downstream changes to L5 queries. It does not identify the slot or establish that a stale value was retrieved. A high attention weight is not a signed contribution to the output logits. Each head reads only a slice of a value; projection, residual mixing and the MLP follow. The earlier old/new slot labels used a post-query bank and are not causal provenance.

**Pool 1:** With L3 in place, removing L5 costs B 0.04310 NLL (95% interval 0.03340–0.05301) but C only 0.00254 (0.00052–0.00455). C actually leads by 0.02915 without L5; B gains 0.04056 more from turning L5 on, reversing that lead. This exactly accounts for the observed 0.01141 gap under this order of intervention. It does not mean L5 damages C: both reads help C's language modeling. Turning both off costs C 0.05043. The full C−B group bootstrap interval [−0.00224,+0.02498] includes zero. Do not claim a replicated general NLL penalty.

## Inside the checkpoints

|Quantity|B|C|
|---|---:|---:|
|L5 normalized standalone CE, Pool 1|9.99455|2.68555|
|L3 / L5 sigmoid gates|.537 / .678|.646 / .493|
|L3 / L5 output projection Frobenius norms|12.39 / 15.72|14.40 / 12.31|
|L3 / L5 read RMS, mean over batches|.145 / .228|.224 / .163|
|L5 output norms by head, lexical first|6.42, 6.45, 8.76, 9.36|4.44, 5.26, 6.62, 7.76|
|Shared lexical projection norm|5.982|5.986|
|Entity residual scorer norm|3.890|4.743|
|Novelty threshold|.2233|.4979|

Normalization approximately cancels a scalar gate on a nonzero read. The auxiliary objective can reward the direction of the L5 vector without rewarding a large residual contribution. C's L5 read is much more directly decodable but smaller and less useful at the margin. B was never optimized for standalone decoding; its high standalone CE is not evidence of poor retrieval. At a hypothetical reconstruction error of 0.35, the learned admission multiplier is .821 in B versus .145 in C. This is a conditional calculation, not measured write frequency. The gate does not suppress hit updates. Norms alone cannot prove which token the model stores.

## Long recall: bypassing the bank

On the first four locked matched 7,018 pairs, we replaced the last query token's L3 and L5 reads with the original location token's unmixed value, retaining each learned output projection and gate. This uses known answers, so it tests the pathway, not deployable accuracy. CAM-off instead removes both reads at all positions. The table shows target minus foil logits on the order where the target differs from the repeated location.

|Pair|C off|C normal|C forced|B off|B normal|B forced|
|---|---:|---:|---:|---:|---:|---:|
|0|−9.17|−7.10|−0.86|−4.53|−2.11|+4.62|
|1|−13.64|−8.35|−2.07|−12.69|−7.14|+3.03|
|2|−6.42|−5.55|−2.69|−6.73|−7.78|−1.64|
|3|−6.59|−6.41|−0.78|−9.34|−9.38|+3.53|

All opposite orders passed throughout. C's mean adverse margin moved from −8.96 off to −6.85 normal to −1.60 forced. C selected the initial location among its first four write candidates 8/8 times versus B 5/8. Selection is not admission. B got 3/4 both when forced versus 0/4 normally. C got 0/4 either way. Thus C responds to correct evidence but even this direct injection at learned strength did not overcome its bias. A pure missed-candidate explanation fails on these examples. B is a positive control for the intervention. Four pairs do not establish population rates.

The CAM-off margins nearly reverse sign between orders, showing a strong repeated-location preference outside CAM. This does not distinguish local attention from cortex. The intervention leaves previous reads intact, and raw values need not have the scale of stored mixtures. Next: on all 32 pairs compare correct vs foil injections at matched norm across gains and layers, then replay the query with filler SWA history cleared and bank fixed. This would separate strength, identity and history effects. No evidence here proves which gradients caused the learned changes.

[trace25.py](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/trace25.py) · [All order margins](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/trace25-7062.out). Job 7062, RTX 6000 Ada, gpu-pt1-04, 1:57, exit 0, 10.49 GiB peak. Frozen FP32.

## Audit contract

[Script](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/audit25.py) · [Raw weights, full SHA256 and item margins](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/audit25-7061.out). MFCF 7061, RTX 6000 Ada, gpu-pt1-04, 21 s exit 0, peak .326 GiB. Strict reload, finite parameters, hashes match training. FP32, no gradients, no updates, Pool 1 8,891 scored tokens, 20k paired group resamples seed 17. C reproduced locked NLL and one-update score. Single training seed, exploratory width 1072; sampled IDF and no valid prelaunch actual-slot check. No Pool 2. No claim about gradients during training or additional seeds.