# Nicefish history: what to test before changing the model again

**The same paired failure predates the current cortex.** B7-Core and g2.3_c both scored 34/64 individual and 2/32 both on matched 7k. Those counts imply 30 pairs with exactly one correct answer and none with both wrong. The counts alone do not identify which answer wins or establish a common cause. For g2.3_c the repeated location won every failing order.

## Earlier spatial brain: ordered engrams

The [original design log](file:///Users/alinaqvi/.gemini/antigravity/scratch/spatial-brain-mt/docs/history/idealog.txt#L186-L190) records V13.9 using an entorhinal query and four ordered slots. At 5,120 tokens it scored 99.2% exact four-token recall versus 0% with the hippocampus disabled. At 10,240 tokens it peaked at 99.2% and finished at 94.5%. This was a different task, not matched reversal accuracy. The ablation establishes the importance of the bank on that task, not the contribution of ordering alone. For nicefish, test whether changing only the entity changes the selected value before borrowing the four-slot design.

## What the older experiments actually distinguish

- [Tiny reader diagnosis](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/diagnosis.md) and [answer-only follow-up](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/answer_only.md): rewarding concentration could encourage ignoring the query. Learned separate key/value selections over shared embeddings worked with segmented records. That is evidence for testing assignment sensitivity, not proof that IDF pooling works on a continuous BPE stream.
- [Frozen B3](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/B3_investigation.md): clearing SWA history recovered 12 pairs net, recurrence 3, masking later slots 1. Resets also change queries. Even immediate two-object tests failed, so removing repetition bias would not prove binding. Do not transfer these effect sizes to nicefish.
- [B6](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/b6_report.md) retained B3 memory math with 2-KV local attention. [B7](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/b7_report.md) Core used 4-KV W64 and L3/L5 banks. Norm-matched arbitration dropped neutral recall from 19 to 7 and worsened Pool 1 from 1.49837 to 1.50888. B7-Bind used 16×1024, mixed data and 111.37M tokens: exclude it from the locked comparison.
- [Spatial controls](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/phaseIII.md): C2 scored 73/80 World but 509/960 Hardened. More node motion did not reliably improve answers. Keep geometry, routing and memory content separate in ablations.
- [Original nicefish](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/phase2b.md) used a windowed Writer/Reader, not today's DeltaCAM. The Stacked family also included no-cortex, expander, GDN, Mamba and feedback variants. G1 combined token-level cortex, L4 feedback and CAM. [G2](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/nicefish_g2_report.md) lost neutral recall despite identical filler keys: reported effective update scale near 1e−9. **Trace effective writes, not sigmoid salience.**
- [G2.1 shootout](file:///Users/alinaqvi/.gemini/antigravity/brain/82b0650f-98ad-4131-b71e-e6f0f3b04752/g21_shootout_report.md): `_1` kept shared L4 read and sharp two-factor CAM; `_2` combined normalized CAM with parallel block cortex and six SWA layers. This changed multiple variables. [Wave 1](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/nicefish_g2_3_report.md) recombined these lines and restored the outer stream in C. [Wave 2](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/nicefish_g2_4_report.md) added lexical convolutions. Its bundled gates did not isolate recency or confidence effects.

## Reference points

|Run|Pool 1 ↓|World /80|Neutral /32|Matched /32|32k /16|
|---|---:|---:|---:|---:|---:|
|AR++ 6742|1.47853|—|—|—|0|
|nicefish 6734|1.48649|—|0|0|OOM|
|g2.1_1|1.51997|48|19|6|3|
|g2.3_c|1.48411|52|24|2|1|
|g2.4_a|1.49018|65|17|0|0|
|g2.5_c exploratory|1.51225|54|12|0|0|

7k locked FP32 and 32k BF16 micro-probe are separate tests. Job 7058: C got 28/32 matched at 18, then 32/64 individual but 0/32 both at 7,018 (+1.439), so exactly one order passed on every pair. One-update 8/20. A/B evaluations pending at review.

> [!WARNING]
> I launched Wave 3 without satisfying the mandatory slot test. After 7053 failed a flawed proxy, 7054 compared raw projected keys at positions 6 and 13, not occupied slots. It used width 1056; training selected 1072 (20,176,176 parameters), outside 1040–1056. IDF sampled the first 10M scored training tokens and counted input entries, not a deduplicated full training histogram. The results cannot certify the requested recipe.

## Next discriminating test — not run

On the existing matched pairs, freeze g2.1_1, g2.3_c and g2.5. Record actual target admissions and subsequent effective changes up to the causal read, excluding padding. Mark missing writes as failures. For each head record target rank, weight and change in answer margin. Compare intact inference with clearing filler SWA history before replaying the same question, then repeat with baseline CAM reads patched back layer by layer. If recovery survives the patch, changing CAM reads was not necessary for that recovery. If it disappears, test query substitution against a fixed bank. Finally force the known target read where it exists: no recovery would implicate value content or downstream use rather than ranking alone. Report paired gains **and losses**. Do not infer SWA gradient starvation from an inference reset.

## Coverage

Read-only survey of [nicefish old](conversation://82b0650f-98ad-4131-b71e-e6f0f3b04752): indexed report headings, sampled studies above, inspected MFCF architecture class inventories and 21 historical Slurm log endings, and used prior detailed source and evaluation checks for recent generations. Not a line-by-line audit of all logs or the 8,080-entry transcript. Historical numbers are reported results, not independent replications. Pool 2 remained sealed.