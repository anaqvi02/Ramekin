# Nicefish g2.6 · Wave 4 research report

**Research analysis & final results, 16 December 2026 · All 3 arms complete (`9,302` steps, `100M` tokens) · Pool 2 sealed**

**Recommendation: judge Wave 4 by whether a changed fact can change the answer, not just whether the right slot scores highly.** The evidence points to two problems requiring different fixes. Recent competing statements create a strong preference for one answer. Increasing the number of distinct facts weakens the influence of the original fact even with neutral recent context. A better arbitration gate could address the first without improving the second.

> [!IMPORTANT]
> All behavioral numbers below are from frozen g2.5 checkpoints unless explicitly labeled preflight. The new analysis uses saved item-level scores. No g2.6 validation result or winner is implied. The full Wave 4 evaluations were still pending at this snapshot.

## 1. What counts as progress

The research goal is reliable long-distance reasoning under a modest memory budget. Prefer higher interference-resistant recall, provided short-distance reasoning survives. Roughly twice a matched S4's memory is a **target**, not a veto. Spend additional computation where it buys information recovery; do not assume a future kernel will eliminate every cost. Keep this wave's original gates intact so priorities do not move after seeing results.

|What to measure|Reference or decision rule|
|---|---|
|Matched retention, both orders|≥10/32 at 7,018 and ≥5/16 at 32,764|
|Recent conflicting facts|≥12/32 late at 914; also report early, so collapsing the early condition cannot masquerade as progress|
|Short-range quality|Pool 1 ≤1.490; World-State ≥62/80 with one-update ≥13/20; neutral ≥23/32|
|Additional research checks|18-token and one-distractor pairs, same-entity corrections, distinct-entity load, accuracy versus bytes. Not retroactive gates.|

Pool 1 measures language prediction, not reasoning. World-State and reversal accuracy test narrower skills, not general intelligence. A model can pass our screen by learning template regularities. Before scaling, replicate with independently generated prompts, changed wording, multi-token names, balanced location counts and unseen combinations. Do not open Pool 2 for development.

## 2. What we have accomplished

|Checkpoint|Pool 1 ↓|World /80|Neutral /32|Matched /32|32k /16|Why keep it|
|---|---:|---:|---:|---:|---:|---|
|AR++ 6742|1.47853|—|—|—|0|Language control|
|g2.1_1|1.51997|48|19|6|3|Strongest matched counts among these historical nicefish runs|
|g2.3_c|1.48411|52|24|2|1|Language and neutral balance|
|g2.4_a|1.49018|65|17|0|0|World-State without reliable matched recall|
|g2.5_a|1.48676|54|0|0|0|No-clamp baseline|
|g2.5_b|1.50085|67|23|2|2|Best recent World-State control|
|g2.5_c|1.51225|54|12|0|0|Counterexample to optimizing standalone memory CE|

The historical V13.9 ordered engram experiment reported 94.5% final four-token exact recall at 10,240 tokens. Different task and supervision; not comparable to these reversal pairs. Its useful lesson is to test whether identity and value stay linked. The later B3 reset experiments independently implicated local history. See [architecture history](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/nicefish_history.md) and [Wave 3 controls](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/nicefish_g2_5_report.md).

**The systems achievement is real but narrower than recall.** The frozen B evaluator streamed 131,072 tokens at the same measured peak allocation as 8,192. It reproduced both 7k accuracy counts and passed a 2,048-token FP32 logit test. It did not establish accurate recall at 131k. More importantly, no single historical control dominates all three objectives: language, updates and conflict-resistant recall.

## 3. New analysis: separate sensitivity to the fact from preference for an answer

Take two prompts with the same query and filler. Only the original location changes. Let m₁ be the target-minus-foil margin when the original location is the repeated candidate, and m₂ the corresponding margin when the answer must go against repetition. Define:

$$S=(m_1+m_2)/2,\qquad B=(m_1-m_2)/2.$$

S measures how much the answer logits follow the change in the fact. B measures the preference shared by the two prompts, oriented toward the repeated candidate. For neutral tests the orientation is arbitrary, so use absolute bias. The worse margin is **S − |B|**. The pair passes exactly when this is positive. These are identities at the output, not assumptions about separate neurons. Positive S alone can reflect copying the original location without genuine entity binding.

### 3.1 Recency mostly moves the preference, not the fact signal

Reanalysis of job 7063: 32 pairs at 914 tokens. Early and late have the same 20 competing and 108 neutral sentences in different order. All-matched, cut and swap use 128 competing sentences. Cut blocks direct SWA from question tokens to the prefix. Swap exchanges the two orders' question-time CAM outputs at both readers.

|Model / condition|Mean S|Mean signed B|S positive /32|Both /32|
|---|---:|---:|---:|---:|
|g2.5_b early|2.579|0.589|31|22|
|g2.5_b late|1.990|6.819|30|2|
|g2.5_b all matched|1.576|7.043|29|2|
|g2.5_b cut|1.993|3.515|29|7|
|g2.5_b CAM off|−0.030|8.065|11|0|
|g2.5_b swap|−1.636|7.024|3|0|
|g2.5_c early|1.871|0.379|32|9|
|g2.5_c late|1.362|6.981|32|0|
|g2.5_c all matched|1.319|7.108|32|0|
|g2.5_c swap|−1.197|7.113|0|0|

**For B, 6.23 of the 6.82 lost conflict logits come from increased preference for the repeated answer.** The remaining 0.59 comes from weaker sensitivity to the fact. Late minus early, paired 95% intervals: ΔB +6.23 [5.31, 7.18]; ΔS −0.59 [−1.03, −0.15]. For C, ΔB +6.60 [5.48, 7.73], ΔS −0.51 [−0.72, −0.30]. This is an arithmetic decomposition of a prompt intervention. It does **not** identify a single −6.82-logit attention head.

The most revealing control is swapping reads. In C every pair moves in the right direction normally, and every pair moves in the wrong direction after swapping. Bias barely changes. The memory pathway conveys information about the original location despite 0/32 both-order accuracy. In B, cutting attention reduces signed bias by 3.53 [3.02, 4.06] but increases S by only 0.42 [0.22, 0.64]. Those are reasons to test selective competition control, not to remove local attention. The cut also changes representations and downstream memory queries.

### 3.2 More entities produce a different error

Reanalysis of frozen g2.5_b streaming job 7065. Each 1,024-token scene asks about the first object. More distinct facts replace filler; the final 128 neutral filler tokens before the question stay fixed. Location alternatives and initial object are paired across loads.

|Distinct objects|Mean occupied slots|Mean S|Mean absolute bias|S positive /32|Both /32|
|---:|---:|---:|---:|---:|---:|
|2|8.53|3.250|2.601|32|19|
|8|19.28|1.573|2.737|32|9|
|32|48.23|0.822|2.708|30|4|
|64|72.78|0.563|2.610|31|2|

At 64 objects the model still moves the right way on 31/32 pairs, but crosses the decision boundary in both directions on only two. S falls by 2.686 logits [2.252, 3.150], about 83%, while mean absolute bias is almost unchanged. This is not evidence of global slot exhaustion: 28% of slots were occupied on average. It is consistent with dilution across readers, collisions, low-strength writes, or weak downstream conversion. Replacing filler with facts also changes token composition. We have not isolated the cause of the attenuation.

**Practical consequence:** report S and |B| alongside accuracy. A model that halves preference but leaves S near zero may pass a narrow recency test and still fail as soon as the number of entities rises. Conversely, an intervention that increases S can be worth pursuing even before it wins many pairs.

Methods: [decompose.py](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/decompose.py) · [computed statistics](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/decomposition.txt) · [914 raw data](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_5/distance-7063.out) · [capacity raw data](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/stream_results.json). Pointwise paired percentile intervals, 10,000 resamples of scenes, seed 17. Exploratory, one training seed; neither intervals nor counts establish retraining stability.

## 4. Implementation audit: where information can disappear

### A. The writer has a much smaller training problem than the deployed reader

[Writer and update rule](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/nicefish_g2_6.py#L136-L248). Four candidates per 16-token block means at most 64 candidates in a fresh 256-token training chunk, and at most 60 visible to its last block. Training randomly caps slots at 16–64; evaluation uses 256. The 64-entity test averages 72.78 occupied slots, above the training reader's structural limit. Even perfect slot-count randomization within the existing chunk cannot reproduce this regime.

- The discrete top-four choice is based on salience, not IDF entity score. A perfect address for a token excluded by top-k never gets its own write. Top-k indices have no direct gradient telling a rejected token it should have won. The continuous admission path and salience budget do receive gradients. Test selection and admission separately.
- Writes average four head similarities before choosing a hit. Reads choose independently per head. Two lexical heads at 0.95 and two contextual heads at 0.20 yield 0.575, below the soft hit midpoint 0.65. This can split an entity across records despite excellent lexical readout. Conversely, separating homonyms may require contextual vetoes. Measure both mistaken merges and duplicate openings.
- Reconstruction-error dedup attenuates new admissions, not hit updates. Repeated small writes compound: an original value's surviving coefficient is its initial write weight times the product of subsequent (1 − α) on that slot. Even α=0.001 repeated 1,000 times leaves about 37%. This is illustrative, not a measured corruption rate. The priority rule takes a maximum; it does not prove a high-priority record remains semantically intact.
- The previous block's bank is what both readers see. A candidate from the same block cannot resolve a query in that block. Keep local reasoning for immediate updates; stratify failures by query offset modulo 16 and vary prefix padding before drawing conclusions from a single alignment.

### B. Correct rank is insufficient at fixed temperature

[Read path](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/nicefish_g2_6.py#L251-L275). With one target, M−1 equal competitors and cosine advantage Δ, a single head assigns the target

$$w=1/(1+(M-1)e^{-\Delta/0.07}).$$

For 50% mass, Δ must be 0.136 with 8 occupied slots, 0.299 with 73 and 0.388 with 256. At 73 slots a 0.10 lead yields only about 5.5% mass in this equal-competitor example. Real competitors vary; these are not observed gaps or universal bounds. Log the actual log-sum-exp over competitors per head, not just top rank. Independently attended 64-dimensional value slices can come from different records, so measure whether heads agree on the entity and whether agreement helps the final margin. The earlier temperature sweep on g2.3_c gained only two matched pairs at best; sharpening cannot fix a wrong winner.

### C. What g2.6 arbitration can and cannot do

[Layer path](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/nicefish_g2_6.py#L632-L669). A retains addition. B/C interpolate SWA and the already gated CAM read at L3 and L5. The scalar gate sees the incoming hidden state, memory read and per-head maxima. At initialization it passes about 90% of SWA and 10% of the existing CAM read. A versus B therefore changes baseline memory gain as well as adding learned competition. A constant-gate and a gate-shuffle control are necessary to credit adaptive arbitration.

The gate sees no explicit runner-up gap, entropy, distinct source IDs or direct SWA delta. Identical maxima can describe a unique match or many ties. A scalar suppresses syntax and misleading copy features together. Earlier layers, L4, the residual stream and cortex can carry recent information around it. In particular the L3 writer consumes the **pre-arbitration** x + SWA result; an output gate cannot repair a corrupted write on the same pass. C removes offsets 4–32 only on 10% of training steps. Combined with 20% independent clamping, about 2% of steps leave upper attention only offsets 0–3. Lower layers still expose recent content. The mask creates an incentive, not a requirement to read memory.

### D. Cortex and training incentives

[Spatial recurrence](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/nicefish_g2_6.py#L345-L459) pools eight-token blocks and applies two communication ticks before emitting a delayed code. The fast matrix message is computed before the tick loop, with the fast matrix updated after it. Increasing ticks alone does not implement repeated queries to DeltaCAM. If more compute is available, compare another cortex tick with a second explicit read conditioned on the first result. Their functions are different.

[Training loop](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/train_g26_wave4.py#L131-L164) optimizes next-token prediction plus salience budget and spatial repulsion. No term explicitly asks the model to distinguish a recent fact about another object from a legitimate correction. CAM is reset each draw. Cortex carry is detached; the sampler uses ordered packed rows, so row-index continuity across successive batches is not guaranteed. Verify story IDs across carries before treating this as long-document supervision. Until then, carry might function as noise rather than useful history. The implementation does not establish gradient starvation; measure route-specific gradients before claiming it.

## 5. Memory accounting and a fair S4 comparison

[Streaming evidence](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/streaming_wave4.md) · [state implementation](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/streaming_eval.py#L185-L320).

|Component|Per-stream estimate|Interpretation|
|---|---:|---|
|Shared live CAM|386 KiB FP32|256 × (128 keys + 256 values + 2 scalars), not two banks|
|Cortex|≈81 KiB|Hidden state, 64 fast matrices and delayed code|
|Local KV|1 MiB if BF16|Six windows sum to 512 positions × 512 channels × K/V × 2 bytes|
|Convolution tails, lexical history, positions, segments|Additional bounded state|Count actual tensor dtypes and storage aliases, including any FP32 promotions|
|Whole frozen g2.5_b evaluator|121.38 MiB peak allocation|B=1, BF16 autocast, identical at 8k/32k/131k; includes weights and work buffers, not just persistent state|

Do not compare 121 MiB to S4 recurrent bytes. Measure persistent bytes per additional sequence separately from model weights, transient workspace, graph pools and training activation peaks. Compare S4 recurrent decode on the same GPU, vocabulary, precision, parameter scale and token budget at batches 1, 8 and 32. Report memory and recall together. A state ratio above 2× is acceptable if the recall frontier moves materially. No matched S4 ratio has been established.

Under the assumed dtypes, halving KV head count could save about 512 KiB per sequence, more than another 256 FP32 CAM slots cost. That is a budget option, not a recommendation to enlarge the bank. First show a capacity bottleneck that extra slots fix. Exact retention of unbounded independent random facts is impossible in finite precision. Extra computation helps find, verify or consolidate information that remains; it cannot reconstruct an arbitrary fact absent from every state.

## 6. Next experiments in decision order

**First, use completed checkpoints without training.** Apply the same paired scenes, then verify any choice on fresh development scenes. Keep checkpoints frozen. The following are proposals, not changes to the running jobs.

|Question|Smallest useful control|Decision if positive|What would falsify it?|
|---|---|---|---|
|Is arbitration conditional?|Compare learned gates with layer-mean gates and shuffled gates, separately at L3/L5. Log S, absolute bias, correct updates and 18-token accuracy.|Keep learned gates only if they beat the constant control on conflicts while preserving true updates.|A constant gate matches the result: prefer simple residual scaling.|
|Is the original value missing or diluted?|Track top-k, actual admissions, surviving coefficients, rank, mass and head agreement across 2/8/32/64 objects. Force the correct versus wrong stored slot at matched norm; contrast with raw value injection.|Stored-slot rescue suggests read selection; only raw-value rescue suggests write or mixing loss.|Neither beats wrong-value injection: examine downstream use or task shortcuts.|
|Can extra computation substitute for bytes?|Rerank a bounded shortlist from a first read using entity and relation evidence. Compare a second query with equal-count repeated identical reads and hard top-1.|Try learned second-pass verification if target recall@k is high and reranking improves choices.|If the target rarely enters the shortlist, work on writes first.|
|Does the model know when to update?|Cross same vs other entity with same vs changed value, balance order, alias and filler counts, and vary block phase.|Only prefer a reduction in repetition bias that also accepts valid recent corrections.|If all recent evidence is ignored, reject the fix.|

**Second, if load-sensitive attenuation persists, test training exposure before adding parameters.** In a separately labeled study, prefill a detached bank from genuine preceding chunks, then score the same 64×256 target window. Use segment-safe positive histories, shuffled-history negatives and a reset control. Match scored tokens, disclose extra context tokens and forbid future or repeated-label leakage. This gives the reader experience with large occupied banks; it does not teach a detached writer through distant gradients. If writer credit remains the issue, test short counterfactual distractor pairs with answer supervision on a separately reported data track. Do not reintroduce g2.5_c's unconditional standalone CE: it improved isolated decoding while the main model obtained little incremental L5 benefit.

**Third, use the soft memory budget only if needed.** If the correct value still survives but several candidates compete, try relation-aware reranking before more storage. If distinct records are merged, compare a protected entity–relation address against the current mean-head write rule with identical bank bytes. If true occupancy saturation emerges on high-diversity streams, then test a second compact tier or modest sublinear growth and report the incremental recall per MiB. The strongest competing explanation is a task-distribution problem: a short training context with rare explicit corrections may not teach conflict resolution regardless of architecture. A data-only control is therefore essential.

## 7. Theoretical determination: which lever should we pull?

**Prioritize selective suppression on conflict and stronger retrieval under load. Do not treat either as sufficient for both tasks.** My prediction is that the direct action of Wave 4 arbitration is more likely to change which evidence wins than to improve the fidelity of stored facts. The direction and magnitude of the trained effect are empirical questions.

### An exact recovery criterion under a restricted intervention

Suppose an intervention multiplies fact sensitivity S by a positive factor a and signed bias B by a positive factor b, uniformly across scenes. Then the two resulting margins are aS ± bB. For each pair with positive S, both orders pass iff a/b > |B|/S. Nonpositive S cannot be rescued by positive rescaling. Sort the ratios for positive-S pairs; the kth smallest is the strict threshold for k wins. This uses individual scenes, not the ratio of two averages.

|Frozen sample|Current both|Threshold a/b for 12 wins|Wins at 2× / 3× / 4× / 5×|
|---|---:|---:|---:|
|g2.5_b late 914|2|2.8061|3 / 12 / 17 / 19|
|g2.5_c late 914|0|4.9703|2 / 2 / 7 / 12|
|g2.5_b 64 objects|2|3.5042|5 / 10 / 12 / 18|

With S fixed, B's late screen needs just over 64.36% attenuation of bias under this model. Getting back to the two-object score of 19/32 at 64 objects requires a ratio above 5.1389. The 12-win line on the capacity task is illustrative, not a new promotion gate. These are **not** required gate values, universal bounds, or predicted scores. An adaptive change can target borderline pairs more cheaply. Multiplying all logits by a common temperature cannot change a single reversal outcome because a/b remains one.

### What the actual gate can express

Freeze the incoming state x, local contribution d, gated memory read r and cortex c at one reader. Its output is x+c+d+g(r−d). For an affine downstream answer contrast with projection w, the margin correction relative to g=0 is exactly g times w·(r−d). Under a nonlinear decoder this is a local approximation using the margin gradient. A positive correction requires that the memory direction beat the local direction on that contrast. If neither endpoint passes under the affine model, **no scalar interpolation passes**. Conversely, a wrong local answer and right memory endpoint can be rescued by an interior gate. This is a limit of one fixed-state reader, not of the entire network: two readers, nonlinear layers and joint training can move the endpoints. A is additive, not the g=0 endpoint.

There is a second limitation: two cases with the same gate inputs (x, r, four maxima) but different local deltas receive the same gate. If one needs strong local suppression and the other needs the latest true update, their feasible gate intervals can be disjoint. The model may encode that distinction indirectly in x. Test whether it actually does before adding channels. Also, L3 writes before arbitration. With the upstream state fixed, changing g cannot change which original records were admitted. It can change the subsequent L5 query. This is why better output accuracy alone cannot establish improved storage.

### Decision before the results

Run the cheapest disproof first: freeze the trained B/C checkpoints and sweep gates at the final question, separately by layer, retaining the baseline elsewhere. Measure both-order scores, S and absolute bias for competing facts and genuine same-entity corrections. Compare against a constant-gate baseline and the original learned gates. If one constant works on both tasks, the simplest explanation is gain calibration, not sophisticated arbitration. If different cases require incompatible settings, test a small controller that sees local-versus-memory disagreement and per-head competitor mass, not just maximum cosine. If even forced correct stored values fail, prioritize the decoding path before training another address mechanism.

For high load, test target survival and recall@k before investing in extra passes. A reranker confined to k records cannot select a missing target. If target coverage is high, spend compute scoring complete candidate records with a shared entity–relation hypothesis before mixing their values. If low, distinguish missing writes from a poor shortlist by inspecting the entire bank. Prefer writer changes only for lost records. This order avoids paying twice for memory when the bottleneck is selection. No theoretical argument picks the trained A/B/C winner without the held-out behavior.

## 8. What this suggests for the theoretical objective

Follow one fact from the sentence to the answer logits. Each step below can discard or dilute it before the next one sees it.

```mermaid
flowchart LR
  A["Source sentence"] --> B["Layer-3 state z"]
  B --> C["Top-4 per 16 tokens, salience only"]
  C --> D["Mean-head hit or new admission"]
  D --> E["Blend with up to 255 other records"]
  E --> F["Four independent head softmaxes"]
  F --> G["64-d per-head values mixed by slot"]
  G --> H["Scalar or convex gate at L3/L5"]
  H --> I["Partial residual routing, MLP, final mean"]
  I --> J["Answer contrast"]
```

Encoded below as a plain chain for readers without diagram rendering: source sentence → layer-3 state → top-4 salience candidate → write/admit → blend into one bank → per-head readout → value mixing → arbitration → output.

### Ranked candidates, strongest evidence first

|Rank|Where|Mechanism|Evidence|Status|
|---:|---|---|---|---|
|1|Write address|A perfect address is useless if the token is not among the four most salient in its block.|The gate 7068 found the target at position 6 inside the top four, but the opening fact's location at 13 had to share the same block. A 16-token block with an object, relation and two alternative locations is crowded.|Measured once|
|2|Write hit rule|Hits use the **mean** of four head similarities; reads use heads separately. A 0.95 lexical and 0.20 contextual match averages below the soft hit region.|Arithmetic; no exhaustion of the rule against a recorded merge.|Structural, untested|
|3|Blending|The bank has no reserved capacity or exact erase. Each later hit overwrites a convex mixture of key **and** value, including the new key into the old record.|End-to-end streamed recall degrades at 2k/4k tokens; separate write and read loss cannot be measured directly, only inferred from gates.|Inference only|
|4|Competition at read|Fixed 0.07 temperature over up to 256 occupied slots. A 0.10 cosine lead yields about 3.6% mass against 63 equal competitors, 5.5% against 72, 8.6% against 255.|Terminal-head calculation; does not describe the adaptive reader as a whole.|Bounded, diagnostic|
|5|Value mixing|Each head selects slots independently. With roughly 5.5% target mass and 72 competitors, a head routed to a wrong slot can add thousands of times more foreign scaled value energy than target contributions.|Needs the stored-slot rescue test to separate wrong selection from downstream suppression.|Untested|
|6|Arbitration limits|A scalar gate is shared by all channels and does not see the SWA delta. Cone reasoning says no scalar interpolation passes when neither endpoint passes.|See §7; exact for an affine fixed-state reader.|Derived|
|7|Routing and output|The four-stream route sends the post-attention z only to its own stream. Attention and memory output enter other streams only through learned gates, then a mean over lanes before the vocabulary projection.|Code inspection; no measured contribution.|Structural|
|8|Training incentive|Next-token loss plus salience budget and repulsion. No objective asks for cross-entity discrimination. Synthetic segment resets and random carry may provide weak pressure.|Inference from code; no ablation.|Hypothesis|

Latent numerical slop is secondary. The 81 KiB cortex and 386 KiB bank share streams with entity and relation tokens. Only **16 of 64 `h` columns** receive the new block's pooled input at L3, and only a quarter are read onward. The cortex uses block-averaged input and a feature matrix computed **before** the two ticks. The two ticks exchange messages among columns but cannot ask DeltaCAM a second question; adding ticks is not the same as repeated retrieval.

The pointwise margins already pass on both orders for 27–29 pairs at zero distractors, so block phase alone is not the main explanation. Before blaming a cross-block delay, stratify by question offset modulo 16 with varied padding.

## 9. First principles: what super-long recall requires vs. what nicefish does

Under a bounded-memory, compute-rich regime (`~2× S4` memory target, FLOPs deprioritized), super-long recall (`100k–1M+` tokens, many entities, updates, and multi-hop queries) requires six distinct capabilities. Auditing [nicefish_g2_6.py](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/nicefish_g2_6.py) against each requirement highlights where the current design hits structural walls.

|Fundamental requirement|Why super-long recall needs it|How `nicefish_g2_6` handles it|Structural mismatch|
|---|---|---|---|
|**1. Event-driven admission & write gating**|Long streams alternate between dense facts and long filler. Fixed-rate writes flood memory on filler and drop facts in dense blocks.|Selects fixed `top_k=4` per `16`-token block (`25%` of tokens) by salience. Novelty gate (`err_t`) only attenuates `phi_admit`, **not** `phi_hit` (`0.85 * phi_hit * w_hit`).|Repetitive distractors matching an existing slot still trigger hit updates (`0.85` blend) unattenuated by `err_t`. Dense blocks with `>4` key tokens drop candidates without gradient.|
|**2. Role-filler / relational binding**|Must distinguish `(ball, loc)->bag` from `(toy, loc)->room` across arbitrary phrasing, not just fixed 4-token templates.|`k_lex` pools `x_emb` over fixed lags `(1,2,3,4)` weighted by `idf_prior + s_ent_net`. `k_ctx` uses `L3` hidden state (`W=64` SWA).|Any clause putting an entity `>4` tokens before its value misses `k_lex`. No explicit relation slot; `"gave X to Y"` and `"put X in Z"` share the same entity-dominated `k_lex`.|
|**3. Capacity & collision-free scaling**|In $d$-dim unit-vector keys, random-key cross-talk scales as $O(\sqrt{N/d})$. At $N=64$ in $d=32$, expected max noise cosine is already $\approx 0.51$.|`256` slots, `d_head=32` per head (`2` lex + `2` ctx), fixed `tau=0.07` softmax. `prio = max(prio, sel * pt)` never decays.|Once `256` slots reach high `prio`, `pt - p_min - 0.10 < 0` freezes admission for the rest of a `100k+` stream. `d_head=32` is tight for hundreds of entities at fixed `tau=0.07`.|
|**4. Non-destructive updating vs. preservation**|Unrelated facts must not overwrite each other; genuine corrections (`"moved ball to box"`) must supersede stale facts.|`s_star >= 0.65` (mean over 4 heads) blends `0.85` new into old; `< 0.65` opens a new slot with **no** timestamp or version order.|Mean-head averaging causes split writes when lexis matches (`0.95`) but context differs (`0.20`). Without recency/versioning, `m_old` and `m_new` tie on lexical keys.|
|**5. Local vs. episodic arbitration**|Local SWA (`W=64/128`) exerts a strong recency bias (`+6.2` to `+6.6` logits on late distractors in `7063`).|`g2.6_b/c` add scalar `g_arb` at `L3`/`L5` seeing `(x, r_cam, s_max_heads)`, applied after `L3` writes.|A scalar gate cannot suppress SWA's distractor copy without suppressing local syntax; it also cannot repair an `L3` write made before arbitration.|
|**6. Iterative multi-hop retrieval & verification**|Multi-hop queries (`"Where is the object Tom gave Mary?"`) require sequential retrieve-reason-retrieve loops over memory.|`SpatialCortex` (`L2`) runs **before** `DeltaCAM` (`L3/L5`) writes or reads. `DeltaCAM` only reads twice (`L3`, `L5`) from the same bank.|No closed loop from `DeltaCAM` back into `SpatialCortex` (removed in `g2.4_c` due to `524k` param tax). Extra cortex ticks cannot re-query `DeltaCAM`.|

**Bottom line for the post-Wave-4 architecture:** If we are willing to spend compute freely while keeping memory near `~2× S4`, the highest-leverage structural changes are: (a) **priority decay / LRU-aware eviction** so `256+` slot banks do not freeze on long streams, (b) **entity-relation structured keys + explicit update/append separation** so corrections supersede without corrupting unrelated slots, and (c) **an iterative retrieve–verify–reason loop** between `DeltaCAM` and `SpatialCortex` (using compute to score a top-$k$ shortlist rather than single-shot `0.07`-softmax blending).

## 10. Wave 4 run record and interpretation plan

The objective rewards recall per byte under modest compute, with short-range reasoning preserved. The audit suggests the most promising residual improvement is **conditional addressing and verification** over an exact, inspectable record store, not deeper mixture of values. Formally:

- Make an address a function of the entity, relation and segment, not of a mean that mixes lexis and context. Keep readout per head, but decide **when** heads can veto each other.
- Treat each stored fact as a record that can be tested and updated. Exact key/value slots with a learned collision policy preserve what the current blend destroys. The test is whether one record can be corrected without editing its neighbors, measured by the same-entity update and cross-entity interference sets.
- Use cheap extra compute for verification: read several candidates, evaluate each record against the query and relation, then emit. This is only better if target recall@k is high. My prediction is that more distinct facts degrade cheaply retrievable target coverage, so measure that before training.
- Spend memory only where measured. With bounded windows already fixed, halving KV heads saves roughly half a MiB per stream, more than extra CAM slots cost. That is a budget trade, not a justification to enlarge the bank.

The strongest competing explanation, not yet excluded, is the training distribution: short chunks, random resets and rare explicit corrections may fail to teach conflict handling regardless of architecture. A data-only control at fixed architecture should be run before attributing a failure to memory design. The next decisive experiment is the frozen-checkpoint intervention in §7, followed by one variable-data comparison. No claim of causality in this table is established by the current runs.

|Arm|Compiled job|GPU|Parameters|Final step / scored tokens|Final interval tok/s · peak GiB|Total elapsed (train+eval)|SHA-256 prefix|
|---|---:|---|---:|---:|---:|---:|---|
|A · upper-only clamp|7077|L40S|20,028,336|9,302 / 100,000,000|40,340 · 11.05|48:27|`9ae2cf78`|
|B · A + arbitration|7075|RTX 6000 Ada|20,030,394|9,302 / 100,000,000|25,955 · 11.21|1:16:55|`ba45056c`|
|C · B + recent mask|7076|RTX 6000 Ada|20,030,394|9,302 / 100,000,000|25,944 · 11.21|1:16:54|`8b91b131`|

[Run snapshot](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/interim.txt). These are interim training logs, not comparative quality scores. All restarted at zero after cancelling eager jobs 7069–7071. Compiled preflights 7072–7074 passed. Shared 1056 width, 64×256, 100M scored targets, 9,302 planned steps, seed 1409, full scored training IDF, independent stochastic schedules. A has 2,058 fewer gate parameters. Wave 3 comparisons also change width, prior and RNG scheduling. Attribute effects primarily within Wave 4, not to the clamp alone across waves.

The initial check 7066 rejected a hit because it required a new allocation at the location token. Trace 7067 showed the opening fact had already admitted slot 1. [Revised preflight 7068](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/proof.txt) required opening-fact admission, majority retained location contribution and a lexical win on the same prompt. Observed 0.8059 surviving coefficient, 0.9848 versus 0.6932 across four occupied slots. This validates one initialization case, not the learned model.

## 11. Final Wave 4 results & gate verdicts

All three arms completed `9,302` steps (`100,000,000` scored tokens) and exited `0`, followed by locked FP32 evaluations, `O(1)` streaming `32k` probes, and `914`-token early/late diagnostics ([raw Wave 4 output](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/wave4_final.txt)).

### Side-by-side comparison vs. baselines

|Checkpoint|Pool 1 ↓ (Δ vs AR++ [95% CI])|Zero-EOS 2048 ↓|WS 1-upd / 2-upd / Long|WS Total /80|Neutral 7k /32|Matched 7k /32|32k /16|
|---|---|---:|---|---:|---:|---:|---:|
|AR++ 6742|1.47853|—|—|—|—|—|0|
|nicefish 6734|1.48649|—|—|—|0|0|OOM|
|g2.1_1|1.51997|2.00125|5 / 22 / 21|48|19|6|3*|
|g2.3_c|1.48411|1.92606|8 / 22 / 22|52|24|2|1*|
|g2.4_a|1.49018|1.93492|13 / 29 / 23|65|17|0|0*|
|g2.5_a|1.48676 (`+0.00823`)|1.93879|14 / 24 / 16|54|0|0|0*|
|g2.5_b|1.50085 (`+0.02232`)|1.93541|13 / 26 / 28|67|23|2|2*|
|**g2.6_a**|1.50136 (`+0.02283` `[+0.00993, +0.03603]`)|1.95600|4 / 27 / **30**|61|**24** (`56/64`)|**2** (`34/64`)|0 (`16/32`)|
|**g2.6_b**|1.49591 (`+0.01739` `[+0.00401, +0.03053]`)|1.95862|**14** / 18 / 18|50|10 (`42/64`)|0 (`32/64`)|0 (`16/32`)|
|**g2.6_c**|**1.49321** (`+0.01468` `[+0.00180, +0.02758]`)|**1.94474**|5 / 20 / 23|48|13 (`45/64`)|0 (`32/64`)|0 (`16/32`)|

*\*Prior `32k` probes used the non-streaming Flex path; `g2.6_a/b/c` used the verified `O(1)` streaming BF16 probe.*

### `914`-token early-vs-late recency diagnostic & `S / signed_B` decomposition

|Arm|`914` Early (both /32)|`914` Late (both /32)|Early `S` / `signed_B`|Late `S` (`S>0`) / `signed_B`|
|---|---:|---:|---:|---:|
|**g2.6_a**|**22** (`54/64`)|**2** (`34/64`)|`+3.046` / `+0.270`|`+2.166` (`31/32`) / `+6.725`|
|**g2.6_b**|11 (`43/64`)|0 (`32/64`)|`+2.026` / `−0.127`|`+1.614` (`32/32`) / `+7.827`|
|**g2.6_c**|13 (`45/64`)|0 (`32/64`)|`+1.739` / `−0.238`|`+1.234` (`32/32`) / `+6.940`|

### Wave 4 decision gate verdicts

|Gate|Target|`g2.6_a`|`g2.6_b`|`g2.6_c`|
|---|---|---:|---:|---:|
|Pool 1 recovery|`<= 1.490`|❌ `1.50136`|❌ `1.49591`|❌ `1.49321`|
|World-State Total|`>= 62/80`|❌ `61/80`|❌ `50/80`|❌ `48/80`|
|World-State `1-upd`|`>= 13/20`|❌ `4/20`|✅ `14/20`|❌ `5/20`|
|Retain Neutral `7k`|`>= 23/32`|✅ `24/32`|❌ `10/32`|❌ `13/32`|
|Retain Matched `7k`|`>= 10/32`|❌ `2/32`|❌ `0/32`|❌ `0/32`|
|`32k` streaming|`>= 5/16`|❌ `0/16`|❌ `0/16`|❌ `0/16`|
|`914` late matched|`>= 12/32`|❌ `2/32`|❌ `0/32`|❌ `0/32`|
|**Gates passed**|`7/7`|**`1/7`**|**`1/7`**|**`0/7`**|

### Key takeaways from Wave 4
1. **Upper-layer-only clamping (`g2.6_a`) did not recover Pool 1 (`1.50136` vs `g2.5_b` `1.50085`)**, though it preserved `Retain Neutral 7k` (`24/32`) and hit `30/30` on `World-State Long` (while `1-upd` dropped to `4/20`).
2. **Convex arbitration (`g2.6_b/c`, initialized at `g_arb ~ 0.10`) weakened `DeltaCAM` instead of suppressing `SWA`:** Under `100M` TinyStories next-token CE (`T=256`, empty `DeltaCAM` at chunk start), `g_arb` stayed biased toward SWA (`Pool 1` improved to `1.49321–1.49591`), which reduced late `914` fact sensitivity `S` (`2.166 -> 1.614 / 1.234`) while leaving `signed_B` at `+6.9` to `+7.8` logits.
3. **`DeltaCAM` still points the right way on `31–32 / 32` pairs (`S > 0`)**, confirming our training-method diagnosis: the next clean experiment is a **data & detached-bank carry control** (training `DeltaCAM` on populated `>256`-token banks + disjoint conflict/update contrast) rather than another unverified architectural gate.