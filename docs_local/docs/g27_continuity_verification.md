# G2.7 continuity fix: verification

Implemented in [g27_continuous.py](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/arena/continuity/g27_continuous.py). This opt-in variant retains one local block of detached per-layer inputs and recomputes the local attention/filter path over that history plus new tokens. Recurrent CAM/Cortex states advance only for the new block. Original checkpoint and source remain unchanged.

## Checks

- Frozen checkpoint SHA-256 unchanged: `17d2271f7f0ce0e7aa43bb9c90e5a6a5db5c651520d3c279abcc3c124492dbbd`.
- Joined-call equivalence on 8 sequences × 512 tokens: mean absolute logit difference 0.00843; max 0.15625, BF16.
- Arbitrary API split pattern (31, 224, 1, 1, 255 tokens) produces bit-identical logits to the joined call.
- EOS isolation passes: prior document’s local history does not affect tokens after EOS.
- Retained local history: about 6.29 MB per batch lane at B=1.

## Paired Val-Dev NLL

First 8 qualifying Val-Dev documents, first 8,192 targets each; same tokens, weights and BF16 evaluation. RTX 6000 Ada, Slurm job 7387, completed exit 0:0 in 46 seconds. The old path and continuous path ran in alternating order for each chunk.

| Metric | Original G2.7 | Continuous context | Change |
|---|---:|---:|---:|
| All 65,536 targets | 3.41774 | 3.33678 | −0.08096 |
| Positions after first 4,096 | 3.42013 | 3.33645 | −0.08368 |
| Throughput | 35,968 tok/s | 35,695 tok/s | −0.8% |

The improvement is consistent with the earlier independent 64-document intervention (+0.0828 NLL from replaying adjacent local chunks), but this small eight-document subset is not a final arena result or a substitute for a larger paired-document interval.

Evaluation script: [check_continuous.py](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/arena/continuity/check_continuous.py). Raw paired measurements: [nll.npy](file:///work/ah2naqvi/caldera/arena_8k_g27/continuity/nll.npy).

## Scope and next step

This verifies an inference-time local-context repair against the frozen checkpoint. It is not trained with the new state interface, so its measured gain should not be treated as proof that retraining preserves the gain. Next, train an isolated candidate with the continuity state carried in the training stream and run full Val-Dev comparison; retain the original G2.7 as control. CAM remains disabled in effect at its trained parameters; lowering the novelty threshold increased NLL in the prior intervention, so that is not part of this fix.