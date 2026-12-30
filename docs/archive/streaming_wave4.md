# Streaming verification · frozen g2.5_b

MFCF 7065 · L40S gpu-pt1-05 · 69 seconds · exit 0 · SHA-256 `1df5bd84ffc763886c837ca087011b039160e21f3826c0efcd95289995c712a2`. No training, no Pool 2.

The [streaming engine](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/streaming_eval.py) processes 16 tokens per step. It retains bounded layer KV windows, cortex recurrent state, one live shared CAM bank including priority, fixed convolution/lexical tails, position and segment metadata. A transient pre-write copy serves both causal readers for the current block. Neither KV nor CAM history scales with total length. The caller must consume logits incrementally; collecting all outputs or materializing full test inputs is not constant-space.

## Acceptance tests

FP32 reference comparison across all 2,048 positions and vocabulary entries on one matched prefix: max absolute difference **0.0000162125**, below 0.0001. At 7,018 the individual and paired counts agree; average margins are close, not identical. This is not bitwise parity or a guarantee on arbitrary inputs.

|FP32 7k|Individual|Both|Reference margin|Stream margin|
|---|---:|---:|---:|---:|
|Neutral|55/64|23/32|3.25517|3.25427|
|Matched|34/64|2/32|1.68138|1.69071|

|B=1 BF16 autocast, repeated block|Peak allocation (bytes)|Tokens/s|
|---:|---:|---:|
|8,192|127,273,984|3,458.5|
|32,768|127,273,984|3,459.7|
|131,072|127,273,984|3,458.8|

121.38 MiB peak PyTorch allocation at every length, with a warmed CUDA graph, not total device residency or CUDA context. One timing per length, not a speed comparison. This measures bounded memory, not correctness at 131k.

## Capacity at fixed 1,024-token length

32 paired scenes; query the initial object, vary the number of distinct objects, preserve its alternative answers and final 128 neutral filler tokens before the question. Additional locations can repeat; additional objects are distinct. Occupancy sampled before processing the final query block.

|Facts|Individual|Both orders|Mean margin|Occupied /256|
|---:|---:|---:|---:|---:|
|2|51/64|19/32|3.250|8.53|
|8|41/64|9/32|1.573|19.28|
|32|36/64|4/32|0.822|48.23|
|64|34/64|2/32|0.563|72.78|

At 64 facts the bank averaged 28.4% occupancy. The task deteriorates well before global saturation; neither slot collisions nor failed admissions are ruled out. More facts also replace neutral filler. This is a first-fact retention probe, not an estimate of how many arbitrary bindings the model can recover.

[Verification script](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/verify_stream.py) · [Prompt generator](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/probes.py) · [Raw margins](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/stream_results.json) · [Job log](file:///Users/alinaqvi/.gemini/antigravity/brain/71de7799-9292-460d-b772-69b8d6fb236c/scratch/nicefish_g2_6/streaming-log.txt)