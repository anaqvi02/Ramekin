# Library notes — external documentation facts that decide instrument questions

Retrieved via **Context7** (`/websites/pytorch`) on 2026-12-22. Cited because two open
questions in this campaign are decided by documented library behaviour, not by opinion.
Sources are PyTorch 2.14 docs (`docs.pytorch.org/docs/2.14/...`).

---

## 1. SDPA backends do not agree bitwise — so bit-identity is the wrong C0 criterion

> **"Bitwise matching numerics across different SDPA backends are not guaranteed, even for
> the same inputs and dtype. Each backend performs floating-point accumulation in a
> different order, and because floating-point addition is not associative, the results will
> differ between backends."**
> — `notes/randomness.html`, *CUDA Scaled Dot Product Attention*

**Why this matters here.** Job 7823's C0 guard demanded `max|dlogit| <= 1e-6` between a
256-chunk and a 384-chunk forward, and its *positive control* compared 256 vs 384 and got
`0.000e+00`. It read that as "deterministic" and then declared itself vacuous. But
non-associativity means the honest expectation is a **small non-zero** delta, and a
**bit-identical** cross-chunk result is the signature of a computation that **did not
change shape** — i.e. the chunk boundary never fell inside the attended span on that row.
So `0.0` was evidence *for* the "never exercised" reading, not against it.

**Consequence for the plan:** C0 must assert a **pair** of facts:

- same chunk twice → `pick` identical (determinism), and
- different chunk on a *known-flipping* row → either `pick` differs, or `max|dlogit| > 1e-4`
  (bite). If neither, the row cannot adjudicate and must be replaced.

Do not loosen the threshold; **change what is being tested**.

Determinism characteristics (same page), useful when choosing a probe configuration:

| Backend | Forward | Backward |
|---|---|---|
| `SDPBackend.MATH` | Deterministic | Deterministic |
| `SDPBackend.FLASH_ATTENTION` | Deterministic | Non-deterministic (atomic ops) unless `torch.use_deterministic_algorithms(True, warn_only=False)` |
| `SDPBackend.EFFICIENT_ATTENTION` | Deterministic | Non-deterministic when `num_splits_key > 1`; forced to 1 by the same flag |
| `SDPBackend.CUDNN_ATTENTION` | Deterministic | Non-deterministic; **disabled** when the flag is set |

Pin the backend explicitly when a probe must be reproducible:

```python
from torch.nn.attention import sdpa_kernel, SDPBackend
with sdpa_kernel(SDPBackend.MATH):
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
```

Note also: the MATH backend upcasts fp16/bf16 inputs to **fp32** by default and downcasts
the result, "to mitigate numerical errors due to low-precision intermediate buffers". So the
CAM read path may not be doing bf16 accumulation at all even under `autocast(bfloat16)` —
worth confirming before attributing a 1e-2 delta to chunking alone. The override is
`torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)`; do not enable it casually, it
changes every number in the ledger.

## 2. `torch.cuda.is_bf16_supported()`

> "Return a bool indicating if the current CUDA/ROCm device supports dtype bfloat16."

Correct for the ENV GUARD. It is a *device* check, not a *build* check — pair it with a real
bf16 matmul in the guard, since the failure being guarded against (job 7817) was a node whose
venv resolved to Python 3.10 with no `torch` at all.

Also available: `torch.accelerator.get_device_capability(device)` returns
`{"supported_dtypes": set(...)}`, a stronger statement than a single bool.

## 3. Disabling compilation — the documented ways, and one caveat

The campaign's contract says *"probes set `TORCHDYNAMO_DISABLE=1`"*. Context7 surfaced the
**documented APIs** but **not** `TORCHDYNAMO_DISABLE` as a documented environment variable.
Treat the env var as de-facto, and use a documented mechanism where the result matters:

| Mechanism | Scope | Notes |
|---|---|---|
| `@torch.compiler.disable` | decorated function + everything it calls | `recursive=False` disables only the decorated frame |
| `torch.compiler.set_stance("force_eager")` | context manager, whole region | "quickly disable torch.compile without modifying the torch.compile call" |
| `torch.compile(..., disable=True)` | that one compiled callable | "Turn torch.compile() into a no-op for testing" |

**Action:** in new probe wrappers, set the env var **and** wrap the hot entry point in
`torch.compiler.set_stance("force_eager")`. Then assert the compile tax was actually avoided
by timing the first forward — a guard, not a hope (instrument rule 5).

## 4. `TORCH_LOGS` — for when a probe disagrees with itself

Useful when the chunk-size question is finally adjudicated, because it exposes *why* two
paths differ:

```
TORCH_LOGS="graph_breaks,recompiles,guards" python probe.py
```

- `graph_breaks` — where Dynamo gave up and why
- `recompiles` — which function recompiled and which guard failed
- `guards`, `dynamic` — shape/guard churn, relevant because 256 vs 512 chunking changes
  tensor shapes and can silently select a different compiled graph

Programmatic equivalent: `torch._logging.set_logs(graph_breaks=True)`.

**This is a live hypothesis for H2.** If recomputation granularity differs because the two
chunk sizes hit different compiled graphs (or different SDPA backends via shape-dependent
dispatch), then the "structural difference" is not in the arithmetic of the carry path at
all — it is in *dispatch*. That would be cheaper to fix than re-basing the ledger, and it
should be checked **before** concluding H2.
