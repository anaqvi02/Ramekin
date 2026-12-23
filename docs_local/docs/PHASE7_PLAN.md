# Phase 7 — Instrument Repair, Then the N=16 Science

> **For agentic workers:** REQUIRED SUB-SKILL: use `superpowers:executing-plans` (recommended — see *Execution Handoff*) or `superpowers:subagent-driven-development`. Steps use `- [ ]` checkboxes.

**Goal:** Replace the broken ruler (chunk-size / eval-path ambiguity) with one that has been *observed to fail*, then use it to answer the one question the campaign has never answered causally: **is the CAM read itself the ceiling at N=16?**

**Architecture:** Two phases. Phase A touches no science — it repairs four instruments and proves each repair by watching its guard reject a known-bad input. Phase B spends GPU only on cells whose ruler Phase A certified. No task in Phase B may run before its Phase A dependency has printed its `_OK` line **and** its guard test has exited non-zero.

**Tech Stack:** PyTorch 2.8.0+cu128 (Python 3.12.3), Triton kernels (`_TritonCAMReadG30`, `variant_writer`), Slurm (`gpu-gen`), `okgate` guard library, `/opt/uw/slurm/current/bin/{sbatch,squeue}`.

**Spec:** `docs/cam_roadmap.md` §4.33, §4.35, §4.39, §4.41, §4.44, §4.45, §4.46 (the pre-registrations and verdicts this plan executes against), plus `HANDOFF.md` §2–§4.

## Global Constraints

- `okgate.py` md5 `d52b9a61b89bc6be2a47a2dbdb9a3e64` — **never edit**. All gate fixes are caller-side.
- `camreg_last.pt` md5 `4b20f58983a96265a51716f7b3b2077e` — read-only input; never overwrite.
- Never open, read, or evaluate `data_8k/test.bin`. `sealed_split_access = False`.
- Never modify `models/*.py`, `checkpoints/g30.pt`, `train.py` without explicit user approval.
- Never change the numerics of `camrec.py` / `multirec.py` eval paths without stating the old value in the same commit.
- Every `sbatch` pins `--gres=gpu:l40s:1` (bare `--gres=gpu:1` lands on a torch-less gtx1080ti node — job 7817).
- Every wrapper carries the fatal ENV GUARD: `python3.12`, `import torch`, `torch.cuda.is_bf16_supported()`.
- Every new probe sets `TORCHDYNAMO_DISABLE=1` **and** `torch.compiler.set_stance("force_eager")`, then times the first forward to prove the compile tax was avoided.
- Every caller asserts `gate.n_err == 0` (`okgate` R2 tolerates exactly 50% cell loss).
- **No `*_OK` token may be printed before its guard has been observed to exit non-zero on a broken input.**
- `n >= 64` per reported cell, or the cell is labelled `n_low` in the log and in the ledger.
- One declared chunk size per run, named in the log header.
- No `==` on float32 buffers; `math.isclose` / `abs(a-b) < 1e-6`.
- 1-retry cap per job: diagnose the class, fix once, retry at most once.
- All new scripts under `scripts/cam_phase6/`, all outputs under `/tmp/cam_phase7/`, logs linked into `scripts/overnight/`.
- Pre-register predictions **and falsifiers** in the script docstring before `sbatch`.

## Review Focus

Failure modes this plan's *tests* cannot catch, most likely first. Each is assigned a step below.

1. **A guard that passes because its control never exercised the phenomenon** — 7823's exact failure. C0 returned `0.000e+00` and could not tell "deterministic" from "unchanged shape". Pinned by Task 2 step 6.
2. **A gate that passes with half its cells missing** — `okgate` R2's `frac > 0.5` boundary let 9/24 errors through in 7814. Pinned by Task 1 step 4.
3. **A summary statistic whose definition was never emitted** — D2's 5/6/0 repairs, arithmetically impossible at n=32. Pinned by Task 6 step 3.
4. **Attribution by elimination mistaken for attribution** — "cortex contributes nothing, therefore the CAM does" is exactly the inference §4.35 exists to reject. Pinned by Task 5 step 2.
5. **A one-row difference at n=32 read as an effect** — the ±0.06 floor. Pinned by Task 4 step 5.

---

## Execution Handoff

Recommendation: **inline (`executing-plans`)**. The tasks share instruments — Task 3 cannot start before Task 2's guard test exits non-zero, and Tasks 5–7 all consume Task 2's declared chunk size. A fresh implementer per task would re-derive that coupling from scratch each time. One fresh reviewer on the whole phase at the end is the right spend.

---

### Task 1: Close the `n_err` hole in the two remaining callers

**Files:**
- Modify: `scripts/cam_phase6/theta_probe.py` (add caller-side assertion + `table.get(key)` with `ERR` print)
- Modify: `scripts/cam_phase6/rank_probe.py` (pass `results=` to `okgate.verify`, add `n_err` assertion)
- Test: `scripts/cam_phase6/selftest_gates.py` (new)

**Interfaces:**
- Consumes: `okgate.verify(cases, results=..., ...)` → returns object with `.n_ok`, `.n_err` (existing, unmodified).
- Produces: `assert_gate_clean(gate, tag) -> None` raising `SystemExit(3)` when `gate.n_err != 0`; imported by every later task's script.

- [ ] **Step 1: Write the failing test**

```python
# scripts/cam_phase6/selftest_gates.py
from assert_gate_clean import assert_gate_clean

class FakeGate:
    def __init__(self, n_ok, n_err): self.n_ok, self.n_err = n_ok, n_err

def test_rejects_partial_failure():
    # 3 errors in a 6-case cell: okgate R2's boundary (frac > 0.5) PASSES this.
    try:
        assert_gate_clean(FakeGate(n_ok=3, n_err=3), 't')
    except SystemExit as e:
        assert e.code == 3
        return
    raise AssertionError('assert_gate_clean accepted n_err=3 — the 7814 hole is open')

def test_accepts_clean():
    assert_gate_clean(FakeGate(n_ok=6, n_err=0), 't')
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /work/ah2naqvi/caldera/arena_8k_g27 && ../env/py312-cu128/bin/python -m pytest scripts/cam_phase6/selftest_gates.py -v` (CPU only, no GPU)
Expected: FAIL — `ModuleNotFoundError: assert_gate_clean`

- [ ] **Step 3: Implement `scripts/cam_phase6/assert_gate_clean.py`**

```python
import sys
def assert_gate_clean(gate, tag, expected_n=None):
    if gate.n_err != 0:
        print(f'GATE_DIRTY [{tag}] n_ok={gate.n_ok} n_err={gate.n_err} — refusing', flush=True)
        sys.exit(3)
    if expected_n is not None and gate.n_ok != expected_n:
        print(f'GATE_COVERAGE [{tag}] n_ok={gate.n_ok} != {expected_n} — refusing', flush=True)
        sys.exit(3)
    print(f'GATE_CLEAN [{tag}] n_ok={gate.n_ok}', flush=True)
```

Then in `theta_probe.py` and `rank_probe.py`, call it immediately after the existing `okgate.verify(...)`, and replace the summary-table index with `row = table.get(key)` followed by an `ERR` print and `continue` when `row is None`.

- [ ] **Step 4: Run test to verify it passes**

Run: `../env/py312-cu128/bin/python -m pytest scripts/cam_phase6/selftest_gates.py -v`
Expected: PASS, 2 passed. **Both** tests — the reject case is the one that must fail without the fix.

- [ ] **Step 5: Commit**

```bash
git add scripts/cam_phase6/assert_gate_clean.py scripts/cam_phase6/selftest_gates.py \
        scripts/cam_phase6/theta_probe.py scripts/cam_phase6/rank_probe.py
git commit -m "fix(gates): callers assert n_err==0; theta_probe summary tolerates missing keys"
```

---

### Task 2: `chunkparity` v2 — a C0 that detects a *flip*, not a zero delta

**Files:**
- Modify: `scripts/cam_phase6/chunkparity.py`
- Modify: `scripts/cam_phase6/chunkparity.sh`
- Test: the `--crash-detector` path inside the script

**Interfaces:**
- Consumes: `camrec.load`, `camrec.RecCam.compute_tail`, `model.logits(x, state)`; `okgate`.
- Produces: lines `CHUNKPARITY_GATE_C0_OK`, `CHUNKPARITY_GATE_C0_BITE_OK`, `GUARD_TEST_OK`, `CHUNKPARITY_PREFLIGHT_OK`, and a per-row JSON with `pick256, pick512, tail512, gold_logit, top_logit, margin, occ, logits[27]` per path.

**Pre-registration (write before `sbatch`):** on the chosen rows, `pick256 == pick512 == tail512` for ≥ 90% of rows; the flipping rows are identified by `pick` disagreement between `tail512` and `pick256`. **Falsifier:** if no row in the targeted cell disagrees, the cell is not the cell 7816 measured and the run reports `NO_FLIP_CELL` and stops — it must not report "no difference".

- [ ] **Step 1: Re-target the cells**

Replace the 16 rows at `(N=16, d=8192)` / `(N=16, d=24576)` with `(N=16, d=24576)` and `(N=8, d=24576)`, `n=32` each (`--count 32`), because those are the two cells where 7816's G2 parity gate actually fired (`delta 0.062 → 2 rows of 32`, opposite directions).

- [ ] **Step 2: Change C0's assertion to a two-part test**

```python
# C0a determinism: same chunk twice
assert rec['pick_a'] == rec['pick_b'], f"C0 NOT DETERMINISTIC row {i}"
assert abs(rec['max_dlogit_same']) < 1e-6
# C0b bite: a different chunk must actually change something on a KNOWN-flipping row
if rec['is_flip_row']:                       # from tail512 vs pick256 disagreement
    assert (rec['pick384'] != rec['pick256']) or (rec['max_dlogit_384'] > 1e-4), \
        f"C0 CONTROL VACUOUS row {i}: chunking changed nothing"
```

Print `CHUNKPARITY_GATE_C0_OK` only after C0a and C0b both pass on every flip row.

- [ ] **Step 3: Update `--crash-detector`**

The detector must force `is_flip_row = False` on every row, and the wrapper must then observe `exit 3` with `C0 CONTROL VACUOUS`.

- [ ] **Step 4: Run the guard test FIRST, alone**

Run: `sbatch scripts/cam_phase6/chunkparity.sh --crash-detector`
Expected: `GUARD_TEST_FAIL C0 ... rc=3` printed, wrapper exits non-zero, **no measurement line**. If it prints `GUARD_TEST_OK`, the detector is not functioning — stop.

- [ ] **Step 5: Run the real measurement**

Run: `sbatch --gres=gpu:l40s:1 ... scripts/cam_phase6/chunkparity.sh`
Expected: `CHUNKPARITY_PREFLIGHT_OK`, `CHUNKPARITY_GATE_C0_OK`, `CHUNKPARITY_GATE_C0_BITE_OK`, `GUARD_TEST_OK`, `CHUNKPARITY_OK`, then `verdict=H1_KNIFE_EDGE` or `verdict=H2_STRUCTURAL`. Log `NODELIST` (no `sacct` on this cluster).

- [ ] **Step 6: Commit + pre-register the reading**

```bash
git add scripts/cam_phase6/chunkparity.py scripts/cam_phase6/chunkparity.sh
git commit -m "feat(chunkparity): C0 detects a flip; target cells 7816 saw disagree"
```

---

### Task 3: Adjudicate H1 vs H2 and record the ruling

**Files:**
- Modify: `docs/cam_roadmap.md` (append §4.47)

**Interfaces:**
- Consumes: Task 2's per-row JSON.
- Produces: a `Ruling:` line in §4.47 that Task 4 reads to choose its configuration.

- [ ] **Step 1: Check dispatch before believing H2** (see `docs/LIBRARY_NOTES.md` §4)

Run the Task 2 probe once with `TORCH_LOGS="recompiles,graph_breaks"` on 2 rows. Expected: a log line naming every recompiled frame. If the two chunk sizes select **different compiled graphs**, the "structural" difference is dispatch, not arithmetic, and H2 must be restated before any ledger re-basing.

- [ ] **Step 2: Rule**

- If `max|dlogit|` is 1e-2..1e-1 on flipped rows, `occ` identical, margins small → **H1**. Ruling: *the ledger's `hit` values stand; the floor is ±0.06 at n=32.*
- If `max|dlogit|` is O(1), or `occ` differs across paths on the same row → **H2**. Ruling: *stop science; fix the carry path; re-base the ledger at the trained chunk.*
- If the run prints `NO_FLIP_CELL` → **no ruling**; the cell selection was wrong, fix and re-run once.

- [ ] **Step 3: Append and commit**

```bash
git add docs/cam_roadmap.md && git commit -m "ledger §4.47: chunk-size adjudication"
```

---

### Task 4: Re-base the headline at `n=64`, one declared chunk

**Files:**
- Create: `scripts/cam_phase6/rebase64.sh` (wrapper + ENV GUARD)
- Modify: `scripts/cam_phase6/ablate_pool.py` (`--count` → 64, `--chunk` explicit, print `chunk=` in header)

**Interfaces:**
- Consumes: Task 3's ruling; `ablate_pool.build_rows`, `okgate`.
- Produces: `ABLATE64={...}` JSON with `n=64` per cell, arms `normal/zero/shufv`, at `(N=4,8,16) × (d=8192, 24576)`.

- [ ] **Step 1: Declare the chunk**

Header line must read `CHUNK=256` (the reference scorer's value, so results remain comparable to the whole ledger) **or** `CHUNK=512` (the trained value). Whichever is chosen, it is printed on line 1 and is the only chunk used in the run. If Task 3 ruled H2, the chunk must be 512 and every prior `hit` is re-labelled, not silently kept.

- [ ] **Step 2: Run**

Run: `sbatch --gres=gpu:l40s:1 --cpus-per-task=8 --time=04:00:00 scripts/cam_phase6/rebase64.sh`
Expected: `OKGATE PASS ... n_err=0`, `GATE_CLEAN`, 6 cells at `n=64`, `occ=256/256` in every arm.

- [ ] **Step 3: Verify the floor collapsed**

Compare each cell's `hit` against the n=32 value. Expected: differences ≤ 0.05 where the effect is real, and the 0.688-vs-0.750 spread at N=16 d=8192 **resolving to a single value** (they were different rows, not different models). If a difference exceeds 0.08, the n=32 numbers were noise and must be footnoted in the ledger.

- [ ] **Step 4: Commit**

```bash
git add scripts/cam_phase6/rebase64.sh scripts/cam_phase6/ablate_pool.py
git commit -m "feat(ablate): n=64 single-chunk re-base; floor collapses"
```

---

### Task 5: P2 — the causal per-row read test

**Files:**
- Create: `scripts/cam_phase6/p2read.py`
- Create: `scripts/cam_phase6/p2read.sh`
- Test: `--crash-detector` path

**Interfaces:**
- Consumes: `recall`-generated rows (same generator as `ablate_pool`); the read hook (`self.reader_hook`) already used by `_TritonCAMReadG30`; `out_projs[j](y)` at `variants.py:147`.
- Produces: per-row `{row, gold, pick_normal, pick_ablated, read_points_away, was_wrong}` and the 2×2 count `{away&wrong, away&right, toward&wrong, toward&right}`.

**Rationale (why this and not another cosine):** 7812's per-channel rank and 7816's raw-`y` cosine both failed (§4.42.5, §4.45.2). This task measures the *effect* of removing the read on selected rows, which needs no representational theory.

- [ ] **Step 1: Define "points away" causally, not geometrically**

A row is `read_points_away` if **ablating the read changes the model's pick away from gold** — i.e. `pick_ablated == gold != pick_normal` is `read_helps`; `pick_normal != gold` while the read's argmax key (computed as `argmax` over the pooled read's own key scores, in the basis `out_projs[j]` consumes) is not gold is `read_away`.

- [ ] **Step 2: Guard test**

Run: `sbatch scripts/cam_phase6/p2read.sh --crash-detector`, which forces `read_away = False` on all rows. Expected: `exit 3` with `P2_GUARD_VACUOUS`. If it passes, the split is not being computed.

- [ ] **Step 3: Measure**

Run: `sbatch --gres=gpu:l40s:1 scripts/cam_phase6/p2read.sh --count 64`
Expected: `P2_PREFLIGHT_OK` (gold present on every row), then the 2×2. Decision rule, pre-registered: **if `away&wrong / (away&wrong + away&right) >= 0.80`**, the read is the ceiling at N=16 → the lever is key separation. **If `away&wrong` is near zero while `wrong` is 10/32**, the read is delivering gold and being overridden downstream → the lever is the head, not the memory.

- [ ] **Step 4: Commit**

```bash
git add scripts/cam_phase6/p2read.py scripts/cam_phase6/p2read.sh
git commit -m "feat(p2read): causal per-row test of whether the read is the N=16 ceiling"
```

---

### Task 6: D2 rewritten — emit `repairs` per row

**Files:**
- Modify: `scripts/cam_phase6/ablate_pool.py` (emit `repairs` per row into the ablation JSON)
- Modify: `scripts/cam_phase6/ablate_dist.sh`

**Interfaces:**
- Consumes: Task 4's `n=64` runner.
- Produces: `repairs = [(row_id, from_label, to_label)]` where `from_label ∈ {wrong, absent}`, `to_label = hit`, emitted **per row**, summed only afterwards.

- [ ] **Step 1: Emit the field**

For each row, record `pick` per arm. `wrong→right` = `pick_zero != gold and pick_normal == gold and pick_zero != ABSENT`. Print one line per repair.

- [ ] **Step 2: Add an arithmetic assertion (this is the D2 bug, caught in code)**

```python
assert n_repairs_wrong <= count_absent_free_rows(normal, zero), \
    f"D2 impossible: {n_repairs_wrong} wrong->right repairs but only {n} wrong rows exist in zero"
```

This assertion, had it existed, would have rejected §4.41.4's 5/6/0 at n=32 (only 1 row could be wrong in `zero`).

- [ ] **Step 3: Run at n=64** and print `repairs_wrong` and `repairs_absent` as **two separate** ordinals. Never a single "repairs" number.

- [ ] **Step 4: Commit**

```bash
git add scripts/cam_phase6/ablate_pool.py scripts/cam_phase6/ablate_dist.sh
git commit -m "feat(ablate): per-row repairs emitted; D2 arithmetic assertion"
```

---

### Task 7: Attribute the static 10 wrong rows at N=16

**Files:**
- Create: `scripts/cam_phase6/wrongrows.py`
- Create: `scripts/cam_phase6/wrongrows.sh`

**Interfaces:**
- Consumes: Task 4's per-row dump (same seeds ⇒ same rows).
- Produces: for each of the 10 wrong rows: `gold_rank_in_read`, `read_argmax_is_gold`, `logit_margin`, `key_cosine_to_gold` — plus the row identities, so the "same 10 rows" question is answered by measurement instead of inference (§4.41.5 limit 2).

- [ ] **Step 1: Dump row identity, not rates.** Expected: a table of exactly the rows that are wrong in `normal` *and* `zero`, with a per-row verdict `READ_DISCRIMINATION` / `DOWNSTREAM_OVERRIDE` / `UNRESOLVED`.
- [ ] **Step 2: Pre-register:** if ≥ 8 of 10 are `READ_DISCRIMINATION`, Task 5's rule is corroborated and the next lever is key separation. If ≥ 4 are `DOWNSTREAM_OVERRIDE`, H1 of the hypothesis in `HANDOFF.md` §11 dies.
- [ ] **Step 3: Commit.**

---

### Task 8: Close the ledger

**Files:**
- Modify: `docs/cam_roadmap.md` (append §4.47–§4.49 + Phase-7 sections)
- Modify: `docs/cam_report_6.md` (strike-through corrections at §7 pointing to §4.41/§4.33)

**Interfaces:**
- Consumes: every prior task's log lines.
- Produces: a ledger that ends after the last executed job, with no dangling promises.

- [ ] **Step 1: Append §4.47** — 7815 write-up (D1 pass verbatim, D2 failure) and 7823's vacuous-control finding.
- [ ] **Step 2: Append §4.48** — 7817 root cause (bare `--gres=gpu:1` → `gpu-pt1-03` → Python 3.10, no torch) + the `gpu-gen` node map.
- [ ] **Step 3: Append §4.49** — 7823 result, including the explicit statement that `NO_FLIP_ON_THIS_SAMPLE` is **not** evidence.
- [ ] **Step 4: Correct Report 6 in place** — its §7 item 3 ("write `cortex_ablate.py`") is superseded by §4.33, and its A2 premise by §4.41. Strikethrough, don't delete: the record of having been wrong is part of the record.
- [ ] **Step 5: Commit** with a message naming all four appendices.

---

## Self-review

**Spec coverage.** Every open item in `HANDOFF.md` §10 maps to a task: item 1→T2, 2→T3, 3→T5, 4→T6, 5→T7, 6→T4, 7→T1, 8→T8. Nothing in §10 is unowned.

**Step scan.** Each step names one command or one function with a signature, and one `Expected:` line. The two steps that could hide a decision (Task 4 step 1, Task 5 step 1) state the decision rule explicitly.

**Type consistency.** `assert_gate_clean(gate, tag, expected_n=None)` is defined in T1 and consumed in T2/T4/T5. `repairs = [(row_id, from_label, to_label)]` is defined in T6 and is *not* reused in T5, which uses `was_wrong` booleans — deliberately, because T5's 2×2 is a causal split, not a repair census.

**Proportion.** The plan is shorter than the spec it implements (`cam_roadmap.md` is 5,949 lines); code bodies appear only for the two assertions that are the whole point of their tasks.

**Review Focus.** All five lines are pinned: 1→T2 s6, 2→T1 s4, 3→T6 s2, 4→T5 s2, 5→T4 s3.
