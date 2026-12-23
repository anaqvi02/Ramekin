# NiceFish — O(1) memory at million-token distance

**Status: the mechanism is verified end to end without an oracle, and its capacity law is measured. Not yet ported into `g30`.**

---

## 1. The result

A store with a **fixed 65,792-byte state** (K 64×128, V 64×128, used 64 flags — no `L` term) recalls planted associations at **100.00 %** after **1,048,576 intervening tokens**, on **4 independent seeds**, every individual key at 100 %.

| setting | value |
|---|---|
| facts held | 4 of 64 slots |
| tokens of distractor before the query | 1,048,576 (16,384 blocks) |
| recall, 4 seeds × 2 distances | **8 / 8 cells at 100.00 %** |
| worst cell over the whole grid | **100.00 %** |
| occupancy after facts / after 16,384 noise blocks | **4 / 4** |
| negative control (zeroed read), all 4 seeds | **0.00 %** |

Occupancy never moves from 4: **not one of 16,384 noise blocks was admitted**. Distance costs
nothing here because nothing is ever overwritten — which is the whole point of gating the write
instead of evicting from it.

Arithmetic: 1,048,576 tokens of attention KV at `d=128`, one layer, is ~537 MB. This is 64 KiB —
**8,000× less, and flat in `L`**.

### 1.1 The write signal is label-free

No oracle. The salience head is trained on a predicate over **token identity and frequency only**
— no query positions, no targets:

> a token is worth writing iff it occurs at most 3 times **and** its first-to-last span is ≥ 16

which on this task resolves to "this token comes from the rare alphabet". Precision 100 %,
recall 100 % against the writable keys it never sees.

### 1.2 The capacity law is `min(1, M/N)` — measured, not assumed

| N facts | slots used | recall | `M/N` | delta |
|---|---|---|---|---|
| 4 | 4 | 100.00 % | 100 % | — |
| 16 | 16 | 100.00 % | 100 % | — |
| 32 | 32 | 100.00 % | 100 % | — |
| 64 | 64 | 100.00 % | 100 % | — |
| 96 | 64 | 66.67 % | 66.7 % | 0.0 |
| 128 | 64 | 49.22 % | 50.0 % | 0.8 |
| 256 | 64 | 24.61 % | 25.0 % | 0.4 |

Control 0.00 % at N=16 and N=128. So above `M` the store degrades as an **unbiased FIFO sample**
— no collapse, no corruption of the survivors by partial keys. That is what a usable memory has
to do: lose the oldest thing, not everything.

---

## 2. What makes it work

**Admission, not eviction.** A block writes only if its peak salience clears zero. Forced writes
at 65,536 tokens drop recall to 2.7 %, identical to a zeroed read. The store's value is in
*declining to write* — the inverse of a KV cache, where every token is written and a policy
decides what survives.

**The objective must target the argmax, not each position.** The write is `argmax(salience)` over
a 64-token block, so a value token scoring 0.1 above its key silently stores `(value, noise)` and
burns a slot. Binary cross-entropy is indifferent to that — it only asks each position to be
right on its own. With BCE alone the head reached 97.7 % per-token accuracy and **still lost one
fact in two of four seeds** (75 % recall, occupancy 4, one key at 0 %). Adding a per-block margin
— the labelled position must beat *every* unlabelled position by 2 — took the same grid to 8/8 at
100 %. Occupancy 4 with a dead entry is the signature of a wrong **argmax**, not a lost slot.

---

## 3. What went wrong before this, and why it took so long

Everything below produced a confident wrong number at some point. Kept because the pattern
matters more than the individual bugs.

1. **The label was not a function of token identity.** The score head sees `emb(token)` only —
   no position, no context — but the label marked the *needle* occurrence of a key as 1 and the
   *query* occurrence of **the same token** as 0. An exact 50/50 split no function of identity can
   resolve, so the BCE optimum sat at `score = 0`, which **is** the admission threshold. Occurrence
   became a numerical coin flip: occupancy 0 at eval (0.00 % recall), some writes during training
   (43 % then degrading). The arithmetic confirms it: 8 ambiguous positions per 512 × ln 2 =
   **0.0108**, against an observed final `aux` of **0.0115**. Fixed by labelling the token, not the
   position; the grid went 0.00 % → 100.00 %.
   *Lesson: read a loss's floor before reading its trend.*
2. **The check that "verified" that label had the same blind spot.** It divided by pre-query key
   tokens, so it never looked at the query occurrences — the exact positions that made the label
   ill-posed. A metric that agrees with your hypothesis because it shares its assumption is not
   evidence.
3. **Eviction was wrong.** `used.gt(0).to(long).argmax(1)` returns the *first* set flag, so a full
   store evicted slot 0 forever and 63 of 64 entries were immortal. Replaced with a monotone write
   counter; that is why §1.2 could be measured at all.
4. **76 % at 262k was my harness** — it fed the query block during the plant pass. **The distance
   sweep was void** — noise and facts shared one generator, so each distance planted different
   facts. **The negative control could not fail** — it cleared the zero flag before querying and
   reported 86 %. **`refcam`'s 2-layer state was 128.5 KiB, not 64.2** — the counter used layer 0.
5. Earlier failures that were real design evidence, not bugs: `topw=4/8/16` (more writes = worse),
   `salz` (per-block salience standardisation multiplied the selector gradient 104.8×, forward
   unchanged to 9.5e-07, **and still did not learn**). So the deadlock was never gradient scale:
   a loss at 4 query positions cannot supervise a decision over 64 positions per block. That is
   why the gate needs its own auxiliary objective — §1.1 and §2.

---

## 4. What this does and does not establish

**Established:** a 64 KiB admitted store holds associations at 100 % across 1 M tokens without an
oracle, with a control that fails when the read is destroyed, a measured capacity law, and a
per-block objective that makes the write decision reliable.

**Not established:**

- **Nothing about language.** Every number here is a synthetic association task. No text result
  of any kind exists, and no NLL claim is made.
- **Nothing about `g30`.** No file in `models/` has been edited. The port is designed (§5) but not
  run.
- **No claim that rarity is identifiable without a global prior.** There is a short proof that it
  is not: at a token's *first* occurrence, `x_{≤t}` contains no evidence about whether it will
  recur, so any causal gate needs a prior on identity — a learned frequency. Real text supplies
  that prior (Zipf), and a language model already computes the quantity for free on every step:
  `−log p(x_t | x_{<t})`, the per-token loss. On this task the alphabets make the prior trivially
  available; on text the same slot is filled by surprise. **That is the reason the `g30` gate
  should be driven by per-token loss, not a frequency table.**
- **The distractors are uniform.** Real text is Zipfian, where a rare token recurring *is* the
  memorable event. Uniform noise is the hardest case for a frequency cue, so this is a floor, not
  a ceiling.

---

## 5. The port to `g30`, precisely

The deployed writer (`scripts/overnight/variants.py`) takes **top-4 writes per 16-token block** into
256 slots, with `gate = sigmoid(...)` used **only for ranking** — there is no threshold, so nothing
can ever be declined. Horizon = 256 / (4/16) = **exactly 1024 tokens**. At L=2048 the needles in the
failing eval were already 1.9× beyond it, and at L=8192, 7.9×.

> [!WARNING]
> Horizon does **not** by itself explain `both = 0/32`. `metrics.py` also reports
> `neutral_L1024`, and the deployed model scores **0/32 at L=1024 too** — a length that sits
> *inside* the 1024-token horizon. So the horizon arithmetic explains the 2048/8192 failures
> but leaves the 1024 failure unexplained. The remaining candidates are the `(k_t, v_t)`
> pairing (46.48 % vs 99.41 % in the toy) and the fact that `salience_proj` has no objective
> at all, so the top-4 write positions are effectively arbitrary. Pairing is therefore the
> first change to make, not the last.

Three changes, all behind a new recipe flag so existing recipes are untouched:

| # | change | reason |
|---|---|---|
| 1 | `(k_t, v_t)` → `(k_t, v_{t+1})` | measured: 46.48 % vs 99.41 %; the only change that can affect L=1024 |
| 2 | top-4 per block → top-1 per block, gated by `gate > θ` | top-4 is 4 writes/block = horizon 1024; the gate is a ranker with no off-switch |
| 3 | supervise `cam.salience_proj` with BCE + per-block margin | it currently receives gradient only through the write weight and has no objective at all |

Reader untouched: restricting the read to top-4 of 256 slots scored **100.00 %** vs 99.41 % dense,
so the top-4 reader is **not** a deficiency — that earlier claim is retracted.

Horizon after the change: `M / admission_rate`. With one gated write per 16-token block the
horizon is ≥ 4096 tokens and grows without bound on a boring stream, because the gate declines.
**The horizon becomes a property of the data, not a constant.**

---

## 6. Reproduce

```
cd scripts/diag_dec20/admission
bash run8.sh          # selftest, train, capacity law, 4-seed distance grid
```
Checkpoints `net5_spread_v1024_mg.pt` / `net5_spread_v64_mg.pt`, sha256 printed by the script.
