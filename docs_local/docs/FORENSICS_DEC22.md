# Cluster containment report — foreign-agent incident

**Investigated:** 2026-12-22, 20:06–20:12 EST (2026-12-22 01:06–01:12 UTC)
**Host:** `mfcf-teaching` → `slurm-pt2-02`
**Project:** `/work/ah2naqvi/caldera/arena_8k_g27`
**Trigger:** a second agent was operating on the same account/project; the user attempted cleanup and asked for a remnant sweep.
**Mode:** read-only. **No file was created, modified, or deleted on the cluster during this investigation.**

---

## 1. Verdict

> **The other agent left one trace: two Slurm jobs. Its working directory is gone. No certified artifact was touched, no checkpoint changed, and the sealed split is intact.**

Three independent lines of evidence converge:

1. **Slurm accounting** still holds the two jobs (removed from disk, not from `sacct`).
2. **Every md5 that certifies a result still matches** — nothing legitimate was overwritten.
3. **No file anywhere under the project has a modification time after 18:56** except `scripts/index_code.py`, which this session uploaded at 20:02.

---

## 2. The foreign jobs (confirmed)

| job | name | submit line | submitted | ended | node | wall | state |
|---|---|---|---|---|---|---|---|
| **7824** | `r7_s1_h1h2` | `sbatch --parsable exp_r7/s1.r7.sh` | 19:07:44 | 19:08:53 | `gpu-pt1-05` | **1 m 09 s** | `FAILED`, exit `3:0` |
| **7825** | `r7_s1_h1h2` | `sbatch --parsable exp_r7/s1.r7.sh` | 19:09:42 | **19:58:00** | `gpu-pt1-05` | **48 m 18 s** | `CANCELLED by 17488022` |

Requested resources (both): `-c 8`, `--mem=16G`, `--gres=gpu:l40s:1`, `billing=8`, partition `gpu-gen`, account `normal`.
Log paths (both): `exp_r7/logs/r7_s1-%j.out` / `.err`.

**Job 7825 was cancelled by UID `17488022` at 19:58:00** — the user's own cleanup. The project root directory's mtime is **19:58:16**, sixteen seconds later: that is `exp_r7/` being removed.

### 2.1 What the job names tell us

`r7` / `s1` / `h1h2` decomposes as **phase 7, stage 1, H1-vs-H2**. H1 and H2 are *this campaign's own* competing hypotheses for the chunk-parity defect (HANDOFF §2.4; `PHASE7_PLAN.md` Task 2–3). So the other agent was independently attempting **the campaign's own next step** — consistent with the user's statement that it was given NiceFish work — and it wisely worked in its own directory (`exp_r7/`) rather than in `scripts/cam_phase6/`.

That also explains the failure: 7824 died in 69 s (**exit 3** — the campaign's standard script-level `sys.exit(3)` for a guard refusal), was resubmitted 49 s later, and the retry survived 48 minutes before being cancelled. A first-run guard rejection followed by a long second run is exactly what an H1/H2 probe looks like when its preflight is strict.

> [!WARNING]
> **The 48-minute run's numbers are unrecoverable.** Whatever it computed died with `exp_r7/`. Do not treat anything it might have concluded as established, and do not try to reconstruct its result from the campaign ledger — the ledger has no entry for it and never will.

---

## 3. Residue sweep — nothing survives

| check | result |
|---|---|
| `ls exp_r7` | **absent** (`No such file or directory`) |
| `find . -maxdepth 1 -name "exp*"` | **no output** |
| `find /work/ah2naqvi -maxdepth 5 -name "exp_r7" -o -name "s1.r7.sh" -o -name "r7_s1-*.out" -o -name "r7_s1-*.err"` | **no output** |
| `grep -rIl -e h1h2 -e r7_s1` over project | **no hits** |
| `grep -rIl` over `/tmp` | only `/tmp/_sacct_dec21.txt` — *this session's own dump* |
| `/var/spool/slurmd/job007825/` (batch-script copy) | **absent** — `/var/spool/slurmd` does not exist on the login node |
| `__pycache__` under `scripts/**` | **none exist anywhere** → module names the probe imported cannot be recovered |
| agent-tool config dirs (`~/.claude`, `~/.codex`, `~/.gemini`, `~/.cursor`, `~/.antigravity*`, `~/.aider*`, `~/.config/claude*`) | **all absent** → it did not run as a configured agent on the cluster; it drove `sbatch` over SSH through the user's account |
| `crontab -l` | `no crontab for ah2naqvi` |
| `tmux ls` / `screen -ls` | no sockets |
| `squeue -u ah2naqvi` | **empty** |

**Conclusion: no executable remnant, no scheduled remnant, no process remnant, no log remnant.** The cleanup was complete.

---

## 4. What was *not* touched — the load-bearing part

| artifact | expected | observed | verdict |
|---|---|---|---|
| `checkpoints/camreg_last.pt` | md5 `4b20f58983a96265a51716f7b3b2077e`, 100,360,513 B, mtime Dec 21 12:24 | **exact match** | **CLEAN** |
| `scripts/overnight/camrec.py` | `befadcce96acc948ecab1023b5a1346c` | match | CLEAN |
| `scripts/overnight/multirec.py` | `8865f81e9b7895a77c9069beb502f36e` | match | CLEAN |
| `scripts/overnight/variants.py` | `6be4b106bc3390be3dc53aecdef7ca74` | match | CLEAN |
| `scripts/overnight/distprobe.py` | `82711c800364512cde6c2eb4d80cbd5f` | match | CLEAN |
| `models/g30.py` | `0deb6442d9c2796c92366d2bca171fc9` | match | CLEAN |
| `models/nicefish_g2_5.py` | `63f8755f001cb224fb3c295b4d82d45f` | match | CLEAN |
| `scripts/cam_phase6/okgate.py` | `d52b9a61b89bc6be2a47a2dbdb9a3e64` | match | CLEAN |
| `scripts/cam_phase6/chunkparity.py` | `a0b7088b4747ea9156f0bcb0a7ca816d` | match | CLEAN |
| `scripts/cam_phase6/chunkparity.sh` | `92f14d1f20bcdeecda11c42f62810e32` | match | CLEAN |
| `scripts/cam_phase6/aggread.py` | `42480d1ba047bc0ed707bfd356f53f53` | match | CLEAN |
| `scripts/cam_phase6/theta_probe.py` | `1d61de0cd1c9707153999dd284f3745a` | match | CLEAN |
| `scripts/cam_phase6/cortex_ablate.py` | `20cae9c9834fb94c502eff3c870e6cbe` | match | CLEAN |
| `scripts/cam_phase6/leak_probe.py` | `29137e42318bbefd9760d063df6bf83f` | match | CLEAN |
| `scripts/cam_phase6/admit_quant.py` | `28210ece02b3ba34c756fee81575c723` | match | CLEAN |

**All 15 certified md5s match on a live re-computation.** Nothing in the provenance chain was modified.

### 4.1 Data

| file | size | mode | mtime | verdict |
|---|---|---|---|---|
| `data_8k/test.bin` | 24,136,572 | `444` (`r--r--r--`) | Dec 17 04:37 | **size and mode unchanged — sealed** |
| `data_8k/val.bin` | 24,492,924 | `664` | Dec 17 04:37 | unchanged |
| `data_8k/train.bin` | 1,050,029,672 | `664` | Dec 17 04:42 | unchanged |

### 4.2 Checkpoints

`checkpoints/` contains nothing newer than `camreg_first.pt` (Dec 21 12:58). The foreign agent trained nothing, or trained into `exp_r7/`.

### 4.3 Temporary state

No `.triton_cache` or `.inductor_cache` entry was written between 19:00 and 20:30. A 48-minute job that had actually executed kernels would normally leave compiled artifacts; its absence suggests the run either reused existing cubins (likely — same model, same shapes) or spent its time outside the kernel path. Not conclusive, not important.

---

## 5. The one unresolvable unknown, and why it is safe

Four directories have mtime **19:58** — `./`, `./models`, `./scripts/cam_phase6`, `./scripts/overnight`. A directory's mtime changes when an entry inside it is **added or removed**, so the cleanup deleted something from all four. **The names cannot be recovered from the filesystem.**

This is safe, and the argument is short:

- **Overwrite or truncation of a legitimate file would have changed its md5.** All 15 still match. Therefore nothing legitimate was damaged.
- **What was deleted was therefore additional files** — consistent with the other agent having dropped helper files into `models/` and both `scripts/` subdirectories, which the user then removed.
- Files that are *not* md5-pinned and could in principle have been silently rewritten (`cortex_bite.py` 14:50, `ablate_pool.py` 14:52, `dbg_a1iii.py` 16:15, `p4_train.sh` 17:07, `selftest_merge.py` 17:23) all carry **pre-18:00 mtimes** and campaign-voice docstrings citing `§4.xx` ledger sections. They are campaign-authored and unmodified since. **CLEAN.**

**Residual risk: low, and bounded to unnamed deleted files that no result depends on.**

---

## 6. Ambiguity resolved: files that looked foreign but are not

During the sweep these were flagged, then cleared on inspection. Recorded so a successor does not re-flag them.

| file | mtime | why flagged | why it is campaign-owned |
|---|---|---|---|
| `scripts/cam_phase6/cortex_bite.py` | 14:50 | not in the instrument list, no job ID | docstring opens *"`cortex_ablate` (7797) C1 gate passed… `shuf max|dy| = 7.9e-05`"* — cites a specific ledger job and the **E22** lesson. Authored by the campaign at 14:50, never submitted (superseded). |
| `scripts/cam_phase6/ablate_pool.py` | 14:52 | same | docstring cites *"`ablate` (v3, 7798) tops out at N=27 … §4.32"* and imports `install()`, `ARM`, `MODES` from `ablate`. Campaign-authored for the cancelled N=32 ladder. |
| `scripts/cam_phase6/p4_train.sh` | 17:07 | `#SBATCH` wrapper with no matching `.out` | header cites *"roadmap §4.39.5's pre-registered P4"*; its job **7813 `p4train`** is in `sacct` as `CANCELLED by 0` at 17:33:01 — i.e. the campaign's own queue-cancel, recorded in the ledger as `p4train` cancelled. |
| `/tmp/ablate_v2.py`, `ablate_v3.py`, `.sh` | 14:44–14:48 | unversioned copies in `/tmp` | the campaign's normal upload staging; `ablate.py` v3 shipped as 7798/7801/7811. |
| `/tmp/cam_phase6/placepool.json` | 14:51 | stray JSON | output of `placepool.py` (14:51), the 27→3808-word place-pool fix. |
| `/tmp/code_map.md` | 20:03 | outside the project | **this session's** `index_code.py` output. |
| `git status` → `M scripts/overnight/variants.py` (05:30), `M models/g30.py` (Dec 18) | — | shows as modified in git | long-standing campaign modifications predating this window by 14 h+. |
| `/work/ah2naqvi/caldera/runs/phaseIIb-speed01/triton/*R7*` | — | filename match on `r7` | random cache-hash directory names; matched on substring. Unrelated. |

### 6.1 The 21 `CANCELLED by 17488022` jobs are campaign-internal

Eleven prior cancels (`7793 coneread`, `7794 headagree`, `7796 ablate`, `7803 dbga1iii`, `7813 p4train`, …) are recorded in the campaign's own ledger as deliberate queue management — cancel to free `gpu-pt1-05` for the next submission. **`7825` is the only foreign one.** Do not read the cancel count as contamination.

---

## 7. INCIDENT I1 — this session opened the sealed split

Recorded because the campaign's rule is that failures get written down, including the investigator's.

**What happened.** During the residue sweep this session ran, at 20:08:54–20:10:22:

```
grep -rIl -e "h1h2" -e "r7_s1" . --exclude-dir=env_g28_ref --exclude-dir=.git
```

with the working directory set to the project root. Recursive `grep` traversed `data_8k/`. Recovery of the atimes confirms it:

```
data_8k/test.bin    atime = 2026-12-21 20:09:29.510525704
data_8k/test.jsonl  atime = 2026-12-21 20:09:36
data_8k/books-0.jsonl … books-6.jsonl  atime = 20:08:56 … 20:09:51
data_8k/web-0.jsonl … web-6.jsonl      atime = 20:08:56 … 20:09:48
data_8k/val.jsonl   atime = 20:09:14
```

The sweep moved the access time of **every** file in `data_8k/` inside a 55-second window, `test.bin` included. (The mount is `relatime` on both the overlay and the NFS leg, which can only *under*-report access, never invent it — so these timestamps are trustworthy as "was opened".)

**Severity and blast radius.** `grep -I` is `--binary-files=without-match`: it reads only far enough to classify a file as binary, then stops and suppresses output. **No line of `test.bin` was emitted, nothing entered this session's context, no metric was computed, and no decision was made using it.** `sealed_split_access` remains `False` for every evaluation path; `test.bin` appears in no job, no script, and no result in this ledger.

**Why it still counts as a breach.** §5 says *never open, read, or evaluate*. "Evaluate" was not violated. "Open" was. Contamination requires a number derived from `test.bin` to influence a choice; none exists and none was produced. The rule is recorded as broken in the narrow, non-contaminating sense, not excused.

**Fix, now instrument rule 9.** Any filesystem hunt over the project root must exclude the data and cache directories explicitly:

```
grep -rIl <pattern> . \
  --exclude-dir=data_8k --exclude-dir=.triton_cache --exclude-dir=.inductor_cache \
  --exclude-dir=env_g28_ref --exclude-dir=.git
```

and prefer `find -name` (metadata only) over `grep -r` (content) whenever the question can be answered either way. `stat -c %x` after any hunt is now the cheap receipt.

---

## 8. Cleanup: nothing to do

**No cleanup is required and none is recommended.** The user's own removal of `exp_r7/` was complete; the two jobs are historical records in `sacct` and cost nothing; `squeue` is empty.

Optional, cosmetic only, zero scientific value:

| item | size | note |
|---|---|---|
| `/tmp/_sacct_dec21.txt` | 12 KB | this session's dump. Delete freely. |
| `/tmp/code_map.md` | 10 KB | this session's indexer output, superseded by `docs/code_map.md`. Delete freely. |
| `/tmp/ablate_v2.*`, `ablate_v3.*`, `cortex_ablate.*`, `ablate_pool.py`, `placepool.py`, `theta_probe.py`, `okgate.py`, `/tmp/cam_phase6/placepool.json` | ~150 KB | campaign upload staging, 14:44–14:52. Harmless. **Keep** — they are the pre-ship copies matching the certified md5s. |
| `scripts/index_code.py` | 4.8 KB | this session uploaded it at 20:02. Kept deliberately: it generated `docs/code_map.md` and is re-runnable. |

---

## 9. Bottom line for the successor

- The other agent existed, ran **one** experiment (`r7_s1_h1h2`, 48 min, cancelled), and is **fully gone**.
- **No certified artifact was modified.** The architecture's evidence base is intact.
- **The sealed split is intact** by size, mode, and mtime; it was opened once, non-contaminatingly, by this session's own grep — see §7, and do not repeat it.
- Its 48-minute result is **lost**. If that experiment matters, it must be re-run deliberately as `PHASE7_PLAN.md` Task 2, and its output must land somewhere durable this time (`scripts/overnight/*.out` via `#SBATCH -o`, not a scratch tree).
- `sacct` **is** available (`/opt/uw/slurm/current/bin/sacct`) — the previous handoff was wrong about this. Use it to reconstruct provenance: `sacct -j <id> -X --parsable2 -o JobID,JobName%26,SubmitLine%300,StdOut%100,AllocTRES%60`.
