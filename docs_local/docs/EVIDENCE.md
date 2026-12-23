# Evidence log — what was verified in this session, and how

Written 2026-12-22 01:0xZ. Every number below was produced by a command run **in this
session**, against the live cluster. Nothing here is copied from a prior summary.

## 1. Host and project identity

```
$ ssh -o BatchMode=yes mfcf-teaching 'cd /work/ah2naqvi/caldera/arena_8k_g27 && pwd && ls'
/work/ah2naqvi/caldera/arena_8k_g27
   (top level: train.py, submit.sh, job.sh, models/, scripts/, checkpoints/,
    data_8k/, logs/, release-*.json, and ~40 root-level dbg*/probe scripts)
```

- Python files under the project: **8,153** (includes the venv; the relevant tree is
  `scripts/`, `models/`, and the root-level scratch scripts).
- venv: `../env/py312-cu128/` — the only one present.

## 2. Checkpoint and module md5s (fresh `md5sum`, 2026-12-22)

```
4b20f58983a96265a51716f7b3b2077e  checkpoints/camreg_last.pt      100,360,513 bytes
befadcce96acc948ecab1023b5a1346c  scripts/overnight/camrec.py            1501 lines
8865f81e9b7895a77c9069beb502f36e  scripts/overnight/multirec.py           237 lines
6be4b106bc3390be3dc53aecdef7ca74  scripts/overnight/variants.py           214 lines
82711c800364512cde6c2eb4d80cbd5f  scripts/overnight/distprobe.py          298 lines
0deb6442d9c2796c92366d2bca171fc9  models/g30.py                           229 lines
63f8755f001cb224fb3c295b4d82d45f  models/nicefish_g2_5.py                 663 lines
d52b9a61b89bc6be2a47a2dbdb9a3e64  scripts/cam_phase6/okgate.py            351 lines  (NEVER EDIT)
a0b7088b4747ea9156f0bcb0a7ca816d  scripts/cam_phase6/chunkparity.py       314 lines
92f14d1f20bcdeecda11c42f62810e32  scripts/cam_phase6/chunkparity.sh       3366 bytes (fixed copy)
42480d1ba047bc0ed707bfd356f53f53  scripts/cam_phase6/aggread.py           458 lines
1d61de0cd1c9707153999dd284f3745a  scripts/cam_phase6/theta_probe.py       263 lines
20cae9c9834fb94c502eff3c870e6cbe  scripts/cam_phase6/cortex_ablate.py     315 lines
29137e42318bbefd9760d063df6bf83f  scripts/cam_phase6/leak_probe.py
28210ece02b3ba34c756fee81575c723  scripts/cam_phase6/admit_quant.py
```

**All fifteen match the values the campaign's certified runs cite.** `chunkparity.sh` is the
*fixed* value (`92f14d…`); the pre-fix value `31be695…` is what appears in 7817's log, and
that is expected, not a discrepancy.

## 3. Data split state

```
-r--r--r--+  24,136,572  data_8k/test.bin    <- SEALED. Never open. Never evaluate.
-rw-rw-r--+ 1,050,029,672 data_8k/train.bin
-rw-rw-r--+  24,492,924  data_8k/val.bin
```

`sealed_split_access = False` is present in the forensics scripts
(`scripts/forensics_g210.py:895`, `forensics_g30_bind_runner.py:617`,
`forensics_g210_1c_full_native.py:63`, `forensics_g210_next.py:912`,
`forensics_g210_bounded.py:914`). The seal was honoured in this session: `test.bin` was only
`ls`-ed for size, never read.

## 4. Queue state

```
$ /opt/uw/slurm/current/bin/squeue -u ah2naqvi
JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)
```

Empty header only — **no jobs in flight** at the time of writing.

## 5. Job output inventory (`scripts/overnight/*.out`, most recent 25)

```
18:56  chunkpar-7823.out      2302 B     <- exit 3, C0 vacuous (§2.4 of HANDOFF)
18:51  chunkpar-7817.out       342 B     <- exit 3 in 2 s, wrong GRES / no torch
18:51  ablateD-7815.out       8960 B     <- D1 PASS / D2 unadjudicable
18:21  aggread-7816.out       3085 B     <- exit 3, refuted twice
18:10  thetaprb-7814.out      9896 B     <- theta dead 6/6
17:32  rankprb-7812.out       6214 B     <- exit 3, statistic wrong
17:21  ablate-7811.out        5691 B     <- A3
17:06  rankprb-7810.out       1605 B     <- exit 3
17:00  admitq-7808.out        8627 B
16:56  rankprb-7809.out       1605 B
16:55  dbga1iii-7807.out      1964 B
16:53  admitq-7806.out        1763 B
16:52  dbga1iii-7804.out       430 B
16:52  thetaprb-7802.out      5271 B
16:13  ablate-7801.out        2195 B
16:12  leakprobe-7800.out    11109 B     <- CAM_CARRIES_IT
15:18  ablate-7798.out        1851 B
15:18  admitq-7799.out        1763 B
15:17  cortexabl-7797.out     7689 B     <- cortex contributes ≤1 row, and it's a gain
14:47  ablate-7796.partial.out / ablate-7796.out
14:42  ablate-7795.out        1171 B
14:41  coneread-7793.out      1586 B
14:35  gainprobe-7791.out    35932 B
```

25 job outputs exist for the window; 8 of them carry no usable number by design (the guards
refused). That ratio is the campaign's actual bottleneck and is why the instrument contract
in HANDOFF §4 exists.

## 6. Ledger state

```
$ wc -l docs/cam_roadmap.md      -> 5949
```

Section headers present (top-level `##`), in order, from §4.30:

| section | subject | outcome recorded |
|---|---|---|
| 4.30 | `gainprobe` 7791 second interim | 15/16 cells, controlled dissociation |
| 4.31 | E21/E22 | two `ablate` builds that would each have printed a fabricated A2 |
| 4.32 | N ceiling was an instrument ceiling | 27 → 3808 places, N=64 buildable |
| **4.33** | **`cortex_ablate` 7797** | **cortex read contributes nothing measurable at 8k–32k** |
| 4.34 | E24/E25 | two instruments failed closed |
| **4.35** | **`leak_probe` 7800** | **`CAM_CARRIES_IT` — Report 5's thesis refuted** |
| 4.36 | `theta_probe` T1 interim | θ=0.9 admits 5 slots; grid correction |
| 4.37 | two staged instruments + decision tree | pre-registered before run |
| 4.38 | the instrument tax | `ablate` was never broken, its guard was |
| **4.39** | **`admit_quant` 7808** | **write gate near-perfect; 64–160 write band unreachable** |
| 4.40 | `rank_probe` 7810 | exit 3, hook kept the wrong chunk |
| **4.41** | **`ablate` 7811** | **A3 — the first ablate verdict in campaign history** |
| 4.42 | `rank_probe` 7812 | statistic wrong, three gate holes, no model claim survives |
| 4.43 | pre-registration for 7816 | written into the script header before `sbatch` |
| **4.44** | **`theta_probe` 7814** | **θ is a dead, negative lever, 6/6** |
| **4.45** | **`aggread` 7816** | **refuted twice; found the chunk-size mismatch** |
| 4.46 | pre-registration for 7817 | H1 predicted, H2 as the structured alternative |

**Missing and owed:** §4.47 (7815 + D2 failure), §4.48 (7817 root cause + node audit),
§4.49 (7823 result). The ledger ends at §4.46.

## 7. Corrections this evidence forced on the inherited summary

Documented at length in HANDOFF §9. In short:

| inherited claim | what the evidence shows |
|---|---|
| "A3 died" | **7811 returned A3** — the CAM read IS causally load-bearing. A3.1/A3.2 (the θ follow-ups) died, not A3 |
| "`cortex_ablate.py` must be written" | **it exists (315 lines, md5 `20cae…`) and ran as 7797**, exit 0 |
| "the Branch-A2 ladder is the surviving path" | premise falsified; A2.1/A2.2 dead; θ dead 6/6 |

## 8. How the code map was produced

`scripts/index_code.py` (uploaded to the cluster this session) parses each module with
`ast` and emits `docs/code_map.md`: line count, md5, purpose (first docstring line),
third-party/local imports, a class table (`class | line | bases | methods(line)`), and a
function table (`function | line | args`). 15 modules, 256 lines of output.

**It is not a substitute for a caller graph.** See `docs/graphify_status.md`.

---

## 3. Cluster containment verification — 2026-12-22, 20:06–20:12 EST

Full record: `FORENSICS_DEC22.md`. Summary of what was checked and what it returned. **Read-only investigation; nothing on the cluster was created, modified, or deleted.**

### 3.1 Foreign Slurm jobs (from `sacct`, the only surviving record)

```
7824  r7_s1_h1h2  sbatch --parsable exp_r7/s1.r7.sh   FAILED            19:07:44 → 19:08:53  1m09s  gpu-pt1-05  exit 3:0
7825  r7_s1_h1h2  sbatch --parsable exp_r7/s1.r7.sh   CANCELLED (user)  19:09:42 → 19:58:00 48m18s  gpu-pt1-05  exit 0:0
```

Both requested `-c 8 --mem=16G --gres=gpu:l40s:1`, partition `gpu-gen`, account `normal`. Log paths `exp_r7/logs/r7_s1-%j.{out,err}` — **deleted with `exp_r7/`**.

### 3.2 Residue checks — all negative

| check | result |
|---|---|
| `exp_r7/` present? | **no** |
| `find /work/ah2naqvi -maxdepth 5 -name s1.r7.sh / exp_r7 / r7_s1-*.out / *.err` | **no output** |
| `grep -rIl -e h1h2 -e r7_s1` over project | **no hits** |
| `grep -rIl` over `/tmp` | only this session's own `_sacct_dec21.txt` |
| `__pycache__` anywhere under `scripts/` | **none exist** |
| `/var/spool/slurmd/job007825/` | **absent** (`/var/spool/slurmd` does not exist on the login node) |
| agent config dirs (`~/.claude`, `~/.codex`, `~/.gemini`, `~/.cursor`, `~/.antigravity*`, `~/.aider*`) | **all absent** |
| `crontab -l` | `no crontab for ah2naqvi` |
| `tmux ls` / `screen -ls` | no sockets |
| `squeue -u ah2naqvi` | **empty** |
| files in project modified 19:00–20:30 | **only** `scripts/index_code.py` (20:02, this session) |
| `.triton_cache` / `.inductor_cache` entries 19:00–20:30 | **none** |
| checkpoints newer than Dec 21 12:58 | **none** |
| `*.pt` newer than Dec 21 00:00 | all 12 are campaign checkpoints, 04:20–12:58 |

### 3.3 Certified provenance — all 15 md5s re-verified live, all matching

```
camreg_last.pt            4b20f58983a96265a51716f7b3b2077e   mtime Dec 21 12:24, 100,360,513 B
camrec.py                 befadcce96acc948ecab1023b5a1346c
multirec.py               8865f81e9b7895a77c9069beb502f36e
variants.py               6be4b106bc3390be3dc53aecdef7ca74
distprobe.py              82711c800364512cde6c2eb4d80cbd5f
models/g30.py             0deb6442d9c2796c92366d2bca171fc9
models/nicefish_g2_5.py   63f8755f001cb224fb3c295b4d82d45f
okgate.py                 d52b9a61b89bc6be2a47a2dbdb9a3e64
chunkparity.py            a0b7088b4747ea9156f0bcb0a7ca816d
chunkparity.sh            92f14d1f20bcdeecda11c42f62810e32
aggread.py                42480d1ba047bc0ed707bfd356f53f53
theta_probe.py            1d61de0cd1c9707153999dd284f3745a
cortex_ablate.py          20cae9c9834fb94c502eff3c870e6cbe
leak_probe.py             29137e42318bbefd9760d063df6bf83f
admit_quant.py            28210ece02b3ba34c756fee81575c723
```

### 3.4 Data integrity

```
data_8k/test.bin    24,136,572 B  mode 444  mtime Dec 17 04:37   size+mode unchanged → SEALED
data_8k/val.bin     24,492,924 B  mode 664  mtime Dec 17 04:37
data_8k/train.bin 1,050,029,672 B mode 664  mtime Dec 17 04:42
```

### 3.5 Incident I1 — this session opened the sealed split

`data_8k/test.bin` atime moved to **2026-12-21 20:09:29.510525704**, caused by this session's own `grep -rIl` over the project root at 20:08:54–20:10:22. Every `data_8k/*.jsonl` atime moved in the same 55-second window, confirming the traversal. `grep -I` (`--binary-files=without-match`) stopped at the first NUL byte and emitted nothing: **no content entered the transcript, no metric was computed, no selection was made.** The mount is `relatime` on both legs, which can only under-report access, so the timestamps are trustworthy as "was opened". Recorded rather than excused — new instrument rule 9 (exclude `data_8k` from every search).

### 3.6 Corrections this verification forced

| prior claim | corrected |
|---|---|
| "`sacct` is unavailable" (HANDOFF §6 item 5) | **False.** `/opt/uw/slurm/current/bin/sacct` works and retains submit lines, TRES, log paths, exit codes. It is how the foreign jobs were identified after their script had been deleted. |
| Directory mtime 19:58 on `./`, `models/`, `scripts/cam_phase6/`, `scripts/overnight/` | Means **deletion** (entries removed), not new work. Safe *because* an overwrite would have changed an md5 and none did. The deleted names are unrecoverable and no result depends on them. |
| `cortex_bite.py` (14:50), `ablate_pool.py` (14:52), `p4_train.sh` (17:07) looked foreign | **Campaign-owned.** Each cites a specific `§4.xx` ledger section in its own docstring; `p4_train.sh`'s job is `p4train` = 7813, `CANCELLED by 0` at 17:33:01 per `sacct`. Keep them. |
| The 21 `CANCELLED by 17488022` jobs on Dec 21 | 20 are this campaign's own queue management (freeing `gpu-pt1-05` for the next submit) and are already in the ledger. **`7825` is the only foreign one.** |
