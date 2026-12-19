# NiceFish overnight runbook — 2026-12-19

Job 7605 passed preflight. Job 7606 runs the ladder on MFCF `gpu-pt1-05`.
Logs are **node-local and temporary**, not in Git or the login node's `/tmp`.
While 7606 is running, from the MFCF login shell:

```sh
srun --overlap --jobid=7606 -N1 -n1 -c1 bash -c 'cd /tmp/overnight_loop && tail -n 10 7606.log 7606.err && cat leaderboard.md'
```

Under `/tmp/overnight_loop/`:
- `7605.log`, `7605.err`: seam assertion, carry norms, state size and VRAM.
- `7606.log`, `7606.err`: training progress and diagnostics. `baseline.json`: frozen reference.
- `r<rung>_<attempt>/{763,1526}.{json,pt,sha256}`: midpoint and endpoint. Attempt 1 is the retry.
- `leaderboard.md`: promotion history. `MORNING_REPORT.md`: written on completion. `g212_500m/`: victory only.

Earlier shared logs relative to repo root: `logs/camz-7590.out` (ablation), `logs/g212-7603.out` and `logs/e25m-7604.out` (legacy 25M trial; unrelated lanes were joined, not a contiguous baseline).

## Code map

`job.sh` sets up Slurm. `loop.py` owns promotion and reports. `training.py` owns batching, BPTT and scheduling. `metrics.py` evaluates. `variants.py` wires the model to `variant_reader.py`, `variant_writer.py` and `../cam_write_arm1.py`.

The working tree used the existing G2.11 `models/g30.py` with learned `cam.read_scales`; its uncommitted model edit and `checkpoints/g30.pt` are not included here. Check those before replay. From the repository root, use `sbatch scripts/overnight/job.sh --smoke` first, then `sbatch scripts/overnight/job.sh` only for a new run with fresh node-local storage.

`archive/quick25m_debug/` holds obsolete one-off probes, not runnable entry points. Some rely on their former location. Do not use them for validation.
