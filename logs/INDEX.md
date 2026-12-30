# `logs/` Index — Verified `exp_r10` Results & Diagnostic Reports

All JSON files in this directory are verbatim outputs from MFCF (`mfcf-teaching`) Slurm runs on `Ramekin-1 (G30)` (`2.0B`-token pretrained checkpoint `g30_2b.pt` and downstream `exp_r10` runs). Zero weights (`.pt`), datasets (`.bin`), or raw `.out`/`.err` dumps are tracked.

## Primary Milestone Runs (`8025`–`8037`)

| Job ID | Result File | Checkpoint & MD5 | Settings (`pd`, `katn`, `wb`) | One-Line Verdict |
|:--|:--|:--|:--|:--|
| `8025` | `results_eval_v2_arm2_full.json` | `g30_2b_v2_arm2.pt` (`6df7514911237501cf552602d4644f10`) | `pd=0.9999` (+ sweep), `katn=1`, `wb=128` | Track A `ov=3.0585 (+0.0619)`, `16k–32k=2.9701`, `p_sink=0.3937`; `recall.py` `31/31/31/15`; sharp `pd` inversion (`8k: 27/32→1/32`, `24k: 2/32→31/32`). |
| `8026` | `results_eval_v2_arm2_long.json` | `g30_2b_v2_arm2.pt` (`6df7514911237501cf552602d4644f10`) | `pd=0.9999`, `katn=1`, `wb=128`, `mode=long` | `N=4,8 @ 24k = 16/16 (100%)`; `N=1,16 @ 262k = 0/16` (`W(0.9999)≈120k`). Note: script exited 3 only because `OkGate` had 0 NLL gates registered in `mode=long`. |
| `8031` | `results_eval_v2_arm2_pd999_full.json` | `g30_2b_v2_arm2.pt` (`6df7514911237501cf552602d4644f10`) | `pd=0.999` (+ sweep), `katn=1`, `wb=128` | Apples-to-apples NLL `ov=3.0582 (+0.0616)`, `16k–32k=2.9684 (+0.0586)`, `p_sink=0.4126`; `pd_sweep` matches `8025` to 3 decimals. |
| `8034` | `results_attrib_katn.json`, `results_attrib_katn_verdict.json` | `g30_2b.pt` (`34d413f60cdf65b69842979339c00417`) vs `g30_2b_v2_arm2.pt` (`6df7514911237501cf552602d4644f10`) | `pd∈{0.999,0.9999}`, `katn∈{0,1}`, `wb=None/128` | `v2\|katn=1` reproduces `60/64 (93.8%)` vs `v2\|katn=0` `8/64 (12.5%)` (`Δ=-52`); `raw` stays `6/64` either way (`Δ=0`). Pre-registered verdict: `MIXED`. |
| `8035` | `results_eval_s1bcont_step1000_pd999_full.json` | `r10_s1bcont_armA_step1000.pt` (`f354288041c91532ff7e0a1e422b3039`) | `pd=0.999` (+ sweep), `katn=0`, `wb=16` | **Passes all 3 gates:** `ov=2.9977 (+0.0011)`, `16k–32k=2.9104 (+0.0006)`, `p_sink=0.0621`, `L1024 +1.05`; synthetic flat `1/32` across all `pd` (`katn=0` bottleneck). |
| `8037` | `results_probe_purity.json` | `g30_2b_v2_arm2.pt` (`6df75149...`) & `r10_s1bcont_armA_step1000.pt` (`f3542880...`) | `pd∈{0.999,0.9995,0.9999}`, `N=16`, `d∈{8192,24576}` | **Exact Triton parity** (`max_gate=0`, `max_k=6.855e-7`, `max_prio=2.205e-6`). Proves **`m_min` Inversion Livelock** on `v2_arm2` (`ovw: 0→214.6→256.2` when `p_min_g > p*≈0.859`) and **100% pure bank** on `step1000` (`fil95=0`, `pres_q=1.0`, `ovw=0.0`). |

## Earlier `exp_r10` Stage 0 / 1A / 1B Diagnostic & Training Logs

| Job / Stage | Result File | Checkpoint & MD5 | Settings (`pd`, `katn`, `wb`) | One-Line Verdict |
|:--|:--|:--|:--|:--|
| Gate 0 (Probes 3 & 4) | `results_gate0_p34.json` | `camreg_2b_v2_last.pt` & `g30_2b.pt` (`34d413f6...`) | 16-doc `cos_sink` & read-scale `α` sweeps + module zero-ablation | `p_sink` shift worsens NLL (`3.1324→3.2661`); zeroing CAM confirms `Q6` + local chassis carry `16k–32k`. |
| Stage 1A (`sel` v1, job `8001`) | `results_gate1a.json` | `r10_s1a_sel.pt` (`7a510e1eeebd718fa25ea54be90ee9bf`) | `pd=0.9999`, `katn=0`, `steps=50` | Early-stopped (`p99_filler=-5.94`), but natural `ov=3.0440 > 3.015` (FAIL). |
| Stage 1A `wb` check (`8003`) | `results_s1a_wb_check.json` | `g30_2b.pt` vs `r10_s1a_sel.pt` | `wb∈{16,128}`, 16-doc Track A | Confirmed `s1a_sel` natural NLL drift was salience penalty strength, not `wb` alone. |
| Stage 1A v2 (`8004`, `wb=128`) | `results_gate1a_v2_wb128.json` | `r10_s1a_v2_wb128.pt` (`27b59eeca363d8b735b4d3a94d4034f9`) | `pd=0.9999`, `wb=128`, `w_nat_sal=1.0` | `ov=3.0157` (borderline), `p99_filler=-1.07` (FAIL: too weak on filler). |
| Stage 1A v2 (`8005/8006`, `wb=16`) | `results_gate1a_v2_wb16.json` | `r10_s1a_v2_wb16.pt` (`92c2db2945925d88ebea5775c567871b`) | `pd=0.9999`, `wb=16`, `w_nat_sal=0.25` | `ov=3.0099` (PASS), `p99_filler=-1.81` (FAIL: just above `-2.0`). |
| Stage 1A PASS (`8007`) | `results_gate1a_pass.json` | `r10_s1a_pass.pt` (`7c236d5d6cb65c5bb523f70263c7fa72`) | `pd=0.9999`, `wb=16`, `w_nat_sal=0.15`, `steps=300` | **PASS:** `ov=3.0107 <= 3.015`, `p99_filler=-2.344 <= -2.0`, `top4_recall=1.0`. |
| Gate 1 Arm A (`step200`) | `results_g1_armA_step200.json` | `r10_g1_armA_step200.pt` (`1acba2ef80b85d767ec4ac5f75fa4c8e`) | `pd=0.9999`, `katn=0`, `wb=16`, `3 Sem + 1 Ep` | `ov=3.0218 (+0.0252)`, `L1024=+1.46`; beats Arm B on NLL & recall margin; selected for continuation. |
| Gate 1 Arm B (`step200`, `8018`) | `results_g1_armB_step200.json` | `r10_g1_armB_step200.pt` (`35db038df0f6e64261a6c2be1f650032`) | `pd=0.9999`, `katn=0`, `wb=16`, all 4 heads | `ov=3.0398 (+0.0432)`, `L1024=+0.92`; worse NLL drift and lower margin than Arm A. |
| `wb` Synthetic Diag | `results_diag_wb_synth.json` | `g30_2b`, `s1a_pass`, `g1_armA_200`, `g1_armB_200` | `wb∈{16,128}`, `katn=0` | All `katn=0` checkpoints score `0/32–2/32` at both `wb=16` and `wb=128`. |
| `v2_arm2` Control (`8024`) | `results_probe_v2arm2.json` | `g30_2b.pt` vs `g30_2b_v2_arm2.pt` | `n=64`, `pd∈{0.999,0.9999}` | Verified `screen_n64` harness reproduces `59/64 (92.2%)` on `v2_arm2 @ pd=0.999`. |
| Stage 1B Cont (`8023`) | `results_s1bcont_armA_step1000.json` | `r10_s1bcont_armA_step1000.pt` (`f354288041c91532ff7e0a1e422b3039`) | `pd=0.9999`, `katn=0`, `wb=16`, `steps=1000` | `ov=3.0089 (+0.0123)`, `16k–32k=2.9354`, `L1024=+1.05`; synthetic `1/32` (later re-adjudicated in `8035`/`8037`). |

## Diagnostic Reports

| File | Description |
|:--|:--|
| `r10_pd_crossing.md` | Full write-up of the `prio_decay` crossing, `8037` Triton-parity Purity Probe proof of `m_min` Inversion Livelock, `8034` `key_at_name` attribution, `8035` `step1000` re-adjudication, and formal retraction of the earlier `pd(d)` framing. |
