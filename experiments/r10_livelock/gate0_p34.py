#!/usr/bin/env python3
"""Fast L40S runner for Gate 0 Probes 3 & 4."""
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "exp_r10", ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from gate0_probe import DATA, eval_recall_suite, eval_valdev_nll, load_reccam, load_val_docs  # noqa: E402
from okgate import OkGate  # noqa: E402


def main():
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    docs64 = load_val_docs(64)
    docs16 = docs64[:16]
    gate = OkGate(expected_cases=["probe3", "probe4"], cell_key=lambda k: k, name="gate0_p34")
    results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

    with torch.compiler.set_stance("force_eager"):
        print("\n===== PROBE 3: p_sink & Read-Scale Drift on camreg_2b_v2_last =====", flush=True)
        m3 = load_reccam("exp_2b/ckpts/camreg_2b_v2_last.pt")
        p3 = {"sink_sweep_16doc": {}, "alpha_sweep_16doc": {}, "full_64doc": {}}
        for cs in (0.30, 0.15, 0.05, -0.05):
            r = eval_valdev_nll(m3, docs16, cos_sink=cs, read_alpha=1.0)
            p3["sink_sweep_16doc"][str(cs)] = r
            print(f"  16doc cos_sink={cs:+.2f} ov={r['overall']:.4f} 16k={r['bin_16k_32k']:.4f} p_sink={r['mean_p_sink']:.4f} sec={r['sec']}", flush=True)
        best_cs = min(p3["sink_sweep_16doc"].keys(),
                      key=lambda k: abs((p3["sink_sweep_16doc"][k]["mean_p_sink"] or 1.0) - 0.07))
        for a in (0.0, 0.25, 0.5, 1.0):
            r = eval_valdev_nll(m3, docs16, cos_sink=0.30, read_alpha=a)
            p3["alpha_sweep_16doc"][str(a)] = r
            print(f"  16doc alpha={a:.2f} ov={r['overall']:.4f} 16k={r['bin_16k_32k']:.4f} p_sink={r['mean_p_sink']:.4f} sec={r['sec']}", flush=True)
        for lbl, cs, a in [("alpha=0.0", 0.30, 0.0), (f"cos_sink={best_cs}", float(best_cs), 1.0)]:
            r = eval_valdev_nll(m3, docs64, cos_sink=cs, read_alpha=a)
            p3["full_64doc"][lbl] = r
            print(f"  64doc {lbl:<15s} ov={r['overall']:.4f} 4k-8k={r['bin_4k_8k']:.4f} 16k={r['bin_16k_32k']:.4f} p_sink={r['mean_p_sink']:.4f} sec={r['sec']}", flush=True)
        del m3
        torch.cuda.empty_cache()
        results["probe3"] = p3
        gate.ok("probe3", p3)

        print("\n===== PROBE 4: Raw g30_2b.pt Module Ownership (Zero CAM vs Zero Q6) =====", flush=True)
        m4 = load_reccam("exp_2b/ckpts/g30_2b.pt", raw_g30=True)
        p4 = {}
        for lbl, alpha, zc in [("baseline", 1.0, False), ("zero_cam", 0.0, False), ("zero_q6", 1.0, True)]:
            nll = eval_valdev_nll(m4, docs64, cos_sink=0.30, read_alpha=alpha, zero_cortex=zc)
            rec = eval_recall_suite(m4, tok, read_alpha=alpha, zero_cortex=zc)
            p4[lbl] = {"nll": nll, "recall": rec}
            c914 = rec["correction_L914"]
            print(f"  raw_g30_2b {lbl:<10s} ov={nll['overall']:.4f} 4k-8k={nll['bin_4k_8k']:.4f} "
                  f"16k={nll['bin_16k_32k']:.4f} | c914={c914['both']}/32({c914['margin']:+.3f}) "
                  f"L1k={rec['neutral_L1024']['both']}/32({rec['neutral_L1024']['margin']:+.3f}) sec={nll['sec']}", flush=True)
        del m4
        torch.cuda.empty_cache()
        results["probe4"] = p4
        gate.ok("probe4", p4)

    gate.verify()
    assert gate.n_err == 0, f"gate.n_err={gate.n_err}"
    results["total_sec"] = round(time.perf_counter() - t0, 1)
    Path("exp_r10/results_gate0_p34.json").write_text(json.dumps(results, indent=2))
    print(f"GATE0_P34_OK sec={results['total_sec']}", flush=True)


if __name__ == "__main__":
    main()
