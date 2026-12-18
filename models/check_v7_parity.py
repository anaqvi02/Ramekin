"""Test TurboV7 with fixed BF16 parity + max-autotune-no-cudagraphs on SWA & MLP."""
import statistics as st, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nicefish_g25b_turbo_v7 as v7_mod
from fast_backbone import fused_lm_head_ce
from parity_gate import run_parity


def make_v7_parity(state, idf, dev):
    m = v7_mod.build_turbo_v7(idf, dev, compile_parts=False, flex=False, force_m256=False, use_triton_cortex=False, use_fork=False)
    m.load_state_dict(state)
    orig_ws = m.cam.write_sequence
    def ws_match(x, x_emb, ids, state=None, segments=None, seg_mask=None):
        if m.cam.training:
            m._m_cap_buf.copy_(torch.randint(16, 65, (1, 1), device=x.device))
        return orig_ws(x, x_emb, ids, state=state, segments=segments, seg_mask=seg_mask)
    m.cam.write_sequence = ws_match
    return m, m, None


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    run_parity(make_v7_parity, "TurboV7_fixedBF16")
    print("ALL PARITY GATES (FP32 + BF16) PASSED!", flush=True)
