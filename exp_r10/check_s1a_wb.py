import json, sys, time
from pathlib import Path
import torch
sys.path[:0] = ["exp_r10", "models", "scripts", "scripts/overnight", "scripts/cam_phase6", "."]
import camrec
from cam_write_r10_bwd import triton_cam_write_g30 as w9999
from stage1a_sel import gate1a_natural_audit, load_val_docs

camrec.triton_cam_write_g30 = w9999
docs = load_val_docs(16)
res = {}
for name, path in [("raw_g30_2b", "exp_2b/ckpts/g30_2b.pt"), ("s1a_sel", "exp_r10/ckpts/r10_s1a_sel.pt")]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for wb in (16, 128):
        m = camrec.RecCam(wb=wb, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
        m.load_state_dict(ck.get("model", ck), strict=False)
        m = m.to("cuda").eval()
        m.CHUNK = 512
        with torch.no_grad(), torch.compiler.set_stance("force_eager"):
            r = gate1a_natural_audit(m, docs)
        k = f"{name}_wb{wb}"
        res[k] = r
        print(f"{k:<20s} ov={r["overall"]:.4f} 4k-8k={r["bin_4k_8k"]:.4f} 16k={r["bin_16k_32k"]:.4f} ps={r["mean_p_sink"]:.4f} top4>0.1={r["frac_top4_gt_01"]:.4f} sec={r["sec"]}", flush=True)
        del m
        torch.cuda.empty_cache()
Path("exp_r10/results_s1a_wb_check.json").write_text(json.dumps(res, indent=2))
print("WB_CHECK_OK", flush=True)
