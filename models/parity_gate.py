"""Fail-closed parity gate: unclipped B=4, T=32 fwd+bwd vs unmodified eager g2.5_b."""
import math, sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b


def run_parity(make_turbo_fn, label="turbo"):
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cuda")
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(1409)
    x = torch.randint(3, 4096, (4, 32), device=dev)
    y = torch.randint(3, 4096, (4, 32), device=dev)

    for dtype_name, use_bf16, loss_tol, glob_tol, param_tol in [
        ("FP32", False, 1e-4, 1e-4, 5e-4),
        ("BF16", True, 2e-3, 1e-2, None),
    ]:
        torch.manual_seed(1409)
        m_ref = NicefishG2_5_b(d_ff=1072, flex=False, use_compile=False, idf_prior=idf).to(dev)
        state = {k: v.clone() for k, v in m_ref.state_dict().items()}
        m_ref.train()
        m_ref.zero_grad(set_to_none=True)
        torch.manual_seed(7777)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z_ref = m_ref(x, clamp_w16=False)
            l_ref = F.cross_entropy(z_ref[:, :-1].reshape(-1, 4096).float(), y[:, 1:].reshape(-1))
            a_ref = 0.1 * m_ref.stats["diffuse_loss"] + m_ref.stats["repel_loss"]
        (l_ref + a_ref).backward()
        g_ref = {n: p.grad.detach().float().clone() for n, p in m_ref.named_parameters() if p.grad is not None}
        loss_ref_val = float((l_ref + a_ref).item())
        del m_ref
        torch.cuda.empty_cache()

        m_t, fwd_t, bm_fn = make_turbo_fn(state, idf, dev)
        m_t.train()
        m_t.zero_grad(set_to_none=True)
        torch.manual_seed(7777)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            bm = bm_fn(m_t, x) if bm_fn is not None else None
            z_t = fwd_t(x, bm, clamp_w16=False) if bm is not None else fwd_t(x, clamp_w16=False)
            l_t = F.cross_entropy(z_t[:, :-1].reshape(-1, 4096).float(), y[:, 1:].reshape(-1))
            a_t = 0.1 * m_t.stats["diffuse_loss"] + m_t.stats["repel_loss"]
        (l_t + a_t).backward()
        loss_t_val = float((l_t + a_t).item())

        loss_diff = abs(loss_t_val - loss_ref_val)
        num, den = 0.0, 0.0
        per_param = []
        for n, p in m_t.named_parameters():
            if n not in g_ref:
                continue
            gt = p.grad.detach().float() if p.grad is not None else torch.zeros_like(g_ref[n])
            dn = (gt - g_ref[n]).pow(2).sum().item()
            dd = g_ref[n].pow(2).sum().item()
            num += dn
            den += dd
            abs_d = math.sqrt(dn); rel = abs_d if dd < 1e-14 else math.sqrt(dn / dd)
            per_param.append((rel, n))
        glob_rel = math.sqrt(num / max(den, 1e-16))
        per_param.sort(reverse=True)

        print(f"[{label} | {dtype_name}] loss_abs_diff={loss_diff:.2e} (tol={loss_tol:.0e}) | glob_grad_rel={glob_rel:.2e} (tol={glob_tol:.0e})")
        if dtype_name == "BF16":
            print("  BF16 top3:", [(round(r,4), nm) for r, nm in per_param[:3]])
        if dtype_name == "FP32":
            key_groups = ["pos_raw", "B_u", "B_v", "B_sparse", "delay", "s_ent", "w_lex", "routes", "cam."]
            for grp in key_groups:
                matches = [(r, nm) for r, nm in per_param if grp in nm]
                if matches:
                    print(f"  worst {grp:<10}: {matches[0][0]:.2e} ({matches[0][1]})")
            print(f"  overall worst: {per_param[0][0]:.2e} ({per_param[0][1]})")
            assert per_param[0][0] <= param_tol, f"FP32 per-param grad_rel {per_param[0]} > {param_tol}"
        assert loss_diff <= loss_tol, f"{dtype_name} loss_diff {loss_diff} > {loss_tol}"
        assert glob_rel <= glob_tol, f"{dtype_name} glob_rel {glob_rel} > {glob_tol}"
        del m_t, fwd_t
        torch.cuda.empty_cache()
    print(f"[{label}] PARITY GATE PASS")
