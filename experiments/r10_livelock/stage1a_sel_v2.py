#!/usr/bin/env python3
"""exp_r10/stage1a_sel_v2.py — Stage 1A Fixed `sel` with natural-text salience preservation.

8003 proved why v1 hit ov=3.0440 despite zero negative penalty on prose:
  - wb=128 vs wb=16 alone only cost +0.0103 (3.0765 -> 3.0868 on 16 docs).
  - The other +0.0363 came from salience_proj drifting on natural text (top4>0.1 fell 88.6% -> 42.6% at wb=16).

Fix: keep margin=2.0 strictly on synthetic MultiFact fact vs filler tokens, AND add a
separate-pass natural-text salience anchor (MSE on sal_logit toward frozen raw g30_2b.pt)
on L=2048 prose from train_2b.bin so natural content tokens stay identical to raw g30_2b.pt.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "exp_r10", ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import camrec  # noqa: E402
from cam_write_r10_bwd import triton_cam_write_g30 as triton_cam_write_r10  # noqa: E402
from distprobe import DistFact  # noqa: E402
from okgate import OkGate  # noqa: E402
from stage1a_sel import (  # noqa: E402
    DATA,
    extract_fact_and_filler_masks,
    gate1a_multifact_audit,
    gate1a_natural_audit,
    gate1a_recall_l1k_sal_audit,
    get_sal_logits_forward,
    load_val_docs,
    md5_file,
)

TRAIN_BIN = ROOT / "exp_2b" / "train_2b.bin"


def sample_train_span(mm, length, rng):
    idx = rng.randint(0, len(mm) - length - 1)
    arr = np.asarray(mm[idx:idx + length], dtype=np.int64).copy()
    arr[arr == 0] = 1
    arr[0] = 0
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="exp_2b/ckpts/g30_2b.pt")
    ap.add_argument("--out-ckpt", default="exp_r10/ckpts/r10_s1a_sel_v2.pt")
    ap.add_argument("--out-json", default="exp_r10/results_gate1a_v2.json")
    ap.add_argument("--wb", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--w-nat-sal", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1409)
    args = ap.parse_args()

    camrec.triton_cam_write_g30 = triton_cam_write_r10
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    mm = np.memmap(TRAIN_BIN, dtype="<u2", mode="r")

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    ref_w = ck.get("model", ck)["cam.salience_proj.weight"].float().cuda().detach().clone()
    ref_b = ck.get("model", ck)["cam.salience_proj.bias"].float().cuda().detach().clone()

    model = camrec.RecCam(wb=args.wb, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
    model.load_state_dict(ck.get("model", ck), strict=False)
    model = model.to("cuda")
    model.CHUNK = 512

    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("cam.salience_proj."))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    print(f"STAGE1A_V2 START wb={args.wb} w_nat_sal={args.w_nat_sal} lr={args.lr} margin={args.margin} prio_decay=0.9999", flush=True)
    t0 = time.perf_counter()
    early_stopped = False
    final_step = 0

    for step in range(1, args.max_steps + 1):
        final_step = step
        N = rng.choice([1, 2, 4, 8, 16])
        if N <= 4:
            L = rng.choice([2048, 4096])
            d = rng.choice([512, 1024]) if L == 2048 else rng.choice([1024, 2048, 3072])
        elif N == 8:
            L, d = 4096, rng.choice([512, 1024, 2048])
        else:
            L, d = 4096, rng.choice([512, 1024, 1536])
        rows = df.rows(L, args.batch, N, d, args.seed + step * 37)
        x = torch.as_tensor([r[0] for r in rows], dtype=torch.long, device="cuda")
        pres = [r[3] for r in rows]

        opt.zero_grad(set_to_none=True)
        # 1. Synthetic MultiFact fact vs filler margin hinge + block top-4 BCE
        sl = get_sal_logits_forward(model, x, wb=args.wb)
        fm, flm = extract_fact_and_filler_masks(x, pres, wb=args.wb)
        s_fact, s_fill = sl[fm], sl[flm]
        l_margin = F.relu(args.margin - s_fact).mean() + F.relu(args.margin + s_fill).mean()
        B_, T_ = x.shape
        nb = T_ // args.wb
        sl_b = sl[:, :nb * args.wb].view(B_, nb, args.wb)
        fm_b = fm[:, :nb * args.wb].view(B_, nb, args.wb)
        has_f = fm_b.any(dim=-1)
        l_rank = F.binary_cross_entropy_with_logits(sl_b[has_f], fm_b[has_f].float()) if has_f.any() else sl.sum() * 0.0

        # 2. Natural-text salience preservation anchor (matches raw g30_2b.pt salience_proj on prose!)
        nat_ids = sample_train_span(mm, 2048, rng)
        x_nat = torch.from_numpy(nat_ids)[None].cuda()
        h_buf = []

        def h_hook(_mod, _inp, h):
            h_buf.append(h.detach())

        hd = model.cam.w_norm.register_forward_hook(h_hook)
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model.compute_tail(x_nat, rows=1)
        finally:
            hd.remove()
            model.sel_logit = model.sel_elig = model.probe = None
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
        h_nat = torch.cat(h_buf, dim=1).float()
        sl_ref = F.linear(h_nat, ref_w, ref_b).squeeze(-1)
        sl_stu = model.cam.salience_proj(h_nat).squeeze(-1)
        l_nat_sal = F.mse_loss(sl_stu, sl_ref)

        loss = l_margin + 0.5 * l_rank + args.w_nat_sal * l_nat_sal
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.cam.salience_proj.parameters(), 1.0))

        prog = step / max(1, args.max_steps)
        lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.step()

        if step in (1, 5) or step % 25 == 0:
            with torch.no_grad():
                p99_fl = float(torch.quantile(s_fill, 0.99))
                p50_f = float(torch.quantile(s_fact, 0.50))
                top4_idx = sl_b.topk(4, dim=-1).indices
                t4_rec = float(fm_b.gather(-1, top4_idx).sum() / fm_b.sum().clamp_min(1))
                sal_b = float(model.cam.salience_proj.bias.item())
                sal_wn = float(model.cam.salience_proj.weight.float().norm().item())
            print(f"s1a_v2 step={step:03d}/{args.max_steps} N={N:<2d} loss={loss.item():.4f} "
                  f"mrg={l_margin.item():.4f} rnk={l_rank.item():.4f} nat_sal={l_nat_sal.item():.4f} "
                  f"top4={t4_rec:.4f} f_p50={p50_f:+.2f} fl_p99={p99_fl:+.2f} "
                  f"sal_b={sal_b:+.3f} sal_wn={sal_wn:.3f} grad={gnorm:.3f} sec={time.perf_counter()-t0:.1f}",
                  flush=True)
            if step >= 100 and t4_rec >= 0.99 and p99_fl <= -2.0 and l_nat_sal.item() <= 0.15:
                print(f"EARLY_STOP s1a_v2 step={step}", flush=True)
                early_stopped = True
                break

    print("\n===== GATE 1A V2 AUDIT =====", flush=True)
    model.eval()
    docs64 = load_val_docs(64)
    mf_audit = gate1a_multifact_audit(model, df, n_rows=16, N=16, d=8192)
    l1k_audit = gate1a_recall_l1k_sal_audit(model, tok)
    nat_audit = gate1a_natural_audit(model, docs64)
    sal_b = round(float(model.cam.salience_proj.bias.item()), 4)
    sal_wn = round(float(model.cam.salience_proj.weight.float().norm().item()), 4)
    pass_ov = nat_audit["overall"] <= 3.015
    pass_fl = mf_audit["p99_filler"] <= -2.0
    gate_pass = bool(pass_ov and pass_fl)
    print(f"  POST-SEL sal_b={sal_b:+.4f} sal_wn={sal_wn:.4f}", flush=True)
    print(f"  MultiFact N=16@8k: top4={mf_audit['top4_recall']:.4f} sal_fact={mf_audit['sal_fact_p50_95_99']} "
          f"sal_filler={mf_audit['sal_filler_p50_95_99']} (p99={mf_audit['p99_filler']:+.3f} <= -2.0? {pass_fl})", flush=True)
    print(f"  Recall L1024:      needle_max={l1k_audit['l1k_needle_max_p50_95_99']} filler={l1k_audit['l1k_filler_p50_95_99']}", flush=True)
    print(f"  Val-Dev 64-doc:    overall={nat_audit['overall']:.4f} (<= 3.015? {pass_ov}) "
          f"4k-8k={nat_audit['bin_4k_8k']:.4f} 16k-32k={nat_audit['bin_16k_32k']:.4f} "
          f"p_sink={nat_audit['mean_p_sink']:.4f} frac(top4>0.1)={nat_audit['frac_top4_gt_01']:.4f}", flush=True)
    print(f"  GATE1A_V2_VERDICT: PASS={gate_pass}", flush=True)

    out_ck = Path(args.out_ckpt)
    out_ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(), "wb": args.wb, "vocab_ptr": False, "theta_admit": 0.0,
        "anchor": 0, "key_at_name": 0, "prio_decay": 0.9999, "stage": "s1a_sel_v2",
        "step": final_step, "gate1a_pass": gate_pass,
    }, out_ck)
    res = dict(
        init=args.init, out_ckpt=str(out_ck), out_md5=md5_file(out_ck),
        wb=args.wb, w_nat_sal=args.w_nat_sal, steps=final_step, early_stopped=early_stopped,
        sal_b=sal_b, sal_wn=sal_wn, prio_decay=0.9999,
        multifact=mf_audit, recall_l1k=l1k_audit, natural=nat_audit,
        gate1a_pass=gate_pass, pass_overall_le_3015=pass_ov, pass_p99_filler_le_m2=pass_fl,
        total_sec=round(time.perf_counter() - t0, 1),
    )
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    gate = OkGate(expected_cases=["gate1a_v2"], cell_key=lambda k: k, name="stage1a_sel_v2")
    gate.ok("gate1a_v2", res)
    gate.verify()
    assert gate.n_err == 0
    print(f"STAGE1A_V2_DONE PASS={gate_pass}", flush=True)
    return 0 if gate_pass else 2


if __name__ == "__main__":
    sys.exit(main())
