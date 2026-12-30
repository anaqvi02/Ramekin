#!/usr/bin/env python3
"""exp_r10/stage1a_sel.py — Stage 1A Fixed `sel` Stage with surgical filler-margin hinge.

- Starts from raw exp_2b/ckpts/g30_2b.pt (7847).
- Sets prio_decay = 0.9999 via isolated exp_r10/cam_write_r10_bwd.py (zero tracked edits).
- ONLY cam.salience_proj is trainable.
- Applies m=2.0 margin hinge strictly to synthetic MultiFact fact vs filler tokens:
    L_sel_margin = mean(relu(2.0 - sal_logit_fact)) + mean(relu(2.0 + sal_logit_filler))
  NO blanket negative penalty on natural-prose tokens (protects the 3 frozen semantic heads).
- Early-stops once top4 >= 0.99 AND p99(sal_logit_filler) <= -2.0 (evaluated on fresh MultiFact batch).
- Immediately runs Gate 1A:
    * Track A 64-doc Val-Dev NLL (overall, 4k-8k, 16k-32k, p_sink) with prio_decay=0.9999
    * frac(w_write > 0.1) & sal_logit [p50, p95, p99] on natural text
    * MultiFact N=16 @ 8k sal_fact / sal_filler [p50, p95, p99]
    * recall.py L1024 sal_logit separation (fact vs filler)
  Pass bar: post-sel overall <= 3.015 AND p99(sal_logit_filler) <= -2.0.
"""
import argparse
import hashlib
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
import recall  # noqa: E402
from cam_write_r10_bwd import triton_cam_write_g30 as triton_cam_write_r10  # noqa: E402
from distprobe import DistFact  # noqa: E402
from okgate import OkGate  # noqa: E402

DATA = ROOT / "data_8k"
BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def md5_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def q3(arr):
    a = np.asarray(arr, dtype=np.float64)
    return [round(float(np.percentile(a, q)), 3) for q in (50, 95, 99)]


def load_val_docs(max_docs=64):
    val = np.fromfile(DATA / "val.bin", dtype="<u2")
    eos = np.flatnonzero(val == 0)
    docs = []
    for i in range(len(eos) - 1):
        a, b = int(eos[i]), int(eos[i + 1])
        if b - a - 1 >= 8192:
            docs.append(val[a:b])
        if len(docs) >= max_docs:
            break
    return docs


def extract_fact_and_filler_masks(ids_batch, present_lists, wb=128):
    """Return bool tensors (fact_mask, filler_mask) of shape (B, T) for exact MultiFact blocks."""
    B, T = ids_batch.shape
    fact_m = torch.zeros((B, T), dtype=torch.bool, device=ids_batch.device)
    filler_m = torch.ones((B, T), dtype=torch.bool, device=ids_batch.device)
    for b in range(B):
        row = ids_batch[b].tolist()
        for p_tok in present_lists[b]:
            try:
                pos = row.index(p_tok)
            except ValueError:
                continue
            fact_m[b, pos] = True
            # Exclude the entire 128-token block containing a fact from filler negatives
            blk = pos // wb
            lo, hi = blk * wb, min(T, (blk + 1) * wb)
            filler_m[b, lo:hi] = False
        # Exclude BOS/EOS/pad (<= 0) and trailing query block (last wb tokens)
        filler_m[b, ids_batch[b] <= 0] = False
        filler_m[b, max(0, T - wb):] = False
    return fact_m, filler_m


def get_sal_logits_forward(model, x, wb=128):
    """Run backbone forward (no grad into backbone) and collect sal_logit [B, T] via hook."""
    buf = []

    def hook(_mod, _inp, h):
        buf.append(model.cam.salience_proj(h).squeeze(-1).float())

    hd = model.cam.w_norm.register_forward_hook(hook)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.compute_tail(x, rows=1)
    finally:
        hd.remove()
        model.sel_logit = model.sel_elig = model.probe = None
        model._wc, model._rc = [], {}
        model._carry_h = model._carry_ok = None
    return torch.cat(buf, dim=1)


@torch.no_grad()
def gate1a_natural_audit(model, docs):
    """Compute Track A 64-doc Val-Dev NLL + natural-text sal_logit quantiles & frac(w_write > 0.1)."""
    sal_all = []
    p_all_gt01 = 0
    p_all_tot = 0
    S = np.zeros(len(BINS), dtype=np.float64)
    C = np.zeros(len(BINS), dtype=np.int64)
    ps_s = 0.0
    ps_c = 0

    def sink_hook(j, idx, p, vis):
        nonlocal ps_s, ps_c
        ps = (1.0 - p.float().sum(dim=-1)).clamp(0.0, 1.0)
        ps_s += float(ps.sum())
        ps_c += int(ps.numel())

    def w_hook(_mod, _inp, h):
        sl = model.cam.salience_proj(h)[0, :, 0].float()
        nonlocal p_all_gt01, p_all_tot
        # Approximate w_write > 0.1 via gate > 0.1 for top-4 per 128-token block
        n_cur = sl.numel()
        if n_cur >= model.wb:
            nb = n_cur // model.wb
            top4 = sl[:nb * model.wb].view(nb, model.wb).topk(4, dim=-1).values.sigmoid()
            p_all_gt01 += int((top4 > 0.1).sum().item())
            p_all_tot += int(top4.numel())
        sal_all.append(sl[::16].cpu().numpy())

    hd = model.cam.w_norm.register_forward_hook(w_hook)
    model.reader_hook = sink_hook
    t0 = time.perf_counter()
    try:
        for doc in docs:
            ml = min(len(doc), 32769)
            seq = torch.from_numpy(doc[:ml].astype(np.int64)).cuda()
            n_tgt = ml - 1
            state = None
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
            for start in range(0, n_tgt, 512):
                end = min(start + 512, n_tgt)
                n = end - start
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, state = model._tail(seq[start:end][None].contiguous(), rows=n, state=state)
                loss = F.cross_entropy(
                    lg[0, :n].float(), seq[start + 1 : end + 1], reduction="none"
                ).double().cpu().numpy()
                pos = np.arange(start, end)
                for bi, (lo, hi) in enumerate(BINS):
                    mk = (pos >= lo) & (pos < hi)
                    if mk.any():
                        S[bi] += loss[mk].sum()
                        C[bi] += int(mk.sum())
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
    finally:
        hd.remove()
        model.reader_hook = None
    flat_sal = np.concatenate(sal_all) if sal_all else np.zeros(1)
    return dict(
        n_docs=len(docs),
        overall=round(float(S.sum() / C.sum()), 4),
        bin_4k_8k=round(float(S[3] / C[3]), 4),
        bin_16k_32k=round(float(S[5] / C[5]), 4),
        mean_p_sink=round(ps_s / max(1, ps_c), 4),
        frac_top4_gt_01=round(p_all_gt01 / max(1, p_all_tot), 4),
        nat_sal_p50_95_99=q3(flat_sal),
        sec=round(time.perf_counter() - t0, 1),
    )


@torch.no_grad()
def gate1a_multifact_audit(model, df, n_rows=16, N=16, d=8192, seed=9101):
    rows = df.rows(32768, n_rows, N, d, seed)
    sf, sfl = [], []
    top4_hits, top4_tot = 0, 0
    for st in range(0, len(rows), 4):
        batch = rows[st:st + 4]
        x = torch.as_tensor([r[0] for r in batch], dtype=torch.long, device="cuda")
        pres = [r[3] for r in batch]
        sl = get_sal_logits_forward(model, x, wb=model.wb)
        fm, flm = extract_fact_and_filler_masks(x, pres, wb=model.wb)
        sf.extend(sl[fm].cpu().tolist())
        sfl.extend(sl[flm].cpu().tolist())
        # top-4 hit rate on fact blocks
        B_, T_ = x.shape
        nb = T_ // model.wb
        sl_b = sl[:, :nb * model.wb].view(B_, nb, model.wb)
        fm_b = fm[:, :nb * model.wb].view(B_, nb, model.wb)
        top4_idx = sl_b.topk(4, dim=-1).indices
        hit_b = fm_b.gather(-1, top4_idx).sum(-1)
        need_b = fm_b.sum(-1).clamp_max(4)
        top4_hits += int(hit_b.sum().item())
        top4_tot += int(need_b.sum().item())
    return dict(
        top4_recall=round(top4_hits / max(1, top4_tot), 4),
        sal_fact_p50_95_99=q3(sf),
        sal_filler_p50_95_99=q3(sfl),
        p99_filler=round(float(np.percentile(np.asarray(sfl), 99)), 4),
        p50_fact=round(float(np.percentile(np.asarray(sf), 50)), 4),
    )


@torch.no_grad()
def gate1a_recall_l1k_sal_audit(model, tok):
    sf, sfl = [], []
    for lbl, rows in recall.conditions(tok, count=16):
        if lbl != "neutral_L1024":
            continue
        for st in range(0, len(rows), 8):
            batch = rows[st:st + 8]
            x = torch.as_tensor([r[0] for r in batch], dtype=torch.long, device="cuda")
            sl = get_sal_logits_forward(model, x, wb=model.wb)
            # First wb block contains the planted needle; middle blocks are neutral filler
            sf.extend(sl[:, :model.wb].max(dim=-1).values.cpu().tolist())
            sfl.extend(sl[:, 2 * model.wb:-model.wb].reshape(-1).cpu().tolist())
    return dict(
        l1k_needle_max_p50_95_99=q3(sf),
        l1k_filler_p50_95_99=q3(sfl),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="exp_2b/ckpts/g30_2b.pt")
    ap.add_argument("--out-ckpt", default="exp_r10/ckpts/r10_s1a_sel.pt")
    ap.add_argument("--out-json", default="exp_r10/results_gate1a.json")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=1409)
    ap.add_argument("--broken", action="store_true")
    args = ap.parse_args()

    if args.broken:
        g = OkGate(expected_cases=["gate1a"], cell_key=lambda k: k, name="stage1a_broken")
        g.err("gate1a", RuntimeError("intentional --broken self-test"))
        g.verify()
        die("GATE_DIRTY stage1a_broken (expected exit 3)")

    # Patch writer to prio_decay=0.9999 everywhere inside camrec
    camrec.triton_cam_write_g30 = triton_cam_write_r10

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model = camrec.RecCam(wb=128, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
    model.load_state_dict(ck.get("model", ck), strict=False)
    model = model.to("cuda")
    model.CHUNK = 512

    # Freeze EVERYTHING except cam.salience_proj
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("cam.salience_proj."))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["cam.salience_proj.weight", "cam.salience_proj.bias"], f"unexpected trainable: {trainable}"
    model.train()

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.0,
    )

    print(f"STAGE1A START init={args.init} md5={md5_file(args.init)} trainable={trainable} "
          f"margin={args.margin} prio_decay=0.9999 wb=128 max_steps={args.max_steps}", flush=True)

    # Set eval/train mode: keep backbone frozen/eval (still runs cleanly)
    t0 = time.perf_counter()
    early_stopped = False
    final_step = 0
    for step in range(1, args.max_steps + 1):
        final_step = step
        N = random.choice([1, 2, 4, 8, 16])
        if N <= 4:
            L = random.choice([2048, 4096])
            d = random.choice([512, 1024]) if L == 2048 else random.choice([1024, 2048, 3072])
        elif N == 8:
            L = 4096
            d = random.choice([512, 1024, 2048])
        else:
            L = 4096
            d = random.choice([512, 1024, 1536])
        rows = df.rows(L, args.batch, N, d, args.seed + step * 37)
        x = torch.as_tensor([r[0] for r in rows], dtype=torch.long, device="cuda")
        pres = [r[3] for r in rows]

        opt.zero_grad(set_to_none=True)
        # Forward salience logits with grad enabled on salience_proj only
        sl = get_sal_logits_forward(model, x, wb=model.wb)
        fm, flm = extract_fact_and_filler_masks(x, pres, wb=model.wb)

        s_fact = sl[fm]
        s_fill = sl[flm]
        l_margin = F.relu(args.margin - s_fact).mean() + F.relu(args.margin + s_fill).mean()

        # Also block-wise top-4 ranking loss (BCE pushing fact tokens > block max filler)
        B_, T_ = x.shape
        nb = T_ // model.wb
        sl_b = sl[:, :nb * model.wb].view(B_, nb, model.wb)
        fm_b = fm[:, :nb * model.wb].view(B_, nb, model.wb)
        has_f = fm_b.any(dim=-1)
        if has_f.any():
            sl_f = sl_b[has_f]
            tg_f = fm_b[has_f].float()
            l_rank = F.binary_cross_entropy_with_logits(sl_f, tg_f)
        else:
            l_rank = sl.sum() * 0.0

        loss = l_margin + 0.5 * l_rank
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.cam.salience_proj.parameters(), 1.0))

        # Hard stray-grad check
        stray = [n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
        if stray:
            die(f"STRAY GRAD on frozen params: {stray[:5]}")

        # Cosine LR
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
            print(f"s1a step={step:03d}/{args.max_steps} N={N:<2d} L={L} loss={float(loss):.4f} "
                  f"mrg={float(l_margin):.4f} rnk={float(l_rank):.4f} top4={t4_rec:.4f} "
                  f"f_p50={p50_f:+.2f} fl_p99={p99_fl:+.2f} sal_b={sal_b:+.3f} sal_wn={sal_wn:.3f} "
                  f"grad={gnorm:.3f} sec={time.perf_counter()-t0:.1f}", flush=True)
            if step >= 50 and t4_rec >= 0.99 and p99_fl <= -2.0:
                print(f"EARLY_STOP s1a at step={step} (top4={t4_rec:.4f}, fl_p99={p99_fl:+.2f})", flush=True)
                early_stopped = True
                break

    # ===== GATE 1A AUDIT =====
    print("\n===== GATE 1A AUDIT =====", flush=True)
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
    print(f"  Recall L1024:      needle_max={l1k_audit['l1k_needle_max_p50_95_99']} "
          f"filler={l1k_audit['l1k_filler_p50_95_99']}", flush=True)
    print(f"  Val-Dev 64-doc:    overall={nat_audit['overall']:.4f} (<= 3.015? {pass_ov}) "
          f"4k-8k={nat_audit['bin_4k_8k']:.4f} 16k-32k={nat_audit['bin_16k_32k']:.4f} "
          f"p_sink={nat_audit['mean_p_sink']:.4f} frac(top4>0.1)={nat_audit['frac_top4_gt_01']:.4f} "
          f"nat_sal={nat_audit['nat_sal_p50_95_99']}", flush=True)
    print(f"  GATE1A_VERDICT:    PASS={gate_pass}", flush=True)

    # Save checkpoint (compatible with camrec.load)
    out_ck = Path(args.out_ckpt)
    out_ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "wb": 128,
        "vocab_ptr": False,
        "theta_admit": 0.0,
        "anchor": 0,
        "key_at_name": 0,
        "prio_decay": 0.9999,
        "stage": "s1a_sel",
        "step": final_step,
        "gate1a_pass": gate_pass,
    }, out_ck)

    res = dict(
        init=args.init,
        out_ckpt=str(out_ck),
        out_md5=md5_file(out_ck),
        steps=final_step,
        early_stopped=early_stopped,
        sal_b=sal_b,
        sal_wn=sal_wn,
        prio_decay=0.9999,
        multifact=mf_audit,
        recall_l1k=l1k_audit,
        natural=nat_audit,
        gate1a_pass=gate_pass,
        pass_overall_le_3015=pass_ov,
        pass_p99_filler_le_m2=pass_fl,
        total_sec=round(time.perf_counter() - t0, 1),
    )
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    gate = OkGate(expected_cases=["gate1a"], cell_key=lambda k: k, name="stage1a_sel")
    gate.ok("gate1a", res)
    gate.verify()
    assert gate.n_err == 0
    print(f"STAGE1A_DONE ckpt={out_ck} md5={res['out_md5']} PASS={gate_pass}", flush=True)
    return 0 if gate_pass else 2


if __name__ == "__main__":
    sys.exit(main())
