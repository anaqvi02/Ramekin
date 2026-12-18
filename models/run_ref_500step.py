"""Run 500-step unmodified g2.5_b reference (seed=1409, exact train_g25_wave3 protocol) and save ref_500step.json."""
import json, math, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/work/ah2naqvi/caldera/b7")
from nicefish_g2_5 import CAP, NicefishG2_5_b, max_dff_for_arm
from unique_story_stream import UniqueStoryStream

BUDGET = 100_000_000


def lr_at(step, seen, base=6e-4, budget=BUDGET, warmup=500, floor=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, seen / budget))))


def main():
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    torch.set_float32_matmul_precision("highest")
    rng = random.Random(1409)

    pack = Path("/work/ah2naqvi/caldera/datasets/packed-v1")
    stream = UniqueStoryStream(pack, 64)
    idf_prior = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    d_ff, nparam = max_dff_for_arm(NicefishG2_5_b)
    m_raw = NicefishG2_5_b(d_ff=d_ff, flex=True, use_compile=True, idf_prior=idf_prior).to(dev)
    fwd = m_raw

    weights = {id(mod.weight) for mod in m_raw.modules() if isinstance(mod, torch.nn.Linear)}
    g_decay, g_nodecay = [], []
    for w in m_raw.parameters():
        (g_decay if (w.ndim >= 2 and id(w) in weights) else g_nodecay).append(w)
    opt = torch.optim.AdamW(
        [dict(params=g_decay, weight_decay=0.1), dict(params=g_nodecay, weight_decay=0.0)],
        lr=6e-4, betas=(0.9, 0.95), fused=True,
    )

    tbptt_state = None
    seen = 0
    records = {}
    t0 = time.perf_counter()
    clamp_count = 0

    for step in range(500):
        lr = lr_at(step, seen)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        x_full, labels_full, n_full = stream.draw(BUDGET - seen)
        xb = x_full.to(dev, non_blocking=True)
        yb = labels_full.to(dev, non_blocking=True)

        use_state = None
        if tbptt_state is not None:
            p_reset = 0.50 - 0.30 * min(1.0, seen / BUDGET)
            if rng.random() >= p_reset:
                use_state = tbptt_state
        clamp_w16 = (rng.random() < 0.20)
        if clamp_w16:
            clamp_count += 1

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bm = m_raw.make_block_mask(xb, clamp_w16=clamp_w16)
            logits = fwd(xb, bm, tbptt_state=use_state, clamp_w16=clamp_w16)[:, 15:-1]
            tbptt_state = m_raw._next_tbptt
            aux = 0.1 * m_raw.stats["diffuse_loss"] + m_raw.stats["repel_loss"]

        ce_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), yb.reshape(-1), ignore_index=-100, reduction="sum")
        ce_scaled = ce_sum * (1.0 / max(1, n_full))
        (ce_scaled + aux).backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(m_raw.parameters(), 1.0).item())
        opt.step()
        seen += n_full
        s1 = step + 1
        if s1 in (1, 10, 50, 100, 250, 500):
            st = m_raw.stats
            rec = dict(
                step=s1, seen=seen, nll=ce_sum.item() / max(1, n_full),
                gnorm=gnorm, pos_disp=float(st["pos_disp"]), tau_mean=float(st["tau_mean"]),
                p_write=float(st["p_write"]), clamp_count=clamp_count,
                elapsed_s=time.perf_counter() - t0,
            )
            records[str(s1)] = rec
            print(f"[REF step {s1:3d}] NLL={rec['nll']:.5f} gnorm={gnorm:.3f} pos_disp={rec['pos_disp']:.4f} tau={rec['tau_mean']:.4f} p_write={rec['p_write']:.5f} clamps={clamp_count} t={rec['elapsed_s']:.1f}s", flush=True)

    out_path = Path(__file__).resolve().parent / "ref_500step.json"
    out_path.write_text(json.dumps(records, indent=2))
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
