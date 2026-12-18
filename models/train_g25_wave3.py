"""Training harness for Wave 3: nicefish-g2.5_a, nicefish-g2.5_b, nicefish-g2.5_c (all 64x256)."""
import argparse
import hashlib
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/work/ah2naqvi/caldera/b7")
from nicefish_g2_5 import CAP, NicefishG2_5_a, NicefishG2_5_b, NicefishG2_5_c, max_dff_for_arm
from unique_story_stream import UniqueStoryStream

BUDGET = 100_000_000


def lr_at(step, seen, base=6e-4, budget=BUDGET, warmup=500, floor=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, seen / budget))))


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["a", "b", "c"], required=True)
    p.add_argument("--pack", type=Path, default=Path("/work/ah2naqvi/caldera/datasets/packed-v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--flex", action="store_true")
    a = p.parse_args()

    dev = torch.device("cuda")
    prop = torch.cuda.get_device_properties(dev)
    torch.manual_seed(1409)
    torch.set_float32_matmul_precision("highest")
    rng = random.Random(1409)

    stream = UniqueStoryStream(a.pack, 64)
    assert stream.total >= BUDGET

    idf_prior = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    cls = {"a": NicefishG2_5_a, "b": NicefishG2_5_b, "c": NicefishG2_5_c}[a.arm]
    d_ff, nparam = max_dff_for_arm(cls)
    assert nparam <= CAP, (nparam, CAP)
    m_raw = cls(d_ff=d_ff, flex=a.flex, use_compile=True, idf_prior=idf_prior).to(dev)
    fwd = torch.compile(m_raw) if a.compile else m_raw

    weights = {id(mod.weight) for mod in m_raw.modules() if isinstance(mod, torch.nn.Linear)}
    g_decay, g_nodecay = [], []
    for w in m_raw.parameters():
        (g_decay if (w.ndim >= 2 and id(w) in weights) else g_nodecay).append(w)
    opt = torch.optim.AdamW(
        [dict(params=g_decay, weight_decay=0.1), dict(params=g_nodecay, weight_decay=0.0)],
        lr=6e-4, betas=(0.9, 0.95), fused=True,
    )

    contract = dict(
        arm=f"g2.5_{a.arm}", budget=BUDGET, batch=64, bptt=16, lr=6e-4, warmup=500,
        seed=1409, precision="bf16", d_ff=m_raw.d_ff, params=nparam,
    )

    step = seen = 0
    previous = 0.0
    if a.output.exists():
        ck = torch.load(a.output, map_location="cpu", weights_only=True)
        stream = UniqueStoryStream(a.pack, 64, cursor=ck["sampler"])
        m_raw.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        step, seen, previous = ck["step"], ck["sampler"], ck["training_seconds"]
        del ck

    print(json.dumps(dict(device=prop.name, arm=f"g2.5_{a.arm}", params=nparam, slack=CAP - nparam,
                          d_ff=m_raw.d_ff, contract=contract, resumed_at=seen)), flush=True)

    stop = False

    def _handle_sigusr1(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGUSR1, _handle_sigusr1)
    t0 = last = time.perf_counter()
    last_seen = seen

    def save():
        a.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(dict(
            format=f"nicefish-g2.5_{a.arm}:1", state=m_raw.state_dict(), optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(dev),
            step=step, sampler=stream.state_dict(),
            training_seconds=previous + time.perf_counter() - t0,
            contract=contract, scored_training_tokens=seen,
        ), a.output)

    tbptt_state = None
    max_gnorm = 0.0
    while seen < BUDGET and not stop:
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

        clamp_w16 = (a.arm in ("b", "c")) and (rng.random() < 0.20)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bm = m_raw.make_block_mask(xb, clamp_w16=clamp_w16) if a.flex else None
            logits = fwd(xb, bm, tbptt_state=use_state, clamp_w16=clamp_w16)[:, 15:-1]
            tbptt_state = m_raw._next_tbptt
            aux = 0.1 * m_raw.stats["diffuse_loss"] + m_raw.stats["repel_loss"]
            if a.arm == "c" and m_raw._last_r_cam_l5 is not None:
                cam_logits = F.linear(m_raw.norm(m_raw._last_r_cam_l5[:, 15:-1]), m_raw.embed.weight)
                aux_cam = F.cross_entropy(
                    cam_logits.reshape(-1, cam_logits.size(-1)).float(),
                    yb.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ) * (0.1 / max(1, n_full))
                aux = aux + aux_cam

        ce_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), yb.reshape(-1), ignore_index=-100, reduction="sum"
        )
        ce_scaled = ce_sum * (1.0 / max(1, n_full))
        (ce_scaled + aux).backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(m_raw.parameters(), 1.0).item())
        if grad_norm > max_gnorm:
            max_gnorm = grad_norm
        assert math.isfinite(grad_norm) and math.isfinite(float(ce_scaled.item())), f"NaN/Inf at step {step}"
        opt.step()
        seen += n_full
        step += 1

        if step <= 3 or step % 500 == 0 or seen >= BUDGET:
            now = time.perf_counter()
            alloc = torch.cuda.max_memory_allocated(dev) / 2**30
            dt = max(now - last, 1e-6)
            st = m_raw.stats
            print(
                f"Step {step} | NLL {(ce_sum.item() / max(1, n_full)):.5f} | scored {seen} | "
                f"tok/s {(seen - last_seen) / dt:.1f} | GiB {alloc:.2f} | "
                f"pos_disp {st['pos_disp']:.4f} | d_std {st['dist_std']:.4f} | tau {st['tau_mean']:.4f} | "
                f"p_write {st['p_write']:.5f} | occ {st['cam_occ']:.4f} | act {st['active_slots']:.1f} | "
                f"mr {st['match_rate']:.3f} | gnorm {grad_norm:.3f} | max_gnorm {max_gnorm:.3f}",
                flush=True,
            )
            last, last_seen = now, seen
            max_gnorm = 0.0
        if step % 1500 == 0:
            save()

    save()
    sha = hashlib.sha256(a.output.read_bytes()).hexdigest()
    print(f"FINAL arm=g2.5_{a.arm} step={step} seen={seen} sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
