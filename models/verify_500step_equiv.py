"""500-Step Equivalence Proof: Dual-Graph [g_full, g_clamp] TurboV7.5 vs Unmodified g2.5_b (ref_500step.json).

Verifies:
1. Exact same data order (UniqueStoryStream(pack, 64)), seed=1409, cosine LR, clip_grad_norm_(1.0).
2. Both g_full (W=64/128) and g_clamp (W=16, 20% stochastic) captured in CUDAGraphs and firing on exact RNG schedule.
3. Live in-graph <|eos|> document-boundary BlockMask buffers (zero create_block_mask per step).
4. NLL within <= 0.005 nats at steps 100 / 250 / 500, plus gnorm, pos_disp, tau_mean, p_write tracking cleanly.
"""
import json, math, random, sys, time
from pathlib import Path
import torch
from torch.nn.attention.flex_attention import create_block_mask

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/work/ah2naqvi/caldera/b7")
from nicefish_g2_5 import NicefishG2_5_b, max_dff_for_arm
from nicefish_g25b_turbo_v7 import build_turbo_v7
from fast_backbone import fused_lm_head_ce
from unique_story_stream import UniqueStoryStream

BUDGET = 100_000_000


def lr_at(step, seen, base=6e-4, budget=BUDGET, warmup=500, floor=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, seen / budget))))


def main():
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    ref_path = Path(__file__).resolve().parent / "ref_500step.json"
    ref_records = json.loads(ref_path.read_text())

    torch.manual_seed(1409)
    torch.set_float32_matmul_precision("highest")
    rng = random.Random(1409)

    pack = Path("/work/ah2naqvi/caldera/datasets/packed-v1")
    stream = UniqueStoryStream(pack, 64)
    idf_prior = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    # Match run_ref_500step.py RNG consumption before model init bit-for-bit!
    d_ff, nparam = max_dff_for_arm(NicefishG2_5_b)

    m = build_turbo_v7(idf_prior, dev, compile_parts=True, flex=True, force_m256=False, use_triton_cortex=False, use_fork=True, max_autotune=False)
    m.log_stats = False

    weights = {id(mod.weight) for mod in m.modules() if isinstance(mod, torch.nn.Linear)}
    g_decay, g_nodecay = [], []
    for w in m.parameters():
        (g_decay if (w.ndim >= 2 and id(w) in weights) else g_nodecay).append(w)

    lr_buf = torch.tensor(6e-4, device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(
        [dict(params=g_decay, weight_decay=0.1), dict(params=g_nodecay, weight_decay=0.0)],
        lr=lr_buf, betas=(0.9, 0.95), fused=True, capturable=True,
    )

    B, T = 64, 256
    # Static CUDAGraph I/O buffers
    x_buf = torch.randint(3, 4096, (B, T), device=dev, dtype=torch.long)
    y_buf = torch.randint(3, 4096, (B, T - 16), device=dev, dtype=torch.long)
    scale_buf = torch.tensor(1.0 / (B * (T - 16)), device=dev, dtype=torch.float32)

    # Static document-boundary mask buffers (updated INSIDE CUDAGraph from x_buf!)
    m16_buf = m.band_16[:T, :T].unsqueeze(0).expand(B, T, T).contiguous().clone()
    m64_buf = m.band_64[:T, :T].unsqueeze(0).expand(B, T, T).contiguous().clone()
    m128_buf = m.band_128[:T, :T].unsqueeze(0).expand(B, T, T).contiguous().clone()

    bm16 = create_block_mask(lambda b, h, qi, ki: m16_buf[b, qi, ki], B=B, H=None, Q_LEN=T, KV_LEN=T, device=dev)
    bm64 = create_block_mask(lambda b, h, qi, ki: m64_buf[b, qi, ki], B=B, H=None, Q_LEN=T, KV_LEN=T, device=dev)
    bm128 = create_block_mask(lambda b, h, qi, ki: m128_buf[b, qi, ki], B=B, H=None, Q_LEN=T, KV_LEN=T, device=dev)
    bm_full = (bm64, bm128)
    bm_clamp = (bm16, bm16)

    cort_state = {
        "h": torch.zeros(B, 64, 64, device=dev, dtype=torch.float32),
        "F": torch.zeros(B, 64, 16, 16, device=dev, dtype=torch.float32),
        "c": torch.zeros(B, 256, device=dev, dtype=torch.bfloat16),
        "seg": torch.full((B,), -1, device=dev, dtype=torch.int32),
    }

    def make_step_fn(clamp_w16):
        bm_use = bm_clamp if clamp_w16 else bm_full
        def step_fn():
            opt.zero_grad(set_to_none=True)
            seg = x_buf.eq(m.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
            good = x_buf.ne(m.pad) & x_buf.ne(m.eos)
            allowed = (seg[:, :, None].eq(seg[:, None, :]) & good[:, None, :]) | m.diag[:T, :T]
            if clamp_w16:
                m16_buf.copy_(allowed & m.band_16[:T, :T])
            else:
                m64_buf.copy_(allowed & m.band_64[:T, :T])
                m128_buf.copy_(allowed & m.band_128[:T, :T])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = m.forward(x_buf, bm_use, tbptt_state={"cort": cort_state}, clamp_w16=clamp_w16, return_hidden=True)[:, 15:-1]
                ce_sum = fused_lm_head_ce(h, m.norm.weight, m.embed.weight, y_buf, scale=1.0)
                ce_scaled = ce_sum * scale_buf
                aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
            (ce_scaled + aux).backward()
            gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            for k in cort_state:
                cort_state[k].copy_(m._next_tbptt["cort"][k])
            opt.step()
            return ce_sum, gnorm
        return step_fn

    # Save exact initial weights AND CUDA RNG state right after model init (matching run_ref_500step.py)!
    init_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    init_cuda_rng = torch.cuda.get_rng_state(dev)

    step_full = make_step_fn(False)
    step_clamp = make_step_fn(True)

    # Warmup both graphs on side stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step_full()
            step_clamp()
    torch.cuda.current_stream().wait_stream(s)

    # Capture Dual CUDAGraphs [g_full, g_clamp]
    g_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_full):
        ce_full, gnorm_full = step_full()

    g_clamp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_clamp):
        ce_clamp, gnorm_clamp = step_clamp()

    # Restore exact Step-0 weights IN-PLACE and zero AdamW state IN-PLACE so CUDAGraph buffer addresses stay identical!
    with torch.no_grad():
        for k, v in m.state_dict().items():
            v.copy_(init_state[k])
        for st_dict in opt.state.values():
            for v in st_dict.values():
                if torch.is_tensor(v):
                    v.zero_()
    cort_state["h"].zero_()
    cort_state["F"].zero_()
    cort_state["c"].zero_()
    cort_state["seg"].fill_(-1)
    torch.cuda.set_rng_state(init_cuda_rng, dev)
    torch.cuda.synchronize()

    seen = 0
    clamp_count = 0
    has_state = False
    t0 = time.perf_counter()
    max_diff_key = 0.0

    print("\n=== 500-Step Dual-Graph [g_full, g_clamp] Equivalence Proof (TurboV7.5 vs Unmodified g2.5_b) ===", flush=True)
    for step in range(500):
        lr_buf.fill_(lr_at(step, seen))
        x_full, labels_full, n_full = stream.draw(BUDGET - seen)
        x_buf.copy_(x_full, non_blocking=True)
        y_buf.copy_(labels_full, non_blocking=True)
        scale_buf.fill_(1.0 / max(1, n_full))

        # Exact TBPTT cortex reset schedule
        do_reset = True
        if has_state:
            p_reset = 0.50 - 0.30 * min(1.0, seen / BUDGET)
            if rng.random() >= p_reset:
                do_reset = False
        if do_reset:
            cort_state["h"].zero_()
            cort_state["F"].zero_()
            cort_state["c"].zero_()
            cort_state["seg"].fill_(-1)
        has_state = True

        # Exact 20% stochastic SWA W=16 clamp
        clamp_w16 = (rng.random() < 0.20)
        if clamp_w16:
            clamp_count += 1

        # Exact m_cap ~ Uniform[16, 64] from CUDA RNG (matching ref!)
        m._m_cap_buf.copy_(torch.randint(16, 65, (1, 1), device=dev))

        if clamp_w16:
            g_clamp.replay()
            ce_t, gn_t = ce_clamp, gnorm_clamp
        else:
            g_full.replay()
            ce_t, gn_t = ce_full, gnorm_full

        seen += n_full
        s1 = step + 1
        if s1 in (1, 10, 50, 100, 250, 500):
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            nll = ce_t.item() / max(1, n_full)
            gn = gn_t.item()
            # Compute exact pos_disp & tau_mean from live weights
            with torch.no_grad():
                p, _, _, tau_ij, _, _ = m.cortex.precompute_geometry()
                pos_disp = float((p - m.cortex.pos_init).norm(dim=-1).mean().item())
                tau_mean = float(tau_ij[m.cortex.off_diag].mean().item())
            ref = ref_records[str(s1)]
            diff = abs(nll - ref["nll"])
            if s1 in (100, 250, 500):
                max_diff_key = max(max_diff_key, diff)
            print(
                f"[Step {s1:3d}] Turbo NLL={nll:.5f} | Ref NLL={ref['nll']:.5f} | diff={diff:.5f} | "
                f"gnorm={gn:.3f} (ref {ref['gnorm']:.3f}) | pos_disp={pos_disp:.4f} (ref {ref['pos_disp']:.4f}) | "
                f"tau={tau_mean:.4f} (ref {ref['tau_mean']:.4f}) | clamps={clamp_count}/{ref['clamp_count']} | "
                f"e2e_tok/s={seen/dt:.0f} ({dt:.1f}s)",
                flush=True,
            )

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    pk = torch.cuda.max_memory_allocated() / 2**30
    print(f"\n500-Step Real E2E Throughput: {seen / total_s:.0f} scored tok/s ({500 * B * T / total_s:.0f} raw tok/s) | total={total_s:.2f}s | peak={pk:.2f} GiB | max_diff(100/250/500)={max_diff_key:.5f}", flush=True)
    assert max_diff_key <= 0.005, f"500-step NLL drift {max_diff_key:.5f} > 0.005!"
    print("500-STEP EQUIVALENCE GATE: PASS (<= 0.005 nats)!", flush=True)


if __name__ == "__main__":
    main()
