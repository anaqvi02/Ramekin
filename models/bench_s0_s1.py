"""Stage 0 Baseline vs Stage 1 (Triton mHC) + Stage 4 (Triton CE) benchmark at (64, 256)."""
import statistics as st, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b
from triton_mhc import triton_route
from triton_ce import triton_cross_entropy
from parity_gate import run_parity


def make_ce_mhc_model(state, idf, dev):
    m = NicefishG2_5_b(d_ff=1072, flex=False, use_compile=False, idf_prior=idf).to(dev)
    m.load_state_dict(state)
    m._route = triton_route
    return m, m, None


def run_bench(label, use_triton_mhc=False, use_triton_ce=False):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = NicefishG2_5_b(d_ff=1072, flex=True, use_compile=True, idf_prior=idf).to(dev)
    if use_triton_mhc:
        m._route = triton_route
    fwd = torch.compile(m)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True)
    x = torch.randint(3, 4096, (64, 256), device=dev)
    y = torch.randint(3, 4096, (64, 240), device=dev)
    bm = m.make_block_mask(x, clamp_w16=False)

    def step(tb=None):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = fwd(x, bm, tbptt_state=tb, clamp_w16=False)[:, 15:-1]
            if use_triton_ce:
                loss = triton_cross_entropy(z, y, scale=1.0 / (64 * 240))
            else:
                loss = F.cross_entropy(z.reshape(-1, 4096).float(), y.reshape(-1))
            aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        (loss + aux).backward()
        opt.step()
        return m._next_tbptt

    tb = None
    for _ in range(8):
        tb = step(tb)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ms = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            tb = step(tb)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) / 30.0 * 1000.0)
    pk = torch.cuda.max_memory_allocated() / 2**30
    print(f"[{label}] 64x256: {st.mean(ms):.2f} ± {st.stdev(ms):.2f} ms/step | {16384*1000/st.mean(ms):.0f} tok/s | peak={pk:.2f} GiB", flush=True)
    del m, fwd, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name())
    # Parity check for Triton CE
    x = torch.randn(4, 31, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(0, 4096, (4, 31), device="cuda")
    y[0, 0] = -100
    l_ref = F.cross_entropy(x.float().view(-1, 4096), y.view(-1), ignore_index=-100, reduction="sum") / 123.0
    l_ref.backward()
    g_ref = x.grad.detach().clone()
    x.grad = None
    l_tri = triton_cross_entropy(x, y, scale=1.0 / 123.0)
    l_tri.backward()
    g_tri = x.grad.detach().clone()
    print(f"[Triton_CE BF16] loss_diff={abs(l_ref.item()-l_tri.item()):.2e} | grad_rel={(g_tri-g_ref).float().norm()/g_ref.float().norm():.2e}", flush=True)

    run_bench("Stage0_Baseline", use_triton_mhc=False, use_triton_ce=False)
    run_bench("Stage1_Triton_mHC", use_triton_mhc=True, use_triton_ce=False)
    run_bench("Stage1+4_Triton_mHC_CE", use_triton_mhc=True, use_triton_ce=True)
