"""Exact CUDA-event per-module breakdown of compiled g2.5_b (B=64, T=256)."""
import sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b

dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name())
idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
m = NicefishG2_5_b(d_ff=1072, flex=True, use_compile=True, idf_prior=idf).to(dev)
compiled_flex = torch.compile(flex_attention)

# Wrap _swa to use compiled_flex (matching compiled training)
import nicefish_g2_5 as nf
def fast_swa(layer, x, mask, kv1, idx, block_mask=None):
    b, n, d = x.shape
    a = m._filter(layer.canon_a, layer.an(x), mask)
    z = m._filter(layer.canon_b, layer.qkv(a), mask).view(b, n, 24, 64).transpose(1, 2)
    q, k, v = z[:, :8], z[:, 8:16], z[:, 16:]
    if idx == 0: kv1 = (k, v)
    else:
        k = torch.lerp(k, kv1[0], m.key_logits[idx - 1].sigmoid().to(k.dtype))
        v = torch.lerp(v, kv1[1], layer.vgate(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(v.dtype))
    cos, sin = m.cos[:n].to(q.dtype), m.sin[:n].to(q.dtype)
    q = nf.rotate((F.rms_norm(q.float(), (64,), eps=1e-6) * layer.qk_gain[0]).to(q.dtype), cos, sin)
    k = nf.rotate((F.rms_norm(k.float(), (64,), eps=1e-6) * layer.qk_gain[1]).to(k.dtype), cos, sin)
    q = q * torch.exp(-layer.log_temp).to(q.dtype)[None, :, None, None]
    o, lse = compiled_flex(q, k, v, block_mask=block_mask, return_lse=True)
    lse = lse.reshape(b, 8, n)
    o = o * torch.sigmoid(lse.float() - layer.sink.float().reshape(1, -1, 1)).unsqueeze(-1).to(o.dtype)
    o = o * layer.g1(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
    return layer.attn_out(o.transpose(1, 2).reshape(b, n, d)), kv1

m._swa = fast_swa

times = {k: 0.0 for k in ["mHC", "SWA", "SpatialCortex", "CAM_write", "CAM_read", "CE", "BWD", "AdamW", "Total"]}
orig_route, orig_swa = m._route, m._swa
orig_cw, orig_cr = m.cortex.write_blocks, m.cortex.read
orig_dw, orig_dr = m.cam.write_sequence, m.cam.read_causal

def wrap(name, fn):
    def f(*a, **kw):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn(*a, **kw)
        e.record()
        ev_pairs.append((name, s, e))
        return out
    return f

m._route = wrap("mHC", orig_route)
m._swa = wrap("SWA", orig_swa)
m.cortex.write_blocks = wrap("SpatialCortex", orig_cw)
m.cortex.read = wrap("SpatialCortex", orig_cr)
m.cam.write_sequence = wrap("CAM_write", orig_dw)
m.cam.read_causal = wrap("CAM_read", orig_dr)

opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True)
x = torch.randint(3, 4096, (64, 256), device=dev)
y = torch.randint(3, 4096, (64, 240), device=dev)
bm = m.make_block_mask(x, clamp_w16=False)

for it in range(13):
    ev_pairs = []
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z = m(x, bm, clamp_w16=False)[:, 15:-1]
        s_ce, e_ce = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ce.record()
        loss = F.cross_entropy(z.reshape(-1, 4096).float(), y.reshape(-1))
        e_ce.record()
        ev_pairs.append(("CE", s_ce, e_ce))
        aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
    s_b, e_b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s_b.record()
    (loss + aux).backward()
    e_b.record()
    ev_pairs.append(("BWD", s_b, e_b))
    s_o, e_o = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s_o.record()
    opt.step()
    e_o.record()
    ev_pairs.append(("AdamW", s_o, e_o))
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if it >= 3:
        times["Total"] += dt_ms
        for nm, s, e in ev_pairs:
            times[nm] += s.elapsed_time(e)

N = 10.0
tot = times["Total"] / N
print(f"\n=== Exact CUDA-Event Breakdown (B=64, T=256, {16384*1000/tot:.0f} tok/s, {tot:.2f} ms/step) ===")
known_fwd = sum(times[k] / N for k in ["mHC", "SWA", "SpatialCortex", "CAM_write", "CAM_read", "CE"])
bwd_ms = times["BWD"] / N
opt_ms = times["AdamW"] / N
other_ms = tot - (known_fwd + bwd_ms + opt_ms)
for k in ["BWD", "CAM_write", "SpatialCortex", "SWA", "mHC", "CAM_read", "CE", "AdamW"]:
    v = times[k] / N
    print(f"  {k:<16}: {v:7.2f} ms ({100*v/tot:5.1f}%)")
print(f"  {'SwiGLU/MLP/Gap':<16}: {other_ms:7.2f} ms ({100*other_ms/tot:5.1f}%)")
