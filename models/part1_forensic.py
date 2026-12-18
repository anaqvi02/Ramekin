"""Part 1: TBPTT row-continuity bug check, O(1) streaming check, and 64-object rescue diagnostic on frozen g2.5_b."""
import gc, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/work/ah2naqvi/caldera")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "b7"))

from nicefish_g2_5 import DH, NicefishG2_5_b, safe_l2_norm
from streaming_eval import Stream
from probes import capacity, enc, scores
from contiguous_stream import ContiguousChunkStream
from unique_story_stream import UniqueStoryStream


def extend_ctx(m, length, dev):
    if m.diag.size(0) >= length:
        return
    pos = torch.arange(length, device=dev)
    lag = pos[:, None] - pos[None, :]
    m.diag = torch.eye(length, dtype=torch.bool, device=dev)
    m.band_16 = (lag >= 0) & (lag < 16)
    m.band_64 = (lag >= 0) & (lag < 64)
    m.band_128 = (lag >= 0) & (lag < 128)
    ang = pos[:, None] * 10000 ** (-torch.arange(0, DH, 2, device=dev) / DH)
    m.cos, m.sin = ang.cos(), ang.sin()


def check_tbptt_bug():
    print("\n=== 1. TBPTT ROW-CONTINUITY BUG CHECK ===")
    pack = ROOT / "datasets/packed-v1"
    u = UniqueStoryStream(pack, 64)
    prev_seg_end = None
    cross_story_leaks = 0
    total_pairs = 0
    for step in range(20):
        x, _, _ = u.draw(100_000_000 - u.cursor)
        seg = x.eq(2).to(torch.int32).cumsum(1)
        if prev_seg_end is not None:
            # In g2.5/g2.6, seg starts at 0 on every batch, so if prev batch ended with seg==0 (no EOS)
            # and next batch starts with seg==0, cortex thinks same_b0=True across unrelated shuffled rows!
            leaks = (prev_seg_end == 0) & (seg[:, 0] == 0)
            cross_story_leaks += int(leaks.sum().item())
            total_pairs += x.size(0)
        prev_seg_end = seg[:, -1]
    print(f"UniqueStoryStream silent cross-story carry (seg_end==0 & next_seg_0==0): {cross_story_leaks}/{total_pairs} ({100*cross_story_leaks/total_pairs:.1f}%)")

    cs = ContiguousChunkStream(pack, batch=8, chunk=512)
    prev_end_doc = None
    eos_breaks_ok = True
    for c in range(16):
        x, y, seg, prev_seg = cs.draw_chunk()
        if prev_end_doc is not None:
            assert torch.equal(prev_seg, prev_end_doc), "Contiguous stream doc_id mismatch across chunk boundary!"
        # Verify strictly monotonic & increments iff x == 2 (EOS)
        inc = torch.cat([(seg[:, :1] - prev_seg[:, None]), seg[:, 1:] - seg[:, :-1]], dim=1)
        eos_breaks_ok &= bool(torch.equal(inc, x.eq(2).to(torch.int32)))
        prev_end_doc = seg[:, -1]
    assert eos_breaks_ok
    print("ContiguousChunkStream 8x8192 (16x512 chunks): doc_id continuity & strict EOS-only reset VERIFIED PASS")


@torch.no_grad()
def check_streaming_o1(m):
    print("\n=== 2. O(1) STREAMING VRAM CHECK (frozen g2.5_b) ===")
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        s = Stream(m)
        s.capture(torch.full((1, 16), 5, device="cuda"))
        s.reset()
        block = torch.arange(16, device="cuda")[None] + 10
        peaks = {}
        for n in (8192, 32768, 131072):
            s.reset()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(n // 16):
                z = s.step(block)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            pk = torch.cuda.max_memory_allocated()
            peaks[n] = pk
            print(f"L={n:>6}: peak={pk} bytes ({pk/1024**2:.2f} MiB) | tok/s={n/dt:.1f}")
        assert max(peaks.values()) - min(peaks.values()) < 1024**2
    del s
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def trace_write_and_read(m, x, t_star):
    """Run forward on [B, T] (padded to 16), capturing exact slot provenance & read stats at query token."""
    cam = m.cam
    orig_write = cam.write_sequence
    orig_read = cam.read_causal
    cap = {"attn": [], "sims": [], "V_snaps": None}

    def wrap_write(hx, x_emb, ids, state=None, segments=None, seg_mask=None):
        B, T, _ = hx.shape
        h = cam.w_norm(hx)
        k = cam.compute_write_key(h, x_emb, ids, seg_mask=seg_mask)
        v = cam.v_proj(h)
        sal = torch.sigmoid(cam.salience_proj(h)).squeeze(-1)
        nb = T // cam.block_size
        if segments is None:
            segments = torch.zeros((B, T), device=hx.device, dtype=torch.long)
        seg = segments.view(B, nb, cam.block_size)
        prev = torch.cat([segments[:, :1], seg[:, :-1, -1]], 1)
        elig = seg == seg[:, :, -1:]
        sb = sal.view(B, nb, cam.block_size).masked_fill(~elig, -1.0)
        _, top_idx = torch.topk(sb, cam.top_k, dim=-1)
        top_idx, _ = torch.sort(top_idx, dim=-1)
        valid = elig.gather(2, top_idx)
        idx = (top_idx + torch.arange(nb, device=hx.device)[None, :, None] * cam.block_size).flatten(1)
        slots = torch.arange(cam.n_slots, device=hx.device)
        st = cam.init_state(B, hx.device, hx.dtype)
        K, V, used, prio = st["K"], st["V"], st["used"], st["prio"]
        K_snaps, V_snaps, used_snaps, alphas, admits = [], [], [], [], []
        keys = k.gather(1, idx.unsqueeze(-1).expand(-1, -1, k.size(-1))).unbind(1)
        vals = v.gather(1, idx.unsqueeze(-1).expand(-1, -1, v.size(-1))).unbind(1)
        gates = sal.unsqueeze(-1).gather(1, idx.unsqueeze(-1)).unbind(1)
        for b in range(nb):
            K_snaps.append(K); V_snaps.append(V); used_snaps.append(used)
            ret = (seg[:, b, -1] == prev[:, b])[:, None]
            K = K.masked_fill(~ret[:, :, None], 0); V = V.masked_fill(~ret[:, :, None], 0)
            used = used.masked_fill(~ret, 0); prio = prio.masked_fill(~ret, 0.0)
            for j in range(cam.top_k):
                ii = b * cam.top_k + j
                kt, vt, pt = keys[ii], vals[ii], gates[ii]
                live = valid[:, b, j, None]
                sim_h = cam._mh_cosine_per_head(kt, K)
                sim = sim_h.mean(-1)
                occ = used >= 0.5
                s_star, _ = sim.masked_fill(~occ, -1e4).max(-1, keepdim=True)
                phi_hit = torch.sigmoid(16.0 * (s_star - cam.theta_hit))
                w_hit = F.softmax(sim.masked_fill(~occ, -1e4) * 50.0, dim=-1)
                prio_occ = prio.clone()
                m_min = prio_occ.argmin(-1, keepdim=True)
                p_min = prio_occ.gather(1, m_min)
                phi_admit = (1.0 - phi_hit) * torch.sigmoid(20.0 * (pt.float() - p_min - 0.10))
                has_occ = (occ.sum(-1, keepdim=True) > 0).float()
                w_pre = F.softmax(sim_h.masked_fill(~occ.unsqueeze(-1), -1e4) / 0.07, dim=1) * has_occ.unsqueeze(-1)
                v_pre = torch.einsum("bmh,bmhv->bhv", w_pre.detach(), V.float().view(B, cam.n_slots, cam.n_heads, cam.dv_head).detach()).reshape(B, cam.d_v)
                err = (vt.float() - v_pre).norm(-1, keepdim=True) / (vt.float().norm(-1, keepdim=True) + 1e-6)
                phi_admit = phi_admit * torch.sigmoid(12.0 * (err - cam.theta_novel))
                w_adm = (slots == m_min).to(w_hit.dtype)
                alpha = (torch.clamp(phi_hit * w_hit * 0.85 + phi_admit * w_adm, max=1.0) * live).unsqueeze(-1).to(K.dtype)
                admits.append((phi_admit * w_adm * live).detach())
                alphas.append(alpha.detach().squeeze(-1))
                V = (1.0 - alpha) * V + alpha * vt.unsqueeze(1)
                K = (1.0 - alpha) * K + alpha * kt.unsqueeze(1)
                sel = torch.clamp(phi_hit * w_hit + phi_admit * w_adm, max=1.0) * live
                used = torch.clamp(used + (sel > 0.1).float(), max=1.0)
                prio = torch.maximum(prio, sel * pt.float())
        cap["idx"] = idx.view(B, nb, cam.top_k).detach()
        cap["alpha"] = torch.stack(alphas, 1).view(B, nb, cam.top_k, cam.n_slots)
        cap["admit"] = torch.stack(admits, 1).view(B, nb, cam.top_k, cam.n_slots)
        cap["v_init"] = v[:, t_star].detach()
        snaps, new_st, stats = orig_write(hx, x_emb, ids, state=state, segments=segments, seg_mask=seg_mask)
        cap["V_snaps"] = snaps["V"].detach()
        cap["used_snaps"] = snaps["used"].detach()
        return snaps, new_st, stats

    def wrap_read(hx, x_emb, ids, snaps, reader_idx=0, seg_mask=None):
        B, T, _ = hx.shape
        nb = T // cam.block_size
        q = cam.compute_read_query(hx, x_emb, ids, reader_idx, seg_mask=seg_mask)
        sims_h = cam._mh_cosine_per_head(q.view(B, nb, cam.block_size, cam.d_k), snaps["K"])
        occ = snaps["used"][:, :, None, None, :] >= 0.5
        attn_h = F.softmax(sims_h.masked_fill(~occ, -1e4) / 0.07, dim=-1)
        cap["sims"].append(sims_h.detach().reshape(B, T, cam.n_heads, cam.n_slots))
        cap["attn"].append(attn_h.detach().reshape(B, T, cam.n_heads, cam.n_slots))
        return orig_read(hx, x_emb, ids, snaps, reader_idx=reader_idx, seg_mask=seg_mask)

    cam.write_sequence = wrap_write
    cam.read_causal = wrap_read
    try:
        z = m(x)
    finally:
        cam.write_sequence = orig_write
        cam.read_causal = orig_read
    return z, cap


@torch.no_grad()
def run_capacity_forensics(m):
    print("\n=== 3. FROZEN 64-OBJECT CAPACITY & RESCUE DIAGNOSTIC (g2.5_b) ===")
    extend_ctx(m, 1024, "cuda")
    t_star = len(enc("Tom put the ball in the"))  # 6
    assert t_star == 6

    for n_ent in (2, 8, 32, 64):
        rows = capacity(n_ent)
        top4_hits, admit_hits, surv_coeffs = [], [], []
        ranks_l3, ranks_l5, mass_l3, mass_l5, agree_l3, agree_l5 = [], [], [], [], [], []
        base_gaps = []
        for j in range(0, len(rows), 16):
            batch = rows[j : j + 16]
            x = torch.tensor([r[0] for r in batch], device="cuda")
            opts = torch.tensor([r[1:] for r in batch], device="cuda")
            z, cap = trace_write_and_read(m, x, t_star)
            logits = z[:, -1].gather(1, opts)
            base_gaps.extend((logits[:, 0] - logits[:, 1]).tolist())

            q_blk = (x.size(1) - 1) // 16
            q_pos = x.size(1) - 1
            for b in range(len(batch)):
                blk0_idx = cap["idx"][b, 0]
                in_top4 = bool((blk0_idx == t_star).any().item())
                top4_hits.append(in_top4)
                if not in_top4:
                    continue
                k_pos = int((blk0_idx == t_star).nonzero().item())
                alpha_all = cap["alpha"][b, :q_blk].reshape(-1, 256).double()
                s_star = int(alpha_all[k_pos].argmax().item())
                admitted = bool((cap["admit"][b, 0, : k_pos + 1, s_star].max().item() > 0.1) and (cap["used_snaps"][b, q_blk, s_star].item() >= 0.5))
                admit_hits.append(admitted)
                if not admitted:
                    continue
                surv = float(alpha_all[k_pos, s_star] * (1.0 - alpha_all[k_pos + 1 :, s_star]).prod())
                surv_coeffs.append(surv)

                occ = cap["used_snaps"][b, q_blk] >= 0.5
                for r_i, r_list, m_list, a_list in [(0, ranks_l3, mass_l3, agree_l3), (1, ranks_l5, mass_l5, agree_l5)]:
                    sims_q = cap["sims"][r_i][b, q_pos]  # [H, M]
                    attn_q = cap["attn"][r_i][b, q_pos]  # [H, M]
                    # rank of s_star among occupied slots per head (0 = best)
                    s_masked = sims_q.masked_fill(~occ.unsqueeze(0), -1e4)
                    tgt_sim = s_masked[:, s_star : s_star + 1]
                    rnk = (s_masked > tgt_sim).sum(dim=-1).float().mean().item()
                    r_list.append(rnk)
                    m_list.append(attn_q[:, s_star].mean().item())
                    top_slots = s_masked.argmax(dim=-1)
                    a_list.append(float((top_slots == s_star).float().mean().item()))

        sc = scores(base_gaps)
        g2 = np.array(sc["gaps"])
        S = float(((g2[:, 0] + g2[:, 1]) / 2).mean())
        absB = float((np.abs(g2[:, 0] - g2[:, 1]) / 2).mean())
        print(
            f"N_ent={n_ent:>2} | both={sc['both']:>2}/32 ({sc['correct']}/64) | S={S:.3f} | |B|={absB:.3f} | "
            f"top4={sum(top4_hits)}/64 | admit={sum(admit_hits)}/{len(top4_hits)} | surv={np.mean(surv_coeffs):.3f} | "
            f"L3 rank={np.mean(ranks_l3):.2f} mass={np.mean(mass_l3):.3f} top1={np.mean(agree_l3):.3f} | "
            f"L5 rank={np.mean(ranks_l5):.2f} mass={np.mean(mass_l5):.3f} top1={np.mean(agree_l5):.3f}"
        )

    # Rescue interventions at N_ent = 64
    print("\n--- N_ent=64 Zero-Training Rescue Interventions ---")
    rows64 = capacity(64)
    cam = m.cam
    orig_read = cam.read_causal

    for mode in ("baseline", "stored_target", "stored_wrong_matched_norm", "raw_value"):
        gaps = []
        for j in range(0, len(rows64), 16):
            batch = rows64[j : j + 16]
            x = torch.tensor([r[0] for r in batch], device="cuda")
            opts = torch.tensor([r[1:] for r in batch], device="cuda")
            if mode == "baseline":
                z = m(x)
                logits = z[:, -1].gather(1, opts)
                gaps.extend((logits[:, 0] - logits[:, 1]).tolist())
                continue

            # First get slot provenance for this batch
            _, cap = trace_write_and_read(m, x, t_star)
            q_blk = (x.size(1) - 1) // 16
            q_pos = x.size(1) - 1
            B = x.size(0)
            s_targets, s_wrongs = [], []
            for b in range(B):
                blk0_idx = cap["idx"][b, 0]
                if (blk0_idx == t_star).any():
                    k_pos = int((blk0_idx == t_star).nonzero().item())
                    s_t = int(cap["alpha"][b, :q_blk].reshape(-1, 256)[k_pos].argmax().item())
                else:
                    s_t = 0
                occ_slots = (cap["used_snaps"][b, q_blk] >= 0.5).nonzero().flatten().tolist()
                s_w = next((s for s in occ_slots if s != s_t), s_t)
                s_targets.append(s_t)
                s_wrongs.append(s_w)

            def rescue_read(hx, x_emb, ids, snaps, reader_idx=0, seg_mask=None):
                y = orig_read(hx, x_emb, ids, snaps, reader_idx=reader_idx, seg_mask=seg_mask)
                rows_ix = torch.arange(B, device="cuda")
                if mode == "raw_value":
                    v_inj = cap["v_init"]
                elif mode == "stored_target":
                    v_inj = snaps["V"][rows_ix, q_blk, s_targets]
                else:  # stored_wrong_matched_norm
                    vt = snaps["V"][rows_ix, q_blk, s_targets]
                    vw = snaps["V"][rows_ix, q_blk, s_wrongs]
                    v_inj = vw * (vt.norm(dim=-1, keepdim=True) / (vw.norm(dim=-1, keepdim=True) + 1e-6))
                y[:, q_pos] = cam.out_projs[reader_idx](v_inj) * torch.sigmoid(cam.r_gates[reader_idx]).to(y.dtype)
                return y

            cam.read_causal = rescue_read
            try:
                z = m(x)
            finally:
                cam.read_causal = orig_read
            logits = z[:, -1].gather(1, opts)
            gaps.extend((logits[:, 0] - logits[:, 1]).tolist())

        sc = scores(gaps)
        g2 = np.array(sc["gaps"])
        S = float(((g2[:, 0] + g2[:, 1]) / 2).mean())
        absB = float((np.abs(g2[:, 0] - g2[:, 1]) / 2).mean())
        print(f"{mode:<26} | both={sc['both']:>2}/32 ({sc['correct']}/64) | S={S:.3f} | |B|={absB:.3f} | margin={sc['margin']:.3f}")


def main():
    torch.set_float32_matmul_precision("highest")
    check_tbptt_bug()
    p = ROOT / "runs/nicefish_g2_5_b/model.pt"
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha == "1df5bd84ffc763886c837ca087011b039160e21f3826c0efcd95289995c712a2"
    m = NicefishG2_5_b(d_ff=1072, flex=False, use_compile=False).eval().cuda()
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state"])
    check_streaming_o1(m)
    run_capacity_forensics(m)


if __name__ == "__main__":
    main()
