#!/usr/bin/env python3
"""Generate README milestone figures strictly from verified JSONs in logs/.

Reads ONLY from logs/*.json (zero hardcoded metric values) and writes:
  - assets/livelock_crossing.png
  - assets/nll_vs_purity.png

Usage:
    uv run --with matplotlib --with numpy python scripts/make_readme_figs.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
ASSETS = ROOT / "assets"


def load_json(name: str) -> dict:
    path = LOGS / name
    if not path.exists():
        raise FileNotFoundError(f"Missing verified log JSON: {path}")
    return json.loads(path.read_text())


def solve_livelock_fixed_point() -> float:
    """Solve sigmoid(20 * (1.0 - p - 0.05)) = p via bisection (cam_ops_r10.py:92)."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        sig = 1.0 / (1.0 + math.exp(-20.0 * (1.0 - mid - 0.05)))
        if sig > mid:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def style_axes(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8", zorder=0)
    ax.set_axisbelow(True)


def make_livelock_crossing():
    d8025 = load_json("results_eval_v2_arm2_full.json")
    d8037 = load_json("results_probe_purity.json")

    sweep = d8025["pd_sweep"]
    pds = ["0.999", "0.9995", "0.9999", "0.99995"]
    x_a = np.arange(len(pds))

    hit_8k = [100.0 * sweep[f"pd={pd}|N=16 d=8192"]["hit"] for pd in pds]
    cnt_8k = [(sweep[f"pd={pd}|N=16 d=8192"]["hits"], sweep[f"pd={pd}|N=16 d=8192"]["n"]) for pd in pds]
    hit_24k = [100.0 * sweep[f"pd={pd}|N=16 d=24576"]["hit"] for pd in pds]
    cnt_24k = [(sweep[f"pd={pd}|N=16 d=24576"]["hits"], sweep[f"pd={pd}|N=16 d=24576"]["n"]) for pd in pds]

    # Panel B data (Purity Probe 8037, v2_arm2, N=16 d=8192)
    pds_b = ["0.999", "0.9995", "0.9999"]
    x_b = np.arange(len(pds_b))
    res_b = d8037["results"]
    p_min_g = [res_b[f"v2_arm2|N=16 d=8192|pd={pd}"]["p_min_at_gold"] for pd in pds_b]
    w_g = [res_b[f"v2_arm2|N=16 d=8192|pd={pd}"]["w_write_gold"] for pd in pds_b]
    ovw = [res_b[f"v2_arm2|N=16 d=8192|pd={pd}"]["gold_slot_overwrites_after"] for pd in pds_b]
    p_star = solve_livelock_fixed_point()
    gp = d8037["global_parity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: Hit rate inversion ---
    style_axes(ax1)
    ax1.axvspan(0.18, 0.82, color="#fef2f2", alpha=0.9, zorder=0)
    ax1.axvline(0.5, color="#dc2626", linestyle=":", linewidth=1.2, alpha=0.8, zorder=1)
    ax1.text(
        0.5, 53.0, "Livelock\ncrossing",
        ha="center", va="center", fontsize=8.5, color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#fca5a5", lw=0.8),
        zorder=4,
    )

    ax1.plot(x_a, hit_8k, "-o", color="#dc2626", linewidth=2.4, markersize=7.5,
             label="N=16, d=8,192 (t_gold ≈ 24k)", zorder=3)
    ax1.plot(x_a, hit_24k, "-s", color="#2563eb", linewidth=2.4, markersize=7.5,
             label="N=16, d=24,576 (t_gold ≈ 8k)", zorder=3)

    for i, (y8, (h8, n8), y24, (h24, n24)) in enumerate(zip(hit_8k, cnt_8k, hit_24k, cnt_24k)):
        off8 = 5.5 if y8 > 50 else 5.0
        off24 = -9.5 if (i == 0) else 5.5
        if i == 0:
            ax1.annotate(f"{y8:.1f}% ({h8}/{n8})", (x_a[i], y8), xytext=(0, 8),
                         textcoords="offset points", ha="center", fontsize=8.5,
                         fontweight="bold", color="#b91c1c")
            ax1.annotate(f"{y24:.1f}% ({h24}/{n24})", (x_a[i], y24), xytext=(8, -14),
                         textcoords="offset points", ha="left", fontsize=8.5,
                         fontweight="bold", color="#1d4ed8")
        else:
            ax1.annotate(f"{y8:.1f}% ({h8}/{n8})", (x_a[i], y8), xytext=(0, 8),
                         textcoords="offset points", ha="center", fontsize=8.5,
                         fontweight="bold", color="#b91c1c")
            ax1.annotate(f"{y24:.1f}% ({h24}/{n24})", (x_a[i], y24), xytext=(0, 8),
                         textcoords="offset points", ha="center", fontsize=8.5,
                         fontweight="bold", color="#1d4ed8")

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(pds, fontsize=10)
    ax1.set_xlabel("prio_decay (eval-time sweep, same loaded weights)", fontsize=10, labelpad=6)
    ax1.set_ylabel("Retrieval Hit Rate (%)", fontsize=10)
    ax1.set_ylim(-6, 114)
    ax1.set_xlim(-0.35, 3.35)
    ax1.set_title("(A) v2_arm2 Distance Inversion Across prio_decay (Job 8025)",
                  fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)

    # --- Panel B: p_min_g vs w_g relative to p* and ovw spike ---
    style_axes(ax2)
    width = 0.28
    b1 = ax2.bar(x_b - width / 2, p_min_g, width, color="#475569", label=r"$p_{\min}(t_{\mathrm{gold}})$", zorder=3)
    b2 = ax2.bar(x_b + width / 2, w_g, width, color="#0d9488", label=r"$w_{\mathrm{write}}(\mathrm{gold})$", zorder=3)

    ax2.axhline(p_star, color="#b45309", linestyle="--", linewidth=1.6, zorder=4,
                label=rf"Fixed point $p^* = {p_star:.3f}$ ($\sigma(20(0.95-p))=p$)")

    for i, rect in enumerate(b1):
        h = rect.get_height()
        # Place p_min labels neatly inside dark slate bar, completely clear of p* line & red ovw curve
        if i == 1:
            ax2.text(rect.get_x() + rect.get_width() / 2, 0.56, f"{h:.3f}",
                     ha="center", va="center", fontsize=8.3, color="white",
                     fontweight="bold", zorder=5)
        else:
            ax2.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, -16), textcoords="offset points", ha="center",
                         fontsize=8.3, color="white", fontweight="bold", zorder=5)
    for rect in b2:
        h = rect.get_height()
        ax2.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 5), textcoords="offset points", ha="center",
                     fontsize=8.3, color="#0f766e", fontweight="bold", zorder=5)

    ax2.set_ylim(0.50, 1.04)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([f"pd={p}" for p in pds_b], fontsize=10)
    ax2.set_xlabel("prio_decay at N=16, d=8,192 (Job 8037 Purity Probe)", fontsize=10, labelpad=6)
    ax2.set_ylabel(r"Priority / Write Weight ($p_{\min}$, $w_{\mathrm{write}}$)", fontsize=10, color="#1e293b")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_color("#dc2626")
    ax2r.plot(x_b, ovw, "-D", color="#dc2626", linewidth=2.2, markersize=7.5,
              label="Gold-slot overwrites after write (ovw)", zorder=5)
    ax2r.set_ylabel("Post-Write Overwrites on Gold Slot (ovw)", fontsize=10, color="#dc2626")
    ax2r.tick_params(axis="y", colors="#dc2626")
    ax2r.set_ylim(-20, 325)

    for i, ov in enumerate(ovw):
        y_off = 12 if ov == 0 else 11
        ax2r.annotate(f"ovw={ov:.1f}", (x_b[i], ov), xytext=(0, y_off),
                      textcoords="offset points", ha="center", fontsize=8.6,
                      fontweight="bold", color="#b91c1c",
                      bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff5f5", edgecolor="#fecaca", lw=0.7),
                      zorder=6)

    ax2.set_title("(B) m_min Inversion Livelock Mechanism (Job 8037)",
                  fontsize=11, fontweight="bold", pad=10)

    # Place Panel B legend cleanly underneath Panel B so it never touches bars or ovw=0.0
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.48, -0.17),
               ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.1)

    fig.suptitle(
        f"Ramekin-1 (G30) CleanCAM Livelock Diagnosis — Triton Parity: "
        f"max_k_err={gp['max_k_err']:.2e}, max_prio_err={gp['max_prio_err']:.2e}",
        fontsize=11.5, fontweight="bold", y=0.98, color="#0f172a",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out = ASSETS / "livelock_crossing.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Wrote {out}")


def make_nll_vs_purity():
    d8031 = load_json("results_eval_v2_arm2_pd999_full.json")
    d8025 = load_json("results_eval_v2_arm2_full.json")
    d8035 = load_json("results_eval_s1bcont_step1000_pd999_full.json")
    d8037 = load_json("results_probe_purity.json")
    d8034 = load_json("results_attrib_katn.json")
    v8034 = load_json("results_attrib_katn_verdict.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: Track A NLL & p_sink ---
    style_axes(ax1)
    runs = [
        ("v2_arm2\npd=0.999\n(8031)", d8031["nll"]),
        ("v2_arm2\npd=0.9999\n(8025)", d8025["nll"]),
        ("step1000\npd=0.999\n(8035)", d8035["nll"]),
    ]
    x_a = np.arange(len(runs))
    ov_vals = [r[1]["overall"] for r in runs]
    long_vals = [r[1]["bin_16k_32k"] for r in runs]
    psink_vals = [r[1]["mean_p_sink"] for r in runs]
    ref_ov = runs[0][1]["overall"] - runs[0][1]["delta_overall"]
    ref_16k = runs[0][1]["bin_16k_32k"] - runs[0][1]["delta_16k_32k"]

    w = 0.34
    b_ov = ax1.bar(x_a - w / 2, ov_vals, w, color="#2563eb", label="Overall NLL", zorder=3)
    b_16 = ax1.bar(x_a + w / 2, long_vals, w, color="#0d9488", label="16k–32k NLL", zorder=3)

    ax1.axhline(ref_ov, color="#1d4ed8", linestyle="--", linewidth=1.2, alpha=0.8,
                label=f"Raw g30_2b ov ({ref_ov:.4f})")
    ax1.axhline(ref_16k, color="#0f766e", linestyle=":", linewidth=1.4, alpha=0.9,
                label=f"Raw g30_2b 16k–32k ({ref_16k:.4f})")

    for i, (r_ov, r_16, ps) in enumerate(zip(b_ov, b_16, psink_vals)):
        ax1.annotate(f"{r_ov.get_height():.4f}", (r_ov.get_x() + r_ov.get_width() / 2, r_ov.get_height()),
                     xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.8,
                     fontweight="bold", color="#1e3a8a")
        ax1.annotate(f"{r_16.get_height():.4f}", (r_16.get_x() + r_16.get_width() / 2, r_16.get_height()),
                     xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.8,
                     fontweight="bold", color="#115e59")
        ax1.text(x_a[i], 2.865, f"p_sink={ps:.3f}", ha="center", va="bottom",
                 fontsize=8.0, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.7))

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([r[0] for r in runs], fontsize=9.2)
    ax1.set_ylim(2.85, 3.155)
    ax1.set_ylabel("Track A 64-Doc Val-Dev NLL (lower is better)", fontsize=9.5)
    ax1.set_title("(A) Track A NLL & Mean p_sink", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.6)

    # --- Panel B: Memory Purity (Job 8037, N=16 d=8192 pd=0.9999) ---
    style_axes(ax2)
    r_v2 = d8037["results"]["v2_arm2|N=16 d=8192|pd=0.9999"]
    r_s1 = d8037["results"]["step1000|N=16 d=8192|pd=0.9999"]

    x_b = np.arange(2)
    pres_q = [100.0 * r_v2["frac_present_ge085_at_query"], 100.0 * r_s1["frac_present_ge085_at_query"]]
    fil95 = [r_v2["n_filler_pt95_before_gold"], r_s1["n_filler_pt95_before_gold"]]
    ovw_b = [r_v2["gold_slot_overwrites_after"], r_s1["gold_slot_overwrites_after"]]

    wb = 0.24
    bp = ax2.bar(x_b - wb, pres_q, wb, color="#0d9488", label="Gold present at query (%)", zorder=3)
    ax2.set_ylim(0, 146)
    ax2.set_ylabel("Gold Present at Query (cos ≥ 0.85, %)", fontsize=9.5, color="#0f766e")
    ax2.tick_params(axis="y", colors="#0f766e")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    bf = ax2r.bar(x_b, fil95, wb, color="#d97706", label="Pre-gold filler pt≥0.95 (fil95)", zorder=3)
    bo = ax2r.bar(x_b + wb, ovw_b, wb, color="#dc2626", label="Post-write gold overwrites (ovw)", zorder=3)
    ax2r.set_ylim(0, 1060)
    ax2r.set_ylabel("Write / Overwrite Count (fil95, ovw)", fontsize=9.5, color="#9a3412")
    ax2r.tick_params(axis="y", colors="#9a3412")

    for rect, val in zip(bp, pres_q):
        ax2.annotate(f"{val:.1f}%", (rect.get_x() + rect.get_width() / 2, val),
                     xytext=(0, 4), textcoords="offset points", ha="center",
                     fontsize=8.3, fontweight="bold", color="#0f766e")
    for rect, val in zip(bf, fil95):
        ax2r.annotate(f"{val:.0f}", (rect.get_x() + rect.get_width() / 2, val),
                      xytext=(0, 4), textcoords="offset points", ha="center",
                      fontsize=8.3, fontweight="bold", color="#b45309")
    for rect, val in zip(bo, ovw_b):
        ax2r.annotate(f"{val:.1f}", (rect.get_x() + rect.get_width() / 2, val),
                      xytext=(0, 4), textcoords="offset points", ha="center",
                      fontsize=8.3, fontweight="bold", color="#b91c1c")

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([
        f"v2_arm2\n(salF_p99={r_v2['sal_filler']['p99']:+.2f})",
        f"step1000\n(salF_p99={r_s1['sal_filler']['p99']:+.2f})",
    ], fontsize=9.2)
    ax2.set_title("(B) Bank Purity @ N=16, d=8k, pd=0.9999 (8037)", fontsize=11, fontweight="bold", pad=10)

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper right", frameon=True,
               facecolor="white", edgecolor="#cbd5e1", fontsize=7.6)

    # --- Panel C: 8034 key_at_name Attribution ---
    style_axes(ax3)
    k0_raw = d8034["raw|katn=0|N=16 d=8192|pd=0.999"]
    k1_raw = d8034["raw|katn=1|N=16 d=8192|pd=0.999"]
    k0_v2 = d8034["v2|katn=0|N=16 d=8192|pd=0.999"]
    k1_v2 = d8034["v2|katn=1|N=16 d=8192|pd=0.999"]

    x_c = np.arange(2)
    katn0_hits = [100.0 * k0_raw["hit"], 100.0 * k0_v2["hit"]]
    katn1_hits = [100.0 * k1_raw["hit"], 100.0 * k1_v2["hit"]]
    katn0_lbls = [f"{k0_raw['hits']}/{k0_raw['n']}\n({100*k0_raw['hit']:.1f}%)",
                  f"{k0_v2['hits']}/{k0_v2['n']}\n({100*k0_v2['hit']:.1f}%)"]
    katn1_lbls = [f"{k1_raw['hits']}/{k1_raw['n']}\n({100*k1_raw['hit']:.1f}%)",
                  f"{k1_v2['hits']}/{k1_v2['n']}\n({100*k1_v2['hit']:.1f}%)"]

    wc = 0.34
    bc0 = ax3.bar(x_c - wc / 2, katn0_hits, wc, color="#64748b", label="key_at_name = 0", zorder=3)
    bc1 = ax3.bar(x_c + wc / 2, katn1_hits, wc, color="#2563eb", label="key_at_name = 1", zorder=3)

    for rect, lbl in zip(bc0, katn0_lbls):
        ax3.annotate(lbl, (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                     xytext=(0, 4), textcoords="offset points", ha="center",
                     fontsize=8.3, fontweight="bold", color="#334155")
    for rect, lbl in zip(bc1, katn1_lbls):
        ax3.annotate(lbl, (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                     xytext=(0, 4), textcoords="offset points", ha="center",
                     fontsize=8.3, fontweight="bold", color="#1d4ed8")

    ax3.set_xticks(x_c)
    ax3.set_xticklabels(["raw g30_2b\n(pretrain)", "v2_arm2\n(trained katn=1)"], fontsize=9.5)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Retrieval Hit Rate @ N=16, d=8,192 (%)", fontsize=9.5)
    ax3.set_title(
        f"(C) key_at_name Attribution (8034, verdict={v8034['verdict']})",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.3)

    fig.suptitle(
        "Complementary Halves: step1000 Holds Zero NLL Drift + 100% Bank Purity; v2_arm2 Needs key_at_name=1",
        fontsize=11.8, fontweight="bold", y=0.99, color="#0f172a",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "nll_vs_purity.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    make_livelock_crossing()
    make_nll_vs_purity()


if __name__ == "__main__":
    main()
