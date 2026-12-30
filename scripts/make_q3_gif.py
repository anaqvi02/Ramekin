#!/usr/bin/env python3
"""Generate an animated Q3 (3D hypercube) demo GIF illustrating Ramekin's Q6 Spatial Cortex.

Shows information entering input columns, spreading forward across the cube (tick 1),
looping backwards and laterally with conduction delays (tick 2), updating persistent
per-column fast-weight state (h, F), and emitting causal readout codes.

Usage:
    uv run --with matplotlib --with numpy --with pillow python scripts/make_q3_gif.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_GIF = ROOT / "assets" / "q3_cortex_demo.gif"

# 8 vertices of Q3 cube centered at origin, ordered by Hamming weight (depth from input to readout)
# 0: (-1,-1,-1) input-A
# 1: (-1,+1,-1) input-B
# 2: (-1,-1,+1) hidden
# 3: (+1,-1,-1) hidden
# 4: (-1,+1,+1) hidden
# 5: (+1,+1,-1) hidden
# 6: (+1,-1,+1) readout-A
# 7: (+1,+1,+1) readout-B
VERTS = 0.68 * np.array([
    [-1.0, -1.0, -1.0],  # 0: Input (left)
    [-1.0,  1.0, -1.0],  # 1: Input (left)
    [-1.0, -1.0,  1.0],  # 2: Hidden
    [ 1.0, -1.0, -1.0],  # 3: Hidden
    [-1.0,  1.0,  1.0],  # 4: Hidden
    [ 1.0,  1.0, -1.0],  # 5: Hidden
    [ 1.0, -1.0,  1.0],  # 6: Readout (right)
    [ 1.0,  1.0,  1.0],  # 7: Readout (right)
], dtype=np.float64)

ROLES = {
    0: "input", 1: "input",
    2: "hidden", 3: "hidden", 4: "hidden", 5: "hidden",
    6: "readout", 7: "readout",
}

ROLE_COLORS = {
    "input":   ("#dbeafe", "#2563eb"),
    "hidden":  ("#ede9fe", "#7c3aed"),
    "readout": ("#ccfbf1", "#0d9488"),
}

# All 12 undirected edges of Q3 (Hamming distance 1)
EDGES = []
for i in range(8):
    for j in range(i + 1, 8):
        if np.sum(np.abs(VERTS[i] - VERTS[j]) > 0.1) == 1:
            EDGES.append((i, j))

# Directed signal events: (src, dst, t_start, t_end, kind)
# kind: 'fwd' (blue/violet forward), 'bwd' (amber/rose backward & lateral feedback), 'out' (teal readout)
# Cycle runs t in [0.0, 1.0) seamlessly across N_FRAMES
PULSES = [
    # Phase 1: Forward spread from input corners (0, 1) -> hidden (2, 3, 4, 5)
    (0, 2, 0.06, 0.28, "fwd"),
    (0, 3, 0.08, 0.30, "fwd"),
    (1, 4, 0.07, 0.29, "fwd"),
    (1, 5, 0.09, 0.31, "fwd"),
    (0, 1, 0.12, 0.30, "fwd"),

    # Phase 2: Tick 1 -> spread deeper to readout corners (6, 7) + lateral cross-talk
    (2, 6, 0.24, 0.46, "fwd"),
    (3, 6, 0.26, 0.48, "fwd"),
    (4, 7, 0.25, 0.47, "fwd"),
    (5, 7, 0.27, 0.49, "fwd"),
    (2, 4, 0.28, 0.48, "fwd"),
    (3, 5, 0.29, 0.49, "fwd"),

    # Phase 3: Tick 2 -> BACKWARD & recurrent feedback loops across cube!
    (6, 2, 0.46, 0.68, "bwd"),
    (7, 5, 0.47, 0.69, "bwd"),
    (6, 3, 0.49, 0.71, "bwd"),
    (7, 4, 0.50, 0.72, "bwd"),
    (4, 1, 0.56, 0.76, "bwd"),
    (3, 0, 0.58, 0.78, "bwd"),
    (5, 2, 0.52, 0.74, "bwd"),  # diagonal lateral recurrence
    (4, 3, 0.54, 0.76, "bwd"),  # diagonal lateral recurrence

    # Phase 4: Re-converge to readout corners (6, 7) while state persists
    (2, 6, 0.70, 0.90, "out"),
    (4, 7, 0.71, 0.91, "out"),
    (5, 7, 0.73, 0.92, "out"),
    (3, 6, 0.74, 0.93, "out"),
    (6, 7, 0.76, 0.94, "out"),
]

PULSE_STYLE = {
    "fwd": ("#2563eb", "#93c5fd"),   # crisp blue
    "bwd": ("#e11d48", "#fda4af"),   # rose/crimson backward feedback
    "out": ("#0d9488", "#5eead4"),   # teal causal readout
}


def project(pts3d, yaw, pitch):
    """Simple perspective projection from 3D -> 2D + depth z for painter's sorting."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Rotate around Y (yaw)
    x1 = cy * pts3d[:, 0] + sy * pts3d[:, 2]
    y1 = pts3d[:, 1]
    z1 = -sy * pts3d[:, 0] + cy * pts3d[:, 2]
    # Rotate around X (pitch)
    x2 = x1
    y2 = cp * y1 - sp * z1
    z2 = sp * y1 + cp * z1
    # Perspective
    cam = 5.4
    scale = cam / (cam - z2)
    return np.stack([x2 * scale, y2 * scale], axis=-1), z2


def smooth_bump(t, center, width):
    d = min(abs(t - center), 1.0 - abs(t - center))
    if d >= width:
        return 0.0
    u = d / width
    return 0.5 * (1.0 + math.cos(math.pi * u))


def phase_info(t):
    if t < 0.25:
        return 0, "1. Input Block Arrives", "Pooled tokens enter input columns (blue) and start spreading forward"
    if t < 0.48:
        return 1, "2. Forward Spread (Tick 1)", "Columns exchange signals across edges and update local fast weights"
    if t < 0.74:
        return 2, "3. Backward & Lateral Recurrence (Tick 2)", "Signals loop backwards and across the cube — bidirectional, not feedforward"
    return 3, "4. Causal Readout + Persistent State", "Readout columns emit context codes while every column holds O(1) memory"


def render_frame(frame_idx, n_frames):
    t = frame_idx / n_frames
    # Positive yaw puts Input (I0, I1) on FAR LEFT and Readout (O0, O1) on FAR RIGHT
    yaw = 0.36 + 0.16 * math.sin(2.0 * math.pi * t)
    pitch = 0.25 + 0.06 * math.cos(2.0 * math.pi * t)

    pts2d, depth = project(VERTS, yaw, pitch)
    # Shift cube slightly down to sit dead-center between top legend and bottom banner
    pts2d[:, 1] -= 0.10

    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=108)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(-2.65, 2.65)
    ax.set_ylim(-1.95, 1.90)
    ax.set_aspect("equal")
    ax.axis("off")

    # Title & subtitle
    ax.text(0.0, 1.72, "How the Q6 Spatial Cortex Works (3D Q3 Cube Demo)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a")
    ax.text(0.0, 1.48, "8 spatial columns in 3D  •  Ramekin scales this to 64 columns on a 6D hypercube",
            ha="center", va="center", fontsize=8.8, color="#64748b")

    # External Input arrow (left) & Readout arrow (right)
    in_glow = smooth_bump(t, 0.06, 0.14)
    out_glow = smooth_bump(t, 0.88, 0.14)

    in_center = 0.5 * (pts2d[0] + pts2d[1])
    out_center = 0.5 * (pts2d[6] + pts2d[7])

    # Input token arrow
    ax.annotate(
        "", xy=(in_center[0] - 0.24, in_center[1]), xytext=(-2.35, in_center[1]),
        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.4",
                        color="#2563eb", lw=1.8 + 1.8 * in_glow, alpha=0.50 + 0.50 * in_glow),
        zorder=2,
    )
    ax.text(-2.38, in_center[1] + 0.18, "8-token\nblock in", ha="left", va="bottom",
            fontsize=8.8, fontweight="bold", color="#1d4ed8", alpha=0.70 + 0.30 * in_glow)

    # Readout context arrow
    ax.annotate(
        "", xy=(2.38, out_center[1]), xytext=(out_center[0] + 0.24, out_center[1]),
        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.4",
                        color="#0d9488", lw=1.8 + 1.8 * out_glow, alpha=0.50 + 0.50 * out_glow),
        zorder=2,
    )
    ax.text(2.40, out_center[1] + 0.18, "context\ncode out", ha="right", va="bottom",
            fontsize=8.8, fontweight="bold", color="#0f766e", alpha=0.70 + 0.30 * out_glow)

    # Base cube edges (depth-cued alpha/width)
    for i, j in EDGES:
        z_avg = 0.5 * (depth[i] + depth[j])
        front = (z_avg + 1.6) / 3.2
        alpha = 0.28 + 0.42 * np.clip(front, 0.0, 1.0)
        lw = 1.2 + 1.1 * np.clip(front, 0.0, 1.0)
        ax.plot([pts2d[i, 0], pts2d[j, 0]], [pts2d[i, 1], pts2d[j, 1]],
                color="#94a3b8", linewidth=lw, alpha=alpha, zorder=3)

    # Track node excitation from arriving/departing pulses + persistent memory baseline
    node_energy = np.full(8, 0.22)
    node_energy[0] += 0.75 * in_glow
    node_energy[1] += 0.75 * in_glow
    node_energy[6] += 0.80 * out_glow
    node_energy[7] += 0.80 * out_glow

    # Active traveling signal packets (with glowing trails & arrowheads)
    for src, dst, t0, t1, kind in PULSES:
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            # Smooth ease-in-out
            u_s = u * u * (3.0 - 2.0 * u)
            p0, p1 = pts2d[src], pts2d[dst]
            is_diag = np.sum(np.abs(VERTS[src] - VERTS[dst]) > 0.1) > 1
            col_main, col_halo = PULSE_STYLE[kind]

            # Slight curve for backward/diagonal paths so forward & backward visibly separate
            mid = 0.5 * (p0 + p1)
            vec = p1 - p0
            perp = np.array([-vec[1], vec[0]])
            norm = np.linalg.norm(perp) + 1e-6
            bend = (0.24 if kind == "bwd" else 0.0) * (1.2 if is_diag else 0.75)
            ctrl = mid + bend * (perp / norm)

            def bez(s):
                return ((1 - s) ** 2) * p0 + 2 * (1 - s) * s * ctrl + (s ** 2) * p1

            # Draw active path highlight
            ts_path = np.linspace(0.0, 1.0, 24)
            path_pts = np.array([bez(s) for s in ts_path])
            ax.plot(path_pts[:, 0], path_pts[:, 1], color=col_main,
                    linewidth=2.0 if not is_diag else 1.5,
                    linestyle="--" if is_diag else "-",
                    alpha=0.38 if kind == "bwd" else 0.30, zorder=5)

            # Trail behind packet
            s_lo = max(0.0, u_s - 0.24)
            ts_tr = np.linspace(s_lo, u_s, 14)
            tr_pts = np.array([bez(s) for s in ts_tr])
            ax.plot(tr_pts[:, 0], tr_pts[:, 1], color=col_main,
                    linewidth=3.4, alpha=0.82, solid_capstyle="round", zorder=7)

            # Packet head + glow halo
            head = bez(u_s)
            ax.scatter([head[0]], [head[1]], s=190, color=col_halo, alpha=0.55, edgecolors="none", zorder=8)
            ax.scatter([head[0]], [head[1]], s=65, color=col_main, edgecolors="white", linewidths=1.0, zorder=9)

            # Excite src at departure and dst at arrival
            node_energy[src] += 0.65 * max(0.0, 1.0 - 2.2 * u)
            node_energy[dst] += 0.85 * max(0.0, 2.2 * u - 1.2)

    node_energy = np.clip(node_energy, 0.0, 1.2)

    # Draw nodes back-to-front by depth
    order = np.argsort(depth)
    for idx in order:
        x, y = pts2d[idx]
        z = depth[idx]
        front = np.clip((z + 1.6) / 3.2, 0.0, 1.0)
        role = ROLES[idx]
        fc, ec = ROLE_COLORS[role]
        e = node_energy[idx]
        r = 0.125 + 0.020 * front

        # Persistent fast-weight memory halo (outer ring pulsing with state)
        halo = Circle((x, y), r + 0.035 + 0.045 * e, facecolor=ec, edgecolor="none",
                      alpha=0.10 + 0.22 * e, zorder=10 + front)
        ax.add_patch(halo)

        # Column core
        core = Circle((x, y), r, facecolor=fc, edgecolor=ec,
                      linewidth=1.8 + 1.2 * e, zorder=11 + front)
        ax.add_patch(core)

        # Tiny label inside node
        lbl = f"I{idx}" if role == "input" else (f"O{idx-6}" if role == "readout" else f"H{idx-1}")
        ax.text(x, y, lbl, ha="center", va="center", fontsize=8.0,
                fontweight="bold", color=ec, zorder=12 + front)

    # Compact legend (top-left/right cleanly below subtitle)
    legend_items = [
        ("#2563eb", "Forward spread"),
        ("#e11d48", "Backward & lateral recurrence"),
        ("#0d9488", "Causal readout"),
    ]
    lx = -1.78
    for col, text in legend_items:
        ax.scatter([lx], [1.22], s=42, color=col, zorder=15)
        ax.text(lx + 0.09, 1.22, text, ha="left", va="center", fontsize=8.4,
                fontweight="bold", color="#334155", zorder=15)
        lx += 1.28 if "Forward" in text else 1.85

    # Bottom phase banner
    p_idx, p_title, p_sub = phase_info(t)
    banner_colors = [
        ("#eff6ff", "#93c5fd", "#1d4ed8"),
        ("#f5f3ff", "#c4b5fd", "#6d28d9"),
        ("#fff1f2", "#fda4af", "#be123c"),
        ("#f0fdfa", "#5eead4", "#0f766e"),
    ][p_idx]
    banner = FancyBboxPatch(
        (-2.35, -1.86), 4.70, 0.44,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=banner_colors[0], edgecolor=banner_colors[1], linewidth=1.3, zorder=14,
    )
    ax.add_patch(banner)
    ax.text(0.0, -1.56, p_title, ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=banner_colors[2], zorder=15)
    ax.text(0.0, -1.74, p_sub, ha="center", va="center",
            fontsize=8.2, color="#334155", zorder=15)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(buf[:, :, :3].copy(), mode="RGB")
    plt.close(fig)
    return img


def main():
    n_frames = 72
    frames = [render_frame(i, n_frames) for i in range(n_frames)]
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    # Quantize with clean adaptive palette for crisp text & compact GitHub file size
    pal_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for f in frames]
    pal_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=pal_frames[1:],
        duration=65,  # ~15.4 fps -> ~4.7s smooth loop
        loop=0,
        optimize=True,
    )
    size_kb = OUT_GIF.stat().st_size / 1024
    print(f"Wrote {OUT_GIF} ({n_frames} frames, {size_kb:.1f} KiB)")

    # Save 3 key inspection snapshots into /tmp so we can visually verify phases
    for tag, idx in [("fwd", 10), ("bwd", 42), ("out", 60)]:
        frames[idx].save(f"/tmp/q3_check_{tag}.png")


if __name__ == "__main__":
    main()
