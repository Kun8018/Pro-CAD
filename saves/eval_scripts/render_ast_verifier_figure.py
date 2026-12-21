#!/usr/bin/env python3
"""
Generate a SIGGRAPH / TOG publication-grade schematic illustrating:
  Provenance-Tracked Spec -> Pruned CadQuery Semantic AST (L1) & OCCT B-rep (L2)
  -> Dual-Route Closed-Loop Verification (REGENERATE vs RECLARIFY)
with real 3D CAD renders of UID 00198299 embedded directly in the figure.

Must be run with /home/amdin/miniconda3/envs/cad-agent/bin/python.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh

sys.path.insert(0, "/home/amdin/Pro-CAD")
from src.mesh_utils import cadquery_to_mesh, load_mesh_from_stl, normalize_mesh

OUT_DIR = Path("/home/amdin/Pro-CAD/paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CL_JSON = "/home/amdin/Pro-CAD/saves/eval_results/clarifier_baseline_2469/clarifier_2469_work.json"
SR_JSON = "/home/amdin/Pro-CAD/saves/eval_results/spec_repair_coder_2469/spec_repair_coder_2469_work.json"


def center_and_scale(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    m.vertices = m.vertices - m.bounding_box.centroid
    ext = float(np.max(m.bounding_box.extents))
    if ext > 1e-8:
        m.vertices = m.vertices * (0.94 / ext)
    return m


def studio_shade(mesh: trimesh.Trimesh, base_rgb: np.ndarray) -> np.ndarray:
    normals = mesh.face_normals
    l1 = np.array([0.55, -0.65, 0.85]); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.75, 0.45, 0.35]); l2 /= np.linalg.norm(l2)
    intensity = np.clip(0.30 + 0.56 * np.clip(normals @ l1, 0, 1) + 0.16 * np.clip(normals @ l2, 0, 1), 0.24, 1.0)
    rgba = np.ones((len(normals), 4), dtype=np.float32)
    rgba[:, :3] = np.clip(base_rgb[None, :] * intensity[:, None], 0, 1)
    return rgba


def draw_3d_inset(fig, rect, mesh: trimesh.Trimesh, base_rgb: np.ndarray):
    ax3d = fig.add_axes(rect, projection="3d")
    m = center_and_scale(mesh)
    tris = m.vertices[m.faces]
    poly = Poly3DCollection(
        tris,
        facecolors=studio_shade(m, base_rgb),
        edgecolors=(0.12, 0.15, 0.20, 0.20),
        linewidths=0.18,
        antialiaseds=True,
    )
    ax3d.add_collection3d(poly)
    lim = 0.54
    ax3d.set_xlim(-lim, lim); ax3d.set_ylim(-lim, lim); ax3d.set_zlim(-lim, lim)
    ax3d.set_box_aspect([1, 1, 1])
    ax3d.view_init(elev=28, azim=-48)
    ax3d.set_axis_off()
    ax3d.set_facecolor("none")


def box(ax, x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.2, r=0.015, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.6, rad=0.0, ls="-", z=5):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle="-|>,head_length=6,head_width=3.6",
                        connectionstyle=f"arc3,rad={rad}",
                        color=color, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(a)


def main():
    cl = json.load(open(CL_JSON))
    sr = json.load(open(SR_JSON))
    idx = 872  # UID 00198299 (conflict_k2: solid disk vs annular puck with pocket!)
    bad_mesh = normalize_mesh(cadquery_to_mesh(cl[idx]["pass1_code_extracted"]))
    good_mesh = normalize_mesh(cadquery_to_mesh(sr[idx]["pass1_code_extracted"]))

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(15.0, 5.6), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage headers (4 crisp columns)
    headers = [
        (0.018, 0.215, "1. Provenance-Tracked Spec", "#0F766E", "#F0FDFA", "#99F6E4"),
        (0.252, 0.270, "2. Pruned CadQuery AST (L1)", "#1D4ED8", "#EFF6FF", "#BFDBFE"),
        (0.542, 0.220, "3. Dual-Channel Verifier", "#B45309", "#FFFBEB", "#FDE68A"),
        (0.782, 0.200, "4. Provenance Routing", "#4338CA", "#EEF2FF", "#C7D2FE"),
    ]
    for x, w, title, tc, bg, ec in headers:
        box(ax, x, 0.04, w, 0.90, fc=bg, ec=ec, lw=1.2, r=0.018, z=1)
        box(ax, x + 0.008, 0.875, w - 0.016, 0.052, fc=tc, ec="none", lw=0, r=0.010, z=2)
        ax.text(x + w/2, 0.901, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color="white", zorder=3)

    # ================= COLUMN 1: Provenance-Tracked Spec =================
    c1x = 0.028
    c1w = 0.195
    # Feature 1 card
    box(ax, c1x, 0.565, c1w, 0.280, fc="white", ec="#5EEAD4", lw=1.1, r=0.012, z=3)
    ax.text(c1x + 0.010, 0.818, "Feature: outer_cylinder", fontsize=8.8, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(c1x + 0.010, 0.778, "op: add  |  type: cylinder", fontsize=7.6, color="#64748B", zorder=4)
    # Param rows
    box(ax, c1x + 0.008, 0.695, c1w - 0.016, 0.062, fc="#CCFBF1", ec="#14B8A6", lw=0.8, r=0.008, z=4)
    ax.text(c1x + 0.015, 0.733, "radius = 100 mm", fontsize=8.2, fontweight="bold", color="#115E59", family="monospace", zorder=5)
    ax.text(c1x + 0.015, 0.706, "[answer-confirmed]  (was 90)", fontsize=7.0, color="#0F766E", zorder=5)

    box(ax, c1x + 0.008, 0.618, c1w - 0.016, 0.058, fc="#F1F5F9", ec="#CBD5E1", lw=0.7, r=0.008, z=4)
    ax.text(c1x + 0.015, 0.653, "thickness = 42 mm", fontsize=8.0, color="#1E293B", family="monospace", zorder=5)
    ax.text(c1x + 0.015, 0.628, "[user-stated] (±21 symmetric)", fontsize=6.9, color="#475569", zorder=5)

    # Feature 2 card
    box(ax, c1x, 0.240, c1w, 0.295, fc="white", ec="#5EEAD4", lw=1.1, r=0.012, z=3)
    ax.text(c1x + 0.010, 0.508, "Feature: center_pocket", fontsize=8.8, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(c1x + 0.010, 0.468, "op: cut  |  type: hole", fontsize=7.6, color="#64748B", zorder=4)

    box(ax, c1x + 0.008, 0.382, c1w - 0.016, 0.062, fc="#CCFBF1", ec="#14B8A6", lw=0.8, r=0.008, z=4)
    ax.text(c1x + 0.015, 0.420, "radius = 57 mm", fontsize=8.2, fontweight="bold", color="#115E59", family="monospace", zorder=5)
    ax.text(c1x + 0.015, 0.393, "[answer-confirmed]  (was 55)", fontsize=7.0, color="#0F766E", zorder=5)

    box(ax, c1x + 0.008, 0.305, c1w - 0.016, 0.058, fc="#FEF3C7", ec="#F59E0B", lw=0.8, r=0.008, z=4)
    ax.text(c1x + 0.015, 0.340, "depth = 36 mm", fontsize=8.0, color="#92400E", family="monospace", zorder=5)
    ax.text(c1x + 0.015, 0.315, "[agent-assumed] (if omitted)", fontsize=6.9, color="#B45309", zorder=5)

    # Legend pill at bottom of col 1
    box(ax, c1x, 0.070, c1w, 0.140, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, r=0.010, z=3)
    ax.text(c1x + 0.010, 0.182, "Provenance Rank (merge_specs):", fontsize=7.6, fontweight="bold", color="#334155", zorder=4)
    ax.text(c1x + 0.010, 0.145, "1. answer-confirmed  (highest)", fontsize=7.2, fontweight="bold", color="#0F766E", zorder=4)
    ax.text(c1x + 0.010, 0.115, "2. user-stated", fontsize=7.2, color="#334155", zorder=4)
    ax.text(c1x + 0.010, 0.085, "3. inferred  >  4. agent-assumed", fontsize=7.2, color="#B45309", zorder=4)

    # ================= COLUMN 2: Pruned CadQuery Semantic AST =================
    c2x = 0.264
    c2w = 0.246
    # Top mini code box
    box(ax, c2x, 0.715, c2w, 0.135, fc="#0F172A", ec="#334155", lw=1.0, r=0.010, z=3)
    code_lines = [
        "r = cq.Workplane('XY')",
        "      .circle(90)          # stale!",
        "      .extrude(21, both=True)",
        "      # missing .cut(pocket(57))",
    ]
    for li, ln in enumerate(code_lines):
        col = "#FCA5A5" if "stale" in ln or "missing" in ln else "#E2E8F0"
        ax.text(c2x + 0.010, 0.822 - li * 0.028, ln, fontsize=7.3, family="monospace", color=col, zorder=4)

    # Pruned AST Diagram (clean hierarchical node-link tree!)
    # Root node
    rx, ry = c2x + c2w/2, 0.635
    box(ax, rx - 0.058, ry - 0.026, 0.116, 0.052, fc="#DBEAFE", ec="#2563EB", lw=1.2, r=0.010, z=4)
    ax.text(rx, ry + 0.005, "Assign: r", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1E3A8A", zorder=5)
    ax.text(rx, ry - 0.014, "CadQuery Chain", ha="center", va="center", fontsize=6.6, color="#3B82F6", zorder=5)

    # Level 1 API Call nodes
    n1 = (c2x + 0.044, 0.495)
    n2 = (c2x + 0.123, 0.495)
    n3 = (c2x + 0.204, 0.495)
    api_nodes = [
        (n1, "Call", "Workplane", "#FFFFFF", "#3B82F6", "#1E40AF"),
        (n2, "Call", ".circle()", "#FEE2E2", "#DC2626", "#991B1B"),
        (n3, "Call", ".extrude()", "#FFFFFF", "#3B82F6", "#1E40AF"),
    ]
    for (nx, ny), tag, lbl, fc, ec, tc in api_nodes:
        arrow(ax, rx, ry - 0.026, nx, ny + 0.030, color="#64748B", lw=1.2, z=3)
        box(ax, nx - 0.036, ny - 0.028, 0.072, 0.056, fc=fc, ec=ec, lw=1.1, r=0.009, z=4)
        ax.text(nx, ny + 0.010, tag, ha="center", va="center", fontsize=6.6, color="#64748B", zorder=5)
        ax.text(nx, ny - 0.010, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=tc, family="monospace", zorder=5)

    # Level 2 Numeric & String Leaves (what spec_verifier.py extracts!)
    l1 = (c2x + 0.044, 0.345)
    l2 = (c2x + 0.123, 0.345)
    l3 = (c2x + 0.204, 0.345)
    leaves = [
        (n1, l1, "Constant", "'XY'", "#F8FAFC", "#94A3B8", "#334155"),
        (n2, l2, "Constant (FAIL)", "90  ≠ 100", "#FEF2F2", "#DC2626", "#B91C1C"),
        (n3, l3, "Constant (OK)", "21  (×2=42)", "#ECFDF5", "#10B981", "#047857"),
    ]
    for (px, py), (lx, ly), tag, val, fc, ec, tc in leaves:
        arrow(ax, px, py - 0.028, lx, ly + 0.030, color=ec, lw=1.3, z=3)
        box(ax, lx - 0.038, ly - 0.028, 0.076, 0.056, fc=fc, ec=ec, lw=1.2, r=0.009, z=4)
        ax.text(lx, ly + 0.011, tag, ha="center", va="center", fontsize=6.4, fontweight="bold", color=tc, zorder=5)
        ax.text(lx, ly - 0.010, val, ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc, family="monospace", zorder=5)

    # Missing Cut Node (dashed red ghost node!)
    gx, gy = c2x + c2w/2, 0.210
    p_ghost = FancyBboxPatch((gx - 0.095, gy - 0.030), 0.190, 0.060,
                             boxstyle="round,pad=0.004,rounding_size=0.010",
                             facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.2, linestyle="--", zorder=4)
    ax.add_patch(p_ghost)
    ax.text(gx, gy + 0.010, "Missing AST Subtree: .cut(circle(57))", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#B91C1C", zorder=5)
    ax.text(gx, gy - 0.012, "Unmatched [answer-confirmed] value: 57", ha="center", va="center", fontsize=6.8, color="#DC2626", zorder=5)

    # Bottom caption inside Col 2
    box(ax, c2x, 0.070, c2w, 0.088, fc="white", ec="#93C5FD", lw=0.9, r=0.010, z=3)
    ax.text(c2x + c2w/2, 0.128, "AST Extractor (src/spec_verifier.py)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E40AF", zorder=4)
    ax.text(c2x + c2w/2, 0.095, "Visits Constant, UnaryOp(-x), Var-Bindings &\nCadQuery calls → extracts numeric set {90, 21}", ha="center", va="center", fontsize=6.9, color="#334155", zorder=4)

    # ================= COLUMN 3: Dual-Channel Verifier (L1 + L2) =================
    c3x = 0.552
    c3w = 0.200
    # L1 AST Box
    box(ax, c3x, 0.555, c3w, 0.290, fc="white", ec="#F59E0B", lw=1.2, r=0.012, z=3)
    ax.text(c3x + 0.010, 0.818, "L1: AST Symbolic Check", fontsize=8.8, fontweight="bold", color="#92400E", zorder=4)
    ax.text(c3x + 0.010, 0.778, "Matches AST leaves vs. Spec", fontsize=7.3, color="#64748B", zorder=4)

    box(ax, c3x + 0.008, 0.672, c3w - 0.016, 0.082, fc="#FEF2F2", ec="#EF4444", lw=0.9, r=0.008, z=4)
    ax.text(c3x + 0.014, 0.732, "✗ V1: CONFIRMED_VALUE_MISSING", fontsize=6.9, fontweight="bold", color="#B91C1C", zorder=5)
    ax.text(c3x + 0.014, 0.696, "Expected {100, 57} ⊄ AST {90, 21}", fontsize=6.9, family="monospace", color="#7F1D1D", zorder=5)

    box(ax, c3x + 0.008, 0.578, c3w - 0.016, 0.072, fc="#FFFBEB", ec="#F59E0B", lw=0.8, r=0.008, z=4)
    ax.text(c3x + 0.014, 0.628, "⚠ V3: ASSUMED_PARAM_USED", fontsize=6.9, fontweight="bold", color="#B45309", zorder=5)
    ax.text(c3x + 0.014, 0.596, "Flags unconfirmed defaults", fontsize=6.9, color="#78350F", zorder=5)

    # L2 B-rep Box + Real Defective 3D Mesh Inset
    box(ax, c3x, 0.070, c3w, 0.455, fc="white", ec="#F59E0B", lw=1.2, r=0.012, z=3)
    ax.text(c3x + 0.010, 0.498, "L2: OCCT B-rep Geometry", fontsize=8.8, fontweight="bold", color="#92400E", zorder=4)
    ax.text(c3x + 0.010, 0.460, "Executes CadQuery (GT-Free!)", fontsize=7.3, color="#64748B", zorder=4)

    # Real 3D inset of the defective solid disk (no pocket!)
    draw_3d_inset(fig, [c3x + 0.032, 0.255, 0.135, 0.195], bad_mesh, np.array([0.86, 0.52, 0.44]))
    ax.text(c3x + c3w/2, 0.252, "Valid Solid, Wrong Intent!", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#B91C1C", zorder=5)

    box(ax, c3x + 0.008, 0.090, c3w - 0.016, 0.135, fc="#FEF2F2", ec="#EF4444", lw=0.9, r=0.008, z=4)
    ax.text(c3x + 0.014, 0.200, "✗ B_REP_DIM_MISMATCH", fontsize=7.2, fontweight="bold", color="#B91C1C", zorder=5)
    ax.text(c3x + 0.014, 0.165, "Measured bbox: 180×180×42", fontsize=6.8, family="monospace", color="#7F1D1D", zorder=5)
    ax.text(c3x + 0.014, 0.135, "Expected bbox: 200×200×42", fontsize=6.8, family="monospace", color="#7F1D1D", zorder=5)
    ax.text(c3x + 0.014, 0.105, "Inner cyl. face (r=57): None", fontsize=6.8, family="monospace", color="#7F1D1D", zorder=5)

    # ================= COLUMN 4: Provenance-Guided Closed-Loop Routing =================
    c4x = 0.792
    c4w = 0.180

    # Route A: REGENERATE -> Fixed 3D Solid
    box(ax, c4x, 0.450, c4w, 0.395, fc="white", ec="#10B981", lw=1.3, r=0.012, z=3)
    box(ax, c4x + 0.010, 0.788, c4w - 0.020, 0.044, fc="#D1FAE5", ec="#10B981", lw=0.8, r=0.008, z=4)
    ax.text(c4x + c4w/2, 0.810, "Route A: REGENERATE", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#065F46", zorder=5)
    ax.text(c4x + c4w/2, 0.748, "Confirmed/stated violation →\nField-level AST+B-rep diagnostic", ha="center", va="center", fontsize=6.9, color="#334155", zorder=4)

    # Real 3D inset of our exact repaired annular ring with center pocket!
    draw_3d_inset(fig, [c4x + 0.022, 0.525, 0.136, 0.195], good_mesh, np.array([0.22, 0.68, 0.66]))
    box(ax, c4x + 0.010, 0.466, c4w - 0.020, 0.052, fc="#CCFBF1", ec="#0D9488", lw=0.8, r=0.008, z=4)
    ax.text(c4x + c4w/2, 0.492, "✓ Verified Solid (r=100, cut 57)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#115E59", zorder=5)

    # Route B: RECLARIFY
    box(ax, c4x, 0.240, c4w, 0.180, fc="white", ec="#F59E0B", lw=1.1, r=0.012, z=3)
    box(ax, c4x + 0.010, 0.366, c4w - 0.020, 0.042, fc="#FEF3C7", ec="#F59E0B", lw=0.8, r=0.008, z=4)
    ax.text(c4x + c4w/2, 0.387, "Route B: RECLARIFY", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E", zorder=5)
    ax.text(c4x + c4w/2, 0.300, "Violation on [agent-assumed]\n→ Targeted question to User\n→ Spec Manager updates spec", ha="center", va="center", fontsize=7.0, color="#475569", zorder=4)

    # Route C: ACCEPT
    box(ax, c4x, 0.070, c4w, 0.140, fc="white", ec="#6366F1", lw=1.1, r=0.012, z=3)
    box(ax, c4x + 0.010, 0.158, c4w - 0.020, 0.040, fc="#E0E7FF", ec="#6366F1", lw=0.8, r=0.008, z=4)
    ax.text(c4x + c4w/2, 0.178, "Route C: ACCEPT", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#3730A3", zorder=5)
    ax.text(c4x + c4w/2, 0.112, "0 blocking issues in L1 & L2\n→ Return final CAD program", ha="center", va="center", fontsize=7.0, color="#475569", zorder=4)

    # Connecting arrows between columns
    arrow(ax, 0.233, 0.725, 0.252, 0.725, color="#0F766E", lw=1.8)
    arrow(ax, 0.233, 0.410, 0.252, 0.410, color="#0F766E", lw=1.8)
    arrow(ax, 0.522, 0.690, 0.542, 0.690, color="#1D4ED8", lw=1.8)
    arrow(ax, 0.522, 0.350, 0.542, 0.350, color="#1D4ED8", lw=1.8)
    arrow(ax, 0.762, 0.680, 0.782, 0.680, color="#10B981", lw=1.8)
    arrow(ax, 0.762, 0.330, 0.782, 0.330, color="#F59E0B", lw=1.8)
    arrow(ax, 0.762, 0.140, 0.782, 0.140, color="#6366F1", lw=1.8)

    png_path = OUT_DIR / "fig_ast_verifier_pipeline.png"
    pdf_path = OUT_DIR / "fig_ast_verifier_pipeline.pdf"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"Saved AST + L2 B-rep pipeline figure -> {png_path} & {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
