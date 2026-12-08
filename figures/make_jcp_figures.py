"""Generate six publication-grade JCP vector PDF figures using the Acid Dreams palette:
  Gray Olive    #a9a791
  Gold Glaze    #d3b001
  Clementine    #e97500
  Red           #ef0237
  Temptation    #b81e59
  Autumn Purple #804470

Figures:
  1. Fig1.pdf    : Annotated Molecule A & B skeletons (no boxes!) + real Hueckel-SSH closure PES
  2. Fig3.pdf               : Phenylenes and the gluing construction (recolored in Acid Dreams)
  3. Fig4.pdf          : rho -> (||dt||_inf, N_eff^(2/inf)) -> U -> E_T1 bridge (3 panels)
  4. Fig6.pdf         : Asymptotic scaling of g_N, rho_N, rho_N/g_N for linear/angular/branched (3 panels)
  5. Fig7.pdf : Real-space closing-orbital weights & triplet bond shifts on A and B
  6. Fig8.pdf   : Exact 2D (q_+, q_-) Hueckel-SSH T1 landscape & one-sided pattern of angular [3]phenylene
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gapclosure" / "src"))
from gapclosure.skeleton import _Builder

OUT = Path(__file__).resolve().parent / "jcp"
OUT.mkdir(parents=True, exist_ok=True)
DATA = json.load(open(ROOT / "analysis" / "jcp_upgrade_data.json"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Acid Dreams Palette
C_OLIVE = "#a9a791"
C_GOLD = "#d3b001"
C_CLEM = "#e97500"
C_RED = "#ef0237"
C_TEMPT = "#b81e59"
C_PURPLE = "#804470"
C_DARK = "#262322"

# Continuous colormaps from Acid Dreams
CMAP_ACID = LinearSegmentedColormap.from_list(
    "acid_dreams",
    [C_PURPLE, C_TEMPT, C_RED, C_CLEM, C_GOLD],
    N=256,
)
CMAP_CONTOUR = LinearSegmentedColormap.from_list(
    "acid_contour",
    ["#57294c", C_PURPLE, C_TEMPT, C_CLEM, C_GOLD, "#f5eed2"],
    N=256,
)


def draw_skeleton(ax, coords, edges, bond_color="#333333", lw=1.2, offset=(0.0, 0.0), scale=1.0, rotate_deg=0.0, align_horizontal=False):
    pts = np.asarray(coords, float)
    pts = pts - pts.mean(axis=0)
    if align_horizontal:
        _, evecs = np.linalg.eigh(pts.T @ pts)
        pts = pts @ np.column_stack([evecs[:, 1], evecs[:, 0]])
    if rotate_deg != 0.0:
        th = np.deg2rad(rotate_deg)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        pts = pts @ R.T
    pts = pts * scale + np.asarray(offset)
    for u, v in edges:
        ax.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], color=bond_color, lw=lw, solid_capstyle="round", zorder=2)
    return pts


def build_coords_from_links(links):
    b = _Builder()
    ring = {0: list(range(6))}
    for i, a, j in links:
        c = ring[i]
        sq = b.fuse(c[a % 6], c[(a + 1) % 6], 4)
        hx = b.fuse(sq[2], sq[1], 6)
        ring[j] = [hx[5], hx[0], hx[1], hx[2], hx[3], hx[4]]
    sk = b.skeleton("")
    return np.array(sk.pos, float), list(sk.bonds), ring


# =========================================================================
# FIGURE 1: Annotated Molecule A & B (clean text, no boxes!) + Real HSSH PES
# =========================================================================
def make_fig1():
    fig = plt.figure(figsize=(6.9, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis("off")
    ax_a.set_xlim(-6.2, 6.2)
    ax_a.set_ylim(-5.6, 5.6)
    ax_a.text(-6.0, 5.15, "a", fontsize=10.5, fontweight="bold", va="top")

    ab = DATA["ab"]
    # Molecule A (Autumn Purple) — clean borderless typography
    draw_skeleton(ax_a, ab["A"]["coords"], ab["A"]["edges"], bond_color=C_PURPLE, lw=1.28, offset=(-2.45, 2.95), scale=0.35, align_horizontal=True)
    ax_a.text(1.05, 4.10, "Molecule A", fontsize=8.3, fontweight="bold", color=C_PURPLE, va="top", ha="left")
    ax_a.text(
        1.05, 3.35,
        r"Uniform gap: $0.551\,|\beta|$" "\n"
        r"Threshold $\rho = 0.149$" "\n"
        r"$E_{T_1}$ (PPP): $2.25\ \mathrm{eV}$" "\n"
        r"$E_{T_1}$ (DFT): $1.62\ \mathrm{eV}$",
        fontsize=7.6, color=C_DARK, va="top", ha="left", linespacing=1.42,
    )

    # Subtle horizontal hair divider between A and B
    ax_a.plot([-5.4, 5.6], [0.05, 0.05], color=C_OLIVE, lw=0.6, ls=":", alpha=0.7)

    # Molecule B (Clementine) — clean borderless typography
    draw_skeleton(ax_a, ab["B"]["coords"], ab["B"]["edges"], bond_color=C_CLEM, lw=1.28, offset=(-2.45, -2.85), scale=0.33, align_horizontal=True)
    ax_a.text(1.05, -1.55, "Molecule B", fontsize=8.3, fontweight="bold", color=C_CLEM, va="top", ha="left")
    ax_a.text(
        1.05, -2.30,
        r"Uniform gap: $0.552\,|\beta|$" "\n"
        r"Threshold $\rho = 0.129$" "\n"
        r"$E_{T_1}$ (PPP): $1.90\ \mathrm{eV}$" "\n"
        r"$E_{T_1}$ (DFT): $1.44\ \mathrm{eV}$",
        fontsize=7.6, color=C_DARK, va="top", ha="left", linespacing=1.42,
    )

    # Panel (b): Real computed Hueckel-SSH PES
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.text(-0.14, 1.03, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom")

    Y_param = 0.2756
    for label, col in [("A", C_PURPLE), ("B", C_CLEM)]:
        d = ab[label]
        lams = np.array(d["lams"])
        dR_norm_close = Y_param * np.linalg.norm(d["dt_close"])
        dist = lams * dR_norm_close
        s0 = np.array(d["s0_curve"])
        t1 = np.array(d["t1_curve"])

        mask = lams <= 1.06
        ax_b.plot(dist[mask], s0[mask], color=col, lw=1.35, ls="--", alpha=0.85)
        ax_b.plot(dist[mask], t1[mask], color=col, lw=1.85, ls="-", label=f"Molecule {label}")

        idx_c = np.argmin(np.abs(lams - 1.0))
        ax_b.scatter([dist[idx_c]], [s0[idx_c]], color=col, s=36, zorder=5, edgecolor="white", linewidth=0.6)

        idx_m = int(np.argmin(t1[mask]))
        ax_b.scatter([dist[idx_m]], [t1[idx_m]], color=col, marker="D", s=26, zorder=5, edgecolor="white", linewidth=0.5)

    dA = ab["A"]
    dB = ab["B"]
    distA_c = Y_param * np.linalg.norm(dA["dt_close"])
    distB_c = Y_param * np.linalg.norm(dB["dt_close"])

    ax_b.annotate(
        "Same vertical gap\n" + r"($0.921$ vs $0.927\,|\beta|$)",
        xy=(0.005, 0.925), xytext=(0.045, 1.14),
        fontsize=7.3, color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_OLIVE, lw=0.85, connectionstyle="arc3,rad=0.12"),
    )
    ax_b.annotate(
        r"B closes closer ($U_B = 0.88\,|\beta|$)",
        xy=(distB_c, dB["U"]), xytext=(0.032, 0.48),
        fontsize=7.3, color=C_CLEM,
        arrowprops=dict(arrowstyle="->", color=C_CLEM, lw=0.85, connectionstyle="arc3,rad=0.14"),
    )
    ax_b.annotate(
        r"A closes farther ($U_A = 1.02\,|\beta|$)",
        xy=(distA_c, dA["U"]), xytext=(0.142, 1.17),
        fontsize=7.3, color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )
    ax_b.text(0.015, 0.12, r"$S_0$ (dashed)", fontsize=7.3, color=C_OLIVE)
    ax_b.text(0.015, 0.72, r"$T_1 = S_0 + g$ (solid)", fontsize=7.3, color=C_DARK)

    ax_b.set_xlabel(r"Euclidean bond distortion $\|\mathbf{R}-\mathbf{R}_S\|_2$ ($\mathrm{\AA}$)")
    ax_b.set_ylabel("Hückel–SSH energy relative to $S_0$ ($|\\beta|$)")
    ax_b.set_xlim(-0.01, 0.305)
    ax_b.set_ylim(-0.02, 1.28)
    ax_b.legend(loc="lower right", frameon=False)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.16)
    fig.savefig(OUT / "Fig1.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote Fig1.pdf")


# =========================================================================
# FIGURE 3: Phenylenes and the gluing construction (Acid Dreams palette)
# =========================================================================
def make_fig3_la():
    fig = plt.figure(figsize=(6.8, 3.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.05, 1.0], wspace=0.14, hspace=0.22)

    # Zigzag [4]phenylene: ports (0,0,1), (1,2,2), (2,2,3) -> W-shape
    lks_zz = [(0, 0, 1), (1, 2, 2), (2, 2, 3)]
    xy_zz, bds_zz, ring_zz = build_coords_from_links(lks_zz)
    # Orient horizontally
    xy_zz = xy_zz - xy_zz.mean(axis=0)
    _, ev = np.linalg.eigh(xy_zz.T @ xy_zz)
    xy_zz = xy_zz @ np.column_stack([ev[:, 1], ev[:, 0]])

    # Helical [4]phenylene: ports (0,0,1), (1,2,2), (2,4,3) -> U-shape
    lks_hl = [(0, 0, 1), (1, 2, 2), (2, 4, 3)]
    xy_hl, bds_hl, ring_hl = build_coords_from_links(lks_hl)
    # Align head (rings 0,1,2) of helical to head of zigzag via Kabsch!
    head_atoms = sorted(set(ring_zz[0] + ring_zz[1] + ring_zz[2]))
    P = xy_hl[head_atoms] - xy_hl[head_atoms].mean(axis=0)
    Q = xy_zz[head_atoms] - xy_zz[head_atoms].mean(axis=0)
    U_, _, Vt_ = np.linalg.svd(P.T @ Q)
    R_align = U_ @ Vt_
    xy_hl = (xy_hl - xy_hl[head_atoms].mean(axis=0)) @ R_align + xy_zz[head_atoms].mean(axis=0)

    def ring_set(ring_dict, rids):
        return set(a for r in rids for a in ring_dict[r])

    def is_ring_bond(u, v, ring_dict):
        for atoms in ring_dict.values():
            if u in atoms and v in atoms:
                return True
        return False

    # Panel (a): Zigzag [4]phenylene with H1..H4 and S1..S3
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis("off")
    ax_a.set_aspect("equal")
    for u, v in bds_zz:
        conn = not is_ring_bond(u, v, ring_zz)
        col = C_CLEM if conn else C_DARK
        lw = 2.0 if conn else 1.25
        ax_a.plot([xy_zz[u, 0], xy_zz[v, 0]], [xy_zz[u, 1], xy_zz[v, 1]], color=col, lw=lw, solid_capstyle="round", zorder=2)
    for k in range(4):
        ctr = xy_zz[ring_zz[k]].mean(axis=0)
        ax_a.text(ctr[0], ctr[1], f"$H_{k+1}$", ha="center", va="center", fontsize=8.0, color=C_DARK)
    for k in range(3):
        c1 = xy_zz[ring_zz[k]].mean(axis=0)
        c2 = xy_zz[ring_zz[k + 1]].mean(axis=0)
        mid = 0.5 * (c1 + c2)
        ax_a.text(mid[0], mid[1], f"$S_{k+1}$", ha="center", va="center", fontsize=7.0, color=C_CLEM, fontweight="bold")
    pad = 0.9
    ax_a.set_xlim(xy_zz[:, 0].min() - pad, xy_zz[:, 0].max() + pad)
    ax_a.set_ylim(xy_zz[:, 1].min() - pad, xy_zz[:, 1].max() + pad + 0.5)
    ax_a.set_title(r"$\mathbf{a}$   zigzag [4]phenylene (L/A sequence AA)", loc="left", fontsize=8.2, pad=2)

    # Panel (b): Internal hexagon H_k with L (Autumn Purple) and A (Clementine) modes
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axis("off")
    ax_b.set_aspect("equal")
    # Regular hexagon with bottom horizontal edge h0-h1
    angles = np.deg2rad([-120, -60, 0, 60, 120, 180])
    hx = np.column_stack([np.cos(angles), np.sin(angles)])
    # Draw S_{k-1} dashed square below h0-h1
    s0, s1 = hx[0], hx[1]
    d_down = np.array([0.0, -1.0])
    s2, s3 = s1 + d_down, s0 + d_down
    ax_b.plot([s0[0], s3[0], s2[0], s1[0]], [s0[1], s3[1], s2[1], s1[1]], color=C_OLIVE, lw=1.0, ls="--")
    ax_b.text(0.0, -1.35, r"$S_{k-1}$", ha="center", va="center", fontsize=7.6, color=C_DARK)
    # Draw hexagon edges
    edge_styles = {
        (0, 1): (C_DARK, 2.2),     # shared with S_{k-1}
        (1, 2): (C_DARK, 1.15),
        (2, 3): (C_CLEM, 2.5),     # mode A
        (3, 4): (C_PURPLE, 2.5),   # mode L
        (4, 5): (C_CLEM, 2.5),     # mode A
        (5, 0): (C_DARK, 1.15),
    }
    for (u, v), (col, lw) in edge_styles.items():
        ax_b.plot([hx[u, 0], hx[v, 0]], [hx[u, 1], hx[v, 1]], color=col, lw=lw, solid_capstyle="round")
    lbl_pos = [(-0.78, -0.95), (0.78, -0.95), (1.28, 0.0), (0.68, 1.08), (-0.68, 1.08), (-1.28, 0.0)]
    for idx, (lx, ly) in enumerate(lbl_pos):
        ax_b.text(lx, ly, f"$h_{idx}$", ha="center", va="center", fontsize=7.6, color=C_DARK)
    ax_b.text(0.0, 1.28, "L", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_PURPLE)
    ax_b.text(1.05, 0.68, "A", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_CLEM)
    ax_b.text(-1.05, 0.68, "A", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_CLEM)
    ax_b.set_xlim(-1.9, 1.9)
    ax_b.set_ylim(-2.05, 1.65)
    ax_b.set_title(r"$\mathbf{b}$   hexagon $H_k$", loc="left", fontsize=8.2, pad=2)

    # Panel (c): Tail B glued at ab (zigzag)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axis("off")
    ax_c.set_aspect("equal")
    head_s = ring_set(ring_zz, [0, 1, 2])
    tail_s = ring_set(ring_zz, [3])
    # Alternative angular bond on H3 (ring 2, port 4)
    alt_u, alt_v = ring_zz[2][4], ring_zz[2][5]
    for u, v in bds_zz:
        if u in head_s and v in head_s:
            if {u, v} == {alt_u, alt_v}:
                ax_c.plot([xy_zz[u, 0], xy_zz[v, 0]], [xy_zz[u, 1], xy_zz[v, 1]], color=C_TEMPT, lw=2.0, ls=":", zorder=3)
            else:
                ax_c.plot([xy_zz[u, 0], xy_zz[v, 0]], [xy_zz[u, 1], xy_zz[v, 1]], color=C_OLIVE, lw=1.35, solid_capstyle="round", zorder=2)
        elif u in tail_s and v in tail_s:
            ax_c.plot([xy_zz[u, 0], xy_zz[v, 0]], [xy_zz[u, 1], xy_zz[v, 1]], color=C_PURPLE, lw=1.65, solid_capstyle="round", zorder=2)
        else:
            ax_c.plot([xy_zz[u, 0], xy_zz[v, 0]], [xy_zz[u, 1], xy_zz[v, 1]], color=C_CLEM, lw=2.1, solid_capstyle="round", zorder=3)
    ax_c.text(*xy_zz[ring_zz[1]].mean(axis=0), "$A$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_DARK)
    ax_c.text(*xy_zz[ring_zz[3]].mean(axis=0), "$B$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_PURPLE)
    # Label a, b, c, d at the S3 four-membered ring
    a_atom, b_atom = ring_zz[2][2], ring_zz[2][3]
    c_atom, d_atom = ring_zz[3][0], ring_zz[3][1]
    ctr_h3 = xy_zz[ring_zz[2]].mean(axis=0)
    ctr_h4 = xy_zz[ring_zz[3]].mean(axis=0)
    for atm, lbl, ctr in [(a_atom, "$a$", ctr_h3), (b_atom, "$b$", ctr_h3), (c_atom, "$c$", ctr_h4), (d_atom, "$d$", ctr_h4)]:
        p = xy_zz[atm]
        v_in = ctr - p
        v_in = v_in / np.linalg.norm(v_in) * 0.42
        ax_c.text(p[0] + v_in[0], p[1] + v_in[1], lbl, ha="center", va="center", fontsize=7.0, color=C_DARK)
    ax_c.set_xlim(xy_zz[:, 0].min() - pad, xy_zz[:, 0].max() + pad)
    ax_c.set_ylim(xy_zz[:, 1].min() - pad, xy_zz[:, 1].max() + pad + 0.3)
    ax_c.set_title(r"$\mathbf{c}$   tail $B$ glued at $ab$ (zigzag)", loc="left", fontsize=8.2, pad=2)

    # Panel (d): Reglued at the other A bond (helical)
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    ax_d.set_aspect("equal")
    head_h = ring_set(ring_hl, [0, 1, 2])
    tail_h = ring_set(ring_hl, [3])
    for u, v in bds_hl:
        if u in head_h and v in head_h:
            ax_d.plot([xy_hl[u, 0], xy_hl[v, 0]], [xy_hl[u, 1], xy_hl[v, 1]], color=C_OLIVE, lw=1.35, solid_capstyle="round", zorder=2)
        elif u in tail_h and v in tail_h:
            ax_d.plot([xy_hl[u, 0], xy_hl[v, 0]], [xy_hl[u, 1], xy_hl[v, 1]], color=C_PURPLE, lw=1.65, solid_capstyle="round", zorder=2)
        else:
            ax_d.plot([xy_hl[u, 0], xy_hl[v, 0]], [xy_hl[u, 1], xy_hl[v, 1]], color=C_CLEM, lw=2.1, solid_capstyle="round", zorder=3)
    ax_d.text(*xy_hl[ring_hl[1]].mean(axis=0), "$A$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_DARK)
    ax_d.text(*xy_hl[ring_hl[3]].mean(axis=0), "$B$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_PURPLE)
    ax_d.set_xlim(xy_hl[:, 0].min() - pad, xy_hl[:, 0].max() + pad)
    ax_d.set_ylim(xy_hl[:, 1].min() - pad, xy_hl[:, 1].max() + pad + 0.3)
    ax_d.set_title(r"$\mathbf{d}$   reglued at other A bond (helical)", loc="left", fontsize=8.2, pad=2)

    fig.savefig(OUT / "Fig3.pdf", bbox_inches="tight")
    plt.close(fig)


# =========================================================================
# FIGURE 4: Bridge rho -> N_eff^(2/inf) -> U -> E_T1 (Acid Dreams colormap!)
# =========================================================================
def make_fig4():
    rows = DATA["bridge"]
    sub48 = [r for r in rows if r["N"] >= 4]
    ab = DATA["ab"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={"wspace": 0.34})
    norm = plt.Normalize(3.8, 8.2)

    # Panel (a): rho vs U
    ax = axes[0]
    ax.text(-0.18, 1.04, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold")
    sc = ax.scatter(
        [r["rho"] for r in sub48],
        [r["U"] for r in sub48],
        c=[r["N"] for r in sub48],
        cmap=CMAP_ACID, norm=norm, s=12, alpha=0.88, edgecolors="none", zorder=3,
    )
    ax.scatter([ab["A"]["rho"]], [ab["A"]["U"]], color=C_PURPLE, marker="o", s=36, edgecolor="white", lw=0.75, zorder=5)
    ax.scatter([ab["B"]["rho"]], [ab["B"]["U"]], color=C_RED, marker="s", s=32, edgecolor="white", lw=0.75, zorder=5)
    ax.text(ab["A"]["rho"] + 0.005, ab["A"]["U"] + 0.01, "A", fontsize=7.3, color=C_PURPLE, fontweight="bold")
    ax.text(ab["B"]["rho"] + 0.005, ab["B"]["U"] - 0.032, "B", fontsize=7.3, color=C_RED, fontweight="bold")
    ax.text(0.05, 0.88, r"$r_s = 0.966$", transform=ax.transAxes, fontsize=7.6, color=C_DARK)
    ax.set_xlabel(r"Closure threshold $\rho$")
    ax.set_ylabel(r"Closure energy $U$ ($|\beta|$)")
    ax.set_xlim(0.01, 0.215)
    ax.set_ylim(0.58, 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): N_eff^(2/inf) vs N
    ax = axes[1]
    ax.text(-0.18, 1.04, "b", transform=ax.transAxes, fontsize=10.5, fontweight="bold")
    rng = np.random.default_rng(42)
    Ns = list(range(2, 9))
    means = []
    for N_val in Ns:
        vals = [r["neff_2inf"] for r in rows if r["N"] == N_val]
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(
            N_val + jitter, vals,
            color=CMAP_ACID(norm(N_val)) if N_val >= 4 else C_OLIVE,
            s=9, alpha=0.65, edgecolors="none", zorder=2,
        )
        means.append(np.mean(vals))
    ax.plot(Ns, means, color=C_DARK, lw=1.3, marker="o", markersize=3.5, zorder=4, label=r"Mean $N_{\mathrm{eff}}^{(2/\infty)}$")
    ax.scatter([9], [ab["A"]["neff_2inf"]], color=C_PURPLE, marker="o", s=36, edgecolor="white", lw=0.75, zorder=5)
    ax.scatter([9], [ab["B"]["neff_2inf"]], color=C_RED, marker="s", s=32, edgecolor="white", lw=0.75, zorder=5)
    ax.text(9.18, ab["A"]["neff_2inf"], "A", fontsize=7.3, color=C_PURPLE, fontweight="bold", va="center")
    ax.text(9.18, ab["B"]["neff_2inf"], "B", fontsize=7.3, color=C_RED, fontweight="bold", va="center")
    ax.set_xlabel("Number of benzene rings $N$")
    ax.set_ylabel(r"Effective bonds $N_{\mathrm{eff}}^{(2/\infty)}$")
    ax.set_xlim(1.5, 9.8)
    ax.set_ylim(3.5, 9.2)
    ax.set_xticks([2, 4, 6, 8, 9])
    ax.text(0.05, 0.87, r"Total bonds $m = 14\to 70$", transform=ax.transAxes, fontsize=7.1, color=C_OLIVE)
    ax.legend(loc="lower left", frameon=False, fontsize=7.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): U vs E_T1
    ax = axes[2]
    ax.text(-0.18, 1.04, "c", transform=ax.transAxes, fontsize=10.5, fontweight="bold")
    xline = np.linspace(0.0, 1.18, 50)
    ax.plot(xline, xline, color=C_OLIVE, lw=1.1, label=r"$E_{T_1} = U$ (bound)")
    ax.plot(xline, 0.82 * xline, color=C_TEMPT, lw=1.15, ls="--", label=r"$0.82\,U$ (mean)")
    ax.scatter(
        [r["U"] for r in sub48],
        [r["ET1"] for r in sub48],
        c=[r["N"] for r in sub48],
        cmap=CMAP_ACID, norm=norm, s=12, alpha=0.88, edgecolors="none", zorder=3,
    )
    ax.scatter([ab["A"]["U"]], [ab["A"]["ET1"]], color=C_PURPLE, marker="o", s=36, edgecolor="white", lw=0.75, zorder=5)
    ax.scatter([ab["B"]["U"]], [ab["B"]["ET1"]], color=C_RED, marker="s", s=32, edgecolor="white", lw=0.75, zorder=5)
    ax.set_xlabel(r"Closure energy $U$ ($|\beta|$)")
    ax.set_ylabel(r"Triplet energy $E_{T_1}$ ($|\beta|$)")
    ax.set_xlim(0.55, 1.18)
    ax.set_ylim(0.45, 1.15)
    ax.legend(loc="upper left", frameon=False, fontsize=7.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    cbar = fig.colorbar(sc, ax=axes, fraction=0.018, pad=0.02, ticks=[4, 5, 6, 7, 8])
    cbar.set_label("$N$", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0)

    fig.savefig(OUT / "Fig4.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote Fig4.pdf")


# =========================================================================
# FIGURE 6: Asymptotic scaling (Acid Dreams palette)
# =========================================================================
def make_fig6():
    sc = DATA["scaling"]
    fig = plt.figure(figsize=(7.0, 2.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.15, 1.10], wspace=0.32)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis("off")
    ax_a.set_xlim(-5.5, 5.5)
    ax_a.set_ylim(-6.2, 6.2)
    ax_a.text(-5.4, 5.8, "a", fontsize=10.5, fontweight="bold", va="top")

    def make_lin(N): return [(i, 0 if i == 0 else 3, i + 1) for i in range(N - 1)]
    def make_zz(N): return [(i, 0 if i == 0 else (2 if i % 2 == 1 else 4), i + 1) for i in range(N - 1)]
    def make_hel(N): return [(i, 0 if i == 0 else 2, i + 1) for i in range(N - 1)]
    def make_br4(N):
        M = N - 3
        lks = make_zz(M)
        lks += [(1, 4, M), (M, 3, M + 1), (M + 1, 3, M + 2)]
        return lks

    specs = [
        ("Linear (LLL)", make_lin(5), C_PURPLE, (0.0, 4.55), 0.36, 0),
        ("Zigzag (AAA)", make_hel(5), C_TEMPT, (0.0, 1.65), 0.36, 0),
        ("Helical (AAA)", make_zz(5), C_RED, (0.0, -1.50), 0.34, 0),
        ("Branched + L4 arm", make_br4(7), C_CLEM, (0.0, -4.65), 0.28, 0),
    ]
    for title, lks, col, off, scl, rot in specs:
        xy, bds, _ = build_coords_from_links(lks)
        draw_skeleton(ax_a, xy, bds, bond_color=col, lw=1.1, offset=off, scale=scl, rotate_deg=rot, align_horizontal=True)
        ax_a.text(0.0, off[1] + 1.15, title, fontsize=7.2, color=col, ha="center", fontweight="bold")

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.text(-0.18, 1.04, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold")

    series = [
        ("linear", "Linear", C_PURPLE, "o"),
        ("helical", "Zigzag", C_TEMPT, "^"),
        ("zigzag", "Helical", C_RED, "v"),
        ("branched_L4", "Branched + L4", C_CLEM, "s"),
    ]
    for key, lab, col, mk in series:
        pts = sc[key]
        x = np.array([p["N"] + 1 for p in pts], float)
        rho = np.array([p["rho"] for p in pts], float)
        gap = np.array([p["gap"] for p in pts], float)
        ax_b.loglog(x, rho, color=col, lw=1.35, marker=mk, markersize=3.0, label=lab)
        ax_b.loglog(x, gap, color=col, lw=1.0, ls="--", marker=mk, markersize=2.6, markerfacecolor="white", alpha=0.85)

    x_ref = np.linspace(5, 55, 80)
    ax_b.loglog(x_ref, np.pi ** 2 / (x_ref ** 2), color=C_DARK, lw=0.8, ls=":", alpha=0.8)
    ax_b.loglog(x_ref, np.pi ** 2 / (4.0 * x_ref ** 2), color=C_DARK, lw=0.8, ls=":", alpha=0.8)
    ax_b.text(20.0, 0.028, r"$\pi^2/(N+1)^2$", fontsize=6.7, color=C_DARK, rotation=-33)
    ax_b.text(9.0, 0.0020, r"$\pi^2/[4(N+1)^2]$", fontsize=6.7, color=C_DARK, rotation=-33)
    ax_b.text(0.05, 0.06, r"Solid: $\rho_N$  |  Dashed: $g_N$", transform=ax_b.transAxes, fontsize=6.8, color=C_OLIVE)

    ax_b.set_xlabel("$N + 1$")
    ax_b.set_ylabel(r"$\rho_N$ and $g_N$ ($|\beta|$)")
    ax_b.set_xlim(2.7, 58)
    ax_b.set_ylim(7e-4, 1.4)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.text(-0.18, 1.04, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold")
    ax_c.axhline(0.25, color=C_DARK, lw=0.9, ls=":", label=r"Limit $1/4$")
    for key, lab, col, mk in series:
        pts = sc[key]
        x = np.array([p["N"] for p in pts if p["N"] <= 30], float)
        rat = np.array([p["ratio"] for p in pts if p["N"] <= 30], float)
        ax_c.plot(x, rat, color=col, lw=1.35, marker=mk, markersize=3.0, label=lab)
    ax_c.set_xlabel("Number of benzene rings $N$")
    ax_c.set_ylabel(r"Ratio $\rho_N / g_N$ ($|\beta|^{-1}$)")
    ax_c.set_xlim(1.5, 31.5)
    ax_c.set_ylim(0.192, 0.275)
    ax_c.legend(loc="lower right", frameon=False, fontsize=6.7, ncol=2, columnspacing=0.8, handlelength=1.4)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    fig.savefig(OUT / "Fig6.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote Fig6.pdf")


# =========================================================================
# FIGURE 7: Real-space localization in Molecule A vs B (Acid Dreams palette)
# =========================================================================
def make_fig7():
    ab = DATA["ab"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"wspace": 0.08})

    for ax, label, title, sub_note, rot in [
        (axes[0], "A", "Molecule A (delocalized closure)",
         r"$\rho = 0.149$, $N_{\mathrm{eff}}^{(2/\infty)} = 6.58$" "\n" r"Zero mode spread over 8 of 9 rings", 0),
        (axes[1], "B", "Molecule B (localized on L3 arm)",
         r"$\rho = 0.129$, $N_{\mathrm{eff}}^{(2/\infty)} = 5.33$" "\n" r"90% of zero mode & 89% of $\Delta R$ on 3 rings", -15),
    ]:
        d = ab[label]
        pts = np.asarray(d["coords"], float)
        pts = pts - pts.mean(axis=0)
        if rot != 0:
            th = np.deg2rad(rot)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            pts = pts @ R.T
        edges = d["edges"]
        dR = np.asarray(d["dR_T1"], float)
        orb = np.asarray(d["orbital"], float)

        for u, v in edges:
            ax.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], color="#e5e3d8", lw=1.0, zorder=1)

        max_dR = max(np.max(np.abs(ab["A"]["dR_T1"])), np.max(np.abs(ab["B"]["dR_T1"])))
        for (u, v), dr in zip(edges, dR):
            col = C_RED if dr < 0 else C_PURPLE
            lw = 0.4 + 3.2 * (abs(dr) / max_dR)
            alpha = 0.28 + 0.72 * (abs(dr) / max_dR)
            ax.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=2)

        max_orb = max(np.max(ab["A"]["orbital"]), np.max(ab["B"]["orbital"]))
        sizes = 180.0 * (orb / max_orb)
        ax.scatter(pts[:, 0], pts[:, 1], s=sizes, facecolor=C_GOLD, edgecolor=C_CLEM, lw=0.65, alpha=0.72, zorder=4)

        ax.set_aspect("equal")
        ax.axis("off")
        pad = 1.6
        ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
        ax.set_ylim(pts[:, 1].min() - pad - 0.8, pts[:, 1].max() + pad + 0.5)
        panel_lbl = "a" if label == "A" else "b"
        ax.set_title(f"{panel_lbl}   {title}", loc="left", fontsize=8.8, fontweight="bold", pad=4)
        ax.text(0.5, 0.02, sub_note, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.4, color=C_DARK)

    handles = [
        Line2D([0], [0], color=C_RED, lw=2.5, label=r"$T_1$ bond shortens ($\Delta R < 0$)"),
        Line2D([0], [0], color=C_PURPLE, lw=2.5, label=r"$T_1$ bond lengthens ($\Delta R > 0$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GOLD, markeredgecolor=C_CLEM, markersize=7, label="Closing-orbital weight"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(OUT / "Fig7.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote Fig7.pdf")


# =========================================================================
# FIGURE 8: Exact 2D (q_+, q_-) landscape & one-sided pattern (Acid Dreams!)
# =========================================================================
def make_fig8():
    a3 = DATA["ang3_2d"]
    qp = np.array(a3["qp_grid"])
    qm = np.array(a3["qm_grid"])
    E2d = np.array(a3["E_T1_2d"])

    fig = plt.figure(figsize=(6.9, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.26)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.text(-0.15, 1.04, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold")

    QM, QP = np.meshgrid(qm, qp)
    levels = np.linspace(0.875, 1.32, 18)
    cf = ax_a.contourf(QM, QP, E2d, levels=levels, cmap=CMAP_CONTOUR, extend="max", alpha=0.90)
    ax_a.contour(QM, QP, E2d, levels=levels[::2], colors="#3a2033", linewidths=0.45, alpha=0.55)

    ax_a.axvline(0.0, color=C_DARK, lw=1.0, ls="--", zorder=3)
    ax_a.text(0.008, 0.228, "Mirror plane\n($q_- = 0$)", fontsize=7.0, color=C_DARK, va="top")

    ax_a.scatter([0.0], [0.0], color=C_DARK, marker="o", s=26, zorder=5, label=r"$S_0$ minimum")
    ax_a.scatter([0.0], [a3["qp_sym"]], color=C_OLIVE, marker="s", s=34, edgecolor=C_DARK, lw=0.65, zorder=6, label=r"Symmetric $T_1$ ($0.899\,|\beta|$)")
    ax_a.scatter(
        [-a3["qm_brk"], a3["qm_brk"]],
        [a3["qp_brk"], a3["qp_brk"]],
        color=C_RED, marker="D", s=34, edgecolor="white", lw=0.65, zorder=6,
        label=r"Broken-sym. $T_1$ ($0.877\,|\beta|$)",
    )
    ax_a.scatter(
        [-a3["qm_close"], a3["qm_close"]],
        [a3["qp_close"], a3["qp_close"]],
        color=C_GOLD, marker="*", s=98, edgecolor=C_DARK, lw=0.6, zorder=7,
        label=r"Closed-gap points ($g=0$)",
    )

    ax_a.set_xlabel(r"Antisymmetric distortion $q_-$ ($\mathrm{\AA}$)")
    ax_a.set_ylabel(r"Symmetric distortion $q_+$ ($\mathrm{\AA}$)")
    ax_a.set_xlim(-0.26, 0.26)
    ax_a.set_ylim(-0.025, 0.24)
    ax_a.legend(loc="lower center", frameon=False, fontsize=6.7, ncol=2, bbox_to_anchor=(0.5, -0.34))

    cbar = fig.colorbar(cf, ax=ax_a, fraction=0.042, pad=0.02, ticks=[0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    cbar.set_label(r"$E_{T_1}(q_+, q_-)$ ($|\beta|$)", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.0)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axis("off")
    ax_b.text(0.0, 1.04, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold")

    pts = np.asarray(a3["coords"], float)
    pts = pts - pts.mean(axis=0)
    _, evecs = np.linalg.eigh(pts.T @ pts)
    pts = pts @ np.column_stack([evecs[:, 1], evecs[:, 0]])
    edges = a3["edges"]
    dR_brk = np.asarray(a3["dR_T1_brk"], float)
    max_dr = np.max(np.abs(dR_brk))

    ax_b.plot([0.0, 0.0], [pts[:, 1].min() - 0.35, pts[:, 1].max() + 1.05], color=C_OLIVE, lw=1.0, ls="--", zorder=1)
    ax_b.text(0.15, pts[:, 1].max() + 0.9, "Mirror plane\n" + r"($\kappa_{\mathrm{L}} = \kappa_{\mathrm{R}}$)", fontsize=7.2, color=C_OLIVE, va="top")

    for (u, v), dr in zip(edges, dR_brk):
        col = C_RED if dr < 0 else C_PURPLE
        lw = 0.6 + 3.4 * (abs(dr) / max_dr)
        alpha = 0.30 + 0.70 * (abs(dr) / max_dr)
        ax_b.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=3)

    ax_b.set_aspect("equal")
    ax_b.set_xlim(pts[:, 0].min() - 1.2, pts[:, 0].max() + 1.2)
    ax_b.set_ylim(pts[:, 1].min() - 1.8, pts[:, 1].max() + 1.4)
    ax_b.text(
        0.5, 0.04,
        "One-sided broken-symmetry $T_1$\n"
        r"Closure requires $\kappa_{\mathrm{L}}\kappa_{\mathrm{R}} < 0$",
        transform=ax_b.transAxes, ha="center", va="bottom", fontsize=7.6, color=C_DARK,
    )

    fig.savefig(OUT / "Fig8.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote Fig8.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig3_la()
    make_fig4()
    make_fig6()
    make_fig7()
    make_fig8()
    print("All six Acid Dreams figures generated successfully!")
