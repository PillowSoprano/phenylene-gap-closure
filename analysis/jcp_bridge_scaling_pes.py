"""Compute the JCP physical analyses with repository-relative paths:
  1. Bridge metrics (rho, ||dt||_inf, ||dt||_2, N_eff^(2/inf), U_el, U, E_T1) across N = 2..8.
  2. Exact Hueckel-SSH closure-path PES & real-space localization for Molecules A and B.
  3. Exact asymptotic scaling of rho_N, g_N, and rho_N/g_N for linear (N <= 50),
     zigzag, helical, and branched-plus-L4-arm phenylenes (N <= 30).
  4. Exact 2D Hueckel-SSH T1 energy & gap landscape of angular [3]phenylene in (q_+, q_-).

Run from analysis/:  python jcp_bridge_scaling_pes.py
Writes:              analysis/jcp_upgrade_data.json
"""
import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "gapclosure" / "src"))

from gapclosure.skeleton import _Builder
from gapclosure.threshold import closure_threshold
from gapclosure.tree import PhenyleneTree

BH = REPO / "beyond_huckel"
OUT_JSON = Path(__file__).resolve().parent / "jcp_upgrade_data.json"

# Kwapisz-Stolarczyk Hueckel-SSH parameters
R0, X, Y, RREF = 1.523, 0.189, 0.2756, 1.397
K = 2.0 / (X * Y)


def t_of_R(R):
    return 1.0 + (RREF - R) / Y


def R_of_t(t):
    return RREF - Y * (t - 1.0)


def bipartition_from_edges(n, edges):
    col = -np.ones(n, dtype=int)
    col[0] = 0
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    st = [0]
    while st:
        u = st.pop()
        for v in adj[u]:
            if col[v] < 0:
                col[v] = 1 - col[u]
                st.append(v)
    A = [v for v in range(n) if col[v] == 0]
    B = [v for v in range(n) if col[v] == 1]
    ai = {v: i for i, v in enumerate(A)}
    bi = {v: i for i, v in enumerate(B)}
    rr = np.array([ai[a] if col[a] == 0 else ai[b] for a, b in edges])
    cc = np.array([bi[b] if col[a] == 0 else bi[a] for a, b in edges])
    return rr, cc


def hssh_relax(n, ia, ib, occ="S0", R_init=None):
    nh = n // 2
    m = len(ia)
    R = np.full(m, RREF) if R_init is None else np.array(R_init, dtype=float).copy()
    w_occ = np.zeros(n)
    w_occ[:nh] = 2.0
    if occ == "T1":
        w_occ[nh - 1] = 1.0
        w_occ[nh] = 1.0
    for _ in range(10000):
        t = t_of_R(R)
        H = np.zeros((n, n))
        H[ia, ib] = -t
        H[ib, ia] = -t
        e, C = np.linalg.eigh(H)
        p = (C[ia] * C[ib]) @ w_occ
        Rn = R0 - X * p
        if np.max(np.abs(Rn - R)) < 1e-12:
            R = Rn
            break
        R = 0.5 * R + 0.5 * Rn
    t = t_of_R(R)
    H = np.zeros((n, n))
    H[ia, ib] = -t
    H[ib, ia] = -t
    e, C = np.linalg.eigh(H)
    E = float(w_occ @ e) + 0.5 * K * float(np.sum((R - R0) ** 2))
    return R, E, float(e[nh] - e[nh - 1])


def hssh_energy_at_R(n, ia, ib, R):
    nh = n // 2
    t = t_of_R(R)
    H = np.zeros((n, n))
    H[ia, ib] = -t
    H[ib, ia] = -t
    e = np.linalg.eigvalsh(H)
    w_s0 = np.zeros(n)
    w_s0[:nh] = 2.0
    E_s0 = float(w_s0 @ e) + 0.5 * K * float(np.sum((R - R0) ** 2))
    gap = float(e[nh] - e[nh - 1])
    return E_s0, E_s0 + gap, gap


def nearest_l2_closure(n, ia, ib, rr, cc, tS, rho, s_pat):
    nh = n // 2

    def Tmat(t):
        M = np.zeros((nh, nh))
        M[rr, cc] = t
        return M

    tc = 1.0 + rho * s_pat
    tc = tc * (tc @ tS) / (tc @ tc)
    g = tc - tS
    for _ in range(250):
        Ut, _, Vt = np.linalg.svd(Tmat(tS + g))
        u, v = Ut[:, -1], Vt[-1]
        dirn = u[rr] * v[cc]
        dirn /= np.linalg.norm(dirn)
        best = None
        for sg in (1, -1):
            f = lambda c: np.linalg.det(Tmat(tS + sg * c * dirn))
            f0 = f(0.0)
            grid = np.linspace(0.0, 1.5 * np.linalg.norm(g) + 1e-3, 200)
            for a_, b_ in zip(grid[:-1], grid[1:]):
                if np.sign(f(b_)) != np.sign(f0):
                    lo, hi = a_, b_
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        if np.sign(f(mid)) == np.sign(f0):
                            lo = mid
                        else:
                            hi = mid
                    if best is None or hi < best[0]:
                        best = (hi, sg)
                    break
        if best is None:
            break
        gn = best[1] * best[0] * dirn
        if np.linalg.norm(gn - g) < 1e-10:
            g = gn
            break
        g = 0.5 * g + 0.5 * gn
    return g


def build_sk(links):
    b = _Builder()
    ring = {0: list(range(6))}
    for i, a, j in links:
        c = ring[i]
        sq = b.fuse(c[a % 6], c[(a + 1) % 6], 4)
        hx = b.fuse(sq[2], sq[1], 6)
        ring[j] = [hx[5], hx[0], hx[1], hx[2], hx[3], hx[4]]
    return b.skeleton("")


def huckel_gap_from_links(links):
    sk = build_sk(links)
    n = sk.n
    H = np.zeros((n, n))
    for u, v in sk.bonds:
        H[u, v] = H[v, u] = -1.0
    e = np.linalg.eigvalsh(H)
    return float(e[n // 2] - e[n // 2 - 1])


def rho_from_links(N, links):
    links4 = [(i, a % 6, j, 0) for i, a, j in links]
    lo, hi = PhenyleneTree(N, links4).bracket(bits=30)
    return float(0.5 * (lo + hi))


def main():
    D = json.load(open(BH / "patterns_N2-9.json"))
    D_by_id = {d["id"]: d for d in D}
    H_scan = {r["id"]: r for r in json.load(open(BH / "t1_scan.json"))}
    COORDS = json.load(open(BH / "coords_N2-9.json"))

    # 1. Bridge analysis (N = 2..8)
    bridge_rows = []
    for d in D:
        if d["N"] > 8:
            continue
        cp = d["cp"]
        edges = [(a, b) for a, b, _ in cp]
        s_pat = np.array([c for *_, c in cp], float)
        n = 6 * d["N"]
        ia = np.array([a for a, _ in edges])
        ib = np.array([b for _, b in edges])
        rr, cc = bipartition_from_edges(n, edges)

        RS, ES, g0 = hssh_relax(n, ia, ib, "S0")
        tS = t_of_R(RS)
        dt = nearest_l2_closure(n, ia, ib, rr, cc, tS, d["rho"], s_pat)
        Rc = R_of_t(tS + dt)
        Ec, _, _ = hssh_energy_at_R(n, ia, ib, Rc)
        U = Ec - ES
        U_el = 0.5 * K * float(np.sum((Rc - RS) ** 2))
        dt_l2_sq = float(np.sum(dt ** 2))
        dt_linf = float(np.max(np.abs(dt)))
        bridge_rows.append(
            dict(
                id=d["id"], N=d["N"], m_bonds=len(edges), rho=d["rho"], g0=g0,
                ET1=H_scan[d["id"]]["ET1_adiabatic"], U=U, U_el=U_el,
                dt_l2=float(np.sqrt(dt_l2_sq)), dt_linf=dt_linf,
                dt_rel_linf=float(np.max(np.abs(dt / tS))),
                neff_2inf=dt_l2_sq / (dt_linf ** 2),
                ipr=(dt_l2_sq ** 2) / float(np.sum(dt ** 4)),
                softening=U / U_el,
            )
        )

    # 2. Molecules A & B exact Hueckel-SSH PES
    ab_data = {}
    for label, cid in [("A", "PT09-00009"), ("B", "PT09-00036")]:
        d = D_by_id[cid]
        cp = d["cp"]
        edges = [(a, b) for a, b, _ in cp]
        s_pat = np.array([c for *_, c in cp], float)
        n = 6 * d["N"]
        ia = np.array([a for a, _ in edges])
        ib = np.array([b for _, b in edges])
        rr, cc = bipartition_from_edges(n, edges)

        RS, ES, g0_rel = hssh_relax(n, ia, ib, "S0")
        tS = t_of_R(RS)
        dt = nearest_l2_closure(n, ia, ib, rr, cc, tS, d["rho"], s_pat)
        Rc = R_of_t(tS + dt)
        Ec, _, _ = hssh_energy_at_R(n, ia, ib, Rc)
        U = Ec - ES

        rng = np.random.default_rng(1)
        best_T1 = None
        for k in range(5):
            start = RS if k == 0 else RS + rng.normal(0, 0.02, len(RS))
            RT_k, ET_k, _ = hssh_relax(n, ia, ib, "T1", start)
            if best_T1 is None or ET_k < best_T1[1] - 1e-9:
                best_T1 = (RT_k, ET_k)
        RT, ET = best_T1

        lams = np.linspace(0.0, 1.15, 116)
        s0_curve, t1_curve, gap_curve = [], [], []
        for lam in lams:
            e_s0, e_t1, g_lam = hssh_energy_at_R(n, ia, ib, RS + lam * (Rc - RS))
            s0_curve.append(e_s0 - ES)
            t1_curve.append(e_t1 - ES)
            gap_curve.append(g_lam)

        res = closure_threshold(build_sk(d["links"]))
        dt_l2_sq = float(np.sum(dt ** 2))
        dt_linf = float(np.max(np.abs(dt)))
        ab_data[label] = dict(
            id=cid, rho=float(d["rho"]), g_unif=float(res.gap), g0_rel=float(g0_rel),
            U=float(U), ET1=float(ET - ES), neff_2inf=float(dt_l2_sq / (dt_linf ** 2)),
            dt_linf=float(dt_linf), lams=lams.tolist(), s0_curve=s0_curve,
            t1_curve=t1_curve, gap_curve=gap_curve, edges=edges, coords=COORDS[cid],
            orbital=[float(x) for x in res.orbital],
            dR_T1=(RT - RS).tolist(), dt_close=dt.tolist(),
        )

    # 3. Asymptotic scaling
    def make_linear_links(N): return [(i, 0 if i == 0 else 3, i + 1) for i in range(N - 1)]
    def make_helical_links(N): return [(i, 0 if i == 0 else (2 if i % 2 == 1 else 4), i + 1) for i in range(N - 1)]
    def make_zigzag_links(N): return [(i, 0 if i == 0 else 2, i + 1) for i in range(N - 1)]
    def make_branched_L4_links(N):
        M = N - 3
        lks = make_helical_links(M)
        lks += [(1, 4, M), (M, 3, M + 1), (M + 1, 3, M + 2)]
        return lks

    scaling_data = {"linear": [], "zigzag": [], "helical": [], "branched_L4": []}
    for N in list(range(2, 16)) + [18, 20, 25, 30, 40, 50]:
        lks = make_linear_links(N)
        r, g = rho_from_links(N, lks), huckel_gap_from_links(lks)
        scaling_data["linear"].append(dict(N=N, rho=r, gap=g, ratio=r / g))
    for N in list(range(2, 16)) + [18, 20, 25, 30]:
        for key, fn in [("helical", make_zigzag_links), ("zigzag", make_helical_links)]:
            lks = fn(N)
            r, g = rho_from_links(N, lks), huckel_gap_from_links(lks)
            scaling_data[key].append(dict(N=N, rho=r, gap=g, ratio=r / g))
        if N >= 6:
            lks = make_branched_L4_links(N)
            r, g = rho_from_links(N, lks), huckel_gap_from_links(lks)
            scaling_data["branched_L4"].append(dict(N=N, rho=r, gap=g, ratio=r / g))

    # 4. Angular [3]phenylene exact 2D landscape (PT03-00001)
    d_ang3 = D_by_id["PT03-00001"]
    cp_a3 = d_ang3["cp"]
    edges_a3 = [(a, b) for a, b, _ in cp_a3]
    s_pat_a3 = np.array([c for *_, c in cp_a3], float)
    n_a3 = 18
    ia_a3 = np.array([a for a, _ in edges_a3])
    ib_a3 = np.array([b for _, b in edges_a3])
    rr_a3, cc_a3 = bipartition_from_edges(n_a3, edges_a3)

    RS_a3, ES_a3, _ = hssh_relax(n_a3, ia_a3, ib_a3, "S0")
    tS_a3 = t_of_R(RS_a3)
    dt_L = nearest_l2_closure(n_a3, ia_a3, ib_a3, rr_a3, cc_a3, tS_a3, d_ang3["rho"], s_pat_a3)

    coords_a3 = np.array(COORDS["PT03-00001"], float)
    c0 = coords_a3 - coords_a3.mean(axis=0)
    _, evecs = np.linalg.eigh(c0.T @ c0)
    perm_atom = None
    for ax in (0, 1):
        u = evecs[:, ax]
        refl = c0 - 2.0 * np.outer(c0 @ u, u)
        p, ok = [], True
        for i in range(n_a3):
            dists = np.linalg.norm(c0 - refl[i], axis=1)
            j = int(np.argmin(dists))
            if dists[j] > 1e-2:
                ok = False
                break
            p.append(j)
        if ok and p != list(range(n_a3)):
            perm_atom = p
            break
    edge_idx = {tuple(sorted(e)): idx for idx, e in enumerate(edges_a3)}
    perm_bond = [edge_idx[tuple(sorted((perm_atom[a], perm_atom[b])))] for a, b in edges_a3]
    dt_R = dt_L[perm_bond]

    dR_L, dR_R = -Y * dt_L, -Y * dt_R
    v_plus, v_minus = 0.5 * (dR_L + dR_R), 0.5 * (dR_L - dR_R)
    e_plus, e_minus = v_plus / np.linalg.norm(v_plus), v_minus / np.linalg.norm(v_minus)
    qp_close, qm_close = float(dR_L @ e_plus), float(dR_L @ e_minus)

    RT_sym, ET_sym, _ = hssh_relax(n_a3, ia_a3, ib_a3, "T1", RS_a3)
    RT_brk, ET_brk, _ = hssh_relax(n_a3, ia_a3, ib_a3, "T1", RS_a3 + 0.5 * dR_L)

    qp_grid = np.linspace(-0.04, qp_close * 1.35, 90)
    qm_grid = np.linspace(-abs(qm_close) * 1.45, abs(qm_close) * 1.45, 101)
    E_T1_2d = np.zeros((len(qp_grid), len(qm_grid)))
    gap_2d = np.zeros((len(qp_grid), len(qm_grid)))
    for i, qp in enumerate(qp_grid):
        for j, qm in enumerate(qm_grid):
            _, e_t1, g_pt = hssh_energy_at_R(n_a3, ia_a3, ib_a3, RS_a3 + qp * e_plus + qm * e_minus)
            E_T1_2d[i, j] = e_t1 - ES_a3
            gap_2d[i, j] = g_pt

    ang3_2d = dict(
        qp_grid=qp_grid.tolist(), qm_grid=qm_grid.tolist(),
        E_T1_2d=E_T1_2d.tolist(), gap_2d=gap_2d.tolist(),
        qp_close=qp_close, qm_close=abs(qm_close),
        qp_sym=float((RT_sym - RS_a3) @ e_plus), qm_sym=float((RT_sym - RS_a3) @ e_minus),
        qp_brk=float((RT_brk - RS_a3) @ e_plus), qm_brk=abs(float((RT_brk - RS_a3) @ e_minus)),
        ET1_sym=float(ET_sym - ES_a3), ET1_brk=float(ET_brk - ES_a3),
        coords=coords_a3.tolist(), edges=edges_a3,
        dR_L=dR_L.tolist(), dR_R=dR_R.tolist(), dR_T1_brk=(RT_brk - RS_a3).tolist(),
    )

    with open(OUT_JSON, "w") as f:
        json.dump(dict(bridge=bridge_rows, ab=ab_data, scaling=scaling_data, ang3_2d=ang3_2d), f)
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
