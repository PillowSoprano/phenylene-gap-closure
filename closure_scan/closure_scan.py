"""DFT test of the gap-closure mechanism along the Hueckel-SSH closure direction.

For one molecule this script
  1. reads an optimized S0 geometry (xyz, any atom order) and finds the carbon skeleton from distances;
  2. relaxes the Hueckel-SSH ground state on that skeleton and finds the nearest closed-gap point
     (same method as beyond_huckel/l2nearest.py); the model gives E_T1, U, g0 and r = g0/(2U);
  3. turns the model coupling change into bond-length changes dR = R(t_near) - R(t_S) and moves the
     DFT geometry along R(lam) = R_eq + lam * dR (carbon positions by least squares on the bond lengths,
     each H follows its carbon);
  4. at every lam computes UB3LYP/6-31G* energies (density fitting): restricted S0, broken-symmetry
     singlet (kept if lower) and the triplet;
  5. writes everything to <name>_scan.json after each point, so a stopped run resumes.

Analysis (python closure_scan.py analyse <name>_scan.json) reports, for DFT and for the model:
  lam_c   where the singlet-triplet separation extrapolates linearly to zero (the DFT "closure" point)
  U       S0 energy cost of reaching lam_c, from a quadratic fit
  r       position of the triplet minimum along the path divided by lam_c
  ratio   adiabatic E_T1 / U   (needs the adiabatic E_T1 at the same level, --et1 in eV)
  frac    share of the full triplet relaxation energy obtained on this one coordinate

Usage
  python closure_scan.py opt  start.xyz --name mol        # B3LYP S0 and T1 optimizations -> mol_S0.xyz, mol_opt.json
  python closure_scan.py run  S0.xyz --name biphenylene [--lam 0:1.2:0.1] [--et1 1.95]
  python closure_scan.py analyse biphenylene_scan.json
Runs on a GPU with gpu4pyscf if available, otherwise on the CPU with PySCF.
"""
import argparse, json, os, sys, time
import numpy as np

HARTREE_EV = 27.211386245988
# Hueckel-SSH parameters of the paper (Kwapisz-Stolarczyk); energies in |beta|, lengths in Angstrom
R0, XP, YP, RREF = 1.523, 0.189, 0.2756, 1.397
KSSH = 2/(XP*YP)
t_of_R = lambda R: 1.0 + (RREF - R)/YP
R_of_t = lambda t: RREF - YP*(t - 1.0)


# ---------------------------------------------------------------- geometry
def read_xyz(path):
    L = open(path).read().split('\n'); n = int(L[0])
    sym = [l.split()[0] for l in L[2:2+n]]
    X = np.array([[float(v) for v in l.split()[1:4]] for l in L[2:2+n]])
    return sym, X


def write_xyz(path, sym, X, comment=''):
    with open(path, 'w') as f:
        f.write(f'{len(sym)}\n{comment}\n')
        for s, (a, b, c) in zip(sym, X): f.write(f'{s} {a:.8f} {b:.8f} {c:.8f}\n')


def skeleton(sym, X, cut=1.70):
    C = [i for i, s in enumerate(sym) if s == 'C']
    edges = [(i, j) for a, i in enumerate(C) for j in C[a+1:] if np.linalg.norm(X[i]-X[j]) < cut]
    Hof = {k: min(C, key=lambda c: np.linalg.norm(X[c]-X[k])) for k, s in enumerate(sym) if s == 'H'}
    return C, edges, Hof


def bond_lengths(X, edges):
    return np.array([np.linalg.norm(X[a]-X[b]) for a, b in edges])


def displace(X0, edges, C, Hof, target, iters=20):
    """Cartesian geometry whose C-C bond lengths equal `target` (least squares, 3D); H atoms follow."""
    X = X0.copy(); idx = {c: k for k, c in enumerate(C)}
    for _ in range(iters):
        r = bond_lengths(X, edges)
        B = np.zeros((len(edges), 3*len(C)))
        for k, (a, b) in enumerate(edges):
            e = (X[a]-X[b])/r[k]; B[k, 3*idx[a]:3*idx[a]+3] = e; B[k, 3*idx[b]:3*idx[b]+3] = -e
        dx = np.linalg.lstsq(B, target-r, rcond=None)[0].reshape(-1, 3)
        for c in C: X[c] += dx[idx[c]]
        for h, c in Hof.items(): X[h] += dx[idx[c]]
        if np.abs(target - bond_lengths(X, edges)).max() < 1e-7: break
    return X, float(np.abs(target - bond_lengths(X, edges)).max())


# ---------------------------------------------------------------- Hueckel-SSH model on the skeleton
class HSSH:
    def __init__(self, C, edges):
        lab = {c: k for k, c in enumerate(C)}; self.E = [(lab[a], lab[b]) for a, b in edges]
        n = len(C); self.n = n; self.nh = n//2
        self.ia = np.array([a for a, _ in self.E]); self.ib = np.array([b for _, b in self.E])
        col = -np.ones(n, int); col[0] = 0; adj = {i: [] for i in range(n)}
        for a, b in self.E: adj[a].append(b); adj[b].append(a)
        st = [0]
        while st:
            u = st.pop()
            for v in adj[u]:
                if col[v] < 0: col[v] = 1-col[u]; st.append(v)
        A = [v for v in range(n) if col[v] == 0]; B = [v for v in range(n) if col[v] == 1]
        assert len(A) == len(B), 'skeleton is not balanced bipartite'
        ai = {v: i for i, v in enumerate(A)}; bi = {v: i for i, v in enumerate(B)}
        self.rr = np.array([ai[a] if col[a] == 0 else ai[b] for a, b in self.E])
        self.cc = np.array([bi[b] if col[a] == 0 else bi[a] for a, b in self.E])

    def T(self, t):
        M = np.zeros((self.nh, self.nh)); M[self.rr, self.cc] = t; return M

    def energy(self, R, triplet=False):
        t = t_of_R(R); s = np.linalg.svd(self.T(t), compute_uv=False)   # descending
        el = -2*s.sum() + (2*s[-1] if triplet else 0.0)                    # HOMO->LUMO: lose 2 sigma_min
        return el + KSSH/2*np.sum((R-R0)**2)

    def relax(self, triplet=False, R=None):
        from scipy.optimize import minimize
        R = np.full(len(self.E), RREF) if R is None else R
        res = minimize(lambda r: self.energy(r, triplet), R, method='BFGS', options=dict(gtol=1e-10, maxiter=5000))
        return res.x, float(res.fun)

    def nearest_closure(self, tS, nstart=30, seed=1108):
        rng = np.random.default_rng(seed); TS = self.T(tS)
        def first_root(M1):
            lam = np.linalg.eigvals(np.linalg.solve(TS, M1))
            c = [-1/l.real for l in lam if abs(l.imag) < 1e-9*max(1, abs(l)) and abs(l.real) > 1e-14]
            return min(c, key=abs) if c else None
        def project(d):
            d = d/np.linalg.norm(d); c = first_root(self.T(d)); return None if c is None else c*d
        def nearest(g):
            for _ in range(500):
                U, S, Vt = np.linalg.svd(self.T(tS+g)); d = U[self.rr, -1]*Vt[-1, self.cc]
                gn = project(d)
                if gn is None: return None
                if gn @ g < 0:
                    alt = project(-d); gn = -gn if alt is None else alt
                if np.linalg.norm(gn-g) < 1e-11: return gn
                g = 0.5*g + 0.5*gn
            return g
        U, S, Vt = np.linalg.svd(TS); gd = U[self.rr, -1]*Vt[-1, self.cc]
        seeds = [project(gd), project(-gd)]
        for _ in range(nstart):
            seeds.append(project(gd/np.linalg.norm(gd) + rng.normal(0, .3, len(tS))))
            seeds.append(project(rng.normal(0, 1, len(tS))))
        gs = [nearest(g) for g in seeds if g is not None]
        g = min((g for g in gs if g is not None), key=np.linalg.norm)
        assert np.linalg.svd(self.T(tS+g), compute_uv=False)[-1] < 1e-8
        return tS + g

    def summary(self):
        RS, ES = self.relax(); RT, ET = self.relax(True, RS)
        tS = t_of_R(RS); tN = self.nearest_closure(tS); RN = R_of_t(tN)
        U = self.energy(RN) - ES; g0 = 2*np.linalg.svd(self.T(tS), compute_uv=False)[-1]
        lam = np.linspace(0, 1, 201); ET_path = [self.energy(RS+l*(RN-RS), True) - ES for l in lam]
        return dict(RS=RS.tolist(), RN=RN.tolist(), ET1=ET-ES, U=U, g0=g0, r=g0/(2*U), ratio=(ET-ES)/U,
                    lam_Tmin_path=float(lam[int(np.argmin(ET_path))]),
                    frac_path=float((g0 - min(ET_path))/(g0 - (ET-ES))))


# ---------------------------------------------------------------- DFT
try:
    import cupy  # noqa
    from gpu4pyscf.dft import rks as _grks, uks as _guks
    GPU = True
except Exception:
    GPU = False
from pyscf import gto, dft, lib


def _mf(mol, spin):
    if GPU:
        mf = (_grks.RKS(mol, xc='b3lyp') if spin == 0 else _guks.UKS(mol, xc='b3lyp')).density_fit()
    else:
        mf = (dft.RKS(mol) if spin == 0 else dft.UKS(mol)).density_fit(); mf.xc = 'b3lyp'
    mf.conv_tol = 1e-9; mf.max_cycle = 200; mf.grids.level = 3
    return mf


def energies(sym, X, basis='6-31g*'):
    atoms = [(s, tuple(x)) for s, x in zip(sym, X)]
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    rks = _mf(mol, 0); e_r = rks.kernel()
    no = mol.nelectron//2
    C = np.asarray(rks.mo_coeff.get() if GPU else rks.mo_coeff); occ0 = np.asarray(rks.mo_occ.get() if GPU else rks.mo_occ)
    eps = np.asarray(rks.mo_energy.get() if GPU else rks.mo_energy); gap = (eps[no]-eps[no-1])*HARTREE_EV
    # broken-symmetry singlet from the HOMO/LUMO-mixed guess
    h, l = C[:, no-1].copy(), C[:, no].copy(); Ca, Cb = C.copy(), C.copy()
    Ca[:, no-1] = (h+l)/np.sqrt(2); Ca[:, no] = (h-l)/np.sqrt(2)
    Cb[:, no-1] = (h-l)/np.sqrt(2); Cb[:, no] = (h+l)/np.sqrt(2)
    occ = np.zeros_like(occ0); occ[:no] = 1
    dma = Ca[:, occ > 0] @ Ca[:, occ > 0].T; dmb = Cb[:, occ > 0] @ Cb[:, occ > 0].T
    ubs =(_guks.UKS(mol, xc='b3lyp') if GPU else dft.UKS(mol)).density_fit()
    if not GPU: ubs.xc = 'b3lyp'
    ubs.conv_tol = 1e-9; ubs.max_cycle = 300; ubs.grids.level = 3
    e_bs = ubs.kernel(dm0=np.array([dma, dmb]))
    s2_bs = float((ubs.to_cpu() if GPU else ubs).spin_square()[0])
    molT = gto.M(atom=atoms, basis=basis, spin=2, verbose=0)
    ut = _mf(molT, 2); e_t = ut.kernel(); s2_t = float((ut.to_cpu() if GPU else ut).spin_square()[0])
    conv = bool(rks.converged and ubs.converged and ut.converged)
    if GPU: cupy.get_default_memory_pool().free_all_blocks()
    return dict(E_RKS=float(e_r), E_BS=float(e_bs), S2_BS=s2_bs, E_T=float(e_t), S2_T=s2_t,
                E_S0=float(min(e_r, e_bs)), gap_KS_eV=float(gap), converged=conv)


def optimize_geom(sym, X, spin, basis='6-31g*', maxsteps=300):
    """UB3LYP geometry optimization with geomeTRIC; returns coordinates (Angstrom) and energy."""
    from pyscf.geomopt.geometric_solver import optimize
    mol = gto.M(atom=[(s, tuple(x)) for s, x in zip(sym, X)], basis=basis, spin=spin, verbose=0)
    mf = _mf(mol, spin); mol_eq = optimize(mf, maxsteps=maxsteps)
    mf = _mf(mol_eq, spin); e = mf.kernel()
    return np.asarray(mol_eq.atom_coords(unit='Angstrom')), float(e)


def opt(a):
    """S0 optimization, then T1 from the S0 geometry and from a randomly displaced copy; keeps the lower T1."""
    sym, X = read_xyz(a.xyz); out = f'{a.name}_opt.json'
    res = json.load(open(out)) if os.path.exists(out) else {}
    if 'S0' not in res:
        Xs, e = optimize_geom(sym, X, 0, a.basis); res['S0'] = dict(E=e, X=Xs.tolist())
        write_xyz(f'{a.name}_S0.xyz', sym, Xs); json.dump(res, open(out, 'w'), indent=1)
    Xs = np.array(res['S0']['X'])
    for key, start in (('T1_sym', Xs), ('T1_pert', Xs + np.random.default_rng(1).uniform(-.02, .02, Xs.shape))):
        if key not in res:
            Xt, e = optimize_geom(sym, start, 2, a.basis); res[key] = dict(E=e, X=Xt.tolist())
            json.dump(res, open(out, 'w'), indent=1)
    et = min(res['T1_sym']['E'], res['T1_pert']['E']); res['ET1_eV'] = (et - res['S0']['E'])*HARTREE_EV
    json.dump(res, open(out, 'w'), indent=1)
    print(f"{a.name}: adiabatic E_T1 = {res['ET1_eV']:.4f} eV; S0 geometry in {a.name}_S0.xyz")


# ---------------------------------------------------------------- run / analyse
def run(a):
    sym, X0 = read_xyz(a.xyz); C, edges, Hof = skeleton(sym, X0)
    out = f'{a.name}_scan.json'
    res = json.load(open(out)) if os.path.exists(out) else {}
    if 'model' not in res:
        m = HSSH(C, edges).summary(); res['model'] = m
        res['meta'] = dict(xyz=a.xyz, edges=edges, basis=a.basis, gpu=GPU, et1_adiabatic_eV=a.et1)
        json.dump(res, open(out, 'w'), indent=1)
    m = res['model']; dR = np.array(m['RN']) - np.array(m['RS']); Req = bond_lengths(X0, edges)
    lo, hi, st = (float(v) for v in a.lam.split(':'))
    pts = res.setdefault('points', {})
    for lam in np.round(np.arange(lo, hi + 1e-9, st), 4):
        key = f'{lam:.3f}'
        if key in pts: continue
        t0 = time.time(); X, err = displace(X0, edges, C, Hof, Req + lam*dR)
        rec = energies(sym, X, a.basis); rec.update(lam=float(lam), maxerr=err, seconds=time.time()-t0)
        pts[key] = rec; json.dump(res, open(out, 'w'), indent=1)
        print(f'lam {lam:5.2f}  S0 {rec["E_S0"]:.6f}  T {rec["E_T"]:.6f}  ST {(rec["E_T"]-rec["E_S0"])*HARTREE_EV:6.3f} eV'
              f'  <S2>BS {rec["S2_BS"]:.2f}  ({rec["seconds"]:.0f} s)', flush=True)


def analyse(path, et1=None):
    res = json.load(open(path)); m = res['model']; P = sorted(res['points'].values(), key=lambda p: p['lam'])
    et1 = et1 if et1 is not None else res['meta'].get('et1_adiabatic_eV')
    lam = np.array([p['lam'] for p in P]); e0 = P[0]['E_S0']
    S = np.array([(p['E_S0']-e0)*HARTREE_EV for p in P]); T = np.array([(p['E_T']-e0)*HARTREE_EV for p in P])
    ST = T - S
    lin = lam <= 0.6 + 1e-9                        # linear region of the separation
    a1, b1 = np.polyfit(lam[lin], ST[lin], 1); lam_c = -b1/a1
    q = np.polyfit(lam, S, 2); U = np.polyval(q, lam_c)
    i = int(np.argmin(T)); lam_T = lam[i]
    if 0 < i < len(lam)-1:                         # parabolic refinement of the triplet minimum
        c = np.polyfit(lam[i-1:i+2], T[i-1:i+2], 2); lam_T = -c[1]/(2*c[0]); Tmin = np.polyval(c, lam_T)
    else: Tmin = T[i]
    out = dict(lam_c=lam_c, U_eV=U, r=lam_T/lam_c, vertical_T_eV=T[0], path_Tmin_eV=Tmin,
               S0_quadratic_R2=1-np.sum((S-np.polyval(q, lam))**2)/np.sum((S-S.mean())**2),
               ST_linear_R2=1-np.sum((ST[lin]-np.polyval([a1, b1], lam[lin]))**2)/np.sum((ST[lin]-ST[lin].mean())**2))
    if et1 is not None:
        out.update(ET1_adiabatic_eV=et1, ratio=et1/U, frac=(T[0]-Tmin)/(T[0]-et1))
    print(f"{os.path.basename(path)}")
    print(f"  model (Hueckel-SSH): r = {m['r']:.3f}, E_T1/U = {m['ratio']:.3f}, T1 minimum on path at lam = "
          f"{m['lam_Tmin_path']:.3f}, share of relaxation on path = {m['frac_path']:.3f}")
    print('  DFT: ' + ', '.join(f'{k} = {v:.3f}' for k, v in out.items()))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('xyz'); r.add_argument('--name', required=True)
    r.add_argument('--lam', default='0:1.2:0.1'); r.add_argument('--basis', default='6-31g*')
    r.add_argument('--et1', type=float, default=None, help='adiabatic E_T1 at the same level, eV')
    an = sub.add_parser('analyse'); an.add_argument('json'); an.add_argument('--et1', type=float, default=None)
    o = sub.add_parser('opt'); o.add_argument('xyz'); o.add_argument('--name', required=True)
    o.add_argument('--basis', default='6-31g*')
    a = p.parse_args(); lib.num_threads(os.cpu_count())
    if a.cmd == 'run': run(a)
    elif a.cmd == 'opt': opt(a)
    else: analyse(a.json, a.et1)
