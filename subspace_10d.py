"""Product structure (Section sec:product): d = 10, k = 2, eps = 0.5, reference sqrt(eps) dW.

  mu0 = N(0, I_10)
  mu1 = law of U_par Z + sigma xi,  Z ~ 0.3 N((-2,1.5), .3 I) + 0.2 N((2,2), diag(.5,.2)) + 0.5 N((1,-2), [[.7,.3],[.3,.4]]),
        xi ~ N(0, I_10), sigma = 0.3, U = [U_par U_perp] a random orthogonal matrix.
Both marginals split along U, with mu1^par = law(Z + sigma xi_par) (a 2-d Gaussian mixture) and
mu1^perp = N(0, sigma^2 I_8).

Reference value: V* = V*_par + V*_perp (Lemma factor), with V*_par from log-domain Sinkhorn on a 2-d grid
(h = 0.1, checked against h = 0.2) and V*_perp in closed form (Lemma gaussperp).

  (1) Partially quantized block coupling (Proposition partial): k-means cells of N(0, I_2) on the 2-d grid,
      block bound U_N^par + V*_perp, corrected bound, step-potential lower bound J_par + V*_perp.
  (2) Full ten-dimensional block coupling (Proposition block): k-means cells of N(0, I_10); alpha_a, centroids,
      Q_N from fresh Monte Carlo samples of mu0; calV(mu0^N, mu1) by Sinkhorn against m_fit samples of mu1 and
      the semi-dual evaluated on m_eval fresh samples; V*(mu0^N, mu1) = calV - h(mu1) + c_d (Lemma norm), with
      h(mu1) = h(mu1^par) + h(N(0, sigma^2 I_8)) exactly.  These are Monte Carlo estimates.

  python subspace_10d.py [threads]          -> results_10d.json
"""
import sys, time, json
import numpy as np
import torch
from block_2d import Grid, gm_logpdf, full_sinkhorn, block, corrected, eps, T
from potsampler_2d import fit_step, static_checks

torch.set_default_dtype(torch.float64)
d, k, sig2 = 10, 2, 0.09
WZ = np.array([.3, .2, .5]); MZ = np.array([[-2., 1.5], [2., 2.], [1., -2.]])
SZ = np.array([.3 * np.eye(2), np.diag([.5, .2]), np.array([[.7, .3], [.3, .4]])])
S1par = SZ + sig2 * np.eye(2)


class GridPar(Grid):
    """2-d grid problem N(0, I_2) -> mu1^par, with the methods of block_2d.Grid."""
    def __init__(self, h, L0=5.5, L1=6.0):
        self.h = h
        self.x1 = self.x2 = np.arange(-L0, L0 + 1e-9, h)
        self.y1 = self.y2 = np.arange(-L1, L1 + 1e-9, h)
        self.I = (len(self.x1), len(self.x2)); self.J = (len(self.y1), len(self.y2))
        self.X = np.stack(np.meshgrid(self.x1, self.x2, indexing='ij'), -1).reshape(-1, 2)
        self.Y = np.stack(np.meshgrid(self.y1, self.y2, indexing='ij'), -1).reshape(-1, 2)
        la = -.5 * (self.X**2).sum(1); self.la = la - np.logaddexp.reduce(la)
        lb = gm_logpdf(self.Y, WZ, MZ, S1par); self.lb = lb - np.logaddexp.reduce(lb)
        self.mu0 = np.exp(self.la); self.mu1 = np.exp(self.lb)
        self.c = np.log(h) - .5 * np.log(2 * np.pi * eps)
        self.lq1 = T(-(self.y1[None] - self.x1[:, None])**2 / (2 * eps) + self.c)
        self.lq2 = T(-(self.y2[None] - self.x2[:, None])**2 / (2 * eps) + self.c)
        self.Yt = T(self.Y)

    def entropy1(self):   # differential entropy of mu1^par by the Riemann sum of the grid
        return float(-(self.mu1 * self.lb).sum() + 2 * np.log(self.h))


def vperp(n=d - k, lam0=1.0, lam1=sig2):
    c = .5 * (np.sqrt(eps**2 + 4 * lam0 * lam1) - eps)
    return .5 * n * ((lam0 + lam1 - 2 * c) / eps - 1 - np.log(c / lam0))


# ---------------------------------------------------------------------------------- ten-dimensional block
def sample_mu1(n, U, rng):
    j = rng.choice(3, n, p=WZ)
    Z = MZ[j] + np.einsum('nij,nj->ni', np.linalg.cholesky(SZ)[j], rng.standard_normal((n, 2)))
    return Z @ U[:, :k].T + np.sqrt(sig2) * rng.standard_normal((n, d))


def kmeans(P, N, rng, restarts=2, maxit=500):
    Pt = T(P); best = None
    for _ in range(restarts):
        idx = [rng.integers(len(P))]; d2 = ((P - P[idx[0]])**2).sum(1)
        for _ in range(1, N):
            idx.append(rng.choice(len(P), p=d2 / d2.sum())); d2 = np.minimum(d2, ((P - P[idx[-1]])**2).sum(1))
        C = T(P[idx].copy())
        for _ in range(maxit):
            lab = torch.cdist(Pt, C).argmin(1)
            cnt = torch.bincount(lab, minlength=N).double()
            Cn = torch.zeros_like(C).index_add_(0, lab, Pt)
            ok = cnt > 0; Cn[ok] /= cnt[ok, None]; Cn[~ok] = C[~ok]
            if (Cn - C).abs().max() < 1e-10:
                C = Cn; break
            C = Cn
        Q = float(((Pt - C[torch.cdist(Pt, C).argmin(1)])**2).sum(1).mean())
        if best is None or Q < best[0]:
            best = (Q, C)
    return best[1]


def cell_stats(C, n_eval, rng, chunk=200000):
    """alpha_a, cell centroids and within-cell covariances of N(0, I_d) for the Voronoi cells of C, by MC."""
    N = len(C); s0 = torch.zeros(N); s1 = torch.zeros(N, d); s2 = torch.zeros(N, d, d)
    for s in range(0, n_eval, chunk):
        X = T(rng.standard_normal((min(chunk, n_eval - s), d)))
        lab = torch.cdist(X, C).argmin(1)
        s0 += torch.bincount(lab, minlength=N).double()
        s1.index_add_(0, lab, X); s2.index_add_(0, lab, X[:, :, None] * X[:, None, :])
    alpha = s0 / n_eval; xb = s1 / s0[:, None]
    V = s2 / s0[:, None, None] - xb[:, :, None] * xb[:, None, :]
    return alpha, xb, V


def semidual_fit(xb, alpha, Y, tol=1e-9, maxit=20000):
    """Log-domain Sinkhorn for sum_a alpha_a delta_{xb_a} -> empirical mu1 (cost |x-y|^2/(2eps)); returns f."""
    C = -torch.cdist(xb, Y)**2 / (2 * eps); la = torch.log(alpha); lb = -np.log(len(Y))
    g = torch.zeros(len(Y))
    for it in range(maxit):
        f = la - torch.logsumexp(C + g[None], 1)
        g = lb - torch.logsumexp(C + f[:, None], 0)
        f_new = la - torch.logsumexp(C + g[None], 1)
        if (f_new - f).abs().max() < tol:
            f = f_new; break
    lG = f[:, None] + C + g[None]
    kap = torch.softmax(lG, 1)                          # kappa_a on the fitting sample
    return f - torch.log(alpha), kap, it + 1            # f in the parametrization of (discrete)


def semidual_value(f, xb, alpha, Y, chunk=100000):
    """sum_a alpha_a f_a - mean_y log sum_b alpha_b e^{f_b - |xb_b - y|^2/(2eps)}  (a lower bound on calV)."""
    tot = 0.0
    for s in range(0, len(Y), chunk):
        Yc = Y[s:s + chunk]
        tot += float(torch.logsumexp(torch.log(alpha)[:, None] + f[:, None] - torch.cdist(xb, Yc)**2 / (2 * eps),
                                     0).sum())
    return float(alpha @ f) - tot / len(Y)


def full_block(N, U, h1, rng, n_km=100000, n_eval=2000000, m_fit=100000, m_eval=1000000):
    t0 = time.time()
    C = kmeans(rng.standard_normal((n_km, d)), N, rng)
    alpha, xb, V = cell_stats(C, n_eval, rng)
    keep = alpha > 0; alpha, xb, V = alpha[keep], xb[keep], V[keep]
    Q = float((alpha * V.diagonal(dim1=1, dim2=2).sum(1)).sum())
    Yf = T(sample_mu1(m_fit, U, rng))
    f, kap, it = semidual_fit(xb, alpha, Yf)
    m = kap @ Yf; Ca = torch.einsum('aj,ji,jk->aik', kap, Yf, Yf) - m[:, :, None] * m[:, None, :]
    pred = float(torch.einsum('a,aij,aji->', alpha, V, Ca)) / (2 * eps**2)
    Ye = T(sample_mu1(m_eval, U, rng))
    calV = semidual_value(f, xb, alpha, Ye)
    cd = .5 * d * np.log(2 * np.pi * eps)
    VN = calV - h1 + cd
    return dict(N=int(keep.sum()), Q=Q, VN=VN, U=VN + Q / (2 * eps), pred=pred, sk_iters=it, time=time.time() - t0)


def main(Ns=(4, 16, 64, 256, 1024), Ms=(8, 16, 32), seed=11):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    # ---- exact reference
    gr = GridPar(0.1); R = full_sinkhorn(gr)
    R2 = full_sinkhorn(GridPar(0.2))
    Vperp = vperp(); Vstar = R['V'] + Vperp
    h1 = gr.entropy1() + .5 * (d - k) * np.log(2 * np.pi * np.e * sig2)
    print(f"V*_par={R['V']:.8f} (h=0.2: {R2['V']:.8f})  V*_perp={Vperp:.8f}  V*={Vstar:.6f}  h(mu1)={h1:.6f}",
          flush=True)
    out = dict(V=Vstar, Vpar=R['V'], Vpar_h02=R2['V'], Vperp=Vperp, h1=h1, partial=[], full=[], lower=[])
    # ---- (1) partially quantized block coupling and step lower bounds on the 2-d factor
    for N in Ns:
        B = block(gr, N, rng); UL, _ = corrected(gr, B)
        row = dict(N=N, Q=B['Q'], block=B['U'] - R['V'], pred=B['pred'], corr=UL - R['V'])
        out['partial'].append(row)
        print("partial N={N:4d}  Q_N={Q:.3e}  block excess={block:.4e}  predicted={pred:.4e}  "
              "corrected={corr:.4e}".format(**row), flush=True)
    for M in Ms:
        g, lab = fit_step(gr, M, tag='10dpar')
        J, Dst, Den, _ = static_checks(gr, R, g[lab])
        out['lower'].append(dict(M=M, boxes=M * M, gap=R['V'] - J, D_end=Den))
        print(f"lower  M={M:3d} ({M*M} boxes)  V*-J={R['V']-J:.4e}  D(mu1||tilde mu1)={Den:.4e}", flush=True)
    # ---- (2) full ten-dimensional block coupling (Monte Carlo)
    for N in Ns:
        r = full_block(N, U, h1, rng)
        r['excess'] = r['U'] - Vstar
        out['full'].append(r)
        print("full   N={N:4d}  Q_N={Q:.4f}  U_N-V*={excess:.4f}  predicted={pred:.4f}  "
              "[sinkhorn {sk_iters} its, {time:.0f}s]".format(**r), flush=True)
    json.dump(out, open('results_10d.json', 'w'), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
    main()
