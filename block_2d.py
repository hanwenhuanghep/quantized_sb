"""Two-dimensional experiments for the quantized Schroedinger bridge.

d = 2, eps = 0.5, reference sqrt(eps) dW.
  mu0 = 1/2 N((-2,0), I) + 1/2 N((2,0), I)
  mu1 = 0.2 N((-2,2.5), diag(.5,.5)) + 0.3 N((2.5,2), diag(1,.5)) + 0.5 N((0,-2.5), [[1.5,.4],[.4,.7]])
The weights do not match, so every label coupling splits components independently of position.

Population quantities are computed for the grid-discretized marginals (tensor grids, spacing h).
All errors are relative to V* of the same discrete problem, computed by log-domain Sinkhorn with the
separable Gaussian kernel, so they are free of discretization error (as in block_upper.py).

  python block_2d.py upper     # block, predicted excess, corrected coupling, extrapolation, lifted
  python block_2d.py lower     # step-potential lower bounds (grid semi-dual)
  python block_2d.py drift     # Markovian-projection drift error vs. U_N - V*  (coarser grid)
  python block_2d.py seeds     # block error over several k-means seeds
Results are also written to results_2d_<mode>.json in the current directory.
"""
import sys, time, json
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.optimize import minimize, minimize_scalar

torch.set_default_dtype(torch.float64)
eps = 0.5
W0 = np.array([.5, .5]); M0 = np.array([[-2., 0.], [2., 0.]]); S0 = np.array([np.eye(2), np.eye(2)])
W1 = np.array([.2, .3, .5]); M1 = np.array([[-2., 2.5], [2.5, 2.], [0., -2.5]])
S1 = np.array([np.diag([.5, .5]), np.diag([1., .5]), np.array([[1.5, .4], [.4, .7]])])
T = lambda a: torch.as_tensor(a)


def gm_logpdf(P, W, M, S):
    out = []
    for w, m, s in zip(W, M, S):
        d = P - m
        out.append(np.log(w) - .5 * np.einsum('ni,ij,nj->n', d, np.linalg.inv(s), d)
                   - .5 * np.log(np.linalg.det(s)) - np.log(2 * np.pi))
    return logsumexp(np.stack(out), 0)


# ------------------------------------------------------------------------------------------ grids
class Grid:
    def __init__(self, h):
        self.h = h
        self.x1 = np.arange(-7.5, 7.5 + 1e-9, h); self.x2 = np.arange(-5.5, 5.5 + 1e-9, h)
        self.y1 = np.arange(-6.5, 8.0 + 1e-9, h); self.y2 = np.arange(-7.5, 6.5 + 1e-9, h)
        self.I = (len(self.x1), len(self.x2)); self.J = (len(self.y1), len(self.y2))
        self.X = np.stack(np.meshgrid(self.x1, self.x2, indexing='ij'), -1).reshape(-1, 2)
        self.Y = np.stack(np.meshgrid(self.y1, self.y2, indexing='ij'), -1).reshape(-1, 2)
        la = gm_logpdf(self.X, W0, M0, S0); self.la = la - logsumexp(la)
        lb = gm_logpdf(self.Y, W1, M1, S1); self.lb = lb - logsumexp(lb)
        self.mu0 = np.exp(self.la); self.mu1 = np.exp(self.lb)
        self.c = np.log(h) - .5 * np.log(2 * np.pi * eps)          # per-dimension constant of log q
        self.lq1 = T(-(self.y1[None] - self.x1[:, None])**2 / (2 * eps) + self.c)   # (I1, J1)
        self.lq2 = T(-(self.y2[None] - self.x2[:, None])**2 / (2 * eps) + self.c)   # (I2, J2)
        self.Yt = T(self.Y)

    def lq_pts(self, P):
        """log q(p, y) on the y-grid for arbitrary points p (rows), dense."""
        P = T(P)
        return -torch.cdist(P, self.Yt)**2 / (2 * eps) + 2 * self.c

    # separable log-sum-exp operators of the grid kernel
    def lse_y(self, g):   # g (J1,J2) -> (I1,I2): log sum_y q(x,y) e^{g(y)}
        Tm = torch.logsumexp(g[:, None, :] + self.lq2[None], 2)            # (J1, I2)
        return torch.logsumexp(self.lq1[:, :, None] + Tm[None], 1)          # (I1, I2)

    def lse_x(self, f):   # f (I1,I2) -> (J1,J2): log sum_x e^{f(x)} q(x,y)
        Tm = torch.logsumexp(f[:, :, None] + self.lq2[None], 1)            # (I1, J2)
        return torch.logsumexp(self.lq1[:, :, None] + Tm[:, None, :], 0)    # (J1, J2)


def full_sinkhorn(gr, tol=1e-11, maxit=100000):
    """V* of the discrete problem; returns V*, calV, potentials f (x-grid), g (y-grid)."""
    la = T(gr.la).reshape(gr.I); lb = T(gr.lb).reshape(gr.J)
    g = torch.zeros(gr.J)
    t0 = time.time()
    for it in range(maxit):
        f = la - gr.lse_y(g)
        gn = lb - gr.lse_x(f)
        if (gn - g).abs().max() < tol:
            g = gn; break
        g = gn
    f = la - gr.lse_y(g)                                   # rows exact
    lcol = gr.lse_x(f) + g                                 # log column marginal
    V = float((la.exp() * (f - la)).sum() + (lcol.exp() * g).sum())
    calV = V + 2 * gr.c - float((lcol.exp() * lb).sum())
    colerr = float((lcol.exp() - lb.exp()).abs().sum())
    # sanity: discrete semi-dual at the optimal potential equals V*
    Jopt = float((lb.exp() * g).sum() - (la.exp() * (gr.lse_y(g) - 0)).sum())
    return dict(V=V, calV=calV, f=f.reshape(-1), g=g.reshape(-1), iters=it + 1, colerr=colerr,
                Jopt=Jopt, time=time.time() - t0)


# ------------------------------------------------------------------------------------------ quantization
def wkmeans(P, w, N, rng, restarts=3, maxit=3000):
    """Weighted Lloyd (k-means) with k-means++ initialization. Returns labels with minimal distortion."""
    Pt = T(P); wt = T(w); best = None
    for _ in range(restarts):
        idx = [rng.choice(len(P), p=w / w.sum())]
        d2 = ((P - P[idx[0]])**2).sum(1)
        for _ in range(1, N):
            p = w * d2; idx.append(rng.choice(len(P), p=p / p.sum()))
            d2 = np.minimum(d2, ((P - P[idx[-1]])**2).sum(1))
        C = T(P[idx].copy())
        for _ in range(maxit):
            lab = torch.cdist(Pt, C).argmin(1)
            mass = torch.zeros(N).index_add_(0, lab, wt)
            Cn = torch.zeros(N, 2).index_add_(0, lab, wt[:, None] * Pt)
            empty = mass <= 0
            Cn[~empty] /= mass[~empty, None]
            if empty.any():
                Cn[empty] = Pt[torch.randint(len(P), (int(empty.sum()),))]
            if (Cn - C).abs().max() < 1e-12:
                C = Cn; break
            C = Cn
        lab = torch.cdist(Pt, C).argmin(1).numpy()
        Q = float(np.sum(w * ((P - C.numpy()[lab])**2).sum(1)))
        if best is None or Q < best[0]:
            best = (Q, lab)
    return best[1]


def cells(P, w, lab):
    N = lab.max() + 1
    alpha = np.bincount(lab, w, N)
    xb = np.stack([np.bincount(lab, w * P[:, i], N) for i in range(2)], 1) / alpha[:, None]
    V = np.zeros((N, 2, 2))
    for i in range(2):
        for j in range(2):
            V[:, i, j] = np.bincount(lab, w * P[:, i] * P[:, j], N) / alpha - xb[:, i] * xb[:, j]
    return alpha, xb, V


def semidiscrete(lq, la, lb, tol=1e-12, maxit=200000):
    """Log-domain Sinkhorn for sum_a alpha_a delta_{xb_a} -> grid mu1, kernel exp(lq) (N, n_y).
    Returns V(mu0^N, mu1) and log kappa_a (rows of the coupling divided by alpha)."""
    la = T(la); lb = T(lb); g = torch.zeros(lq.shape[1])
    for it in range(maxit):
        f = la - torch.logsumexp(lq + g[None], 1)
        gn = lb - torch.logsumexp(lq + f[:, None], 0)
        if (gn - g).abs().max() < tol:
            g = gn; break
        g = gn
    f = la - torch.logsumexp(lq + g[None], 1)
    lG = f[:, None] + lq + g[None]
    lcol = torch.logsumexp(lG, 0)
    V = float((la.exp() * (f - la)).sum() + (lcol.exp() * g).sum())
    return V, lG - la[:, None], it + 1, float((lcol.exp() - lb.exp()).abs().sum())


def block(gr, N, rng):
    lab = wkmeans(gr.X, gr.mu0, N, rng)
    alpha, xb, Va = cells(gr.X, gr.mu0, lab)
    Q = float(np.trace(Va, axis1=1, axis2=2) @ alpha)
    t0 = time.time()
    VN, lkap, it, colerr = semidiscrete(gr.lq_pts(xb), np.log(alpha), gr.lb)
    tsd = time.time() - t0
    kap = lkap.exp()
    m = kap @ gr.Yt
    Ca = torch.einsum('aj,ji,jk->aik', kap, gr.Yt, gr.Yt) - m[:, :, None] * m[:, None, :]
    pred = float(np.einsum('a,aij,aji->', alpha, Va, Ca.numpy()) / (2 * eps**2))
    return dict(N=N, lab=lab, alpha=alpha, xb=xb, Va=Va, Q=Q, VN=VN, U=VN + Q / (2 * eps), pred=pred,
                lkap=lkap, m=m.numpy(), it=it, colerr=colerr, t_sd=tsd)


def corrected(gr, B, cs=(0.25, 0.5, 1.0, 2.0, 3.0)):
    """Theorem (corrected coupling) with l_a = x - xb_a, g_a = clip(y - m_a, +-c) - mean,
    delta = theta_a l_a(x).g_a(y).  Per cell, c is chosen from `cs` and theta_a in [0, theta_max) minimizes
    the exact cell term of the identity; theta_max is the largest step with 1 + delta >= 0 on the grid
    (the identity needs only this; eta_a < 1 is the sufficient condition used for the explicit bound)."""
    X = T(gr.X); Y = gr.Yt; gain = 0.0; parts = []
    for a in range(B['N']):
        idx = np.where(B['lab'] == a)[0]
        Xa = X[idx]; w = T(gr.mu0[idx] / B['alpha'][a])
        k = B['lkap'][a].exp()
        ell = Xa - T(B['xb'][a]); ell = ell - w @ ell
        Vl = (ell * w[:, None]).T @ Xa
        keep = k > 1e-16 * k.max(); ks = k[keep]
        best = (0.0, 0.0, None)
        for c in cs:
            gg = (Y - T(B['m'][a])).clamp(-c, c); gg = gg - k @ gg
            neg = float((-(ell @ gg.T)).max())
            thmax = min((1 - 1e-9) / max(neg, 1e-300), 4 / eps)
            lin = float(torch.trace(Vl @ ((gg * k[:, None]).T @ Y).T)) / eps
            gs = gg[keep]
            def F(th):
                d = th * (ell @ gs.T)
                return float(w @ ((1 + d) * torch.log1p(d)) @ ks) - th * lin
            r = minimize_scalar(F, bounds=(0, thmax), method='bounded', options=dict(xatol=1e-7 * thmax))
            if r.fun < best[1]:
                best = (r.x, r.fun, gg)
        gain += B['alpha'][a] * best[1]
        parts.append((idx, best[0], ell, best[2]))
    return B['U'] + gain, parts


# ------------------------------------------------------------------------------------------ lifted mixture
def gauss_sb_cond(B):
    """y | x for the Gaussian SB N(m0, I) -> N(m1, B):  mean m1 + C (x - m0), covariance B - C^2."""
    lam, U = np.linalg.eigh(4 * B + eps**2 * np.eye(2))
    D = U @ np.diag(np.sqrt(lam)) @ U.T
    C = .5 * (D - eps * np.eye(2))
    return C, B - C @ C


def lifted_value(gr, pi, chunk=400):
    X = gr.X; Y = gr.Yt; lmu0 = gm_logpdf(X, W0, M0, S0)
    conds = [[gauss_sb_cond(S1[j]) for j in range(3)] for i in range(2)]
    D = 0.0
    for s in range(0, len(X), chunk):
        Xc = X[s:s + chunk]; terms = []
        for i in range(2):
            lpi = gm_logpdf(Xc, [1.], M0[i:i + 1], S0[i:i + 1])
            for j in range(3):
                if pi[i, j] <= 0: continue
                C, Sc = conds[i][j]
                mean = T(M1[j] + (Xc - M0[i]) @ C.T)
                d = Y[None] - mean[:, None]
                Si = T(np.linalg.inv(Sc))
                lk = -.5 * torch.einsum('xyi,ij,xyj->xy', d, Si, d)
                lk = lk - torch.logsumexp(lk, 1, keepdim=True)         # normalized on the y-grid
                terms.append(lk + T(np.log(pi[i, j]) + lpi - lmu0[s:s + chunk])[:, None])
        lc = torch.logsumexp(torch.stack(terms), 0)
        lc = lc - torch.logsumexp(lc, 1, keepdim=True)
        D += float((T(gr.mu0[s:s + chunk])[:, None] * lc.exp() * (lc - gr.lq_pts(Xc))).sum())
    return D


def best_lifted(gr_coarse, gr_fine):
    best = None
    for p11 in np.linspace(0, .2, 21):
        for p12 in np.linspace(0, .3, 31):
            pi = np.array([[p11, p12, .5 - p11 - p12], [.2 - p11, .3 - p12, p11 + p12]])
            v = lifted_value(gr_coarse, np.clip(pi, 0, 1))
            if best is None or v < best[0]:
                best = (v, pi)
    return lifted_value(gr_fine, np.clip(best[1], 0, 1)), best[1]


# ------------------------------------------------------------------------------------------ experiments
def run_upper(h=0.1, Ns=(4, 8, 16, 32, 64, 128, 256), seed=0):
    gr = Grid(h); rng = np.random.default_rng(seed)
    print(f"grid h={h}: n_x={len(gr.X)}  n_y={len(gr.Y)}", flush=True)
    R = full_sinkhorn(gr)
    print(f"V*={R['V']:.8f}  calV={R['calV']:.6f}  iters={R['iters']}  col L1 err={R['colerr']:.1e}  "
          f"semi-dual check {R['Jopt']-R['V']:+.1e}  [{R['time']:.0f}s]", flush=True)
    t0 = time.time()
    Vl, pil = best_lifted(Grid(3 * h), gr)
    print(f"best lifted mixture: error {Vl - R['V']:.4f}  pi={np.round(pil, 3).tolist()}  [{time.time()-t0:.0f}s]",
          flush=True)
    rows = []
    for N in Ns:
        B = block(gr, N, rng)
        t0 = time.time(); UL, _ = corrected(gr, B); tc = time.time() - t0
        row = dict(N=N, Q=B['Q'], U_err=B['U'] - R['V'], pred=B['pred'], UL_err=UL - R['V'],
                   ex_err=B['U'] - B['pred'] - R['V'], sd_iters=B['it'], t_sd=B['t_sd'], t_corr=tc,
                   colerr=B['colerr'])
        rows.append(row)
        print("N={N:4d}  Q_N={Q:.3e}  block={U_err:.3e}  predicted={pred:.3e}  corrected={UL_err:.3e}  "
              "extrap={ex_err:+.2e}   [sd {t_sd:.1f}s, corr {t_corr:.0f}s]".format(**row), flush=True)
    Nn = np.array(Ns, float)
    for key in ('U_err', 'UL_err'):
        e = np.array([r[key] for r in rows]); sl = np.polyfit(np.log(Nn[-4:]), np.log(e[-4:]), 1)[0]
        print(f"slope of log {key} vs log N (last 4): {sl:.2f}")
    json.dump(dict(h=h, V=R['V'], calV=R['calV'], lifted_err=Vl - R['V'], lifted_pi=pil.tolist(),
                   full_iters=R['iters'], full_time=R['time'], rows=rows),
              open('results_2d_upper.json', 'w'), indent=1)


def run_lower(h=0.1, Ms=(4, 8, 16, 32, 48)):
    gr = Grid(h); R = full_sinkhorn(gr)
    print(f"V*={R['V']:.8f}", flush=True)
    la = T(gr.mu0).reshape(gr.I); mu1 = gr.mu1.reshape(gr.J)
    rows = []
    for M in Ms:
        e1 = np.linspace(0, gr.J[0], M + 1).round().astype(int)
        e2 = np.linspace(0, gr.J[1], M + 1).round().astype(int)
        lP1 = torch.stack([torch.logsumexp(gr.lq1[:, e1[l]:e1[l + 1]], 1) for l in range(M)], 1)   # (I1, M)
        lP2 = torch.stack([torch.logsumexp(gr.lq2[:, e2[l]:e2[l + 1]], 1) for l in range(M)], 1)   # (I2, M)
        lP = (lP1[:, None, :, None] + lP2[None, :, None, :]).reshape(-1, M * M)
        b = np.array([[mu1[e1[k]:e1[k + 1], e2[l]:e2[l + 1]].sum() for l in range(M)] for k in range(M)]).ravel()
        bt = T(b); w = la.reshape(-1)

        def negJ(gv):
            g = T(gv).requires_grad_(True)
            J = bt @ g - w @ torch.logsumexp(lP + g[None], 1)
            (-J).backward()
            return -float(J), g.grad.numpy().copy()
        t0 = time.time()
        res = minimize(negJ, np.zeros(M * M), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=50000, maxcor=30, gtol=1e-13, ftol=1e-16))
        gap = R['V'] + res.fun
        side = max(gr.y1[-1] - gr.y1[0], gr.y2[-1] - gr.y2[0]) / M
        rows.append(dict(M=M, boxes=M * M, side=side, gap=gap, iters=res.nit))
        print(f"M={M:3d} ({M*M:5d} boxes, side {side:.3f})  V*-J = {gap:.3e}   [{res.nit} its, {time.time()-t0:.0f}s]",
              flush=True)
    json.dump(dict(V=R['V'], rows=rows), open('results_2d_lower.json', 'w'), indent=1)


def run_drift(h=0.2, Ns=(4, 16, 64), tmax=0.8, nt=16, K=400, seed=2):
    """(1/2eps) int_0^tmax E_{Q^gamma} |b^gamma - b*|^2 dt by Monte Carlo over the bridge mixture Q^gamma,
    which has the same time marginals as its Markovian projection. Compared with D(gamma) - V*."""
    gr = Grid(h); rng = np.random.default_rng(seed); R = full_sinkhorn(gr)
    print(f"grid h={h}: n_x={len(gr.X)} n_y={len(gr.Y)}  V*={R['V']:.8f}", flush=True)
    X = T(gr.X); Y = gr.Yt
    lq = gr.lq_pts(gr.X)                                     # (n_x, n_y)
    gstar = R['g']
    ts = (np.arange(nt) + .5) * tmax / nt; dt = tmax / nt

    def drift_err(lG, K):
        Lr = lG - lq
        p = lG.exp().reshape(-1).numpy(); cdf = np.cumsum(p); cdf /= cdf[-1]
        out = []
        for t in ts:
            ij = np.minimum(np.searchsorted(cdf, rng.random(K)), len(cdf) - 1)
            x = gr.X[ij // len(gr.Y)]; y = gr.Y[ij % len(gr.Y)]
            z = (1 - t) * x + t * y + np.sqrt(eps * t * (1 - t)) * rng.standard_normal((K, 2))
            errs = []
            for s in range(0, K, 2):
                zt = T(z[s:s + 2])
                ax = -torch.cdist(zt, X)**2 / (2 * eps * t)                       # (B, n_x)
                by = -torch.cdist(zt, Y)**2 / (2 * eps * (1 - t))                 # (B, n_y)
                Ly = torch.logsumexp(Lr[None] + ax[:, :, None], 1) + by
                EY = torch.softmax(Ly, 1) @ Y
                EYs = torch.softmax(gstar[None] + by, 1) @ Y
                errs.append(((EY - EYs)**2).sum(1) / (1 - t)**2)
            out.append(float(torch.cat(errs).mean()))
        out = np.array(out)
        return float(out.sum() * dt / (2 * eps)), out

    lGstar = R['f'][:, None] + lq + gstar[None]
    d0, _ = drift_err(lGstar, 20)
    print(f"sanity: drift error of gamma* itself = {d0:.1e} (should be ~0)", flush=True)
    rows = []
    for N in Ns:
        B = block(gr, N, rng)
        UL, parts = corrected(gr, B)
        lGB = T(gr.la)[:, None] + B['lkap'][T(B['lab'])]
        t0 = time.time(); dB, curveB = drift_err(lGB, K); tB = time.time() - t0
        lGL = lGB.clone()
        for idx, th, ell, gg in parts:
            if th > 0:
                lGL[idx] += torch.log1p(th * (ell @ gg.T))
        dL, curveL = drift_err(lGL, K)
        row = dict(N=N, block_bound=B['U'] - R['V'], block_drift=dB, corr_bound=UL - R['V'], corr_drift=dL,
                   curveB=curveB.tolist(), curveL=curveL.tolist())
        rows.append(row)
        print("N={N:3d}  block: U-V*={block_bound:.3e}  drift err[0,{tm}]={block_drift:.3e}   "
              "corrected: U-V*={corr_bound:.3e}  drift err={corr_drift:.3e}   [{t:.0f}s]".format(
                  tm=tmax, t=tB, **row), flush=True)
    json.dump(dict(h=h, V=R['V'], tmax=tmax, K=K, ts=ts.tolist(), rows=rows),
              open('results_2d_drift.json', 'w'), indent=1)


def run_seeds(h=0.1, Ns=(4, 8, 16, 32, 64, 128, 256), seeds=(0, 2, 5, 7)):
    """Sensitivity of the block coupling to the k-means initialization (table of seed ranges)."""
    gr = Grid(h); V = full_sinkhorn(gr)['V']; rows = []
    for N in Ns:
        Bs = [block(gr, N, np.random.default_rng(s)) for s in seeds]
        err = [B['U'] - V for B in Bs]; Q = [B['Q'] for B in Bs]
        row = dict(N=N, err=err, pred=[B['pred'] for B in Bs], Q=Q)
        rows.append(row)
        print(f"N={N:4d}  block err in [{min(err):.4g}, {max(err):.4g}]  Q spread {max(Q)/min(Q)-1:.1e}  "
              f"max |pred/err-1| {max(abs(p/e-1) for p, e in zip(row['pred'], err)):.3f}", flush=True)
    json.dump(dict(h=h, V=V, seeds=list(seeds), rows=rows), open('results_2d_seeds.json', 'w'), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
    dict(upper=run_upper, lower=run_lower, drift=run_drift, seeds=run_seeds)[sys.argv[1]]()
