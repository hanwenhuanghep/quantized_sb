"""1D check of Dirac-quantized (block) upper bounds vs lifted mixture.
mu0 = N(0,1), mu1 = 1/2 N(-s,1) + 1/2 N(s,1), reference sqrt(eps) dW.
All values are D(gamma || mu0 (x) q) computed on fine grids."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

eps = 0.5

def sinkhorn_log(loga, logb, logK, iters=20000, tol=1e-13):
    f = np.zeros(len(loga)); g = np.zeros(len(logb))
    for it in range(iters):
        f = loga - logsumexp(logK + g[None, :], axis=1)
        g_new = logb - logsumexp(logK + f[:, None], axis=0)
        if np.max(np.abs(g_new - g)) < tol:
            g = g_new; break
        g = g_new
    f = loga - logsumexp(logK + g[None, :], axis=1)  # exact rows
    return f[:, None] + logK + g[None, :]           # log gamma


def lloyd_edges(N, it=3000):
    """Lloyd-optimal N-point quantizer of N(0,1); returns cell edges."""
    c = norm.ppf((np.arange(N)+0.5)/N)
    for _ in range(it):
        e = np.concatenate([[-np.inf], (c[1:]+c[:-1])/2, [np.inf]])
        m = norm.cdf(e[1:]) - norm.cdf(e[:-1])
        c = (norm.pdf(e[:-1]) - norm.pdf(e[1:])) / m
    return e

def run(s, Ns=(2, 4, 8, 16, 32, 64), cells='lloyd'):
    L = s + 9
    y = np.linspace(-L, L, 3001); dy = y[1] - y[0]
    x = np.linspace(-9, 9, 2401); dx = x[1] - x[0]
    mu1 = 0.5 * norm.pdf(y, -s, 1) + 0.5 * norm.pdf(y, s, 1); mu1 /= mu1.sum()
    mu0 = norm.pdf(x); mu0 /= mu0.sum()
    logq = lambda xs: -(y[None, :] - xs[:, None])**2 / (2*eps) + np.log(dy) - 0.5*np.log(2*np.pi*eps)
    # reference value V*
    lq = logq(x)
    lg = sinkhorn_log(np.log(mu0), np.log(mu1), lq)
    G = np.exp(lg)
    Vstar = np.sum(G * (lg - np.log(mu0)[:, None] - lq))
    # lifted mixture (only label coupling (1/2,1/2)): gaussian SB N(0,1)->N(+-s,1)
    D = np.sqrt(4 + eps**2); C = 0.5 * (D - eps)
    cond_var = 1 - C**2
    def lgauss(mean): return norm.logpdf(y[None, :], mean + C * x[:, None], np.sqrt(cond_var)) + np.log(dy)
    lcond = np.logaddexp(np.log(.5) + lgauss(-s), np.log(.5) + lgauss(s))
    lcond -= logsumexp(lcond, axis=1, keepdims=True)
    Glift = mu0[:, None] * np.exp(lcond)
    Vlift = np.sum(Glift * (lcond - lq))
    out = dict(s=s, Vstar=Vstar, lift_err=Vlift - Vstar, rows=[])
    for N in Ns:
        # equal-mass quantile cells of mu0 (Lloyd would be slightly better)
        edges = lloyd_edges(N) if cells == 'lloyd' else norm.ppf(np.linspace(0, 1, N + 1))
        cell = np.clip(np.searchsorted(edges, x) - 1, 0, N - 1)
        a = np.bincount(cell, mu0, N)
        xk = np.bincount(cell, mu0 * x, N) / a
        Vk = np.bincount(cell, mu0 * x**2, N) / a - xk**2
        lqk = logq(xk)
        lgk = sinkhorn_log(np.log(a), np.log(mu1), lqk)
        Gk = np.exp(lgk)
        VN = np.sum(Gk * (lgk - np.log(a)[:, None] - lqk))
        Q = np.sum(a * Vk)
        U = VN + Q / (2*eps)                                   # block (Dirac) bound
        kap = Gk / a[:, None]                                  # kappa_k(y)
        mk = kap @ y; Ck = kap @ y**2 - mk**2
        corr = np.sum(a * Vk * Ck) / (2*eps**2)                # predicted excess
        # first-order corrected feasible coupling: kappa_k(y)(1+theta l(x) g(y))
        Ulin = 0.0
        for k in range(N):
            idx = cell == k; xs = x[idx]; w = mu0[idx] / a[k]
            lx = np.clip(xs - xk[k], -3, 3); lx -= w @ lx
            gy = np.clip(y - mk[k], -3, 3); gy -= kap[k] @ gy
            tmax = 1.0 / (np.abs(lx).max() * np.abs(gy).max() + 1e-300)
            best = np.inf
            for th in np.linspace(0, min(tmax, 4/eps), 41):
                cond = kap[k][None, :] * (1 + th * lx[:, None] * gy[None, :])
                lc = np.log(np.maximum(cond, 1e-300))
                val = np.sum(w[:, None] * cond * (lc - logq(xs)))
                best = min(best, val)
            Ulin += a[k] * best
        out['rows'].append(dict(N=N, U_err=U - Vstar, pred=corr, Ulin_err=Ulin - Vstar,
                                Uhat_err=U - corr - Vstar))
    return out

import sys
cells = sys.argv[1] if len(sys.argv) > 1 else 'lloyd'
for s in (2, 8):
    r = run(s, cells=cells)
    print(f"s={s}  V*={r['Vstar']:.4f}  lifted err={r['lift_err']:.4f}")
    for row in r['rows']:
        print("   N={N:3d}  block err={U_err:.2e}  predicted={pred:.2e}  "
              "corrected-feasible err={Ulin_err:.2e}  extrapolated err={Uhat_err:+.2e}".format(**row))
