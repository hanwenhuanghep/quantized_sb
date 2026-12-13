# Lower bound from a step (cell-constant) target potential: J is concave in g, cell integrals of q are erf's.
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize
import importlib.util, sys
eps = 0.5

from scipy.special import log_ndtr
def logPdiff(a, b):  # log(Phi(b)-Phi(a)) for a<b, computed stably in the tails
    sw = a > 0
    A = np.where(sw, -b, a); B = np.where(sw, -a, b)
    lB = log_ndtr(B); lA = log_ndtr(A)
    return lB + np.log1p(-np.exp(np.minimum(lA - lB, -1e-300)))
def Vstar_ref(s):
    y = np.linspace(-s-9, s+9, 3001); x = np.linspace(-9, 9, 2401); dy = y[1]-y[0]
    mu1 = .5*norm.pdf(y,-s,1)+.5*norm.pdf(y,s,1); mu1/=mu1.sum(); mu0=norm.pdf(x); mu0/=mu0.sum()
    lq = -(y[None]-x[:,None])**2/(2*eps)+np.log(dy)-.5*np.log(2*np.pi*eps)
    f=np.zeros(len(x)); g=np.zeros(len(y))
    for _ in range(20000):
        f=np.log(mu0)-logsumexp(lq+g[None],1); gn=np.log(mu1)-logsumexp(lq+f[:,None],0)
        if np.abs(gn-g).max()<1e-13: g=gn; break
        g=gn
    f=np.log(mu0)-logsumexp(lq+g[None],1); lg=f[:,None]+lq+g[None]; G=np.exp(lg)
    return np.sum(G*(lg-np.log(mu0)[:,None]-lq))
xg, wg = np.polynomial.hermite_e.hermegauss(200); wg = wg/wg.sum()   # mu0=N(0,1) quadrature
for s in (2, 8):
    V = Vstar_ref(s)
    for N in (8, 16, 32, 64, 128):
        R = s + 6
        e = np.concatenate([[-np.inf], np.linspace(-R, R, N-1), [np.inf]])
        b = .5*(norm.cdf(e[1:]+s)-norm.cdf(e[:-1]+s)) + .5*(norm.cdf(e[1:]-s)-norm.cdf(e[:-1]-s))
        A_ = (e[None,:-1]-xg[:,None])/np.sqrt(eps); B_ = (e[None,1:]-xg[:,None])/np.sqrt(eps)
        lP = logPdiff(A_, B_)
        def negJ(g):
            Z = lP + g[None]
            val = b@g - wg@logsumexp(Z, 1)
            grad = b - wg@softmax(Z, 1)
            return -val, -grad
        # J of step potential = int log rho dmu1 - int log rho_0 dmu0 ; rho_0 = sum e^{g_l} P_l, but J uses
        # log rho w.r.t. Lebesgue: rho = e^{g_l} on cell l, so int log rho dmu1 = b@g. Matches.
        # V* is relative to mu0 (x) q, J matches that normalization (Theorem certificate).
        res = minimize(negJ, np.zeros(N), jac=True, method='L-BFGS-B', options=dict(maxiter=20000, gtol=1e-12, ftol=1e-15))
        print(f"s={s} N={N:4d}  V*-J = {V + res.fun:.3e}")
