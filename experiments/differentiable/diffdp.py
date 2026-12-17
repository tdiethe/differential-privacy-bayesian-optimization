"""Differentiable privacy oracles + differentiable DP-SGD (JAX).

Privacy oracles
  * gauss_eps / gauss_sigma : analytic Gaussian mechanism (Balle & Wang 2018)
  * sgd_eps / sgd_sigma     : RDP of the Gaussian subsampled WITHOUT replacement
                              (Wang et al. 2019, Thm 27), as in the DPareto results
Both *_sigma functions are root solves with implicit derivatives.
"""
import jax, jax.numpy as jnp, numpy as np
from functools import partial
from jax.scipy.stats import norm
from jax.scipy.special import logsumexp, gammaln
jax.config.update("jax_enable_x64", True)

# ---------- root solve with implicit-function-theorem derivative ----------
def implicit_root(f, lo, hi, iters=60):
    """x(p) with f(x,p)=0, f decreasing in x. Bisection forward, IFT derivative."""
    @jax.custom_jvp
    def solve(p):
        def body(_, lh):
            l, h = lh; mid = .5*(l+h); pos = f(mid, p) > 0
            return jnp.where(pos, mid, l), jnp.where(pos, h, mid)
        l, h = jax.lax.fori_loop(0, iters, body, (jnp.float64(lo), jnp.float64(hi)))
        return .5*(l+h)
    @solve.defjvp
    def _(primals, tangents):
        (p,), (dp,) = primals, tangents
        x = solve(p)
        fx = jax.grad(f)(x, p)
        _, fp = jax.jvp(lambda q: f(x, q), (p,), (dp,))
        return x, -fp/fx
    return solve

# ---------- analytic Gaussian mechanism ----------
def gauss_logdelta(eps, r):            # r = sigma / sensitivity
    a = norm.logcdf(.5/r - eps*r); b = eps + norm.logcdf(-.5/r - eps*r)
    return a + jnp.log(-jnp.expm1(jnp.minimum(b-a, -1e-15)))
_leps = implicit_root(lambda le, p: gauss_logdelta(jnp.exp(le), p[0]) - p[1], -9., 7.)
_lr   = implicit_root(lambda lr, p: gauss_logdelta(p[0], jnp.exp(lr)) - p[1], -5., 9.)
def gauss_eps(sigma, sens, delta):  return jnp.exp(_leps((sigma/sens, jnp.log(delta))))
def gauss_sigma(eps, sens, delta):  return sens*jnp.exp(_lr((eps, jnp.log(delta))))

# ---------- RDP, subsampling without replacement ----------
AL = np.unique(np.r_[2:65, np.geomspace(64, 512, 25).astype(int)])
_J = np.arange(2, AL.max()+1)
from scipy.special import gammaln as _g
with np.errstate(all="ignore"):
    _LB = np.where(_J[None] <= AL[:, None],
                   _g(AL[:, None]+1.)-_g(_J[None]+1.)-_g(np.maximum(AL[:, None]-_J[None], 0)+1.), -np.inf)
_MASK = np.isfinite(_LB); _LB0 = np.where(_MASK, _LB, 0.)
# Wang et al. Thm 27 ("improved_bound_flag=True" in autodp; this is what reproduces the eps values saved
# in examples/). It needs B(2k) = E_{x~N(0,1)}[(r(x)-1)^{2k}], r = exp(x/s - 1/(2 s^2)). autodp evaluates it by
# alternating sums (cancellation-prone); here log B(2k) - log E[r^{2k}] is tabulated by quadrature on a grid in
# log(s) and interpolated with cubic Hermite polynomials, so it is cheap and smooth.
_S = np.linspace(-2.6, 6.1, 700); _K2 = np.arange(2, AL.max()+2, 2)
def _build():
    from scipy.special import logsumexp as lse
    out = np.zeros((len(_S), len(_K2)))
    for a, ls in enumerate(_S):
        s = np.exp(ls); top = _K2/s; ok = top <= 130            # beyond: correction < exp(-32), i.e. zero
        if not ok.any(): continue
        k = _K2[ok]; x = -10 + (top[ok][:, None]+20)*np.linspace(0, 1, 900)[None]
        u = x/s - .5/s**2
        la = np.where(u > 0, u + np.log(-np.expm1(-np.abs(u)-1e-300)), np.log(-np.expm1(-np.abs(u)-1e-300)))
        out[a, ok] = lse(k[:, None]*la - x**2/2, axis=1) + np.log((x[:, 1]-x[:, 0])/np.sqrt(2*np.pi)) - k*(k-1)/(2*s**2)
    return np.minimum(out, 0.)
_T = jnp.asarray(_build()); _h = _S[1]-_S[0]
_D = jnp.asarray(np.gradient(np.asarray(_T), _h, axis=0, edge_order=2))
def _log_B(ls):
    i = jnp.clip(jnp.floor((ls-_S[0])/_h), 0, len(_S)-2).astype(int); t = (ls-_S[0])/_h - i
    corr = ((1+2*t)*(1-t)**2*_T[i] + t*(1-t)**2*_h*_D[i] + t*t*(3-2*t)*_T[i+1] + t*t*(t-1)*_h*_D[i+1])
    return corr + _K2*(_K2-1)/(2*jnp.exp(2*ls))
_LO, _HI = (2*(_J//2))//2-1, (2*((_J+1)//2))//2-1
def rdp_curve(sigma, gamma, improved=True):
    """RDP of ONE step at every order in AL. sigma: noise multiplier z, gamma=m/n."""
    sigma = jnp.asarray(sigma, float); s2 = sigma**2; j = jnp.asarray(_J, float); al = jnp.asarray(AL, float)
    e2 = 1./s2
    first = jnp.minimum(jnp.log(4.)+jnp.log(jnp.expm1(jnp.minimum(e2, 50.))), jnp.log(2.)+e2)
    if improved:
        B = _log_B(jnp.log(sigma)); tail = jnp.log(4.) + .5*(B[_LO]+B[_HI])
        tail = jnp.minimum(tail, jnp.log(2.) + (j-1)*j/(2*s2))     # both are valid bounds
    else: tail = jnp.log(2.) + (j-1)*j/(2*s2)                      # Thm 9, autodp's default
    lt = jnp.where(j == 2, first, tail) + j*jnp.log(gamma)
    terms = jnp.where(_MASK, _LB0 + lt[None], -jnp.inf)
    rdp = jnp.logaddexp(0., logsumexp(terms, axis=1))/(al-1)
    return jnp.minimum(rdp, al/(2*s2))
def sgd_eps(sigma, gamma, steps, delta, improved=True):
    """Constant noise; steps may be real-valued."""
    return jnp.min(steps*rdp_curve(sigma, gamma, improved) + jnp.log(1/delta)/(jnp.asarray(AL, float)-1))
_ls = implicit_root(lambda ls, p: jnp.log(sgd_eps(jnp.exp(ls), p[1], p[2], p[3])) - jnp.log(p[0]), -2.5, 6.)
def sgd_sigma(eps, gamma, steps, delta):
    f = lambda v: jnp.asarray(v, float)
    return jnp.exp(_ls((f(eps), f(gamma), f(steps), f(delta))))

# ---------- models: flat-parameter binary classifiers ----------
H = 16
LINEAR = ("logreg", "svm")
def nparams(model, d): return d+1 if model in LINEAR else (d+1)*H + H+1
def winit(model, d, key):
    if model in LINEAR:        # dpareto's _xavier_initialize_params (magnitude 3)
        sc = jnp.concatenate([jnp.full(d, (6/(d+1))**.5), jnp.full(1, 3**.5)])
        return (jax.random.normal(key, (d+1,))*sc).astype(jnp.float32)
    k1, k2 = jax.random.split(key)
    return jnp.concatenate([(jax.random.normal(k1, ((d+1)*H,))*.5).astype(jnp.float32),
                            (jax.random.normal(k2, (H+1,))/H**.5).astype(jnp.float32)])
def score(model, w, X):
    if model in LINEAR: return X@w[:-1] + w[-1]
    d = X.shape[-1]; W = w[:(d+1)*H].reshape(d+1, H); v = w[(d+1)*H:]
    return jnp.tanh(X@W[:-1]+W[-1])@v[:-1] + v[-1]
def clipped_mean_grad(model, w, X, y, L, wt, hard=True):
    """sum_j wt_j clip_L(grad_j); per-example norms in closed form."""
    if model in LINEAR:
        ys = y*score(model, w, X)
        if model == "logreg": r = -y*jax.nn.sigmoid(-ys)
        elif hard: r = -y*(ys < 1)                       # hinge subgradient
        else: r = -y*jax.nn.sigmoid((1-ys)/.25)          # smoothed: the indicator has zero derivative a.e.
        nr = jnp.abs(r)*jnp.sqrt((X**2).sum(1)+1)
        c = wt*r/jnp.maximum(1., nr/L)
        return jnp.concatenate([X.T@c, c.sum()[None]])
    d = X.shape[1]; W = w[:(d+1)*H].reshape(d+1, H); v = w[(d+1)*H:]
    h = jnp.tanh(X@W[:-1]+W[-1]); r = -y*jax.nn.sigmoid(-y*(h@v[:-1]+v[-1]))
    B = r[:, None]*v[:-1]*(1-h**2)
    nr = jnp.sqrt((B**2).sum(1)*((X**2).sum(1)+1) + r**2*((h**2).sum(1)+1) + 1e-20)
    c = wt/jnp.maximum(1., nr/L); Bc = B*c[:, None]; rc = r*c
    return jnp.concatenate([(X.T@Bc).ravel(), Bc.sum(0), h.T@rc, rc.sum()[None]])

# ---------- DP-SGD, differentiable in (eta, L, sigma, m, N) ----------
def draw(key, n, p, R, N, M):
    """Frozen randomness: distinct minibatch indices (uniform w/o replacement) + Gaussian noise."""
    k1, k2, k3 = jax.random.split(key, 3)
    # iid indices: <1% duplicates per batch at m<=512, n=31k. Simulation shortcut only; the
    # privacy oracle assumes (and a deployment must use) sampling without replacement.
    idx = jax.random.randint(k1, (R, N, M), 0, n, jnp.int32)
    return idx, jax.random.normal(k2, (R, N, p), jnp.float32), jax.random.split(k3, R)

def dpsgd(model, hp, X, y, rnd, hard=False, half=False):
    """hp=(eta,L,sigma,m,N). hard=True: integers m,N exactly (the real algorithm).
    hard=False: example j gets weight sigmoid((m-j)/tau); last step is fractional.
    L and sigma may also be arrays with one value per step.
    half=True also returns the iterate at step N/2 (for the secant estimate of d/dN)."""
    eta, L, sig, m, N = [jnp.asarray(h, jnp.float32) for h in hp]
    idx, xi, k0 = rnd; Nmax, M = idx.shape; jj = jnp.arange(M, dtype=jnp.float32)
    if hard: m, N = jnp.round(m), jnp.round(N); wt = (jj < m).astype(jnp.float32)
    else:    wt = jax.nn.sigmoid((m-jj-.5)/(.05*jax.lax.stop_gradient(m)))
    wt = wt/wt.sum(); L, sig = jnp.broadcast_to(L, (Nmax,)), jnp.broadcast_to(sig, (Nmax,))
    def step(c, a):
        w, wh = c; t, ix, z, Lt, st = a
        g = clipped_mean_grad(model, w, X[ix], y[ix], Lt, wt, hard) + 2*Lt*st/m*z
        w = w - eta*jnp.clip(N-t, 0., 1.)*g
        return (w, jnp.where(t < N/2, jax.lax.stop_gradient(w), wh)), None
    w0 = winit(model, X.shape[1], k0)
    w, wh = jax.lax.scan(jax.checkpoint(step), (w0, w0), (jnp.arange(Nmax, dtype=jnp.float32), idx, xi, L, sig))[0]
    return (w, wh) if half else w

def err01(model, w, X, y): return (y*score(model, w, X) <= 0).mean()
def soft_err(model, w, X, y, tau=.1):
    s = score(model, w, X); s = s/(jnp.sqrt((s**2).mean())+1e-12)   # scale-free, like 0-1 error
    return jax.nn.sigmoid(-y*s/tau).mean()

# ---------- Adult, exactly as shipped in this repo (a1a split, 123 binary features) ----------
import os
_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output_perturbation", "scikit-learn")
def _read(fn):
    rows = [l.split() for l in open(os.path.join(_DATA, fn)) if l.strip()]
    X = np.zeros((len(rows), 123), np.float32); y = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        y[i] = float(r[0]); X[i, [int(t.split(":")[0])-1 for t in r[1:]]] = 1.
    return X, y
def adult(normalize=False):
    (X, y), (Xt, yt) = _read("a1a.train"), _read("a1a.test")
    if normalize:
        c = max(np.linalg.norm(X, axis=1).max(), np.linalg.norm(Xt, axis=1).max()); X, Xt = X/c, Xt/c
    return tuple(map(jnp.asarray, (X, y, Xt, yt)))
