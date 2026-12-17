"""Pareto-front finders. All return [(cost in plain-run equivalents, recommended configs (K,5))...]."""
import time, warnings; warnings.filterwarnings("ignore")
from common import *
EPS_LO, EPS_HI = .05, 10.; EGRID = np.geomspace(EPS_LO, EPS_HI, 12)
LO = np.log([BOX["lr"][0], .1, MMIN, 60.]); HI = np.log([BOX["lr"][1], BOX["L"][1], MMAX, NMAX])       # lr, L, m, steps
CHECK = [160, 320, 640, 1280, 2720] if MODEL != "mnist" else [48, 96, 192, 384, 640, 816]
_cal = jax.jit(jax.vmap(lambda e, m, N: sgd_sigma(e, m/n, N, DELTA)))
def to_config(u, eps):
    """unit-box (lr,L,m,steps) + target eps -> real config with z calibrated; honours the 1..64 epoch limits."""
    u = np.clip(u, 0, 1); v = np.exp(LO + u*(HI-LO)); m = np.round(v[:, 2])
    a, b = np.log(np.maximum(60, n/m)), np.log(np.minimum(EMAX*n/m, NMAX)); N = np.round(np.exp(a + u[:, 3]*(b-a)))
    z = lambda: np.asarray(_cal(jnp.asarray(eps, float), jnp.asarray(m), jnp.asarray(N)))
    for _ in range(40):                 # z <= 16 is enforced by shortening training, never by overspending eps
        zz = z(); bad = zz > 16
        if not bad.any(): break
        N = np.where(bad, np.maximum(1, np.floor(N*np.minimum(.97, (16/zz)**2))), N)
    z = np.clip(zz, *BOX["z"])
    return np.stack([v[:, 0], v[:, 1], z, m, N], 1)
spent = {}        # training examples processed at each checkpoint
def observed_front(H, e, u): return H[[i for i in front(e, u) if e[i] <= EPS_HI]]

def random_search(seed, sampler, R=R_EVAL, K=272):
    H = sampler(np.random.default_rng(seed), K); e = eps_np(H); u = run_hard(H, 1000+seed, R).mean(1)
    spent.update({c: R*float((H[:c//R, 3]*H[:c//R, 4]).sum()) for c in CHECK}); return [(c, observed_front(H[:c//R], e[:c//R], u[:c//R])) for c in CHECK if c <= R*K]

def _gp(Xn, Yn):
    import torch
    from botorch.models import SingleTaskGP; from botorch.fit import fit_gpytorch_mll
    from botorch.models.transforms import Standardize
    from botorch.models.utils.gpytorch_modules import get_matern_kernel_with_gamma_prior
    from gpytorch.mlls import ExactMarginalLogLikelihood
    Xn, Yn = np.asarray(Xn, float), np.asarray(Yn, float)
    g = SingleTaskGP(torch.tensor(Xn), torch.tensor(Yn)[:, None], covar_module=get_matern_kernel_with_gamma_prior(Xn.shape[1]), outcome_transform=Standardize(1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(g.likelihood, g)); return g
logit = lambda p: np.log(np.clip(p, 1e-3, 1-1e-3)/(1-np.clip(p, 1e-3, 1-1e-3)))

def dpareto_bo(seed, R=R_EVAL, K=272, k0=16):
    """The paper's method: GPs on log(eps) and logit(err), hypervolume-improvement acquisition, 5-D box, q=1."""
    import torch; from botorch.models import ModelListGP
    from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement as A
    from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning as NP
    from botorch.optim import optimize_acqf
    torch.manual_seed(seed); lo = np.log([BOX["lr"][0], .1, .1, MMIN, 60]); hi = np.log([BOX["lr"][1], BOX["L"][1], 16, MMAX, NMAX])
    from botorch.acquisition.multi_objective.objective import MCMultiOutputObjective
    class _Floor(MCMultiOutputObjective):
        def forward(self, samples, X=None): return torch.stack([samples[..., 0].clamp(max=-np.log(EPS_LO)), samples[..., 1]], -1)
    def fix(h): h = h.copy(); h[:, 3] = np.round(h[:, 3]); h[:, 4] = np.round(np.clip(h[:, 4], n/h[:, 3], np.minimum(EMAX*n/h[:, 3], NMAX))); return h
    H = fix(sample_paper(np.random.default_rng(seed), k0)); e = eps_np(H); u = run_hard(H, 2000+seed, R).mean(1)
    ref = -torch.tensor([np.log(10.), logit(.999)])
    for k in range(k0, K):
        Z = np.clip((np.log(H)-lo)/(hi-lo), 0, 1); Y = -np.stack([np.log(np.maximum(e, 1e-4)), logit(u)], 1).astype(float)
        F = np.minimum(Y, [-np.log(EPS_LO), np.inf])      # no credit for eps < .05: hypervolume in log(eps) is unbounded there
        model = ModelListGP(_gp(Z, Y[:, 0]), _gp(Z, Y[:, 1]))
        acq = A(model, ref, NP(ref, torch.tensor(F)), objective=_Floor())
        c, _ = optimize_acqf(acq, torch.tensor([[0.]*5, [1.]*5], dtype=torch.double), q=1, num_restarts=4, raw_samples=128, options=dict(maxiter=60))
        h = fix(np.exp(lo + c.detach().numpy()*(hi-lo))); H = np.concatenate([H, h]); e = np.append(e, eps_np(h)); u = np.append(u, run_hard(h, 2000+seed+1000*k, R).mean(1))
    spent.update({c: R*float((H[:c//R, 3]*H[:c//R, 4]).sum()) for c in CHECK}); return [(c, observed_front(H[:c//R], e[:c//R], u[:c//R])) for c in CHECK if c <= R*K]

def contextual_bo(seed, K=640, k0=32, q=8):
    """Ablation: same calibration trick as the gradient method, zeroth-order. One GP err(lr,L,m,steps,eps), single-seed
    evaluations, Thompson batches of 8 across stratified eps; recommends the posterior-mean minimiser at each eps."""
    import torch; torch.manual_seed(seed); rng = np.random.default_rng(seed); out = []
    sE = lambda e: (np.log(e)-np.log(EPS_LO))/np.log(EPS_HI/EPS_LO)
    U = rng.random((k0, 4)); E = EPS_LO*(EPS_HI/EPS_LO)**((rng.permutation(k0)+rng.random(k0))/k0); yv = run_hard(to_config(U, E), 3000+seed, 1)[:, 0]
    while True:
        g = _gp(np.c_[U, sE(E)], logit(yv))
        if len(U) in CHECK:
            C = rng.random((4096, 4)); C = np.concatenate([C, U]); rec = []
            for e in EGRID:
                c = C
                for it in range(4):
                    with torch.no_grad(): mu = g.posterior(torch.tensor(np.c_[c, np.full(len(c), sE(e))])).mean[:, 0].numpy()
                    b = c[mu.argmin()]; c = np.concatenate([b[None], np.clip(b+rng.normal(size=(512, 4))*.1/2**it, 0, 1)])
                rec.append(b)
            A = to_config(U, E); spent[len(U)] = float((A[:, 3]*A[:, 4]).sum()); out.append((len(U), to_config(np.array(rec), EGRID)))
        if len(U) >= K: return out
        En = EPS_LO*(EPS_HI/EPS_LO)**((rng.permutation(q)+rng.random(q))/q); new = []
        for e in En:
            c = np.concatenate([rng.random((384, 4)), np.clip(U[rng.choice(yv.argsort()[:64], 64)]+rng.normal(size=(64, 4))*.1, 0, 1)])
            with torch.no_grad(): s = g.posterior(torch.tensor(np.c_[c, np.full(len(c), sE(e))])).rsample()[0, :, 0].numpy()
            new.append(c[s.argmin()])
        new = np.array(new); yv = np.append(yv, run_hard(to_config(new, En), 3000+seed+len(U), 1)[:, 0]); U = np.concatenate([U, new]); E = np.append(E, En)

# ---------- gradient method ----------
GRAD_COST = 2.1      # measured: see check_gradients.py section 4
_lo, _hi = jnp.asarray(LO), jnp.asarray(HI)
def policy(C, s): return jax.nn.sigmoid(C@jnp.stack([jnp.ones_like(s), s, s*s]))     # C: (4,3) coefficients
def _config(C, s):
    u = policy(C, s); lr, L, m, _ = jnp.exp(_lo + u*(_hi-_lo))
    # steps live INSIDE their feasible interval (1..EMAX epochs, <=NMAX): a hard clip has zero gradient and traps the search
    a, b = jnp.log(jnp.maximum(60., n/m)), jnp.log(jnp.minimum(EMAX*n/m, NMAX)); lN = a + u[3]*(b-a); eps = jnp.exp(jnp.log(EPS_LO)+(s+1)/2*jnp.log(EPS_HI/EPS_LO))
    z = sgd_sigma(eps, m/n, jnp.exp(lN), DELTA); return jnp.stack([lr, L, z, m, lN])
def _pen(z): return .1*jax.nn.relu(jnp.log(z/16.))          # hinge keeps z in dpareto's box
def _loss(C, s, key):
    lr, L, z, m, lN = _config(C, s); N = jnp.exp(lN)
    r = jax.tree.map(lambda a: a[0], draw(key, n, P, 1, NMAX, MMAX))
    # d/dN: the pathwise derivative only sees the last step (variance ~ N^2). Instead freeze N inside training and add
    # the secant of this run's own learning curve between N/2 and N; the dependence of z on N still goes by autodiff.
    sg = jax.lax.stop_gradient
    w, wh = dpsgd(MODEL, (lr, L, z, m, sg(jnp.round(N))), X, y, r, half=True); f = soft_err(MODEL, w, Xt, yt).astype(float)
    slope = sg(f - soft_err(MODEL, wh, Xt, yt))/jnp.log(2.)
    return f + slope*(lN-sg(lN)) + _pen(z)
_vg = jax.jit(jax.vmap(jax.value_and_grad(_loss), (None, 0, 0)))
_cfg = jax.jit(jax.vmap(_config, (None, 0))); _cj = jax.jit(jax.vmap(jax.jacrev(_config), (None, 0)))
if MODEL == "mnist":        # training and its reverse pass on the GPU, accountant/calibration/policy in JAX
    GRAD_COST = 3.1
    def _vg(C, s, key):
        h = np.array(_cfg(C, s)); J = np.asarray(_cj(C, s)); H = h.copy(); H[:, 4] = np.exp(h[:, 4])
        l, G = mnist.loss_and_grad(H, int(key[0][1]) % 1000003); G = np.nan_to_num(G, posinf=0., neginf=0.); z = h[:, 2]
        G[:, 2] += np.where(z > 16, .1/z, 0); return l, np.einsum("bi,bijk->bjk", G, J)
def gradient(seed, iters=64 if MODEL != "mnist" else 40, B=8, lr=.25, trace=None):
    rng = np.random.default_rng(seed); ex = 0.; C = np.zeros((4, 3)); C[:, 0] = rng.normal(size=4)*.5    # ~centre of the box
    mo = np.zeros_like(C); ve = np.zeros_like(C); out = []; avg = []
    for t in range(1, iters+1):
        s = 2*(rng.permutation(B)+rng.random(B))/B - 1
        A = np.asarray(_cfg(jnp.asarray(C), jnp.asarray(s))); ex += GRAD_COST*float((A[:, 3]*np.exp(A[:, 4])).sum())
        l, G = _vg(jnp.asarray(C), jnp.asarray(s), jax.random.split(jax.random.PRNGKey(4000+997*seed+t), B)); G = np.asarray(G)
        nr = np.linalg.norm(G, axis=(1, 2)); G = (G/np.maximum(1, nr/(3*np.median(nr)))[:, None, None]).mean(0)      # robust mean
        mo = .8*mo+.2*G; ve = .95*ve+.05*G**2; C = C - lr*min(1, 2*(1-t/(iters+1)))*(mo/(1-.8**t))/(np.sqrt(ve/(1-.95**t))+1e-8)
        if trace is not None: trace.append((C.copy(), G, float(np.mean(l))))
        if t in (2, 4, 8, 16, 24, 32, 48, iters):
            spent[t*B*GRAD_COST] = ex
            out.append((t*B*GRAD_COST, to_config(np.asarray(jax.vmap(lambda s: policy(jnp.asarray(C), s))(jnp.linspace(-1, 1, 12))), EGRID)))
    return out

def front_error(H, seed, R=16):
    """Mean over log-spaced eps of the best error available at that eps, on FRESH training noise; plus hypervolume."""
    if len(H) == 0: return float("nan"), 0., None
    e = eps_np(H); u = run_hard(H, seed, R).mean(1)
    g = np.geomspace(.1, 10, 25); b = np.array([u[e <= x*1.001].min() if (e <= x*1.001).any() else MAJ for x in g])
    return b.mean(), hypervolume(e, u), (e, u, b)
