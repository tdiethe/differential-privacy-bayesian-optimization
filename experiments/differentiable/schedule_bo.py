"""Backprop against BO on schedules at a fixed eps, lot size and step count (MNIST). Both start from the same tuned constant config, use the same
noise calibration, search the same knots and get the same wall-clock time, everything included.
BO is also scored at twice backprop's time. "BO, shared noise" tests each batch on one common noise draw and models the difference from the start config.
MODEL=mnist python schedule_bo.py <out> <iters> <R> <seeds> <knots,knots,...> eps..."""
import sys, pickle, time; from schedule import *; from methods import logit
def backprop(p, th0, iters, seed):
    """[(seconds, plain-run equivalents, theta)]: average of the last quarter of the iterates so far."""
    log = []; T = []; t0 = time.time()
    class Timed(list):
        def append(s, v): log.append(v[2]); T.append(time.time()-t0)
    adam(p, th0, iters, seed, log=Timed())
    return [(T[k-1], 8*GRAD*k, np.mean(log[k-max(1, k//4):k], 0)) for k in (iters//4, iters)]
GRAD = 4.6      # measured: time of a checkpointed run + gradient over the time of a plain run
def evaluate(p, TH, seed, shared=False):
    """One run of the real algorithm for each theta, in one GPU batch."""
    c = [[np.asarray(a) for a in p.unpack(jnp.asarray(t))] for t in TH]; H = np.array([[a[0], 0, 0, p.m, p.N] for a in c], float)
    S = [mnist.torch.tensor(np.stack([a[j] for a in c]).astype(np.float32), device=mnist.DEV) for j in (1, 2)]; w = mnist.train(H, seed, sched=S, shared=shared)
    u = (mnist.logits(w, mnist.Xt[None].expand(len(TH), -1, -1)).argmax(-1) != mnist.ytl).float().mean(1).cpu().numpy(); return np.where(mnist.torch.isfinite(w).all(1).cpu().numpy(), u, .9)
def gp(U, Y, old=None):
    """Exact GP with BoTorch's dimension-scaled priors; hyperparameters are kept from `old` when given."""
    import torch; from botorch.models import SingleTaskGP; from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll; from gpytorch.mlls import ExactMarginalLogLikelihood
    g = SingleTaskGP(torch.tensor(U), torch.tensor(Y)[:, None], outcome_transform=Standardize(1))
    if old is None: fit_gpytorch_mll(ExactMarginalLogLikelihood(g.likelihood, g))
    else: g.covar_module.load_state_dict(old.covar_module.state_dict()); g.likelihood.load_state_dict(old.likelihood.state_dict()); g.mean_module.load_state_dict(old.mean_module.state_dict())
    g.eval(); return g
def bo(p, th0, limits, seed, shared, q=16, k0=32):
    """GP on the logit error of single runs (shared: minus that of the start config on the same noise), Thompson batches from a local and global candidate pool, cautious recommendation (mean + 1 sd).
    Box: lr within x2.5 of the start, L knots x5, z-shape knots x2.5. Set with the learned schedules in view, which favours BO."""
    import torch; torch.manual_seed(seed); rng = np.random.default_rng(seed); K = p.K; cautious = lambda g: (g.mean[:, 0]+g.variance[:, 0].sqrt()).numpy().argmin(); t0 = time.time(); D = 1+2*K
    w = np.r_[np.log(2.5), np.full(K, np.log(5)), np.full(K, np.log(2.5))]; dec = lambda U: th0 + (2*np.asarray(U)-1)*w
    def smooth(k, sd):      # half the proposals move all knots together or along a ramp, so 16 knots are not searched as 33 unrelated numbers
        Z = rng.normal(size=(k, D))*sd; r = np.linspace(-1, 1, K); h = rng.random(k) < .5
        for a in (1, 1+K): Z[h, a:a+K] = sd*(rng.normal(size=(h.sum(), 1)) + rng.normal(size=(h.sum(), 1))*r + rng.normal(size=(h.sum(), 1))*(r*r-.4))
        return Z
    def ev(U, i):
        if not shared: return logit(evaluate(p, dec(U), 700000+9973*seed+i).astype(float))
        u = logit(evaluate(p, np.r_[[th0], dec(U)], 700000+9973*seed+i, True).astype(float)); return u[1:]-u[0]
    if shared: q -= 1; k0 = 2*q      # the start config takes one place in every batch
    U = np.clip(.5+smooth(k0, .15), 0, 1); U[0] = .5; yv = np.concatenate([ev(U[a:a+q], a) for a in range(0, k0, q)]); out = []; g = None; nfit = 0
    while True:
        refit = len(U) >= 1.2*nfit; g = gp(U, yv, None if refit else g); nfit = len(U) if refit else nfit; post = lambda C: g.posterior(torch.tensor(C))
        with torch.no_grad(): b = U[cautious(post(U))]
        if time.time()-t0 >= limits[len(out)]:
            c = b[None]
            with torch.no_grad():
                for it in range(4): c = np.concatenate([c[:1], np.clip(c[0]+smooth(512, .08/2**it), 0, 1)]); c = c[[cautious(post(c))]]
            out.append((time.time()-t0, len(U), dec(c[0])))
            if len(out) == len(limits): return out, (U, yv)
        C = np.concatenate([np.clip(b+smooth(384, s), 0, 1) for s in (.03, .08, .2)] + [rng.random((128, D))])
        with torch.no_grad(): s = post(C).rsample(torch.Size([q]))[:, :, 0].numpy()
        new = C[s.argmin(1)]; yv = np.append(yv, ev(new, len(U))); U = np.concatenate([U, new])
if __name__ == "__main__":
    out, iters, R, S = sys.argv[1], *map(int, sys.argv[2:5]); KS = [int(k) for k in sys.argv[5].split(",")]; res = []
    EG = np.geomspace(.05, 10, 12); H0 = pickle.load(open(f"results/{MODEL}_gradient.pkl", "rb"))[0][1][-1][3]
    for e in map(float, sys.argv[6:]):
        lr, L, _, m, N = np.exp([np.interp(np.log(e), np.log(EG), np.log(H0[:, j])) for j in range(5)]); P0 = {k: Problem(e, m, N, k) for k in [1]+KS}
        ref = P0[1].hard(P0[1].init(lr, L), 777, R); print("eps", e, "start %.4f" % ref.mean(), flush=True)
        for k in KS: P0[k].grad(P0[k].init(lr, L), 1); evaluate(P0[k], [P0[k].init(lr, L)]*16, 1)      # compile before timing
        for s in range(S):
            for k in KS:
                p = P0[k]; t0 = p.init(lr, L); g = backprop(p, t0, iters, s); lim = [a[0] for a in g]+[2*g[-1][0]]; b, _ = bo(p, t0, lim, s, False); c, _ = bo(p, t0, lim, s, True)
                for name, tr in (("backprop", g), ("BO", b), ("BO, shared noise", c)):
                    us = [p.hard(a[2], 777, R) for a in tr]; res.append((e, name, k, s, ref, [(a[0], a[1], a[2], u) for a, u in zip(tr, us)]))
                    print("  seed %d %2d knots %-16s" % (s, k, name), "  ".join("%4.0fs %5.0f runs %.4f (%+.4f)" % (a[0], a[1], u.mean(), (u-ref).mean()) for a, u in zip(tr, us)), flush=True)
                    pickle.dump(res, open(out, "wb"))
