"""The paper's Gaussian-mechanism example (Sec. 2.2): projected SGD logistic regression + output noise.
Everything is differentiable in closed form, including expected 0-1 accuracy, because the noise is Gaussian:
P[y x'(w + sigma xi) <= 0] = Phi(-y x'w / (sigma |x|)). One jvp through training gives dw/dlambda."""
import time, pickle; from diffdp import *
X, y, Xt, yt = adult(normalize=True); X, y, Xt, yt = [a.astype(jnp.float64) for a in (X, y, Xt, yt)]; m = len(X); nt = jnp.linalg.norm(Xt, axis=1)
DELTA = 1e-6; order = jax.random.permutation(jax.random.PRNGKey(0), m)
def train(lam):                       # "bolton" schedule, batch 1, 10 epochs, projection to radius 1/lam
    def step(w, a):
        t, i = a; s = X[i]@w; g = -y[i]*jax.nn.sigmoid(-y[i]*s)*X[i] + lam*w
        w = w - jnp.minimum(1/(1+lam), 1/(lam*t))*g; nr = jnp.sqrt(w@w+1e-30); return w*jnp.minimum(1., 1/(lam*nr)), None
    return jax.lax.scan(step, jnp.zeros(X.shape[1]), (jnp.arange(1., 10*m+1), jnp.tile(order, 10)))[0]
def err(w, sig): return jax.scipy.stats.norm.cdf(-yt*(Xt@w)/(sig*nt)).mean()
def objective(ll, eps): lam = jnp.exp(ll); return err(train(lam), gauss_sigma(eps, 4/(m*lam), DELTA))
if __name__ == "__main__":
    f = jax.jit(jax.vmap(objective)); g = jax.jit(jax.vmap(lambda l, e: jax.jvp(lambda q: objective(q, e), (l,), (1.,))))
    E = jnp.geomspace(.05, 10, 10); l = jnp.full(10, jnp.log(.01)); v, d = g(l, E); h = 1e-4
    print("gradient check rel.err", np.array(abs(d-(f(l+h, E)-f(l-h, E))/(2*h))/abs(d)).round(7))
    w = train(.01); s = .1; mc = (yt*((w+s*jax.random.normal(jax.random.PRNGKey(1), (4000, len(w))))@Xt.T) <= 0).mean(); print("closed-form err %.5f, Monte Carlo (4000 draws) %.5f" % (err(w, s), mc))
    L = jnp.linspace(jnp.log(1e-4), 0., 60); t = time.time(); W = jax.jit(jax.vmap(train))(L*0+jnp.exp(L)); sig = jax.vmap(lambda e: jax.vmap(lambda a: gauss_sigma(e, 4/(m*jnp.exp(a)), DELTA))(L))(E)
    G = np.array(jax.vmap(lambda sr: jax.vmap(err)(W, sr))(sig)); print("grid: 60 trainings, wall %.1fs" % (time.time()-t)); best = G.min(1)
    t = time.time(); mo = 0*l; ve = 0*l
    for k in range(1, 21):
        v, d = g(l, E); mo = .7*mo+.3*d; ve = .9*ve+.1*d*d; l = jnp.clip(l-.4*mo/(1-.7**k)/(jnp.sqrt(ve/(1-.9**k))+1e-9), jnp.log(1e-4), 0.)
        if k in (5, 10, 20): print("grad iter", k, "max gap to grid optimum %.5f" % float(jnp.max(f(l, E)-best)), "wall %.1fs" % (time.time()-t))
    print("eps    ", np.round(E, 2)); print("lambda*", np.round(jnp.exp(l), 4)); print("grid   ", np.round(jnp.exp(L[G.argmin(1)]), 4)); print("err    ", np.round(f(l, E), 4)); print("griderr", best.round(4))
    pickle.dump((np.array(E), np.array(f(l, E)), best), open("results/output_perturbation.pkl", "wb"))
