"""Autodiff vs finite differences for the privacy oracles and the full hyperparameter -> error pipeline (real Adult)."""
import time
from diffdp import *
def row(n, ad, fd): print(f"  {n:<32} autodiff {float(ad): .5e}  finite-diff {float(fd): .5e}  rel.err {abs(ad-fd)/abs(fd):.1e}")
def fd(f, x, h): return (f(x+h)-f(x-h))/(2*h)
X, y, Xt, yt = adult(); n = len(X); d = 1e-5
print("1. analytic Gaussian mechanism, delta=1e-6")
row("d eps/d sigma", jax.grad(gauss_eps)(3., 1., 1e-6), fd(lambda v: gauss_eps(v, 1., 1e-6), 3., 1e-4))
row("d eps/d sensitivity", jax.grad(gauss_eps, 1)(3., 1., 1e-6), fd(lambda v: gauss_eps(3., v, 1e-6), 1., 1e-4))
print("2. subsampled RDP accountant, delta=1e-5")
a = [1.1, 256/n, 1000.]
for i, nm in enumerate(["z", "sample fraction", "steps"]):
    f = lambda v: sgd_eps(*[v if k == i else a[k] for k in range(3)], d); row(f"d eps/d {nm}", jax.grad(f)(a[i]), fd(f, a[i], a[i]*1e-5))
for i, nm in enumerate(["sample fraction", "steps"]):
    f = lambda v: sgd_sigma(1., *[v if k == i else a[k+1] for k in range(2)], d); row(f"d z*(eps=1)/d {nm}", jax.grad(f)(a[i+1]), fd(f, a[i+1], a[i+1]*1e-4))
print("3. d(soft test error)/d log(hp), z calibrated to eps, 64 frozen seeds")
for model, eps in [("logreg", 1.), ("logreg", .1), ("mlp", 1.)]:
    Nmax = 600; rnd = draw(jax.random.PRNGKey(0), n, nparams(model, 123), 64, Nmax, 420)
    def F(lh):
        lr, L, m, N = jnp.exp(lh); z = sgd_sigma(eps, m/n, N, d)
        return jax.lax.map(lambda r: soft_err(model, dpsgd(model, (lr, L, z, m, N), X, y, r), Xt, yt), rnd, batch_size=32).mean().astype(float)
    l0 = jnp.log(jnp.array([.03, 1., 256., 500.5])); F = jax.jit(F); g = jax.jit(jax.grad(F))(l0); print(f" {model}, eps={eps}")
    for i, nm in enumerate(["lr", "L", "m", "steps"]):
        e = jnp.zeros(4).at[i].set(8e-4 if nm == "steps" else 3e-3); row(f"d err/d log {nm}", g[i], (F(l0+e)-F(l0-e))/(2*e[i]))
print("4. cost of a gradient, 16 vmapped runs of 4000 steps, best of 3")
for model in ["logreg", "mlp"]:
    rnd = draw(jax.random.PRNGKey(0), n, nparams(model, 123), 16, 4000, 512); h = (.03, 1., 1., 256., 3000.)
    fh = jax.jit(jax.vmap(lambda r: err01(model, dpsgd(model, h, X, y, r, hard=True), Xt, yt)))
    fg = jax.jit(jax.vmap(lambda r: jax.grad(lambda lh: soft_err(model, dpsgd(model, jnp.exp(lh), X, y, r), Xt, yt).astype(float))(jnp.log(jnp.array(h)))))
    T = []
    for f in (fh, fg):
        jax.block_until_ready(f(rnd)); b = []
        for _ in range(3): t = time.time(); jax.block_until_ready(f(rnd)); b.append(time.time()-t)
        T.append(min(b)/16)
    print(f"  {model}: plain run {T[0]*1e3:.0f} ms, run+gradient of all 5 hyperparameters {T[1]*1e3:.0f} ms -> ratio {T[1]/T[0]:.1f}")
