"""Checks for schedule.py: accounting against direct summation and autodp, reduction to the constant case, gradients vs finite differences."""
from schedule import *
rng = np.random.default_rng(0); w = []
for m, N, e in [(40, 1500, .1), (256, 1200, 1.), (500, 3000, 5.), (64, 300, .3)]:
    sh = 1.2*np.sin(np.linspace(0, 5, N)) + .3*rng.normal(size=N); T = rdp_table(m/n); lz = np.asarray(calibrate(jnp.asarray(sh), e, T))
    R = sum(np.asarray(jax.vmap(lambda z: rdp_curve(z, m/n))(jnp.exp(lz[a:a+250]))).sum(0) for a in range(0, N, 250)); ex = float(np.min(R+np.log(1/DELTA)/(AL-1)))
    c = float(jnp.exp(calibrate(jnp.zeros(N), e, T)[0])); c0 = float(sgd_sigma(e, m/n, N, DELTA)); w.append([e, ex/e-1, c/c0-1, np.exp(lz).min(), np.exp(lz).max()])
print("target eps | direct-sum eps, rel err | constant z vs sgd_sigma, rel err | z range\n", np.array(w))
p = Problem(1., 256, 600, 6); th = p.init(.03, 1.) + np.r_[0, rng.normal(size=12)*.3]; ct = [jnp.asarray(rng.normal(size=s)) for s in ((), (600,), (600,))]
f = lambda t: sum(float((a*b).sum()) for a, b in zip(p.unpack(jnp.asarray(t)), ct)); g = np.asarray(p._vjp(jnp.asarray(th), tuple(ct)))
fd = np.array([(f(th+1e-5*v)-f(th-1e-5*v))/2e-5 for v in np.eye(13)]); print("schedule+calibration vjp vs finite differences, max abs rel err %.1e" % np.abs(g-fd).max().__truediv__(np.abs(fd).max()))
