"""Per-step noise and clipping schedules: L_t and z_t, t=1..N, with exact RDP composition.
theta = (log lr, K knots of log L_t, K knots of the log-shape of z_t); knots are joined linearly in t/N. The overall level of z is not
free: it is solved so that the whole schedule spends exactly eps, and differentiated by the implicit function theorem."""
from common import *
_GR = jnp.linspace(-2.2, 6., 1641); _gh = _GR[1]-_GR[0]; _AL = jnp.asarray(AL, float)
@jax.jit
def rdp_table(gamma): return jnp.log(jax.lax.map(lambda l: rdp_curve(jnp.exp(l), gamma), _GR, batch_size=64))      # (grid in log z, orders)
def sched_eps(lz, T, wt=1.):
    """eps of a run whose step t has noise multiplier exp(lz[t]): RDP adds over steps. T = rdp_table(m/n), cubic interpolation in log z."""
    x = jnp.clip((lz-_GR[0])/_gh, 1., len(_GR)-2.001); i = jnp.floor(x).astype(int); t = (x-i)[:, None]; a, b, c, d = T[i-1], T[i], T[i+1], T[jnp.minimum(i+2, len(_GR)-1)]
    v = b + .5*t*(c-a + t*(2*a-5*b+4*c-d + t*(3*(b-c)+d-a)))
    return jnp.min((wt*jnp.exp(v)).sum(0) + jnp.log(1/DELTA)/(_AL-1))
_shift = implicit_root(lambda s, p: jnp.log(sched_eps(p[1]+s, p[2])) - p[0], -3., 6.)
def calibrate(shape, eps, T):
    """log z_t = shape_t + the shift that makes the run spend exactly eps."""
    shape = shape-shape.mean(); return shape + _shift((jnp.log(jnp.asarray(eps, float)), shape, T))
def interp(N, K):
    """(N, K) matrix joining K knots linearly over the run; K=1 is a constant, K=N is truly per step."""
    if K == 1: return np.ones((N, 1))
    x = np.linspace(0, K-1, N); i = np.minimum(x.astype(int), K-2); A = np.zeros((N, K)); A[np.arange(N), i] = 1-(x-i); A[np.arange(N), i+1] = x-i; return A
_curves = jax.jit(jax.vmap(rdp_curve, (0, None)))
def direct_eps(lz, m):
    """eps by direct summation over steps, no interpolation."""
    z = np.exp(np.asarray(lz)); R = sum(np.asarray(_curves(jnp.asarray(np.pad(z[a:a+250], (0, max(0, a+250-len(z))), constant_values=1.)), m/n))[:len(z)-a].sum(0) for a in range(0, len(z), 250))
    return float(np.min(R + np.log(1/DELTA)/(AL-1)))
class Problem:
    """Fixed eps, lot size m and steps N. unpack(theta) -> (lr, L_t, z_t)."""
    def __init__(s, eps, m, N, K, parts="Lz"):
        s.eps, s.m, s.N, s.K, s.parts = eps, int(round(m)), int(round(N)), K, parts; s.T = rdp_table(s.m/n); A = jnp.asarray(interp(s.N, K))
        one = jnp.ones(s.N)
        def f(th):
            lL, sh = th[1:1+K], th[1+K:]
            return jnp.exp(th[0]), jnp.exp(A@lL if "L" in parts else lL.mean()*one), jnp.exp(calibrate(A@sh if "z" in parts else 0*one, eps, s.T))
        s.unpack = jax.jit(f)
        s._vjp = jax.jit(lambda th, ct: jax.vjp(f, th)[1](ct)[0])
        if MODEL != "mnist":
            def loss(lr, Ls, zs, key):
                r = jax.tree.map(lambda a: a[0], draw(key, n, P, 1, s.N, int(np.ceil(s.m*1.15))))
                return soft_err(MODEL, dpsgd(MODEL, (lr, Ls, zs, float(s.m), float(s.N)), X, y, r), Xt, yt).astype(float)
            s._g = jax.jit(jax.vmap(jax.value_and_grad(loss, (0, 1, 2)), (None, None, None, 0)))
            def hard(lr, Ls, zs, key):
                r = jax.tree.map(lambda a: a[0], draw(key, n, P, 1, s.N, s.m)); return err01(MODEL, dpsgd(MODEL, (lr, Ls, zs, float(s.m), float(s.N)), X, y, r, hard=True), Xt, yt)
            s._h = jax.jit(jax.vmap(hard, (None, None, None, 0)))
    def exact(s, th):
        """As unpack, with z raised where needed so that the directly summed eps never exceeds the target."""
        lr, Ls, zs = s.unpack(jnp.asarray(th)); lz = jnp.log(zs); e = s.eps
        for _ in range(20):
            d = direct_eps(lz, s.m)
            if d <= s.eps*(1+1e-6): break
            e *= s.eps/d*(1-1e-5); lz = calibrate(lz, e, s.T)
        assert d <= s.eps*(1+1e-5), (d, s.eps); return lr, Ls, jnp.exp(lz)
    def init(s, lr, L): return np.r_[np.log(lr), np.full(s.K, np.log(L)), np.zeros(s.K)]
    def grad(s, th, seed, B=8):
        """Soft errors of B runs and the per-run gradient in theta (B, len(theta))."""
        lr, Ls, zs = s.unpack(jnp.asarray(th))
        if MODEL == "mnist":
            l, a, b, c = mnist.sched_loss_and_grad(float(lr), np.asarray(Ls), np.asarray(zs), s.m, seed, B)
        else: l, (a, b, c) = s._g(lr, Ls, zs, jax.random.split(jax.random.PRNGKey(seed), B))
        g = np.stack([np.asarray(s._vjp(jnp.asarray(th), (jnp.asarray(a[i], float), jnp.asarray(b[i], float), jnp.asarray(c[i], float)))) for i in range(B)])
        return np.asarray(l), np.nan_to_num(g, posinf=0., neginf=0.)
    def hard(s, th, seed, R):
        """Test error of the real algorithm, R fresh seeds."""
        lr, Ls, zs = s.exact(th)
        if MODEL == "mnist": return mnist.sched_hard(float(lr), np.asarray(Ls), np.asarray(zs), s.m, seed, R)
        k = jax.random.split(jax.random.PRNGKey(seed), R); return np.concatenate([np.asarray(s._h(lr, Ls, zs, k[a:a+16])) for a in range(0, R, 16)])
def adam(p, th, iters, seed, B=8, lr=.1, log=None):
    """Adam on theta with a robust mean over runs; returns the average of the last quarter of the iterates."""
    th = np.array(th, float); mo = np.zeros_like(th); ve = np.zeros_like(th); tail = []
    for t in range(1, iters+1):
        l, G = p.grad(th, 50021*(seed+1)+t, B); nr = np.linalg.norm(G, axis=1); g = (G/np.maximum(1, nr/(3*np.median(nr)+1e-30))[:, None]).mean(0)
        mo = .8*mo+.2*g; ve = .95*ve+.05*g**2; th = th - lr*min(1, 2*(1-t/(iters+1)))*(mo/(1-.8**t))/(np.sqrt(ve/(1-.95**t))+1e-8)
        if t > .75*iters: tail.append(th.copy())
        if log is not None: log.append((t, float(l.mean()), th.copy()))
    return np.mean(tail, 0)
