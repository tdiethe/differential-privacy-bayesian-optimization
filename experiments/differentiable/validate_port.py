"""Check the JAX port against (a) autodp, (b) outputs saved by the original MXNet code in examples/."""
import glob, os, pickle, warnings; warnings.filterwarnings("ignore")
from diffdp import *
from autodp import rdp_acct, rdp_bank
def autodp_eps(z, g, N, d, **k):
    a = rdp_acct.anaRDPacct(); a.compose_subsampled_mechanism(lambda x: rdp_bank.RDP_gaussian({'sigma': z}, x), g, coeff=N, **k); return a.get_eps(d)
X, y, Xt, yt = adult(); n = len(X); print("adult", X.shape, Xt.shape, "majority-class error", float((yt > 0).mean()))
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples")
for kind in ["random_sampling_results", "grid_search_results"]:
    for f in glob.glob(f"{root}/{kind}/*/full_results.pkl"):
        res = pickle.load(open(f, "rb")); print(kind, len(res), "runs; hp keys", sorted(res[0][0]))
        E = []; 
        for hp, e, u in res:
            N = round(hp['epochs']*round(n/hp['lot_size'])); g = hp['lot_size']/n
            E.append((e, autodp_eps(hp['z'], g, N, 1e-5, improved_bound_flag=True), float(sgd_eps(hp['z'], g, N, 1e-5)), u))
        E = np.array(E); print("  saved eps | autodp(improved) | ours   (first 6)"); print(np.round(E[:6, :3], 4))
        print("  max rel diff ours vs autodp %.4f, ours vs saved %.4f" % (abs(E[:,2]/E[:,1]-1).max(), abs(E[:,2]/E[:,0]-1).max()))
        # accuracy: rerun the saved configs with DP-Adam in JAX, 64 seeds each
        def adam(hp, rnd, M):
            lr, L, z, m, N = hp; idx, xi, k0 = rnd; wt = (jnp.arange(M) < m)/m
            def step(c, a):
                w, mo, v = c; t, ix, e = a
                g = clipped_mean_grad("logreg", w, X[ix], ys[ix], L, wt.astype(jnp.float32)) + 2*L*z/m*e
                mo2 = .9*mo+.1*g; v2 = .999*v+.001*g*g
                w2 = w - lr*jnp.sqrt(1-.999**t)/(1-.9**t)*mo2/(jnp.sqrt(v2)+1e-8); on = t <= N
                return tuple(a.astype(jnp.float32) for a in (jnp.where(on, w2, w), jnp.where(on, mo2, mo), jnp.where(on, v2, v))), None
            w0 = winit("logreg", 123, k0); T = idx.shape[0]
            return jax.lax.scan(step, (w0, 0*w0, 0*w0), (jnp.arange(1., T+1, dtype=jnp.float32), idx, xi))[0][0]
        ys = y; D = []
        for hp, e, u in res[:12]:
            N = round(hp['epochs']*round(n/hp['lot_size'])); M = hp['lot_size']
            rnd = draw(jax.random.PRNGKey(1), n, 124, 64, N, M)
            c = [jnp.float32(v) for v in (hp['lr'], hp['l2_clipping_bound'], hp['z'], M, N)]
            er = jax.jit(jax.vmap(lambda r: err01("logreg", adam(c, r, M), Xt, yt)))(rnd); D.append((1-u, er.mean(), er.std()))
        D = np.array(D); print("  saved MXNet error | JAX mean | JAX sd over seeds"); print(np.round(D, 3)); print("  z-scores", np.round((D[:,0]-D[:,1])/D[:,2], 1))
