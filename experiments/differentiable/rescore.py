"""Unbiased rescoring. For each of 13 eps targets a method must name ONE config (chosen without the scoring seeds), which is then
scored with 48 fresh seeds. random/dpareto: lowest error (16-seed re-evaluation) among front points with eps <= target.
*_cal: the same pick, with z then recalibrated so it spends exactly the target eps (free: no training runs needed).
gradient/contextual: config at that eps (log-interpolated between / nearest of the 12 stored eps), z recalibrated to it."""
import sys, pickle; from methods import *; from methods import _cal
TG = np.geomspace(.1, 10, 13); WANT = dict(gradient=(33, 67, 134, 268, 537, 1075), contextual=(160, 320, 640), random=(160, 320, 640, 1280, 2720), dpareto=(160, 320, 640, 1280, 2720), dpareto_cal=(160, 320, 640, 1280, 2720), random_cal=(160, 320, 640, 1280, 2720))
def recal(H):
    m = np.round(H[:, 3]); N = np.round(np.clip(H[:, 4], 1, NMAX))
    for _ in range(40):                                     # z <= 16, as in to_config
        z = np.asarray(_cal(jnp.asarray(TG), jnp.asarray(m), jnp.asarray(N)))
        if (z <= 16).all(): break
        N = np.where(z > 16, np.maximum(1, np.floor(N*np.minimum(.97, (16/z)**2))), N)
    return np.stack([H[:, 0], H[:, 1], np.clip(z, .1, 16), m, N], 1)
for name in sys.argv[1:]:
    out = []
    for s, (w, row) in enumerate(pickle.load(open(f"results/{MODEL}_{name.removesuffix('_cal')}.pkl", "rb"))[:5]):
        r2 = []
        for c, _, _, H, (e, u, b), *_ in row:
            if MODEL != "mnist" and int(c) not in WANT[name]: continue
            if name == "gradient": K = recal(np.exp(np.stack([np.interp(np.log(TG), np.log(EGRID), np.log(H[:, j])) for j in range(5)], 1)))
            elif name == "contextual": K = recal(H[[abs(np.log(EGRID/t)).argmin() for t in TG]])
            else: K = np.array([H[np.where(e <= t*1.001, u, 9).argmin()] for t in TG])
            if name.endswith("_cal"): K = recal(K)
            assert (eps_np(K) <= TG*1.02).all() or name in ("random", "dpareto"), eps_np(K)/TG
            U = run_hard(K, 777000+s, 48 if MODEL != "mnist" else 8).mean(1); r2.append((c, U.mean(), U))
        out.append((w, r2)); print(MODEL, name, s, " ".join("%d:%.4f" % (c, v) for c, v, _ in r2), flush=True)
    pickle.dump(out, open(f"results/{MODEL}_{name}_rescored.pkl", "wb"))
