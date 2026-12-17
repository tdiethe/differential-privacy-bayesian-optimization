"""Brute-force reference front: successive halving over random calibrated configs at 7 eps values (~25k runs)."""
import pickle; from methods import *
E = np.geomspace(.1, 10, 7); rng = np.random.default_rng(99); out = []; t = time.time()
for i, e in enumerate(E):
    H = to_config(rng.random((1200, 4)), np.full(1200, e)); u = run_hard(H, 50+i, 1)[:, 0]
    for K, R in [(150, 6), (25, 32)]:
        H = H[u.argsort()[:K]]; u = run_hard(H, 70+i+K, R).mean(1)
    b = u.argmin(); f = run_hard(H[b:b+1], 90+i, 128); out.append((e, f.mean(), H[b])); print("eps %.2f  best err %.4f +- %.4f" % (e, f.mean(), f.std()/128**.5), np.round(H[b], 3), flush=True)
pickle.dump(out, open("results/reference.pkl", "wb")); print("ref mean err", np.mean([o[1] for o in out]), "wall", time.time()-t)
