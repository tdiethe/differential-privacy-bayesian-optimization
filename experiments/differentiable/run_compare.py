"""MODEL=logreg|svm|mnist python run_compare.py <method> <nseeds> [first seed]"""
import sys, pickle; from methods import *
M = dict(random=lambda s: random_search(s, sample_paper), dpareto=dpareto_bo, contextual=contextual_bo, gradient=gradient)
name, S = sys.argv[1], int(sys.argv[2]); res = []
s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
for s in range(s0, s0+S):
    spent.clear(); t = time.time(); tr = M[name](s); w = time.time()-t; row = []
    for c, H in tr:
        fe, hv, d = front_error(H, 9000+s, 16 if MODEL != "mnist" else 4); row.append((c, fe, hv, H, d, spent.get(c)))
    res.append((w, row)); print(name, s, "wall %.0fs" % w, " ".join("%d(%.0fM):%.4f/%.3f" % (q[0], (q[5] or 0)/1e6, q[1], q[2]) for q in row), flush=True)
    pickle.dump(res, open(f"results/{MODEL}_{name}.pkl", "wb"))
