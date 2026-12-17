"""How much can a per-step schedule gain at a fixed eps? Every variant starts from the same tuned constant config (backprop seed 0) with the
same m and N, gets the same gradient budget, and is scored on the same fresh seeds. MODEL=... python schedule_gain.py <out> <iters> <R> <seeds> eps..."""
import sys, pickle, time; from schedule import *
out, iters, R, S = sys.argv[1], *map(int, sys.argv[2:5]); ES = [float(e) for e in sys.argv[5:]]; res = []
EG = np.geomspace(.05, 10, 12); H0 = pickle.load(open(f"results/{MODEL}_gradient.pkl", "rb"))[0][1][-1][3]
for e in ES:
    lr, L, _, m, N = np.exp([np.interp(np.log(e), np.log(EG), np.log(H0[:, j])) for j in range(5)]); print("eps", e, "base lr %.3f L %.2f m %d N %d" % (lr, L, m, N), flush=True)
    for name, K, parts in [("constant", 1, "Lz"), ("noise, 16 knots", 16, "z"), ("clip, 16 knots", 16, "L"), ("both, 16 knots", 16, "Lz"), ("both, every step", round(N), "Lz")][:5 if MODEL != "mnist" else 4]:
        p = Problem(e, m, N, K, parts); base = p.hard(p.init(lr, L), 777, R) if name == "constant" else None; u = []; ths = []; t = time.time()
        for s in range(S): th = adam(p, p.init(lr, L), iters, s); ths.append(th); u.append(p.hard(th, 777, R))
        u = np.array(u); res.append((e, name, m, N, base, u, ths)); pickle.dump(res, open(out, "wb"))
        if base is not None: print("   start            %.4f +- %.4f" % (base.mean(), base.std()/R**.5)); ref = u
        d = (u-ref).mean(0); print("   %-16s %.4f  per seed %s  vs constant %+.4f +- %.4f  (%.0fs)" % (name, u.mean(), np.round(u.mean(1), 4), d.mean(), d.std()/R**.5, time.time()-t), flush=True)
