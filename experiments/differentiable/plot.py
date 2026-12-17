"""results/comparison.png from results/*_rescored.pkl. Every method's noise is recalibrated to each eps target (see rescore.py). Static PNG, light surface."""
import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, MUT, GRID, BG = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT, "text.color": INK,
                     "figure.facecolor": BG, "axes.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False})
M = [("gradient", "Backprop", "#257de0", "o"), ("dpareto_cal", "DPareto-style BO", "#f47230", "s"),
     ("contextual", "Calibrated BO, no gradients", "#00b894", "^"), ("random_cal", "Random search", "#f2a600", "D")]
P = [("logreg", "Adult, logistic regression", (.168, .2), [50, 100, 250, 500, 1000, 2500]), ("svm", "Adult, SVM", (.168, .2), [50, 100, 250, 500, 1000, 2500]),
     ("mnist", "MNIST, 128-64 MLP", (.14, .26), [5, 10, 25, 50, 100, 250, 500])]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.9))
for a, (k, t, yl, xt) in zip(ax, P):
    for f, lab, c, mk in M:
        R = [r for _, r in pickle.load(open(f"results/{k}_{f}_rescored.pkl", "rb"))]; Y = np.array([[q[1] for q in r] for r in R]); x = [q[0] for q in R[0]]
        if k == "mnist":        # run lengths differ a lot between methods here: cost is training examples processed
            x = np.median([[q[5]/1e6 for q in r] for _, r in pickle.load(open(f"results/{k}_{f.removesuffix('_cal')}.pkl", "rb"))], 0)
        a.fill_between(x, Y.min(0), Y.max(0), color=c, alpha=.13, lw=0)
        a.plot(x, np.median(Y, 0), color=c, lw=2, marker=mk, ms=7, mec=BG, mew=1, label=lab)
    a.set_xscale("log"); a.set_xticks(xt, [f"{v:,}" for v in xt]); a.minorticks_off(); a.set_title(t, loc="left", fontsize=11)
    a.set_xlabel("cost: training examples processed, millions" if k == "mnist" else "cost: plain DP-SGD training runs")
    a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.set_ylim(*yl)
ax[0].set_ylabel("mean test error along the front, ε in [0.1, 10]")
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(.04, 1.))
fig.text(.99, .01, "line: median, band: min to max over seeds (3 each; 5 for backprop and random search on Adult); log cost axes; MNIST has its own error scale; noise recalibrated to each target ε for every method", ha="right", color=MUT, fontsize=8)
fig.tight_layout(rect=(0, .03, 1, .94)); fig.savefig("results/comparison.png", dpi=150)
