# Backpropagating through the DP mechanism

Can DPareto's Bayesian optimisation be replaced by gradient descent through the mechanism, the accountant and training?
**It works, but we found no evidence that it is radically faster.** On Adult it ties with BO; on MNIST, BO with the same
calibration trick and no gradients does at least as well. Gradients win only when there are many settings to tune (33 values of a noise and
clipping schedule), but 3-point schedules are as good, and BO handles those. The useful part is the calibration (point 3 below): solving for the
noise at each target eps improves the baseline's fronts at no training cost. Exploratory code (JAX; PyTorch for the MNIST MLP).

![comparison](results/comparison.png)

Mean test error along the front (13 values of eps in [0.1, 10]); median (min-max) over seeds, scored on fresh training noise
(48 runs per point on Adult, 8 on MNIST). "Recalibrated" means z is re-solved so each pick spends exactly the target eps.

| Adult | cost (plain training runs) | LogReg+SGD | SVM+SGD |
|---|---|---|---|
| Backprop, 5 seeds | ~540 | 0.1707 (0.1703-0.1708) | 0.1720 (0.1712-0.1724) |
| DPareto-style BO, recalibrated, 3 seeds | 640 | 0.1708 (0.1696-0.1713) | 0.1726 (0.1714-0.1733) |
| DPareto-style BO, as is, 3 seeds | 640 | 0.1733 (0.1716-0.1733) | 0.1743 (0.1723-0.1751) |
| Calibrated BO, no gradients, 3 seeds | 640 | 0.1720 (0.1716-0.1940) | 0.1738 (0.1720-0.1940) |
| Random search, recalibrated, 5 seeds | 640 | 0.1724 (0.1718-0.1757) | 0.1733 (0.1717-0.1737) |

| MNIST, 784-128-64-10 MLP, 3 seeds | cost (training examples) | at similar cost | end of run |
|---|---|---|---|
| Calibrated BO, no gradients | 78M / 382M | 0.1505 (0.1485-0.1612) | 0.1484 (0.1480-0.1501) |
| Backprop | 93M / 445M | 0.1549 (0.1499-0.1787) | 0.1497 (0.1492-0.1510) |
| DPareto-style BO, recalibrated | 96M | 0.1564 (0.1560-0.1666) | same point |
| DPareto-style BO, as is | 96M | 0.1669 (0.1653-0.1816) | same point |
| Random search, recalibrated | 76M / 639M | 0.2238 (0.2007-0.2495) | 0.1974 (0.1911-0.1989) |

An earlier version of this file claimed 2.4x (LogReg) and 5x (SVM) fewer runs than BO. That came from scoring: backprop was
recalibrated to each target eps and BO was not.

A run+gradient costs 2.1-2.8 plain runs on Adult (charged at 2.1, as measured for linear models) and about 3.1 on MNIST.

Wall clock, **one seed each** (Apple M4), so indicative only. The last column is the time to reach similar quality.

| seconds: training + other | Backprop | DPareto-style BO | Calibrated BO | to similar quality (same order) |
|---|---|---|---|---|
| LogReg | 76 + 2 | 237 + 335 | 70 + 52 | 39 / 85 / 113 |
| MNIST | 1300 + 3 | 157 + 163 | 385 + 55 | 234 (0.1549) / 148 (0.1567) / 106 (0.1505) |

The same MNIST backprop run took 612 s on another occasion; the reason was not established.

## Per-step noise and clipping schedules

L and z may change at every step. RDP adds over steps, so one shift of log z is solved to make the whole schedule spend exactly eps.
Schedules are K knots joined by straight lines. m and steps stay fixed at the tuned constant config.

**Do schedules help?** Change in test error against a constant config re-tuned with the same gradient budget. 256 paired scoring runs; s.e.
0.0001-0.0005. 2 seeds on MNIST, 3 on LogReg.

| | eps | constant | noise, 16 knots | clipping, 16 knots | both, 16 knots |
|---|---|---|---|---|---|
| MNIST | 0.1 | 0.3600 | -0.0081 | -0.0073 | -0.0083 |
| MNIST | 0.3 | 0.1850 | -0.0033 | -0.0032 | -0.0040 |
| MNIST | 1 | 0.1151 | -0.0014 | -0.0016 | -0.0021 |
| LogReg | 0.1 | 0.1921 | -0.0006 | -0.0004 | -0.0015 |
| LogReg | 0.3 | 0.1738 | -0.0001 | 0.0000 | -0.0001 |
| LogReg | 1 | 0.1654 | -0.0007 | -0.0001 | -0.0006 |
| LogReg | 3 | 0.1621 | -0.0005 | +0.0002 | -0.0001 |

About 2% of the error on MNIST, under 1% on LogReg. Noise falls towards the end of training; at eps >= 0.3 on MNIST clipping starts loose and
tightens early. A free value at every step was worse than a constant on LogReg (+0.0004 to +0.0067) and was not run on MNIST. Learned MNIST
schedules reduced to 3 knots keep 96% of the gain at eps=0.1 and 95% at eps=1.

**Does backprop find them faster than BO?** MNIST, 3 seeds, same start, same calibration, same wall-clock time. Mean change from the *start*
config (min to max over seeds), 128 paired scoring runs. At eps=1 about 0.001 of every gain comes from re-tuning the constants, not the schedule.

| eps | knots | time | Backprop | BO | BO, shared noise |
|---|---|---|---|---|---|
| 0.1 | 3 | 145 s | -0.0083 (-0.0087 to -0.0078) | -0.0069 (-0.0080 to -0.0050) | -0.0065 (-0.0072 to -0.0059) |
| 0.1 | 3 | 290 s | not run | -0.0077 (-0.0088 to -0.0061) | -0.0063 (-0.0073 to -0.0057) |
| 0.1 | 16 | 145 s | -0.0082 (-0.0083 to -0.0082) | +0.0018 (+0.0011 to +0.0032) | +0.0035 (-0.0067 to +0.0104) |
| 0.1 | 16 | 290 s | not run | -0.0048 (-0.0055 to -0.0037) | +0.0023 (+0.0009 to +0.0041) |
| 1 | 3 | 280 s | -0.0028 (-0.0028 to -0.0027) | -0.0030 (-0.0036 to -0.0027) | -0.0030 (-0.0035 to -0.0024) |
| 1 | 3 | 565 s | not run | -0.0032 (-0.0037 to -0.0028) | -0.0029 (-0.0037 to -0.0012) |
| 1 | 16 | 280 s | -0.0027 (-0.0028 to -0.0027) | -0.0004 (-0.0010 to +0.0005) | -0.0004 (-0.0017 to +0.0005) |
| 1 | 16 | 565 s | not run | -0.0013 (-0.0021 to -0.0005) | -0.0008 (-0.0022 to -0.0000) |

- 16 knots (33 values): backprop clearly wins; BO does not catch up in twice the time.
- 3 knots (7 values): roughly a tie. Backprop is slightly ahead at eps=0.1, BO slightly ahead at eps=1. Backprop varies less between seeds.
- 16 knots are no better than 3, so the case where gradients win is not one that is needed here.
- A schedule gradient costs about 4.6 plain runs, not 3.1, because steps are recomputed to save memory.
- BO's search box was set with the learned schedules in view, which favours BO. "Shared noise" tests each batch on one noise draw and models the
  difference from the start config; it cut the spread from 0.019 to 0.006 in one check but did not reliably help.

## How it works

1. **Mechanism.** `g + (2Lz/m) xi` is differentiable in L, z, m by reparameterisation; clipping is differentiable a.e.
2. **Accountant.** eps(z, m/n, steps) is differentiable. The subsampled-RDP bound (Wang et al., Thm 27) is reimplemented smoothly.
3. **Calibration.** In DP-SGD eps depends only on (z, m, steps), never on lr or L. Solve for z given a target eps and differentiate
   the root by the implicit function theorem: two objectives become one objective per eps.
4. **One optimisation, whole front.** Learn a quadratic map log(eps) -> (lr, L, m, steps); each step trains 8 runs at different eps.

## What naive backprop gets wrong

| Problem | Symptom | Fix |
|---|---|---|
| Pathwise d/d(steps) sees only the last step | signal-to-noise below 0.3 | secant of the run's own learning curve, N/2 to N: 17-34x lower s.d., small bias |
| Hard clip on "at least 1 epoch" | zero gradient; 3 of 5 seeds stalled | parametrise steps inside the feasible interval |
| Clipping z at its limit | optimiser silently overspends eps | keep z exact; penalise or shorten training |
| Surrogate loss too smooth | loss falls, true error rises | scale-free soft 0-1 error, temperature 0.1 |
| Default subsampling bound (Thm 9) | eps has a floor however large z is | Thm 27 |
| Hinge-loss gradient | indicator has zero derivative a.e. | smoothed indicator in the differentiated pass |

## Gaussian output perturbation (paper Sec. 2.2)

Here expected 0-1 accuracy is closed form, `Phi(-y x'w / (sigma |x|))`, so no surrogate and no 50-run averaging. Gradients
match finite differences to 1e-6 and 20 iterations reach the grid optimum to 7e-5. But after calibration this is a 1-D problem,
and a 60-point grid on the regularisation strength is faster still (about 1 s).

## Validation

- eps matches all 64 values saved in `examples/` to 0.12%; 24 saved MXNet accuracies reproduced within seed noise (max 2.6 s.d.).
- autodp's current *default* bound is looser than the one behind those saved values (up to ~2x at high noise);
  pass `improved_bound_flag=True` to reproduce them.

## Limits

- Few seeds (3-5), so small differences are not resolved. Two datasets, up to a 2-hidden-layer MLP. DP-Adam not run.
- The fixes above were developed on LogReg; SVM and MNIST were not retuned, apart from a shorter MNIST schedule fixed in advance.
- MNIST is cut down from the paper: steps <= 1500 and lot size <= 1536 (paper: 400 epochs, 4000), 3 replicates per BO point, not 10.
- DPareto-style BO spends much of its MNIST budget on short, very private runs, which is why its total is only 96M examples. That may be
  a weakness of this reimplementation rather than of the method.
- MLP gradients have the right sign but are 5-8% too small for lr and L, and for z in one of the two settings checked. ReLU switching,
  which autodiff cannot see, is the likely cause; this was not tested separately.
- Adult cost is counted in runs, not examples, so differences in run length between methods are ignored there.
- On Adult, BO uses the paper's 10 replicates per point, which is most of its cost. BO here is a BoTorch reimplementation (qLogEHVI, privacy objective
  floored at eps=.05; without the floor it chased eps -> 0 and lost to random search), not the original HVPoI code.
- On Adult, lr <= 0.1 and steps <= 4000 for all methods (the step cap costs 0.2% hypervolume). Minibatches are simulated with replacement.
- Reverse mode stores one copy of the weights per step. That fits in 16 GB for this MLP at 1500 steps; larger models need nested checkpointing.
- Threat model is unchanged from the paper: the front and the gradients depend on private data and are not themselves private.
- SVT is not covered: Laplace noise reparameterises, but its threshold outputs are discrete.

## Run

```
python validate_port.py; python check_gradients.py; python output_perturbation.py
MODEL=logreg python run_compare.py gradient 5 10      # method, seeds, first seed; also: dpareto, contextual, random
MODEL=logreg python rescore.py gradient contextual dpareto_cal random_cal      # *_cal: noise recalibrated to each target eps
MODEL=mnist python schedule_gain.py results/mnist_schedule_gain.pkl 32 256 2 .1 .3 1      # ~3.3 h; check_schedule.py tests the accounting
MODEL=logreg python schedule_gain.py results/logreg_schedule_gain.pkl 48 256 3 .1 .3 1 3
MODEL=mnist python schedule_bo.py results/mnist_schedule_bo.pkl 16 128 3 3,16 .1 1      # ~5 h
python plot.py      # needs all methods for logreg, svm and mnist
```

For `MODEL=mnist`, put the four standard MNIST `.gz` files in `data/mnist/` at the repo root (git-ignored).
