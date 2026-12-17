"""DP-SGD on MNIST with dpareto's 784-128-64-10 ReLU MLP: batched training on GPU (PyTorch/MPS or CUDA) and a manual
reverse pass for d(loss)/d(lr, L, z, m). Memory: one copy of the weights per step; each step is re-run to get its VJP."""
import gzip, os, numpy as np, torch
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "mnist")     # the 4 standard .gz files
def _rd(f, o): return np.frombuffer(gzip.open(os.path.join(_D, f)).read(), np.uint8, offset=o).copy()
def _img(f): return torch.tensor(_rd(f, 16).reshape(-1, 784), device=DEV).float()/255
def _lab(f): return torch.tensor(_rd(f, 8).astype(np.int64), device=DEV)
X, yl, Xt, ytl = _img("train-images-idx3-ubyte.gz"), _lab("train-labels-idx1-ubyte.gz"), _img("t10k-images-idx3-ubyte.gz"), _lab("t10k-labels-idx1-ubyte.gz")
Y = torch.nn.functional.one_hot(yl, 10).float(); Yt = torch.nn.functional.one_hot(ytl, 10).float()
n = 60000; SH = [(785, 128), (129, 64), (65, 10)]; P = sum(a*b for a, b in SH); EXAMPLES = [0.]      # running compute meter
def unpack(w):
    o, i = [], 0
    for a, b in SH: o.append(w[:, i:i+a*b].reshape(-1, a, b)); i += a*b
    return o
def init(B, gen):       # dpareto's Xavier init: sd sqrt(6/(in+out)), biases use in=1
    sd = torch.cat([torch.cat([torch.full(((a-1)*b,), (6/(a-1+b))**.5), torch.full((b,), (6/(1+b))**.5)]) for a, b in SH]).to(DEV)
    return torch.randn(B, P, device=DEV, generator=gen)*sd
def logits(w, x):
    for i, W in enumerate(unpack(w)):
        x = x@W[:, :-1] + W[:, -1:]
        if i < 2: x = x.relu()
    return x
def step(w, x, t, lr, L, z, m, wt, xi, gate):
    """One DP-SGD step for B independent runs; per-example gradient norms in closed form. wt sums to 1."""
    W0, W1, W2 = unpack(w); a1 = x@W0[:, :-1]+W0[:, -1:]; h1 = a1.relu(); a2 = h1@W1[:, :-1]+W1[:, -1:]; h2 = a2.relu()
    e2 = (h2@W2[:, :-1]+W2[:, -1:]).softmax(-1)-t; e1 = (e2@W2[:, :-1].mT)*(a2 > 0); e0 = (e1@W1[:, :-1].mT)*(a1 > 0)
    nr = sum((e**2).sum(-1)*((h**2).sum(-1)+1) for e, h in ((e0, x), (e1, h1), (e2, h2))).add(1e-16).sqrt()
    c = (wt/(nr/L[:, None]).clamp(min=1)).unsqueeze(-1); g = []
    for e, h in ((e0, x), (e1, h1), (e2, h2)): ec = e*c; g.append(torch.cat([h.mT@ec, ec.sum(1, keepdim=True)], 1).flatten(1))
    return w - (gate*lr)[:, None]*(torch.cat(g, 1) + (2*L*z/m)[:, None]*xi)
def _rand(seed, t, B, M):
    gen = torch.Generator(DEV).manual_seed(int(seed)*100003+t); ix = torch.randint(0, n, (B, M), device=DEV, generator=gen)
    return ix, torch.randn(B, P, device=DEV, generator=gen)
def _hp(H): return [torch.tensor(np.asarray(H[:, j], np.float32), device=DEV) for j in range(5)]
@torch.no_grad()
def train(H, seed, soft=False, keep=False, sched=None, shared=False):
    """H rows (lr, L, z, m, N). Returns final weights (and the whole trajectory if keep).
    sched=(Ls, zs), tensors (B, T): per-step clipping norms and noise multipliers, replacing columns L and z.
    shared: every row gets the same initial weights, minibatches and noise (common random numbers)."""
    lr, L, z, m, N = _hp(H); B = len(H); M = int(np.ceil(H[:, 3].max()*(1.15 if soft else 1))); T = int(H[:, 4].max()); j = torch.arange(M, device=DEV)
    wt = torch.sigmoid((m[:, None]-j-.5)/(.05*m[:, None])) if soft else (j < m[:, None]).float(); wt = wt/wt.sum(1, keepdim=True)
    R = 1 if shared else B; w = init(R, torch.Generator(DEV).manual_seed(int(seed)+7)).expand(B, -1); tr = torch.empty(T+1, B, P, device=DEV) if keep else None
    for t in range(T):
        if keep: tr[t] = w
        ix, xi = _rand(seed, t, R, M); f = ix.reshape(-1); w = step(w, X[f].view(R, M, -1).expand(B, -1, -1), Y[f].view(R, M, -1).expand(B, -1, -1), lr, *((L, z) if sched is None else (sched[0][:, t], sched[1][:, t])), m, wt, xi, (t < N).float())
        if t % 50 == 49: torch.mps.synchronize() if DEV.type == "mps" else None
    if keep: tr[T] = w
    EXAMPLES[0] += float((H[:, 3]*H[:, 4]).sum()); return (w, tr, M) if keep else w
def _chunks(H, budget):       # group similar lot sizes / lengths so little compute is wasted on padding
    o = np.lexsort((H[:, 4], H[:, 3])); out = []; cur = []
    for i in o:
        c = cur+[i]
        if cur and (len(c) > 16 or H[c, 3].max()*len(c) > 12000 or H[c, 4].max()*len(c) > budget or H[c, 4].max() > 1.6*H[c, 4].min()+50): out.append(cur); cur = [i]
        else: cur = c
    return out+[cur]
@torch.no_grad()
def run_hard(H, seed, R, **_):
    """Test error of the real algorithm: (K,5) configs x R fresh seeds -> (K,R)."""
    K = len(H); HH = np.repeat(np.asarray(H, float), R, 0); HH[:, 3:] = np.round(HH[:, 3:]); u = np.zeros(K*R)
    for q, c in enumerate(_chunks(HH, 1e9)):
        w = train(HH[c], seed*1009+q); p = logits(w, Xt[None].expand(len(c), -1, -1)).argmax(-1); e = (p != ytl).float().mean(1).cpu().numpy()
        u[c] = np.where(torch.isfinite(w).all(1).cpu().numpy(), e, .9)
    return u.reshape(K, R)
def soft_err(w, tau=.1):
    """Multiclass version of the scale-free soft 0-1 error used for Adult (same temperature)."""
    o = logits(w, Xt[None].expand(len(w), -1, -1)); s = (o*Yt).sum(-1) - (o-1e9*Yt).max(-1).values
    return torch.sigmoid(-s/(tau*(s**2).mean(1, keepdim=True).sqrt()+1e-12)).mean(1)
def loss_and_grad(H, seed):
    """Per run: soft error, and d/d(lr, L, z, m, log N). The last is the N/2 -> N secant of the run's own learning curve."""
    H = np.asarray(H, float).copy(); H[:, 4] = np.round(H[:, 4]); l = np.zeros(len(H)); G = np.zeros((len(H), 5))
    for q, c in enumerate(_chunks(H, 4200)):          # <= ~1.8 GB of stored trajectory
        h = H[c]; sd = seed*1009+q; w, tr, M = train(h, sd, soft=True, keep=True); B = len(c); lr, L, z, m, N = _hp(h)
        wv = w.detach().requires_grad_(); f = soft_err(wv); lam, = torch.autograd.grad(f.sum(), wv)
        with torch.no_grad(): fh = soft_err(tr[(N/2).long(), torch.arange(B, device=DEV)])
        acc = torch.zeros(4, B, device=DEV); j = torch.arange(M, device=DEV); tau = .05*m
        for t in range(tr.shape[0]-2, -1, -1):
            ix, xi = _rand(sd, t, B, M); fl = ix.reshape(-1); v = [a.detach().requires_grad_() for a in (tr[t], lr, L, z, m)]
            wt = torch.sigmoid((v[4][:, None]-j-.5)/tau[:, None]); wt = wt/wt.sum(1, keepdim=True)
            g = torch.autograd.grad(step(v[0], X[fl].view(B, M, -1), Y[fl].view(B, M, -1), *v[1:], wt, xi, (t < N).float()), v, lam)
            lam = g[0]; acc += torch.stack(g[1:])
        l[c] = f.detach().cpu().numpy(); G[c, :4] = acc.T.cpu().numpy(); G[c, 4] = ((f.detach()-fh)/np.log(2)).cpu().numpy(); del tr
    return l, G
def sched_loss_and_grad(lr, Ls, zs, m, seed, B, every=16):
    """B runs of one schedule (length T arrays Ls, zs). Returns soft errors (B,), d/dlr (B,), d/dLs and d/dzs (B, T).
    Keeps the weights every `every` steps and re-runs the steps in between, so memory is ~T/every copies, not T."""
    T = len(Ls); S = [torch.tensor(np.tile(a, (B, 1)), dtype=torch.float32, device=DEV) for a in (Ls, zs)]; M = int(np.ceil(m*1.15))
    lr, m = [torch.full((B,), float(a), device=DEV) for a in (lr, m)]; j = torch.arange(M, device=DEV); one = torch.ones(B, device=DEV)
    wt = torch.sigmoid((m[:, None]-j-.5)/(.05*m[:, None])); wt = wt/wt.sum(1, keepdim=True); gl = torch.zeros(B, device=DEV); G = torch.zeros(2, B, T, device=DEV)
    def go(t, w, lr, L, z):
        ix, xi = _rand(seed, t, B, M); f = ix.reshape(-1); return step(w, X[f].view(B, M, -1), Y[f].view(B, M, -1), lr, L, z, m, wt, xi, one)
    w = init(B, torch.Generator(DEV).manual_seed(int(seed)+7)); keep = {}
    with torch.no_grad():
        for t in range(T):
            if t % every == 0: keep[t] = w
            w = go(t, w, lr, S[0][:, t], S[1][:, t])
    wv = w.requires_grad_(); f = soft_err(wv); lam, = torch.autograd.grad(f.sum(), wv)
    for a in sorted(keep, reverse=True):
        seg = [keep.pop(a)]
        with torch.no_grad():
            for t in range(a, min(a+every, T)-1): seg.append(go(t, seg[-1], lr, S[0][:, t], S[1][:, t]))
        for t in range(a+len(seg)-1, a-1, -1):
            v = [q.detach().requires_grad_() for q in (seg.pop(), lr, S[0][:, t], S[1][:, t])]; g = torch.autograd.grad(go(t, *v), v, lam)
            lam = g[0]; gl += g[1]; G[0, :, t] = g[2]; G[1, :, t] = g[3]
    return f.detach().cpu().numpy(), gl.cpu().numpy(), G[0].cpu().numpy(), G[1].cpu().numpy()
@torch.no_grad()
def sched_hard(lr, Ls, zs, m, seed, R):
    """Test error of the real algorithm under a schedule, R fresh seeds."""
    u = []; T = len(Ls); k = max(1, min(16, int(12000//m)))
    for q, a in enumerate(range(0, R, k)):
        b = min(k, R-a); S = [torch.tensor(np.tile(v, (b, 1)), dtype=torch.float32, device=DEV) for v in (Ls, zs)]
        w = train(np.tile([lr, 0, 0, round(m), T], (b, 1)).astype(float), seed*1009+q, sched=S); e = (logits(w, Xt[None].expand(b, -1, -1)).argmax(-1) != ytl).float().mean(1).cpu().numpy()
        u.append(np.where(torch.isfinite(w).all(1).cpu().numpy(), e, .9))
    return np.concatenate(u)
