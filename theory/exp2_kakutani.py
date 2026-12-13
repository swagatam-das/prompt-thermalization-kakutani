"""Exp 2: exact check of the lambda_c = 1/4 dichotomy on the one-layer
construction of Theorem (log-scaled attention). Scores: +lam ln t on position 1,
-lam ln t elsewhere; values zero except position 1 (one-hot of P_1); logits
G * attention-output. Given the prompt, tokens are independent across steps, so
the two path measures are product measures and Kakutani's theorem applies:
equivalent iff sum_t H^2_t < inf.  We compute prod_t BC_t exactly (BC =
Bhattacharyya affinity) and the Bayes-error bounds it implies."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import numpy as np, json

V, G_over_T = 8, 3.0
lams = [0.0, 0.15, 0.2, 0.25, 0.3, 0.35]
nmax = 10 ** 8
grid = np.unique(np.logspace(0.31, 8, 300).astype(np.int64))
res = {}
for lam in lams:
    logBC_cum, kl_cum = [], []
    acc_bc, acc_kl, start = 0.0, 0.0, 2
    gi = 0
    while start <= nmax:
        t = np.arange(start, min(start + 10 ** 7, nmax + 1), dtype=np.float64)
        alpha = t ** (2 * lam) / (t ** (2 * lam) + t - 1)
        g = G_over_T * alpha
        Z = np.exp(g) + V - 1
        bc = (2 * np.exp(g / 2) + V - 2) / Z
        pa = np.exp(g) / Z; po = 1 / Z           # P(a) under a, P(other) under a
        kl = pa * g - po * g                     # KL(p^a||p^b): only tokens a,b differ
        lbc = np.cumsum(np.log(bc)) + acc_bc
        lkl = np.cumsum(kl) + acc_kl
        ti = t.astype(np.int64)
        while gi < len(grid) and grid[gi] <= ti[-1]:
            if grid[gi] >= ti[0]:
                k = grid[gi] - ti[0]
                logBC_cum.append([int(grid[gi]), float(lbc[k]), float(lkl[k])])
            gi += 1
        acc_bc, acc_kl = lbc[-1], lkl[-1]
        start = int(ti[-1]) + 1
    res[lam] = logBC_cum
    n, lb, lk = logBC_cum[-1]
    print(f"lam={lam:.2f}  prod BC at n=1e8: {np.exp(lb):.4f}   cum KL: {lk:.3f}")
json.dump(res, open(RES_THEORY + "exp2.json", "w"))
