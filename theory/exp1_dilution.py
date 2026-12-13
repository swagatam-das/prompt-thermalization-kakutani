"""Exp 1: per-step prompt offset, KL and TV under two prompts with a shared
continuation, for random pre-LN transformers with bounded scores.
Checks: (a) ||dz||_inf ~ t^-1 polylog, (b) KL_t <= osc^2/(8T^2) (Lemma),
(c) KL_t ~ t^-2 so cumulative KL converges while cumulative TV diverges."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import numpy as np, json, sys
from tfm import Transformer, step_divergences

N, m, V = 16384, 16, 64
out = {}
for L in [1, 2, 4]:
    runs = []
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        model = Transformer(V=V, d=32, L=L, heads=2, seed=seed)
        cont = rng.integers(0, V, N - m)
        P1, P2 = rng.integers(0, V, m), rng.integers(0, V, m)
        z1 = model.forward(np.concatenate([P1, cont]))
        z2 = model.forward(np.concatenate([P2, cont]))
        kl, tv, dzinf, osc = step_divergences(z1[m - 1:], z2[m - 1:])  # context length t = m..N
        lemma_ok = bool(np.all(kl <= osc ** 2 / 8 + 1e-15))
        runs.append(dict(kl=kl.tolist(), tv=tv.tolist(), dz=dzinf.tolist(),
                         lemma_ok=lemma_ok, beta=float(model.max_score)))
        print(L, seed, "lemma_ok", lemma_ok, "beta", round(model.max_score, 2), flush=True)
    out[L] = runs
json.dump(out, open(RES_THEORY + "exp1.json", "w"))
