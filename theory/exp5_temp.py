import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import numpy as np, sys, json
from tfm import Transformer, step_divergences
N, m, V = 4096, 16, 64
res = {}
for seed in range(3):
    rng = np.random.default_rng(200 + seed)
    model = Transformer(V=V, d=32, L=2, heads=2, seed=seed)
    cont = rng.integers(0, V, N - m); P1, P2 = rng.integers(0, V, m), rng.integers(0, V, m)
    z1 = model.forward(np.concatenate([P1, cont]))[m-1:]; z2 = model.forward(np.concatenate([P2, cont]))[m-1:]
    for T in [0.5, 1, 2, 4, 8]:
        kl = step_divergences(z1, z2, T)[0]
        res.setdefault(T, []).append(kl.sum())
for T, v in res.items():
    print(f"T={T}: cum KL={np.mean(v):.4f}  T^2*cumKL={T*T*np.mean(v):.4f}")
json.dump({str(k): v for k, v in res.items()}, open(RES_THEORY + "exp5.json", "w"))
