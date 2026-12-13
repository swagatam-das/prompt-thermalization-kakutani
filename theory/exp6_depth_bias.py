"""Random pre-LN Transformers.
(a) depth scaling: L = 1,2,3,4,6,8 (4 seeds), local offset exponent vs the
    prediction of (1+ln t)^{L-1}/t, with fit-window sensitivity;
(b) additive prompt bias lambda' ln i on prompt keys (class lambda = lambda'/2):
    late KL exponent vs lambda' for L = 1,2,4; single-layer prediction
    slope(lambda') = slope(0) + 2 lambda', summability lost at lambda' = 1/2."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, json, numpy as np
from tfm import Transformer, step_divergences

N, m, V = 8192, 16, 64

def run(L, seed, pbias=0.0):
    rng = np.random.default_rng(100 + seed)
    cont = rng.integers(0, V, N - m)
    P1, P2 = rng.integers(0, V, m), rng.integers(0, V, m)
    model = Transformer(V=V, d=32, L=L, heads=2, seed=seed, pbias=pbias, pm=m)
    z1 = model.forward(np.concatenate([P1, cont])); z2 = model.forward(np.concatenate([P2, cont]))
    kl, tv, dz, osc = step_divergences(z1[m - 1:], z2[m - 1:])
    return kl, tv, dz

def slope(t, y, lo, hi):
    s = (t >= lo) & (t < hi)
    return float(np.polyfit(np.log(t[s]), np.log(y[s]), 1)[0])

t = np.arange(m, N + 1)
out = {"depth": {}, "bias": {}}
for L in [1, 2, 3, 4, 6, 8]:
    dzs, kls = [], []
    for seed in range(4):
        kl, tv, dz = run(L, seed); dzs.append(dz); kls.append(kl)
    dz = np.mean(dzs, 0); kl = np.mean(kls, 0)
    rec = {}
    for lo, hi in [(512, 8192), (1024, 8192), (2048, 8192)]:
        pred = -1 + (L - 1) * np.log((1 + np.log(hi)) / (1 + np.log(lo))) / np.log(hi / lo)
        per_seed = [slope(t, d, lo, hi) for d in dzs]
        rec[f"{lo}_{hi}"] = dict(obs=slope(t, dz, lo, hi), pred=float(pred), seed_min=min(per_seed), seed_max=max(per_seed),
                                 kl=slope(t, kl, lo, hi))
    out["depth"][L] = rec
    r = rec["1024_8192"]
    print(f"L={L}: offset slope {r['obs']:.3f} (seeds {r['seed_min']:.2f}..{r['seed_max']:.2f}) pred {r['pred']:.3f}  KL slope {r['kl']:.3f}", flush=True)
for L in [1, 2, 4]:
    for pb in [0.0, 0.25, 0.5, 0.75, 1.0]:
        kls = [run(L, seed, pb)[0] for seed in range(4)]
        kl = np.mean(kls, 0)
        sl = slope(t, kl, 1024, 8192); per = [slope(t, k, 1024, 8192) for k in kls]
        cum = np.cumsum(kl)
        out["bias"][f"{L}_{pb}"] = dict(slope=sl, seed_min=min(per), seed_max=max(per),
                                        cum_2k=float(cum[2048 - m]), cum_8k=float(cum[-1]), kl_mean=kl[::16].tolist())
        print(f"L={L} lambda'={pb}: KL slope {sl:.3f} (seeds {min(per):.2f}..{max(per):.2f})  cumKL 2k {cum[2048 - m]:.3f} 8k {cum[-1]:.3f}", flush=True)
json.dump(out, open(RES_THEORY + "exp6.json", "w"))
