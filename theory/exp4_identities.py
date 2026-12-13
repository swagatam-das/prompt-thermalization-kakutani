"""Exp 4: single-step thermodynamic identities and the non-stationary AEP.
(i)  dH/dT = Var(z)/T^3, C = Var/T^2 <= B^2/T^2;
(ii) entropy band ln(1+(V-1)e^{-2B/T}) <= H <= ln V, ln V - H <= B^2/(2T^2);
(iii) Gibbs KL bound KL <= osc(dz)^2/(8T^2), TV <= osc(dz)/(2T);
(iv) AEP: P(|S_n - sum_t H_t| >= n eps) <= 2 exp(-n eps^2 T^2 / (2 B^2)) on a
     window-2 decoder with random bounded logits (Monte Carlo)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import numpy as np, json

rng = np.random.default_rng(1)
def H(z, T):
    a = z / T; a = a - a.max(); p = np.exp(a); p /= p.sum(); return -(p * np.log(p)).sum(), p

ok = dict(dHdT=0.0, C=True, band=True, ceil=True, kl=True, tv=True)
for _ in range(2000):
    V = rng.integers(2, 200); B = rng.uniform(0.1, 5); T = rng.uniform(0.05, 5)
    z = rng.uniform(-B, B, V); h = 1e-5
    dH = (H(z, T + h)[0] - H(z, T - h)[0]) / (2 * h)
    Hv, p = H(z, T); var = p @ z ** 2 - (p @ z) ** 2
    ok["dHdT"] = max(ok["dHdT"], abs(dH - var / T ** 3) / (1e-12 + var / T ** 3))
    ok["C"] &= var / T ** 2 <= B ** 2 / T ** 2 + 1e-12
    ok["band"] &= np.log1p((V - 1) * np.exp(-2 * B / T)) <= Hv + 1e-12 and Hv <= np.log(V) + 1e-12
    ok["ceil"] &= np.log(V) - Hv <= B ** 2 / (2 * T ** 2) + 1e-12
    z2 = rng.uniform(-B, B, V); _, q = H(z2, T); dz = z - z2; osc = dz.max() - dz.min()
    ok["kl"] &= (p * np.log(p / q)).sum() <= osc ** 2 / (8 * T ** 2) + 1e-12
    ok["tv"] &= 0.5 * np.abs(p - q).sum() <= osc / (2 * T) + 1e-12
print("identity checks:", ok)

# AEP Monte Carlo
V, W, B, T, nsamp = 16, 2, 2.0, 1.0, 20000
table = rng.uniform(-B, B, (V,) * W + (V,))
aep = {}
for n in [25, 100, 400]:
    devs = np.zeros(nsamp)
    s = rng.integers(0, V, (nsamp, W))
    S = np.zeros(nsamp); Hs = np.zeros(nsamp)
    for t in range(n):
        z = table[s[:, 0], s[:, 1]] / T
        z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        Hs += -(p * np.log(p)).sum(1)
        u = rng.random(nsamp)[:, None]; x = (p.cumsum(1) < u).sum(1); x = np.minimum(x, V - 1)
        S += -np.log(p[np.arange(nsamp), x])
        s = np.stack([s[:, 1], x], 1)
    dev = np.abs(S - Hs) / n
    eps_grid = np.linspace(0.02, 0.6, 30)
    emp = [(dev >= e).mean() for e in eps_grid]
    bnd = [min(1, 2 * np.exp(-n * e ** 2 * T ** 2 / (2 * B ** 2))) for e in eps_grid]
    print(n, "bound holds:", all(a <= b + 3 / np.sqrt(nsamp) for a, b in zip(emp, bnd)),
          "emp/bound at eps=0.3:", round(emp[14], 4), round(bnd[14], 4))
    aep[n] = dict(eps=eps_grid.tolist(), emp=emp, bound=bnd)
json.dump(dict(ok={k: (bool(v) if not isinstance(v, float) else v) for k, v in ok.items()}, aep=aep),
          open(RES_THEORY + "exp4.json", "w"))
