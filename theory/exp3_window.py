"""Exp 3: exact finite-window decoders.
(a) random bounded logit table: stationary entropy rate h(T) is smooth; the
    correlation length xi(T) = -1/ln|lambda_2| obeys xi <= W/(-ln(1-e^{-2BW/T})),
    and prompt information I(S_0;S_t) decays below (1-eps)^{floor(t/W)} W ln V.
(b) Kac-type majority chain (V=2): logits +-J*m_W, m_W = window magnetisation.
    For each finite W the order parameter E[m_W^2] is analytic in T, but the
    crossover sharpens with W towards the mean-field point T = J."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import numpy as np, itertools, json
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, spsolve


def build_chain(V, W, logits_fn, T):
    states = list(itertools.product(range(V), repeat=W))
    idx = {s: i for i, s in enumerate(states)}
    rows, cols, vals, H = [], [], [], np.zeros(len(states))
    for s in states:
        z = logits_fn(s) / T
        p = np.exp(z - z.max()); p /= p.sum()
        H[idx[s]] = -(p * np.log(p)).sum()
        for x in range(V):
            rows.append(idx[s]); cols.append(idx[s[1:] + (x,)]); vals.append(p[x])
    K = sp.csr_matrix((vals, (rows, cols)), shape=(len(states),) * 2)
    return states, K, H


def stationary(K):
    n = K.shape[0]
    A = (sp.eye(n) - K.T).tolil()
    A[0, :] = 1.0
    b = np.zeros(n); b[0] = 1
    return spsolve(A.tocsc(), b)


out = {}
# ---------- (a) random table ----------
V, W, B = 3, 4, 2.0
rng = np.random.default_rng(7)
table = {s: rng.uniform(-B, B, V) for s in itertools.product(range(V), repeat=W)}
Ts = np.round(np.concatenate([np.linspace(0.25, 1, 16), np.linspace(1.1, 6, 50)]), 4)
hT, xiT, xibound = [], [], []
for T in Ts:
    st, K, H = build_chain(V, W, lambda s: table[s], T)
    pi = stationary(K)
    hT.append(float(pi @ H))
    ev = np.sort(np.abs(np.linalg.eigvals(K.toarray())))[::-1]
    xiT.append(float(-1 / np.log(ev[1])))
    eps = np.exp(-2 * B * W / T)
    xibound.append(float(W / -np.log1p(-eps)))
# smoothness: discrete second differences of h on the uniform part of the grid
hu = np.array(hT[16:]); d2 = np.diff(hu, 2)
print("max |second diff| of h on uniform grid:", np.abs(d2).max())
print("xi <= bound everywhere:", all(x <= b for x, b in zip(xiT, xibound)))
# prompt-information decay at T=1: P = S_0 uniform over states
T = 1.0
st, K, H = build_chain(V, W, lambda s: table[s], T)
Kd = K.toarray(); n = Kd.shape[0]
Kt = np.eye(n); Iinfo = []
for t in range(0, 61):
    if t > 0: Kt = Kt @ Kd
    marg = Kt.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        I = np.nansum(Kt * np.log(Kt / marg[None, :])) / n
    Iinfo.append(float(I))
eps = np.exp(-2 * B * W / T)
print("I(S0;S_t) t=0,4,8,20,40:", [round(Iinfo[t], 4) for t in (0, 4, 8, 20, 40)])
print("monotone non-increasing:", all(Iinfo[i + 1] <= Iinfo[i] + 1e-12 for i in range(60)))
out["a"] = dict(T=Ts.tolist(), h=hT, xi=xiT, xibound=xibound, I=Iinfo, eps=eps, W=W, B=B, V=V)

# ---------- (b) Kac-type majority chain ----------
J = 1.0
Tb = np.round(np.linspace(0.4, 2.0, 33), 4)
kac = {}
for Wk in [4, 6, 8, 10, 12, 14]:
    m2, xi = [], []
    for T in Tb:
        f = lambda s: np.array([-J, J]) * (2 * np.mean(s) - 1)
        st, K, H = build_chain(2, Wk, f, T)
        pi = stationary(K)
        mW = np.array([2 * np.mean(s) - 1 for s in st])
        m2.append(float(pi @ mW ** 2))
        vals = eigs(K.T.astype(float), k=3, which="LM", return_eigenvectors=False, tol=1e-12, maxiter=20000)
        lam2 = np.sort(np.abs(vals))[::-1][1]
        xi.append(float(-1 / np.log(min(lam2, 1 - 1e-15))))
    kac[Wk] = dict(m2=m2, xi=xi)
    print("W", Wk, "E[m^2] at T=0.6,1.0,1.4:", [round(m2[i], 3) for i in (4, 12, 20)],
          "xi at T=0.6,1.0,1.4:", [round(xi[i], 1) for i in (4, 12, 20)], flush=True)
out["b"] = dict(T=Tb.tolist(), runs=kac)
json.dump(out, open(RES_THEORY + "exp3.json", "w"))
