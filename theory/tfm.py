"""Minimal causal pre-LN softmax transformer in numpy (float64), used to check
the dilution / cumulative-influence theorems. One forward pass over a length-N
sequence returns logits at every position (causality), so a single pass per
prompt gives the whole curve t -> Delta z_t."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import numpy as np


def layernorm(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def sinusoidal(n, d):
    pos = np.arange(n)[:, None]
    i = np.arange(d // 2)[None, :]
    ang = pos / (10000 ** (2 * i / d))
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(ang)
    pe[:, 1::2] = np.cos(ang)
    return pe


class Transformer:
    def __init__(self, V=64, d=32, L=2, heads=2, seed=0, qk_scale=1.0, lam=0.0, pbias=0.0, pm=0):
        rng = np.random.default_rng(seed)
        self.V, self.d, self.L, self.H = V, d, L, heads
        self.dh = d // heads
        self.lam = lam  # scores at query i multiplied by (1 + lam * ln i)
        self.pbias, self.pm = pbias, pm  # additive bias pbias*ln i on keys j < pm (prompt)
        s = 1 / np.sqrt(d)
        self.E = rng.normal(size=(V, d))
        self.layers = []
        for _ in range(L):
            self.layers.append(dict(
                Wq=rng.normal(size=(d, d)) * s * qk_scale,
                Wk=rng.normal(size=(d, d)) * s * qk_scale,
                Wv=rng.normal(size=(d, d)) * s,
                Wo=rng.normal(size=(d, d)) * s,
                W1=rng.normal(size=(d, 4 * d)) * s,
                W2=rng.normal(size=(4 * d, d)) / np.sqrt(4 * d),
            ))
        self.U = rng.normal(size=(V, d)) * s * 2.0
        self.max_score = 0.0

    def attn(self, x, P, block=512):
        n = x.shape[0]
        q, k, v = x @ P["Wq"], x @ P["Wk"], x @ P["Wv"]
        out = np.zeros_like(x)
        for h in range(self.H):
            sl = slice(h * self.dh, (h + 1) * self.dh)
            qh, kh, vh = q[:, sl], k[:, sl], v[:, sl]
            for i0 in range(0, n, block):
                i1 = min(n, i0 + block)
                S = qh[i0:i1] @ kh[:i1].T / np.sqrt(self.dh)
                self.max_score = max(self.max_score, np.abs(S).max())
                rows = np.arange(i0, i1)
                if self.lam:
                    S = S * (1 + self.lam * np.log(rows + 1))[:, None]
                if self.pbias:
                    S[:, :self.pm] += self.pbias * np.log(rows + 1)[:, None]
                mask = np.arange(i1)[None, :] > rows[:, None]
                S[mask] = -np.inf
                S -= S.max(1, keepdims=True)
                A = np.exp(S)
                A /= A.sum(1, keepdims=True)
                out[i0:i1, sl] = A @ vh[:i1]
        return out

    def forward(self, tokens):
        n = len(tokens)
        h = self.E[tokens] + sinusoidal(n, self.d)
        for P in self.layers:
            h = h + self.attn(layernorm(h), P) @ P["Wo"]
            h = h + gelu(layernorm(h) @ P["W1"]) @ P["W2"]
        return layernorm(h) @ self.U.T


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def step_divergences(z1, z2, T=1.0):
    a, b = log_softmax(z1 / T), log_softmax(z2 / T)
    p, q = np.exp(a), np.exp(b)
    kl = (p * (a - b)).sum(-1)
    tv = 0.5 * np.abs(p - q).sum(-1)
    dz = z1 - z2
    osc = dz.max(-1) - dz.min(-1)
    return kl, tv, np.abs(dz).max(-1), osc
