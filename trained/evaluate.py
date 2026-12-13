"""Tests of the theory on the trained decoders.
E1 (P1, P3): on-policy path KL between two prompts; per-step KL/TV/logit offset.
E2 (P2): temperature law T^2 * cumulative KL.
E3 (P4): sliding-window generation: crossover vs window size.
Usage: python3 evaluate.py <experiment> [variant]"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, json, pickle, functools, time, numpy as np, jax, jax.numpy as jnp
from model import forward, decode_step, init_cache, rope_tables
from tokenizers import Tokenizer

H, CTX = 4, 1024
cos, sin = rope_tables(40000, 64)
val = np.fromfile(DATA + "val.bin", dtype=np.uint16).astype(np.int32)
tok = Tokenizer.from_file(DATA + "bpe4096.json")
EOT = tok.token_to_id("<|endoftext|>")

def load(variant):
    return jax.tree_util.tree_map(jnp.asarray, pickle.load(open(f"{CKPT}{variant}.pkl", "rb")))

@functools.partial(jax.jit, static_argnums=(2,))
def logits_full(p, x, variant):
    return forward(p, x, cos, sin, H, variant)

@functools.partial(jax.jit, static_argnums=(3, 4, 5))
def generate(p, prompt, key, n_new, variant, window, T):
    """prompt (B,m). Feeds prompt through a ring cache of size min(window, m+n_new),
    then samples n_new tokens at temperature T. Returns tokens (B,n_new) and the
    per-step entropy of the sampling distribution."""
    B, m = prompt.shape
    size = min(window, m + n_new)
    cache = init_cache(p, B, size, H)
    def feed(c, i):
        lg, c = decode_step(p, c, prompt[:, i], i, cos, sin, H, variant, window)
        return c, lg
    cache, lgs = jax.lax.scan(feed, cache, jnp.arange(m))
    last = lgs[-1]
    def step(carry, i):
        c, lg, k = carry
        k, sk = jax.random.split(k)
        z = lg / T
        x = jax.random.categorical(sk, z, -1)
        lp = jax.nn.log_softmax(z, -1)
        ent = -(jnp.exp(lp) * lp).sum(-1)
        lg2, c = decode_step(p, c, x, m + i, cos, sin, H, variant, window)
        return (c, lg2, k), (x, ent)
    _, (xs, ents) = jax.lax.scan(step, (cache, last, key), jnp.arange(n_new))
    return xs.T, ents.T

def divergences(zP, zQ, T):
    a = jax.nn.log_softmax(zP / T, -1); b = jax.nn.log_softmax(zQ / T, -1)
    pa = jnp.exp(a)
    kl = (pa * (a - b)).sum(-1)
    tv = 0.5 * jnp.abs(pa - jnp.exp(b)).sum(-1)
    dz = zP - zQ
    osc = dz.max(-1) - dz.min(-1)
    return kl, tv, osc

def doc_starts():
    return np.where(val == EOT)[0] + 1

def prompt_pairs(K, m, seed=0):
    rng = np.random.default_rng(seed)
    st = [s for s in doc_starts() if s + m < len(val)]
    idx = rng.choice(len(st), 2 * K, replace=False)
    P = np.stack([val[st[i]:st[i] + m] for i in idx[:K]])
    Q = np.stack([val[st[i]:st[i] + m] for i in idx[K:]])
    return P, Q

def e1(variant, T=1.0, K=8, S=4, m=64, seed=0):
    p = load(variant)
    P, Q = prompt_pairs(K, m, seed)
    P = np.repeat(P, S, 0); Q = np.repeat(Q, S, 0)
    n_new = CTX - m
    xs, _ = generate(p, jnp.asarray(P), jax.random.PRNGKey(seed + 7), n_new, variant, 10 ** 9, T)
    xs = np.asarray(xs)
    KL, TV, OSC = [], [], []
    for b in range(0, len(P), 8):
        zP = logits_full(p, jnp.asarray(np.concatenate([P[b:b + 8], xs[b:b + 8]], 1))[:, :-1], variant)
        zQ = logits_full(p, jnp.asarray(np.concatenate([Q[b:b + 8], xs[b:b + 8]], 1))[:, :-1], variant)
        kl, tv, osc = divergences(zP[:, m - 1:], zQ[:, m - 1:], T)
        KL.append(np.asarray(kl)); TV.append(np.asarray(tv)); OSC.append(np.asarray(osc))
    return np.concatenate(KL), np.concatenate(TV), np.concatenate(OSC)

def model_stats(variant):
    p = load(variant)
    # held-out documents of ordinary prose (the 158k-token Firefox bug list is excluded)
    ends = np.r_[np.where(val == EOT)[0], len(val)]
    starts = np.r_[0, np.where(val == EOT)[0] + 1]
    ok = [(s, e) for s, e in zip(starts, ends) if 1025 <= e - s < 50000]
    x = jnp.asarray(np.stack([val[s:s + CTX] for s, e in ok][:4]))
    (lg, maxs) = jax.jit(lambda p, x: forward(p, x, cos, sin, H, variant, True))(p, x)
    lg = np.asarray(lg)
    out = dict(beta=[float(v) for v in maxs], B_half=float((lg.max(-1) - lg.min(-1)).max() / 2))
    if variant != "std":
        out["c_h"] = [np.log1p(np.exp(np.asarray(l["ss"]))).tolist() for l in p["layers"]]
    lp = jax.nn.log_softmax(lg[:, :-1], -1)
    out["val_nll"] = float(-np.take_along_axis(np.asarray(lp), np.asarray(x)[:, 1:, None], -1).mean())
    return out

if __name__ == "__main__":
    exp = sys.argv[1]
    if exp == "stats":
        print(json.dumps({v: model_stats(v) for v in sys.argv[2:]}, indent=1))
    elif exp == "e1":
        import os
        res = json.load(open(RES_TRAINED + "e1.json")) if os.path.exists(RES_TRAINED + "e1.json") else {}
        for v in sys.argv[2:]:
            t0 = time.time()
            KL, TV, OSC = e1(v)
            res[v] = dict(kl=KL.mean(0).tolist(), tv=TV.mean(0).tolist(), osc=OSC.mean(0).tolist(),
                          cumkl_per_seq=KL.sum(1).tolist(), lemma_ok=bool(np.all(KL <= OSC ** 2 / 8 + 1e-6)))
            print(v, "done", round(time.time() - t0), "s  mean cum KL", KL.sum(1).mean(), flush=True)
        json.dump(res, open(RES_TRAINED + "e1.json", "w"))
    elif exp == "e2":
        v = sys.argv[2]; res = {}
        for T in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]:
            KL, TV, OSC = e1(v, T=T, K=8, S=2, seed=1)
            res[T] = dict(cum=KL.sum(1).tolist())
            print(T, "cumKL", KL.sum(1).mean(), "T^2 cumKL", T * T * KL.sum(1).mean(), flush=True)
        json.dump(res, open(f"{RES_TRAINED}e2_{v}.json", "w"))
    elif exp == "e3":
        v = "std"; p = load(v); res = {}
        B, burn, n = 32, 256, 2048
        rng = np.random.default_rng(3)
        st = [s for s in doc_starts() if s + 32 < len(val)]
        start = np.stack([val[s:s + 32] for s in rng.choice(st, B, replace=False)])
        for W in [16, 32, 64, 128, 256]:
            for T in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4]:
                t0 = time.time()
                xs, ents = generate(p, jnp.asarray(start), jax.random.PRNGKey(W * 100 + int(T * 10)),
                                    burn + n, v, W, T)
                xs = np.asarray(xs)[:, burn:]; ents = np.asarray(ents)[:, burn:]
                np.save(f"{RES_TRAINED}e3_W{W}_T{T}.npy", xs.astype(np.int16))
                res[f"{W}_{T}"] = dict(ent=float(ents.mean()), ent_series=ents.mean(0)[::8].tolist())
                print(W, T, "entropy", round(float(ents.mean()), 3), round(time.time() - t0, 1), "s", flush=True)
        json.dump(res, open(RES_TRAINED + "e3.json", "w"))
