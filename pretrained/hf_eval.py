"""Tests of the theory on pretrained GPT-2 / Pythia / Qwen2.5.
  python3 hf_eval.py val   <model>                      held-out NLL (implementation check)
  python3 hf_eval.py e1    <model> <N> <K> <S> [scale]  on-policy path KL between prompts (T=1)
  python3 hf_eval.py e2    <model> <N> <K> <S>          temperature law
  python3 hf_eval.py e3    <model>                      sliding-window crossover (rotary models)
  python3 hf_eval.py diag  <model> <N>                  attention diagnostics
Prompts: [BOS] + first 63 tokens of distinct Brown-corpus documents (shared BOS => an
attention sink on position 0 carries no prompt information)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, os, re, glob, json, time, functools, numpy as np, jax, jax.numpy as jnp
import hfmodels as hm
from tokenizers import Tokenizer

HF = HF_CACHE
OUT = RES_PRE; os.makedirs(OUT, exist_ok=True)
M = 64
PBIAS = float(os.environ.get("PBIAS", "0")); TAG = os.environ.get("TAG", "")
hm.PB[0], hm.PB[1] = PBIAS, M

def brown_docs():
    docs = []
    for f in sorted(glob.glob(DATA + "raw/brown/c[a-r][0-9][0-9]")):
        t = open(f, encoding="latin-1").read()
        t = re.sub(r"(\S+)/\S+", r"\1", t); t = re.sub(r"\s+", " ", t)
        t = t.replace(" ,", ",").replace(" .", ".").replace("`` ", '"').replace(" ''", '"').replace(" ;", ";").replace(" ?", "?")
        docs.append((os.path.basename(f), t.strip()))
    return docs

def setup(name):
    cfg, P = hm.load(HF + name)
    tok = Tokenizer.from_file(HF + name + "/tokenizer.json")
    bos = tok.token_to_id("<|endoftext|>")
    cos, sin = hm.rope_tables(cfg, 40000)
    return cfg, P, tok, bos, cos, sin

def make_prompts(tok, bos, K, seed):
    docs = brown_docs()
    rng = np.random.default_rng(seed)
    # pair documents from different genres (first letter of file id = genre)
    idx = rng.permutation(len(docs)); A, Bq = [], []
    used = set()
    for i in idx:
        if len(A) == K: break
        if i in used: continue
        for j in idx:
            if j != i and j not in used and docs[j][0][1] != docs[i][0][1]:
                A.append(i); Bq.append(j); used |= {i, j}; break
    enc = lambda i: [bos] + tok.encode(docs[i][1]).ids[:M - 1]
    return np.array([enc(i) for i in A]), np.array([enc(j) for j in Bq])

def build_fns(cfg, cos, sin, window=10 ** 9):
    @jax.jit
    def hid(P, x):
        return hm.hidden(cfg, P, x, cos, sin)

    @functools.partial(jax.jit, static_argnums=(3,))
    def generate(P, prompt, key, n_new, T):
        B, m = prompt.shape
        size = min(window, m + n_new)
        cache = hm.init_cache(cfg, B, size)
        def feed(c, i):
            h, c = hm.decode_step(cfg, P, c, prompt[:, i], i, cos, sin, window)
            return c, h
        cache, hs = jax.lax.scan(feed, cache, jnp.arange(m))
        def step(carry, i):
            c, h, k = carry
            k, sk = jax.random.split(k)
            z = (h @ P["unembed"].T)[:, :tok_V] / T
            x = jax.random.categorical(sk, z, -1)
            lp = jax.nn.log_softmax(z, -1)
            ent = -(jnp.exp(lp) * lp).sum(-1)
            h2, c = hm.decode_step(cfg, P, c, x, m + i, cos, sin, window)
            return (c, h2, k), (x, ent)
        _, (xs, ents) = jax.lax.scan(step, (cache, hs[-1], key), jnp.arange(n_new))
        return xs.T, ents.T

    @jax.jit
    def div(P, hp, hq, T):
        zp = (hp @ P["unembed"].T)[..., :tok_V] / T; zq = (hq @ P["unembed"].T)[..., :tok_V] / T
        a = jax.nn.log_softmax(zp, -1); b = jax.nn.log_softmax(zq, -1); pa = jnp.exp(a)
        kl = (pa * (a - b)).sum(-1); tv = 0.5 * jnp.abs(pa - jnp.exp(b)).sum(-1)
        dz = (zp - zq) * T; osc = dz.max(-1) - dz.min(-1)
        return kl, tv, osc
    return hid, generate, div

tok_V = None

def path_divergence(name, N, K, S, T=1.0, seed=0, bs=4):
    global tok_V
    cfg, P, tok, bos, cos, sin = setup(name)
    tok_V = tok.get_vocab_size()
    hid, generate, div = build_fns(cfg, cos, sin)
    A, Bq = make_prompts(tok, bos, K, seed)
    A = np.repeat(A, S, 0); Bq = np.repeat(Bq, S, 0)
    KL, TV, OSC = [], [], []
    t0 = time.time()
    for b in range(0, len(A), bs):
        xs, _ = generate(P, jnp.asarray(A[b:b + bs]), jax.random.PRNGKey(seed * 1000 + b), N - M, T)
        xs = np.asarray(xs)
        hp = hid(P, jnp.asarray(np.concatenate([A[b:b + bs], xs], 1))[:, :-1])
        hq = hid(P, jnp.asarray(np.concatenate([Bq[b:b + bs], xs], 1))[:, :-1])
        ks, ts, os_ = [], [], []
        for c in range(M - 1, N - 1, 256):
            k, t_, o = div(P, hp[:, c:c + 256], hq[:, c:c + 256], T)
            ks.append(np.asarray(k)); ts.append(np.asarray(t_)); os_.append(np.asarray(o))
        KL.append(np.concatenate(ks, 1)); TV.append(np.concatenate(ts, 1)); OSC.append(np.concatenate(os_, 1))
        print(f"  {name} batch {b} done {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(KL), np.concatenate(TV), np.concatenate(OSC)

if __name__ == "__main__":
    exp, name = sys.argv[1], sys.argv[2]
    if exp == "val":
        cfg, P, tok, bos, cos, sin = setup(name); tok_V = tok.get_vocab_size()
        hid, _, _ = build_fns(cfg, cos, sin)
        docs = brown_docs(); rng = np.random.default_rng(5); nll = []
        for i in rng.choice(len(docs), 4, replace=False):
            ids = [bos] + tok.encode(docs[i][1]).ids[:511]
            h = hid(P, jnp.asarray([ids]))
            z = np.asarray((h @ P["unembed"].T)[0, :-1, :tok_V])
            lp = z - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)) - z.max(-1, keepdims=True)
            nll.append(-lp[np.arange(len(ids) - 1), ids[1:]].mean())
        print(name, "Brown NLL (nats/token):", np.round(nll, 3), "mean", float(np.mean(nll)))
        # greedy sample for a readability check
        _, gen, _ = build_fns(cfg, cos, sin)
        xs, _ = gen(P, jnp.asarray([[bos] + tok.encode("The history of the city begins").ids]), jax.random.PRNGKey(0), 40, 0.01)
        print(repr(tok.decode(np.asarray(xs[0]).tolist())))
    elif exp in ("e1", "e2"):
        N, K, S = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        BS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
        Ts = [1.0] if exp == "e1" else [0.5, 1.0, 2.0, 4.0, 8.0]
        res = {}
        for T in Ts:
            KL, TV, OSC = path_divergence(name, N, K, S, T=T, seed=0 if exp == "e1" else 1, bs=BS)
            res[str(T)] = dict(kl_mean=KL.mean(0).tolist(), tv_mean=TV.mean(0).tolist(),
                               cum=KL.sum(1).tolist(), cumtv=TV.sum(1).tolist(),
                               lemma_ok=bool(np.all(KL <= OSC ** 2 / (8 * T * T) + 1e-5)))
            if exp == "e1":
                np.save(OUT + f"e1{TAG}_{name}_KL.npy", KL); np.save(OUT + f"e1{TAG}_{name}_TV.npy", TV)
            print(name, "T", T, "cumKL", KL.sum(1).mean(), "T^2 cumKL", T * T * KL.sum(1).mean(), flush=True)
        json.dump(res, open(OUT + f"{exp}{TAG}_{name}.json", "w"))
    elif exp in ("e3", "e3fine"):
        FINE = exp == "e3fine"; TFINE = [round(0.8 + 0.05 * i, 2) for i in range(11)]
        cfg, P, tok, bos, cos, sin = setup(name); tok_V = tok.get_vocab_size()
        B, burn, n = 8, 256, 768
        docs = brown_docs(); rng = np.random.default_rng(3)
        start = np.array([[bos] + tok.encode(docs[i][1]).ids[:31] for i in rng.choice(len(docs), B, replace=False)])
        f = OUT + (f"e3fine_{name}.json" if FINE else f"e3_{name}.json")
        res = json.load(open(f)) if os.path.exists(f) else {}
        for W in [16, 64, 256, 1024]:
            _, gen, _ = build_fns(cfg, cos, sin, window=W)
            for T in (TFINE if FINE else [0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.4]):
                if f"{W}_{T}" in res and os.path.exists(OUT + f"{exp}_{name}_W{W}_T{T}.npy"):
                    continue
                t0 = time.time()
                xs, ents = gen(P, jnp.asarray(start), jax.random.PRNGKey(W * 100 + int(T * 100)), burn + n, T)
                xs = np.asarray(xs)[:, burn:]; ents = np.asarray(ents)[:, burn:]
                np.save(OUT + f"{exp}_{name}_W{W}_T{T}.npy", xs.astype(np.int32))
                res[f"{W}_{T}"] = dict(ent=float(ents.mean()))
                print(name, W, T, "entropy", round(float(ents.mean()), 3), round(time.time() - t0, 1), "s", flush=True)
                json.dump(res, open(f, "w"))
    elif exp == "diag":
        N = int(sys.argv[3])
        cfg, P, tok, bos, cos, sin = setup(name); tok_V = tok.get_vocab_size()
        A, _ = make_prompts(tok, bos, 2, 0)
        _, gen, _ = build_fns(cfg, cos, sin)
        xs, _ = gen(P, jnp.asarray(A), jax.random.PRNGKey(1), N - M, 1.0)
        x = jnp.asarray(np.concatenate([A, np.asarray(xs)], 1))
        f = jax.jit(lambda P, x: (lambda c: (hm.hidden(cfg, P, x, cos, sin, collect=c), c)[1])([]))
        mx = [float(v) for v in f(P, x)]
        print(name, "max |score| per layer:", np.round(mx, 1).tolist(), " max:", max(mx))
        json.dump(dict(max_scores=mx), open(OUT + f"diag_{name}.json", "w"))
