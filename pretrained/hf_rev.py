"""Revision experiments on pretrained models.
  python3 hf_rev.py gut  <model> <N> <K>   prompt-source robustness: Gutenberg prompt pairs (different books)
  python3 hf_rev.py more <model> <N> <K> <seed>  additional Brown prompt pairs (new seed), one continuation each
  python3 hf_rev.py e3x  <model>           finite-size scan of the sliding-window crossover:
                                           W in {16,...,1024}, T in [0.8,1.3] (step 0.05), 16 chains,
                                           per-chain mean entropy saved for bootstrap analysis."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, os, re, glob, json, time, numpy as np, jax, jax.numpy as jnp
import hf_eval as he

OUT = he.OUT

def gutenberg_prompts(tok, bos, K, seed):
    books = sorted(glob.glob(DATA + "raw/gutenberg/*.txt"))
    texts = []
    for f in books:
        t = open(f, encoding="latin-1").read()
        t = re.sub(r"\s+", " ", t)
        texts.append((os.path.basename(f), t))
    rng = np.random.default_rng(seed)
    def passage(b):
        name, t = texts[b]
        while True:
            off = int(rng.integers(len(t) // 10, len(t) - 5000))
            k = t.find(". ", off)
            ids = tok.encode(t[k + 2:k + 2000]).ids
            if len(ids) >= he.M - 1:
                return [bos] + ids[:he.M - 1]
    A, Bq = [], []
    for _ in range(K):
        i, j = rng.choice(len(texts), 2, replace=False)      # two different books
        A.append(passage(i)); Bq.append(passage(j))
    return np.array(A), np.array(Bq)

def divergence_with(name, N, A, Bq, seed, bs=4, setup=None):
    cfg, P, tok, bos, cos, sin = setup if setup is not None else he.setup(name)
    he.tok_V = tok.get_vocab_size()
    hid, generate, div = he.build_fns(cfg, cos, sin)
    KL, TV = [], []; t0 = time.time()
    for b in range(0, len(A), bs):
        xs, _ = generate(P, jnp.asarray(A[b:b + bs]), jax.random.PRNGKey(seed * 1000 + b), N - he.M, 1.0)
        xs = np.asarray(xs)
        hp = hid(P, jnp.asarray(np.concatenate([A[b:b + bs], xs], 1))[:, :-1])
        hq = hid(P, jnp.asarray(np.concatenate([Bq[b:b + bs], xs], 1))[:, :-1])
        ks, ts = [], []
        for c in range(he.M - 1, N - 1, 256):
            k, t_, _ = div(P, hp[:, c:c + 256], hq[:, c:c + 256], 1.0)
            ks.append(np.asarray(k)); ts.append(np.asarray(t_))
        KL.append(np.concatenate(ks, 1)); TV.append(np.concatenate(ts, 1))
        print(f"  {name} batch {b} done {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(KL), np.concatenate(TV)

if __name__ == "__main__":
    exp, name = sys.argv[1], sys.argv[2]
    if exp == "gut":
        N, K = int(sys.argv[3]), int(sys.argv[4])
        cfg, P, tok, bos, cos, sin = he.setup(name)
        A, Bq = gutenberg_prompts(tok, bos, K, 21)
        KL, TV = divergence_with(name, N, A, Bq, seed=21, setup=(cfg, P, tok, bos, cos, sin))
        np.save(OUT + f"gut_{name}_KL.npy", KL); np.save(OUT + f"gut_{name}_TV.npy", TV)
        print(name, "gutenberg cumKL", KL.sum(1).mean(), flush=True)
    elif exp == "more":
        N, K, seed = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        cfg, P, tok, bos, cos, sin = he.setup(name)
        A, Bq = he.make_prompts(tok, bos, K, seed)
        KL, TV = divergence_with(name, N, A, Bq, seed=seed, bs=int(os.environ.get("BS", "1")), setup=(cfg, P, tok, bos, cos, sin))
        np.save(OUT + f"more{seed}_{name}_KL.npy", KL); np.save(OUT + f"more{seed}_{name}_TV.npy", TV)
        print(name, "more cumKL", KL.sum(1).mean(), flush=True)
    elif exp == "e3x":
        cfg, P, tok, bos, cos, sin = he.setup(name); he.tok_V = tok.get_vocab_size()
        B, burn, n = 16, 256, 768
        docs = he.brown_docs(); rng = np.random.default_rng(13)
        start = np.array([[bos] + tok.encode(docs[i][1]).ids[:31] for i in rng.choice(len(docs), B, replace=False)])
        f = OUT + f"e3x_{name}.json"
        res = json.load(open(f)) if os.path.exists(f) else {}
        Ts = [round(0.8 + 0.05 * i, 2) for i in range(11)]
        for W in [16, 32, 64, 128, 256, 512, 1024]:
            _, gen, _ = he.build_fns(cfg, cos, sin, window=W)
            for T in Ts:
                key = f"{W}_{T}"
                if key in res: continue
                t0 = time.time()
                xs, ents = gen(P, jnp.asarray(start), jax.random.PRNGKey(100000 + W * 100 + int(round(T * 100))), burn + n, T)
                xs = np.asarray(xs)[:, burn:]; ents = np.asarray(ents)[:, burn:]
                np.save(OUT + f"e3x_{name}_W{W}_T{T}.npy", xs.astype(np.int32))
                res[key] = dict(ent_chain=ents.mean(1).tolist(), ent_var_chain=ents.var(1).tolist())
                print(name, W, T, "entropy", round(float(ents.mean()), 3), round(time.time() - t0, 1), "s", flush=True)
                json.dump(res, open(f, "w"))
