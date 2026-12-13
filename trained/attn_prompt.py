"""Effective positional field on the prompt in the trained decoders.
For each layer, the attention mass that query i places on prompt keys 1 <= j < m
(position 0, a content-free sink, is excluded and reported separately) is averaged
over heads and fitted as  mass(i) ~ i^{-(1-lam_eff)}.  Uniform attention gives
lam_eff = 0; an additive bias lam' ln i on prompt keys gives lam_eff = lam'.
Sequences: exactly those of the 44-sequence thermalization test (bias_sweep.py:
22 held-out 64-token prompts, seed 11, 2 on-policy continuations each), so the field
and the path relative entropy are measured on identical text."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, json, functools, numpy as np, jax, jax.numpy as jnp
from model import ln, apply_rope
import evaluate as ev

H, m, K = 4, 64, 44
cos, sin = ev.cos, ev.sin

@functools.partial(jax.jit, static_argnums=(2,))
def prompt_mass(p, tok, variant, c_post=0.0):
    B, n = tok.shape
    d = p["emb"].shape[1]; dh = d // H
    h = p["emb"][tok]
    pos = jnp.arange(n)
    mask = pos[:, None] >= pos[None, :]
    body, sink = [], []
    for lay in p["layers"]:
        x = ln(h, lay["ln1"])
        qkv = (x @ lay["wqkv"]).reshape(B, n, 3, H, dh).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos[:n], sin[:n]); k = apply_rope(k, cos[:n], sin[:n])
        if variant == "std":
            mult = 1.0 + c_post * jnp.log(pos + 1.0)[None, :, None]
        else:
            c = jnp.log1p(jnp.exp(lay["ss"]))[:, None, None]
            mult = 1.0 + c * jnp.log(pos + 1.0)[None, :, None]
        s = (q @ k.swapaxes(-1, -2)) / np.sqrt(dh) * mult
        a = jax.nn.softmax(jnp.where(mask, s, -1e30), -1)          # (B,H,n,n)
        body.append(a[..., 1:m].sum(-1).mean(1)); sink.append(a[..., 0].mean(1))
        h = h + (a @ v).transpose(0, 2, 1, 3).reshape(B, n, d) @ lay["wo"]
        x = ln(h, lay["ln2"])
        h = h + jax.nn.gelu(x @ lay["w1"]) @ lay["w2"]
    return jnp.stack(body, 1), jnp.stack(sink, 1)                   # (B,L,n)

def run(variant, c_post=0.0):
    p = ev.load(variant)
    P, _ = ev.prompt_pairs(22, m, 11); P = np.repeat(P, 2, 0)
    xs, _ = ev.generate(p, jnp.asarray(P), jax.random.PRNGKey(18), ev.CTX - m, variant, 10 ** 9, 1.0)
    seq = np.concatenate([P, np.asarray(xs)], 1)
    B_, S_ = [], []
    for b in range(0, K, 2):
        bm, sm = prompt_mass(p, jnp.asarray(seq[b:b + 2]), variant, c_post)
        B_.append(np.asarray(bm)); S_.append(np.asarray(sm))
    return np.concatenate(B_), np.concatenate(S_)                   # (K,L,1024)

def slope(M, lo=256, hi=1024):
    t = np.arange(lo, hi)
    return np.polyfit(np.log(t), np.log(M[lo:hi]), 1)[0]

def summarize(body, sink, rng, lo, hi):
    K_, L_, _ = body.shape
    out = {}
    for l in list(range(L_)) + ["all"]:
        f = (lambda X: X.mean(0).mean(0)) if l == "all" else (lambda X, l=l: X[:, l].mean(0))
        s0 = slope(f(body), lo, hi)
        bs = [slope(f(body[rng.integers(0, K_, K_)]), lo, hi) for _ in range(1000)]
        clo, chi = np.percentile(bs, [2.5, 97.5])
        out[str(l)] = dict(lam_eff=1 + s0, ci=[1 + clo, 1 + chi],
                           mass={str(t): float(f(body)[t]) for t in (128, 256, 512, 768, 1023)},
                           sink_1023=float((sink.mean(0).mean(0) if l == "all" else sink[:, l].mean(0))[1023]))
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    res, curves = {}, {}
    for name in ["std", "ssmax"]:
        b, s = run(name)
        res[name] = {f"{lo}_{hi}": summarize(b, s, rng, lo, hi) for lo, hi in [(128, 512), (256, 1024)]}
        curves[name] = b
        for w, r in res[name].items():
            print(name, w, json.dumps({k: [round(v["lam_eff"], 3), [round(x, 3) for x in v["ci"]], {t: round(x, 4) for t, x in v["mass"].items()}] for k, v in r.items()}), flush=True)
    json.dump(res, open(RES_TRAINED + "attn_prompt.json", "w"), indent=1)
    np.savez(RES_TRAINED + "attn_prompt_curves.npz", **curves)
