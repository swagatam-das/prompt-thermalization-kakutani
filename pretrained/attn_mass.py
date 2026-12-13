"""Attention mass on the BOS sink (position 0) and on the prompt body (positions 1..63),
as a function of query position, per layer (mean over heads), for an on-policy sequence.
python3 attn_mass.py <model> <N>"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, json, numpy as np, jax, jax.numpy as jnp
import hfmodels as hm, hf_eval as he

name, N = sys.argv[1], int(sys.argv[2])
cfg, P, tok, bos, cos, sin = he.setup(name); he.tok_V = tok.get_vocab_size()
A, _ = he.make_prompts(tok, bos, 2, 0)
_, gen, _ = he.build_fns(cfg, cos, sin)
xs, _ = gen(P, jnp.asarray(A), jax.random.PRNGKey(3), N - he.M, 1.0)
x = jnp.asarray(np.concatenate([A, np.asarray(xs)], 1))
qpos = np.unique(np.logspace(np.log10(80), np.log10(N - 1), 24).astype(int))

def masses(P, x):
    B, n = x.shape; pos = jnp.arange(n); h = hm.embed(cfg, P, x, pos); rep = cfg.H // cfg.Hkv; out = []
    for lay in P["layers"]:
        def attn_fn(z, lay=lay):
            q, k, v = hm.qkv_proj(cfg, lay, z)
            q, k, v = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
            if cfg.rot:
                q = hm.rope(q, cos[:n], sin[:n], cfg.rot); k = hm.rope(k, cos[:n], sin[:n], cfg.rot)
            if rep > 1:
                k = jnp.repeat(k, rep, 1); v = jnp.repeat(v, rep, 1)
            sq = (q[:, :, qpos] @ k.swapaxes(-1, -2)) / np.sqrt(cfg.dh)
            aq = jax.nn.softmax(jnp.where(jnp.asarray(qpos)[:, None] >= pos[None, :], sq, -1e30), -1)
            out.append((aq[..., 0].mean((0, 1)), aq[..., 1:he.M].sum(-1).mean((0, 1)), aq[..., 1:he.M].sum(-1).mean(0).max(0)))
            outs = []
            for i0 in range(0, n, 512):
                i1 = min(n, i0 + 512)
                s = (q[:, :, i0:i1] @ k[:, :, :i1].swapaxes(-1, -2)) / np.sqrt(cfg.dh)
                s = jnp.where(pos[i0:i1, None] >= pos[None, :i1], s, -1e30)
                outs.append(jax.nn.softmax(s, -1) @ v[:, :, :i1])
            a = jnp.concatenate(outs, 2)
            return hm.out_proj(cfg, lay, a.transpose(0, 2, 1, 3).reshape(B, n, cfg.d))
        h = hm.block(cfg, lay, h, attn_fn)
    return out

res = jax.jit(masses)(P, x)
sink = np.array([np.asarray(r[0]) for r in res]); body = np.array([np.asarray(r[1]) for r in res]); bodymax = np.array([np.asarray(r[2]) for r in res])
json.dump(dict(qpos=qpos.tolist(), sink=sink.tolist(), body=body.tolist(), body_maxhead=bodymax.tolist()),
          open(f"{RES_PRE}mass_{name}.json", "w"))
for i, t in enumerate(qpos):
    if i % 4 == 0 or i == len(qpos) - 1:
        print(f"t={t:5d}  sink mean over layers {sink[:, i].mean():.3f}  prompt-body mass: mean {body[:, i].mean():.4f}  max layer {body[:, i].max():.4f}  max head {bodymax[:, i].max():.3f}")
