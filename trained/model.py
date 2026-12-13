"""Small pre-LN GPT decoder in JAX, with two attention variants:
  std   : s_ij = q_i.k_j / sqrt(dh)                       (bounded scores, lambda = 0)
  ssmax : s_ij = (1 + c_h ln i) q_i.k_j / sqrt(dh)        (length-scaled, as in Scalable-Softmax)
c_h = softplus(raw_h) is learned per head. Rotary position embeddings, so scores
depend on relative offsets only and a sliding-window cache gives a
time-homogeneous window decoder."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import jax, jax.numpy as jnp, numpy as np

# additive prompt-directed positional bias: score += PB[0]*ln(i) on keys j < PB[1]
PB = [0.0, 0]

def softplus(x):
    return jnp.logaddexp(x, 0.0)

def init_params(key, V=4096, d=256, L=4, H=4, variant="std"):
    ks = jax.random.split(key, 1 + 4 * L)
    p = {"emb": jax.random.normal(ks[0], (V, d)) * 0.02, "lnf": jnp.ones(d), "layers": []}
    for l in range(L):
        k1, k2, k3, k4 = ks[1 + 4 * l: 5 + 4 * l]
        p["layers"].append({
            "ln1": jnp.ones(d), "ln2": jnp.ones(d),
            "wqkv": jax.random.normal(k1, (d, 3 * d)) * 0.02,
            "wo": jax.random.normal(k2, (d, d)) * 0.02 / np.sqrt(2 * L),
            "w1": jax.random.normal(k3, (d, 4 * d)) * 0.02,
            "w2": jax.random.normal(k4, (4 * d, d)) * 0.02 / np.sqrt(2 * L),
            "ss": jnp.full((H,), -1.0),   # softplus(-1)=0.31; used only by ssmax
        })
    return p

def ln(x, g, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + eps) * g

def rope_tables(npos, dh):
    inv = 1.0 / (10000 ** (np.arange(0, dh, 2) / dh))
    ang = np.arange(npos)[:, None] * inv[None, :]
    return jnp.asarray(np.cos(ang), jnp.float32), jnp.asarray(np.sin(ang), jnp.float32)

def apply_rope(x, cos, sin):
    # x (..., n, dh); cos/sin (n, dh/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    r1 = x1 * cos - x2 * sin; r2 = x1 * sin + x2 * cos
    return jnp.stack([r1, r2], -1).reshape(x.shape)

def score_mult(layer, pos, variant):
    # pos: absolute 0-based query positions (n,); returns (H, n, 1)
    if variant == "std":
        return 1.0
    c = softplus(layer["ss"])[:, None, None]
    return 1.0 + c * jnp.log(pos + 1.0)[None, :, None]

def forward(p, tok, cos, sin, H, variant="std", return_scores=False):
    """tok (B, n) -> logits (B, n, V). Full causal attention."""
    B, n = tok.shape
    d = p["emb"].shape[1]; dh = d // H
    h = p["emb"][tok]
    pos = jnp.arange(n)
    mask = pos[:, None] >= pos[None, :]
    maxs = []
    for lay in p["layers"]:
        x = ln(h, lay["ln1"])
        qkv = (x @ lay["wqkv"]).reshape(B, n, 3, H, dh).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos[:n], sin[:n]); k = apply_rope(k, cos[:n], sin[:n])
        s = (q @ k.swapaxes(-1, -2)) / np.sqrt(dh) * score_mult(lay, pos, variant)
        if PB[0]:
            s = s + PB[0] * jnp.log(pos + 1.0)[:, None] * (pos < PB[1])[None, :]
        if return_scores:
            maxs.append(jnp.max(jnp.where(mask, jnp.abs(s), 0.0)))
        s = jnp.where(mask, s, -1e30)
        a = jax.nn.softmax(s, -1) @ v
        h = h + a.transpose(0, 2, 1, 3).reshape(B, n, d) @ lay["wo"]
        x = ln(h, lay["ln2"])
        h = h + jax.nn.gelu(x @ lay["w1"]) @ lay["w2"]
    logits = ln(h, p["lnf"]) @ p["emb"].T
    return (logits, maxs) if return_scores else logits

def loss_fn(p, batch, cos, sin, H, variant):
    logits = forward(p, batch[:, :-1], cos, sin, H, variant)
    lp = jax.nn.log_softmax(logits, -1)
    return -jnp.take_along_axis(lp, batch[:, 1:, None], -1).mean()

# ---------------- KV-cache decoding (full context or sliding window) ----------------
def init_cache(p, B, size, H):
    d = p["emb"].shape[1]; dh = d // H; L = len(p["layers"])
    return {"k": jnp.zeros((L, B, H, size, dh)), "v": jnp.zeros((L, B, H, size, dh)),
            "kpos": jnp.full((size,), -10 ** 9, jnp.int32)}

def decode_step(p, cache, tok, pos, cos, sin, H, variant, window):
    """Feed token `tok` (B,) at absolute position `pos`; return logits for pos+1.
    Cache is a ring buffer of length `size`; keys at positions > pos - window are visible."""
    B = tok.shape[0]; d = p["emb"].shape[1]; dh = d // H
    size = cache["kpos"].shape[0]
    slot = pos % size
    kpos = cache["kpos"].at[slot].set(pos)
    visible = (kpos <= pos) & (kpos > pos - window)
    h = p["emb"][tok]
    ks, vs = cache["k"], cache["v"]
    for l, lay in enumerate(p["layers"]):
        x = ln(h, lay["ln1"])
        qkv = (x @ lay["wqkv"]).reshape(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        c, s_ = cos[pos][None, None, :], sin[pos][None, None, :]
        q = apply_rope(q[:, :, None, :], c, s_)[:, :, 0]; k = apply_rope(k[:, :, None, :], c, s_)[:, :, 0]
        ks = ks.at[l, :, :, slot].set(k); vs = vs.at[l, :, :, slot].set(v)
        sc = jnp.einsum("bhd,bhnd->bhn", q, ks[l]) / np.sqrt(dh)
        if variant != "std":
            sc = sc * (1.0 + softplus(lay["ss"])[None, :, None] * jnp.log(pos + 1.0))
        if PB[0]:
            sc = sc + PB[0] * jnp.log(pos + 1.0) * (kpos < PB[1])[None, None, :]
        sc = jnp.where(visible[None, None, :], sc, -1e30)
        a = jnp.einsum("bhn,bhnd->bhd", jax.nn.softmax(sc, -1), vs[l]).reshape(B, d)
        h = h + a @ lay["wo"]
        x = ln(h, lay["ln2"])
        h = h + jax.nn.gelu(x @ lay["w1"]) @ lay["w2"]
    logits = ln(h, p["lnf"]) @ p["emb"].T
    return logits, {"k": ks, "v": vs, "kpos": kpos}
