"""JAX implementations of GPT-2, Pythia (GPT-NeoX) and Qwen2 decoders that load
Hugging Face safetensors checkpoints. Provides full-sequence forward (final hidden
states; logits are computed in chunks by the caller) and a ring-buffer KV-cache
decode step that supports sliding-window generation for rotary models."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import json, numpy as np, jax, jax.numpy as jnp
from safetensors.flax import load_file

# additive prompt-directed positional bias: score += PB[0]*ln(i) on prompt-body keys 1 <= j < PB[1]
PB = [0.0, 0]

class Cfg:
    def __init__(self, path):
        c = json.load(open(path + "/config.json"))
        self.kind = c["model_type"]
        if self.kind == "gpt2":
            self.d, self.L, self.H = c["n_embd"], c["n_layer"], c["n_head"]; self.Hkv = self.H
            self.eps = c["layer_norm_epsilon"]; self.V = c["vocab_size"]; self.npos = c["n_positions"]
            self.rot = 0
        elif self.kind == "gpt_neox":
            self.d, self.L, self.H = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
            self.Hkv = self.H; self.eps = c["layer_norm_eps"]; self.V = c["vocab_size"]
            self.npos = c["max_position_embeddings"]; self.base = c["rotary_emb_base"]
            self.rot = int(self.d // self.H * c["rotary_pct"])
        elif self.kind == "qwen2":
            self.d, self.L, self.H = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
            self.Hkv = c["num_key_value_heads"]; self.eps = c["rms_norm_eps"]; self.V = c["vocab_size"]
            self.npos = c["max_position_embeddings"]; self.base = c["rope_theta"]; self.rot = self.d // self.H
        self.dh = self.d // self.H

def _f32(x):
    return jnp.asarray(x, jnp.float32)

def load(path):
    cfg = Cfg(path)
    w = load_file(path + "/model.safetensors")
    w = {k.replace("transformer.", ""): v for k, v in w.items()}
    g = lambda k: _f32(w[k])
    P = {"layers": []}
    if cfg.kind == "gpt2":
        P["wte"], P["wpe"] = g("wte.weight"), g("wpe.weight")
        P["lnf"] = (g("ln_f.weight"), g("ln_f.bias")); P["unembed"] = P["wte"]
        for i in range(cfg.L):
            p = f"h.{i}."
            P["layers"].append(dict(ln1=(g(p + "ln_1.weight"), g(p + "ln_1.bias")), ln2=(g(p + "ln_2.weight"), g(p + "ln_2.bias")),
                wqkv=g(p + "attn.c_attn.weight"), bqkv=g(p + "attn.c_attn.bias"),
                wo=g(p + "attn.c_proj.weight"), bo=g(p + "attn.c_proj.bias"),
                w1=g(p + "mlp.c_fc.weight"), b1=g(p + "mlp.c_fc.bias"), w2=g(p + "mlp.c_proj.weight"), b2=g(p + "mlp.c_proj.bias")))
    elif cfg.kind == "gpt_neox":
        P["wte"] = g("gpt_neox.embed_in.weight")
        P["lnf"] = (g("gpt_neox.final_layer_norm.weight"), g("gpt_neox.final_layer_norm.bias")); P["unembed"] = g("embed_out.weight")
        for i in range(cfg.L):
            p = f"gpt_neox.layers.{i}."
            P["layers"].append(dict(ln1=(g(p + "input_layernorm.weight"), g(p + "input_layernorm.bias")),
                ln2=(g(p + "post_attention_layernorm.weight"), g(p + "post_attention_layernorm.bias")),
                wqkv=g(p + "attention.query_key_value.weight").T, bqkv=g(p + "attention.query_key_value.bias"),
                wo=g(p + "attention.dense.weight").T, bo=g(p + "attention.dense.bias"),
                w1=g(p + "mlp.dense_h_to_4h.weight").T, b1=g(p + "mlp.dense_h_to_4h.bias"),
                w2=g(p + "mlp.dense_4h_to_h.weight").T, b2=g(p + "mlp.dense_4h_to_h.bias")))
    else:
        P["wte"] = g("model.embed_tokens.weight"); P["lnf"] = (g("model.norm.weight"), None)
        P["unembed"] = g("lm_head.weight") if "lm_head.weight" in w else P["wte"]
        for i in range(cfg.L):
            p = f"model.layers.{i}."
            P["layers"].append(dict(ln1=(g(p + "input_layernorm.weight"), None), ln2=(g(p + "post_attention_layernorm.weight"), None),
                wq=g(p + "self_attn.q_proj.weight").T, bq=g(p + "self_attn.q_proj.bias"),
                wk=g(p + "self_attn.k_proj.weight").T, bk=g(p + "self_attn.k_proj.bias"),
                wv=g(p + "self_attn.v_proj.weight").T, bv=g(p + "self_attn.v_proj.bias"),
                wo=g(p + "self_attn.o_proj.weight").T,
                wg=g(p + "mlp.gate_proj.weight").T, wu=g(p + "mlp.up_proj.weight").T, wd=g(p + "mlp.down_proj.weight").T))
    return cfg, P

# ---------------- building blocks ----------------
def norm(x, wb, eps, kind):
    w, b = wb
    if kind == "qwen2":
        return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + eps) * w
    mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + eps) * w + b

def rope_tables(cfg, npos):
    if cfg.rot == 0:
        return None, None
    inv = 1.0 / (cfg.base ** (np.arange(0, cfg.rot, 2) / cfg.rot))
    ang = np.arange(npos)[:, None] * inv[None, :]
    ang = np.concatenate([ang, ang], -1)
    return jnp.asarray(np.cos(ang), jnp.float32), jnp.asarray(np.sin(ang), jnp.float32)

def rope(x, cos, sin, rot):
    # rotate-half convention on the first `rot` dims; x (..., n, dh), cos/sin (n, rot)
    xr, xp = x[..., :rot], x[..., rot:]
    h = rot // 2
    rot_half = jnp.concatenate([-xr[..., h:], xr[..., :h]], -1)
    return jnp.concatenate([xr * cos + rot_half * sin, xp], -1)

def qkv_proj(cfg, lay, x):
    """x (..., d) -> q (..., H, dh), k,v (..., Hkv, dh)"""
    sh = x.shape[:-1]
    if cfg.kind == "gpt2":
        y = x @ lay["wqkv"] + lay["bqkv"]
        q, k, v = jnp.split(y, 3, -1)
        return q.reshape(*sh, cfg.H, cfg.dh), k.reshape(*sh, cfg.H, cfg.dh), v.reshape(*sh, cfg.H, cfg.dh)
    if cfg.kind == "gpt_neox":
        y = (x @ lay["wqkv"] + lay["bqkv"]).reshape(*sh, cfg.H, 3 * cfg.dh)
        return y[..., :cfg.dh], y[..., cfg.dh:2 * cfg.dh], y[..., 2 * cfg.dh:]
    q = (x @ lay["wq"] + lay["bq"]).reshape(*sh, cfg.H, cfg.dh)
    k = (x @ lay["wk"] + lay["bk"]).reshape(*sh, cfg.Hkv, cfg.dh)
    v = (x @ lay["wv"] + lay["bv"]).reshape(*sh, cfg.Hkv, cfg.dh)
    return q, k, v

def out_proj(cfg, lay, a):
    return a @ lay["wo"] + (lay["bo"] if "bo" in lay else 0.0)

def mlp(cfg, lay, x):
    if cfg.kind == "qwen2":
        return (jax.nn.silu(x @ lay["wg"]) * (x @ lay["wu"])) @ lay["wd"]
    if cfg.kind == "gpt2":
        return jax.nn.gelu(x @ lay["w1"] + lay["b1"], approximate=True) @ lay["w2"] + lay["b2"]
    return jax.nn.gelu(x @ lay["w1"] + lay["b1"], approximate=False) @ lay["w2"] + lay["b2"]

def embed(cfg, P, tok, pos):
    h = P["wte"][tok]
    if cfg.kind == "gpt2":
        h = h + P["wpe"][pos]
    return h

def block(cfg, lay, h, attn_fn):
    if cfg.kind == "gpt_neox":   # parallel residual
        return h + attn_fn(norm(h, lay["ln1"], cfg.eps, cfg.kind)) + mlp(cfg, lay, norm(h, lay["ln2"], cfg.eps, cfg.kind))
    h = h + attn_fn(norm(h, lay["ln1"], cfg.eps, cfg.kind))
    return h + mlp(cfg, lay, norm(h, lay["ln2"], cfg.eps, cfg.kind))

# ---------------- full forward ----------------
def hidden(cfg, P, tok, cos, sin, block_q=512, collect=None):
    """tok (B,n) -> final normalized hidden (B,n,d). If collect is a list, appends per-layer
    (max |score|, attention mass on positions [1, m) and on position 0) diagnostics."""
    B, n = tok.shape
    pos = jnp.arange(n)
    h = embed(cfg, P, tok, pos)
    rep = cfg.H // cfg.Hkv
    for lay in P["layers"]:
        def attn_fn(x, lay=lay):
            q, k, v = qkv_proj(cfg, lay, x)                      # (B,n,H,dh)
            q, k, v = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
            if cfg.rot:
                q = rope(q, cos[:n], sin[:n], cfg.rot); k = rope(k, cos[:n], sin[:n], cfg.rot)
            if rep > 1:
                k = jnp.repeat(k, rep, 1); v = jnp.repeat(v, rep, 1)
            outs, mx = [], 0.0
            for i0 in range(0, n, block_q):          # query blocks bound peak memory
                i1 = min(n, i0 + block_q)
                s = (q[:, :, i0:i1] @ k[:, :, :i1].swapaxes(-1, -2)) / np.sqrt(cfg.dh)
                mask = pos[i0:i1, None] >= pos[None, :i1]
                if collect is not None:
                    mx = jnp.maximum(mx, jnp.max(jnp.where(mask, jnp.abs(s), 0.0)))
                if PB[0]:
                    kp = pos[:i1]
                    s = s + PB[0] * jnp.log(pos[i0:i1] + 1.0)[:, None] * ((kp >= 1) & (kp < PB[1]))[None, :]
                s = jnp.where(mask, s, -1e30)
                outs.append(jax.nn.softmax(s, -1) @ v[:, :, :i1])
            if collect is not None:
                collect.append(mx)
            a = jnp.concatenate(outs, 2)
            return out_proj(cfg, lay, a.transpose(0, 2, 1, 3).reshape(B, n, cfg.d))
        h = block(cfg, lay, h, attn_fn)
    return norm(h, P["lnf"], cfg.eps, cfg.kind)

# ---------------- KV-cache decoding ----------------
def init_cache(cfg, B, size):
    return {"k": jnp.zeros((cfg.L, B, cfg.Hkv, size, cfg.dh)), "v": jnp.zeros((cfg.L, B, cfg.Hkv, size, cfg.dh)),
            "kpos": jnp.full((size,), -10 ** 9, jnp.int32)}

def decode_step(cfg, P, cache, tok, pos, cos, sin, window):
    """Feed token `tok` (B,) at absolute position `pos`; return final hidden (B,d).
    Keys at positions in (pos - window, pos] are visible. For GPT-2, positions must be < 1024."""
    B = tok.shape[0]; size = cache["kpos"].shape[0]; slot = pos % size
    kpos = cache["kpos"].at[slot].set(pos)
    visible = (kpos <= pos) & (kpos > pos - window)
    h = embed(cfg, P, tok, pos)
    ks, vs = cache["k"], cache["v"]
    rep = cfg.H // cfg.Hkv
    for l, lay in enumerate(P["layers"]):
        def attn_fn(x, l=l, lay=lay):
            nonlocal ks, vs
            q, k, v = qkv_proj(cfg, lay, x)                      # (B,H,dh)
            if cfg.rot:
                c, s_ = cos[pos][None, None, :], sin[pos][None, None, :]
                q = rope(q, c, s_, cfg.rot); k = rope(k, c, s_, cfg.rot)
            ks = ks.at[l, :, :, slot].set(k); vs = vs.at[l, :, :, slot].set(v)
            kk, vv = ks[l], vs[l]                                # (B,Hkv,size,dh)
            if rep > 1:
                kk = jnp.repeat(kk, rep, 1); vv = jnp.repeat(vv, rep, 1)
            sc = jnp.einsum("bhd,bhnd->bhn", q, kk) / np.sqrt(cfg.dh)
            if PB[0]:
                sc = sc + PB[0] * jnp.log(pos + 1.0) * ((kpos >= 1) & (kpos < PB[1]))[None, None, :]
            sc = jnp.where(visible[None, None, :], sc, -1e30)
            a = jnp.einsum("bhn,bhnd->bhd", jax.nn.softmax(sc, -1), vv).reshape(B, cfg.d)
            return out_proj(cfg, lay, a)
        h = block(cfg, lay, h, attn_fn)
    return norm(h, P["lnf"], cfg.eps, cfg.kind), {"k": ks, "v": vs, "kpos": kpos}
