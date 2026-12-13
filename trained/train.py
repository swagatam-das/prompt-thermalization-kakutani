import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, time, pickle, functools, numpy as np, jax, jax.numpy as jnp, optax
from model import init_params, loss_fn, rope_tables

variant = sys.argv[1]; steps = int(sys.argv[2]); B = int(sys.argv[3]); ctx = int(sys.argv[4])
V, d, L, H = 4096, 256, 4, 4
train = np.fromfile(DATA + "train.bin", dtype=np.uint16).astype(np.int32)
val = np.fromfile(DATA + "val.bin", dtype=np.uint16).astype(np.int32)
cos, sin = rope_tables(ctx + 1, d // H)
p = init_params(jax.random.PRNGKey(0), V, d, L, H, variant)
sched = optax.warmup_cosine_decay_schedule(0, 2e-3, min(100, steps // 2), steps, 1e-4)
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b2=0.95, weight_decay=0.05))
st = opt.init(p)

@jax.jit
def update(p, st, batch):
    l, g = jax.value_and_grad(loss_fn)(p, batch, cos, sin, H, variant)
    u, st = opt.update(g, st, p)
    return optax.apply_updates(p, u), st, l

@jax.jit
def vloss(p, batch):
    return loss_fn(p, batch, cos, sin, H, variant)

rng = np.random.default_rng(1)
def get(data, b):
    ix = rng.integers(0, len(data) - ctx - 1, b)
    return jnp.asarray(np.stack([data[i:i + ctx + 1] for i in ix]))

t0 = time.time(); log = []
for s in range(1, steps + 1):
    p, st, l = update(p, st, get(train, B))
    if s % 50 == 0 or s == 1:
        msg = f"{variant} step {s} loss {float(l):.3f} {time.time() - t0:.0f}s"
        if s % 250 == 0:
            vl = float(np.mean([vloss(p, get(val, 8)) for _ in range(4)]))
            msg += f" val {vl:.3f}"; log.append((s, float(l), vl))
            pickle.dump(jax.device_get(p), open(f"{CKPT}{variant}.pkl", "wb"))
        print(msg, flush=True)
pickle.dump(jax.device_get(p), open(f"{CKPT}{variant}.pkl", "wb"))
pickle.dump(log, open(f"{CKPT}{variant}_log.pkl", "wb"))
print("done", time.time() - t0)
