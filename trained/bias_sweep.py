"""Trained decoders: (1) baseline path KL with more prompt pairs (22 pairs x 2 samples),
standard and length-scaled models; (2) additive prompt-bias sweep lambda' ln i on the
standard model (22 pairs x 1 sample, bias also applied during on-policy generation)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import sys, json, numpy as np
import model as mdl
import evaluate as ev

res = {}
for v in ["std", "ssmax"]:
    KL, TV, OSC = ev.e1(v, K=22, S=2, m=64, seed=11)
    np.save(f"{RES_TRAINED}big_{v}_KL.npy", KL); np.save(f"{RES_TRAINED}big_{v}_TV.npy", TV)
    print(v, "baseline 44 seqs: cumKL", KL.sum(1).mean(), flush=True)
for pb in [0.0, 0.25, 0.5, 0.75, 1.0]:
    mdl.PB[0], mdl.PB[1] = pb, 64
    ev.jax.clear_caches()   # compiled functions read PB at trace time
    KL, TV, OSC = ev.e1("std", K=22, S=1, m=64, seed=21)
    np.save(f"{RES_TRAINED}bias{pb}_std_KL.npy", KL)
    t = np.arange(64, 64 + KL.shape[1])
    print(f"lambda'={pb}: cumKL {KL.sum(1).mean():.2f}  tail>=512 {KL[:, t >= 512].sum(1).mean():.3f}", flush=True)
mdl.PB[0] = 0.0
