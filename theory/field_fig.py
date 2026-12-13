"""Fig. field: effective prompt field and late relative entropy of the two trained decoders
(the same 44 sequences). Also writes the paired comparison to field_summary.json."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
exec(open(THEORY_SRC + "analyze_rev.py").read().split("rng = np.random")[0])   # shared style
D = RES_TRAINED
Ks, Kl = np.load(D + "big_std_KL.npy"), np.load(D + "big_ssmax_KL.npy"); t = np.arange(64, 1024)
c = np.load(D + "attn_prompt_curves.npz"); S, L = c["std"], c["ssmax"]; pos = np.arange(1024)

def sl(y, tt, lo, hi):
    s = (tt >= lo) & (tt < hi); return float(np.polyfit(np.log(tt[s]), np.log(y[s]), 1)[0])
def stats(i):
    return dict(tail256=Kl[i][:, t >= 256].sum(1).mean() / Ks[i][:, t >= 256].sum(1).mean(),
                tail512=Kl[i][:, t >= 512].sum(1).mean() / Ks[i][:, t >= 512].sum(1).mean(),
                cum=Kl[i].sum(1).mean() / Ks[i].sum(1).mean(),
                kl_std=sl(Ks[i].mean(0), t, 128, 512), kl_ssmax=sl(Kl[i].mean(0), t, 128, 512),
                dkl=sl(Kl[i].mean(0), t, 128, 512) - sl(Ks[i].mean(0), t, 128, 512),
                lam_std=1 + sl(S[i].mean((0, 1)), pos, 128, 512), lam_ssmax=1 + sl(L[i].mean((0, 1)), pos, 128, 512),
                dlam=sl(L[i].mean((0, 1)), pos, 128, 512) - sl(S[i].mean((0, 1)), pos, 128, 512))
rng = np.random.default_rng(3); full = stats(np.arange(44)); B = []
for _ in range(3000):                       # paired bootstrap over the 22 shared prompt pairs
    g = rng.integers(0, 22, 22); B.append(stats(np.r_[2 * g, 2 * g + 1]))
out = {k: [float(full[k])] + [float(x) for x in np.percentile([b[k] for b in B], [2.5, 97.5])] for k in full}
out["tail256_nats"] = [float(Ks[:, t >= 256].sum(1).mean()), float(Kl[:, t >= 256].sum(1).mean())]
json.dump(out, open(RES_THEORY + "field_summary.json", "w"), indent=1)
for k, v in out.items(): print(k, np.round(v, 3))

def binned(tt, y, nb=24):
    e = np.unique(np.geomspace(tt[0], tt[-1] + 1, nb).astype(int)); mid, val = [], []
    for a, b in zip(e[:-1], e[1:]):
        s = (tt >= a) & (tt < b)
        if s.any(): mid.append(np.sqrt(a * b)); val.append(y[s].mean())
    return np.array(mid), np.array(val)

fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.75))
for M, col, lab in [(S, CAT[0], "standard"), (L, CAT[1], "length-scaled")]:
    x, y = binned(pos[64:], M.mean((0, 1))[64:]); ax[0].loglog(x, y, color=col, label=lab, marker="o", ms=2.2)
ref = S.mean((0, 1))[128] * 128 / pos[64:]
ax[0].loglog(pos[64:], ref, color=INK2, lw=0.8, ls="--", label=r"uniform, $\propto i^{-1}$")
ax[0].axvspan(128, 512, color=GRID, alpha=0.5, lw=0)
ax[0].set_xlabel(r"query position $i$"); ax[0].set_ylabel("attention on prompt"); ax[0].set_title("(a) prompt attention")
ax[0].set_ylim(0.003, 1.2); ax[0].legend(loc="lower left", handlelength=1.4)
for K, col, lab in [(Ks, CAT[0], "standard"), (Kl, CAT[1], "length-scaled")]:
    x, y = binned(t, K.mean(0)); ax[1].loglog(x, y, color=col, label=lab, marker="o", ms=2.2)
ax[1].axvspan(128, 512, color=GRID, alpha=0.5, lw=0)
ax[1].set_xlabel(r"context length $t$"); ax[1].set_ylabel("per-step KL (nats)"); ax[1].set_title("(b) prompt influence")
from matplotlib.ticker import NullFormatter
for a in ax:
    a.grid(True, which="major"); a.yaxis.set_minor_formatter(NullFormatter()); a.xaxis.set_minor_formatter(NullFormatter())
fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(FIG + "fig_field.pdf"); fig.savefig(FIG + "preview_fig_field.png", dpi=220)
