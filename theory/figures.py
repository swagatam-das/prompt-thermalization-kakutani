import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = FIG
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "legend.frameon": False, "font.family": "serif",
})


def smooth_log(t, y, k=40):
    """geometric binning for readability (data plotted is the bin mean)."""
    edges = np.unique(np.logspace(np.log10(t[0]), np.log10(t[-1]), k).astype(int))
    tc, yc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (t >= a) & (t < b)
        if sel.any():
            tc.append(np.sqrt(a * b)); yc.append(y[sel].mean())
    return np.array(tc), np.array(yc)


# ---------------- Figure 1: dilution, KL, cumulative influence ----------------
d = json.load(open(RES_THEORY + "exp1.json")); m = 16
fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.95))
for c, L in zip(CAT, ["1", "2", "4"]):
    runs = d[L]
    kl = np.mean([r["kl"] for r in runs], 0); tv = np.mean([r["tv"] for r in runs], 0)
    dz = np.mean([r["dz"] for r in runs], 0); t = np.arange(m, m + len(kl))
    for a, y in [(ax[0], dz), (ax[1], kl)]:
        tc, yc = smooth_log(t[1:], y[1:]); a.loglog(tc, yc, color=c, label=f"$L={L}$")
    ax[2].semilogx(t, np.cumsum(kl), color=c, label=f"$L={L}$")
    ax[3].semilogx(t, np.cumsum(tv), color=c, label=f"$L={L}$")
tt = np.array([300, 16000])
ax[0].loglog(tt, 3 * 300 / tt, ls=(0, (3, 2)), color=INK2, lw=0.9); ax[0].text(2500, 0.6, r"$t^{-1}$", color=INK2)
ax[1].loglog(tt, 0.5 * (300 / tt) ** 2, ls=(0, (3, 2)), color=INK2, lw=0.9); ax[1].text(2500, 0.03, r"$t^{-2}$", color=INK2)
ax[0].set_title(r"(a) logit offset $\|\Delta z_t\|_\infty$"); ax[1].set_title(r"(b) per-step KL")
ax[2].set_title(r"(c) $\sum_{s\leq t}$ KL$_s$"); ax[3].set_title(r"(d) $\sum_{s\leq t}$ TV$_s$")
for a in ax: a.set_xlabel("context length $t$")
ax[0].legend(loc="lower left")
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_dilution.pdf"); plt.close(fig)

# ---------------- Figure 2: Kakutani dichotomy ----------------
d = json.load(open(RES_THEORY + "exp2.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.1))
for c, (lam, rows) in zip(SEQ, d.items()):
    r = np.array(rows); lam = float(lam)
    lw = 2.2 if abs(lam - 0.25) < 1e-9 else 1.3
    lab = rf"$\lambda={lam:.2f}$" + (r" $(=\lambda_c)$" if abs(lam - 0.25) < 1e-9 else "")
    ax[0].semilogx(r[:, 0], np.exp(r[:, 1]), color=c, lw=lw, label=lab)
    ax[1].loglog(r[:, 0], r[:, 2], color=c, lw=lw, label=lab)
ax[0].set_title("(a) Hellinger affinity of the two path laws")
ax[0].set_ylabel("affinity"); ax[0].set_xlabel("generated tokens $n$")
ax[1].set_title("(b) cumulative KL between the two path laws"); ax[1].set_xlabel("generated tokens $n$")
ax[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_kakutani.pdf"); plt.close(fig)

# ---------------- Figure 3: finite memory ----------------
d = json.load(open(RES_THEORY + "exp3.json"))
a = d["a"]; b = d["b"]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0))
T = np.array(a["T"])
ax[0].semilogy(1 / T, a["xi"], color=CAT[0], label=r"exact $\xi(T)$")
ax[0].semilogy(1 / T, a["xibound"], color=INK2, ls=(0, (3, 2)), lw=0.9, label="bound")
ax[0].set_xlabel("$1/T$"); ax[0].set_title(r"(a) correlation length"); ax[0].legend(loc="upper left")
ax[0].set_ylim(1, 1e8)
tt = np.arange(len(a["I"])); eps = a["eps"]
bound = (1 - eps) ** (tt // a["W"]) * a["W"] * np.log(a["V"])
ax[1].semilogy(tt, np.maximum(a["I"], 1e-16), color=CAT[0], label=r"$I(Y_0;Y_t)$")
ax[1].semilogy(tt, bound, color=INK2, ls=(0, (3, 2)), lw=0.9, label="Doeblin bound")
ax[1].set_ylim(1e-12, 20); ax[1].set_xlabel("$t$"); ax[1].set_title("(b) prompt information"); ax[1].legend(loc="lower left")
Tb = np.array(b["T"]); Ws = sorted(b["runs"], key=int)
for c, W in zip(SEQ, Ws):
    ax[2].plot(Tb, b["runs"][W]["m2"], color=c, label=f"$W={W}$")
ax[2].axvline(1.0, color=INK2, lw=0.7, ls=":"); ax[2].set_xlabel("$T/J$")
ax[2].set_title(r"(c) order parameter $\mathbb{E}_\pi[\bar x_W^2]$"); ax[2].legend(ncol=2, loc="lower left")
for c, Ti, lab in zip(CAT, [4, 12, 20], ["$T=0.6J$", "$T=J$", "$T=1.4J$"]):
    ax[3].semilogy([int(w) for w in Ws], [b["runs"][w]["xi"][Ti] for w in Ws], color=c, marker="o", ms=3, label=lab)
ax[3].set_xlabel("window $W$"); ax[3].set_title(r"(d) $\xi$ vs. window"); ax[3].legend(loc="upper left")
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_window.pdf"); plt.close(fig)

# ---------------- Figure 4: AEP ----------------
d = json.load(open(RES_THEORY + "exp4.json"))["aep"]
fig, ax = plt.subplots(figsize=(3.3, 2.0))
for c, (n, r) in zip(CAT, d.items()):
    e = np.array(r["eps"]); emp = np.array(r["emp"])
    ax.semilogy(e, np.maximum(emp, 1e-5), color=c, label=f"empirical, $n={n}$")
    ax.semilogy(e, r["bound"], color=c, ls=(0, (3, 2)), lw=0.9)
ax.set_ylim(1e-5, 1.5); ax.set_xlabel(r"$\varepsilon$")
ax.set_ylabel(r"$\Pr(|S_n-\mathcal{H}_n|\geq n\varepsilon)$"); ax.legend(loc="lower left")
ax.set_title("solid: empirical; dashed: Thm. bound")
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_aep.pdf"); plt.close(fig)
print("figures written")
