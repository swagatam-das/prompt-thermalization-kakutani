"""Revision analysis: bootstrap CIs, additive-bias figures, order-parameter panel."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = FIG
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "legend.frameon": False, "font.family": "serif"})
rng = np.random.default_rng(0)
R = {}

def slope(t, y, lo, hi):
    s = (t >= lo) & (t < hi) & (y > 0)
    return float(np.polyfit(np.log(t[s]), np.log(y[s]), 1)[0])

def boot_slope(X, t, lo, hi, B=1000):
    n = X.shape[0]; v = [slope(t, X[rng.integers(0, n, n)].mean(0), lo, hi) for _ in range(B)]
    return slope(t, X.mean(0), lo, hi), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def boot_frac(X, t, t0, B=1000):
    n = X.shape[0]
    f = lambda M: float(M[:, t >= t0].sum() / M.sum())
    v = [f(X[rng.integers(0, n, n)]) for _ in range(B)]
    return f(X), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_ratio(K, T, t, lo, hi, B=1000):
    n = K.shape[0]; v = []
    for _ in range(B):
        ix = rng.integers(0, n, n); v.append(slope(t, K[ix].mean(0), lo, hi) / slope(t, T[ix].mean(0), lo, hi))
    return slope(t, K.mean(0), lo, hi) / slope(t, T.mean(0), lo, hi), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

# ---------------- trained baselines (44 sequences) ----------------
for v in ["std", "ssmax"]:
    K = np.load(f"{RES_TRAINED}big_{v}_KL.npy"); T = np.load(f"{RES_TRAINED}big_{v}_TV.npy")
    t = np.arange(64, 64 + K.shape[1]); rec = {"n": int(K.shape[0]), "cum": float(K.sum(1).mean()), "cum_se": float(K.sum(1).std() / np.sqrt(K.shape[0]))}
    for lo, hi in [(128, 256), (256, 512), (512, 1024)]:
        rec[f"kl_{lo}"] = boot_slope(K, t, lo, hi); rec[f"tv_{lo}"] = boot_slope(T, t, lo, hi)
    rec["fkl256"] = boot_frac(K, t, 256); rec["ftv256"] = boot_frac(T, t, 256)
    rec["ratio_128_512"] = boot_ratio(K, T, t, 128, 512)
    # fit-window sensitivity for the [128,512] exponent ratio
    rec["ratio_windows"] = {f"{lo}_{hi}": slope(t, K.mean(0), lo, hi) / slope(t, T.mean(0), lo, hi) for lo, hi in [(96, 384), (128, 512), (192, 768)]}
    R[f"trained_{v}"] = rec
Ks, Kl = np.load(RES_TRAINED + "big_std_KL.npy"), np.load(RES_TRAINED + "big_ssmax_KL.npy"); t = np.arange(64, 64 + Ks.shape[1])
ratio = [Kl[rng.integers(0, len(Kl), len(Kl))][:, t >= 256].sum(1).mean() / Ks[rng.integers(0, len(Ks), len(Ks))][:, t >= 256].sum(1).mean() for _ in range(2000)]
# unpaired (conservative) version; the paper reports the paired comparison of field_fig.py
R["ssmax_vs_std_tail256_unpaired"] = dict(std=float(Ks[:, t >= 256].sum(1).mean()), ssmax=float(Kl[:, t >= 256].sum(1).mean()),
                                 ci=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))])

# ---------------- pretrained baselines: bootstrap CIs ----------------
H = RES_PRE
for name in ["gpt2", "pythia-70m", "pythia-160m", "Qwen2.5-0.5B"]:
    K = np.load(H + f"e1_{name}_KL.npy"); T = np.load(H + f"e1_{name}_TV.npy"); t = np.arange(64, 64 + K.shape[1])
    R[f"pre_{name}"] = dict(n=int(K.shape[0]), kl=boot_slope(K, t, 256, 512), tv=boot_slope(T, t, 256, 512),
                            cum=float(K.sum(1).mean()), cum_se=float(K.sum(1).std() / np.sqrt(K.shape[0])),
                            fkl=float(K.mean(0)[t >= 256].sum() / K.mean(0).sum()), ftv=float(T.mean(0)[t >= 256].sum() / T.mean(0).sum()),
                            ratio=boot_ratio(K, T, t, 128, min(1024, t[-1])))

# ---------------- additive bias sweeps ----------------
PB = [0.0, 0.25, 0.5, 0.75, 1.0]
def sweep(files, m=64, lo=256, hi=1024):
    out = {}
    for pb, f in zip(PB, files):
        if not os.path.exists(f): continue
        K = np.load(f); t = np.arange(m, m + K.shape[1])
        out[pb] = dict(slope=boot_slope(K, t, lo, hi), tail512=float(K[:, t >= 512].sum(1).mean()),
                       tail512_se=float(K[:, t >= 512].sum(1).std() / np.sqrt(K.shape[0])), n=int(K.shape[0]),
                       curve=K.mean(0).tolist())
    return out
R["bias_trained"] = sweep([f"{RES_TRAINED}bias{pb}_std_KL.npy" for pb in PB])
R["bias_gpt2"] = sweep([H + f"e1_bias{pb}_gpt2_KL.npy" for pb in PB])
E6 = json.load(open(RES_THEORY + "exp6.json"))
R["bias_random"] = {L: {pb: E6["bias"][f"{L}_{pb}"]["slope"] for pb in PB} for L in [1, 2, 4]}
R["bias_random_range"] = {L: {pb: [E6["bias"][f"{L}_{pb}"]["seed_min"], E6["bias"][f"{L}_{pb}"]["seed_max"]] for pb in PB} for L in [1, 2, 4]}
R["depth"] = E6["depth"]

def crossing(pbs, sl, target=-1.0):
    for (a, sa), (b, sb) in zip(zip(pbs, sl), zip(pbs[1:], sl[1:])):
        if sa < target <= sb:
            return a + (target - sa) * (b - a) / (sb - sa)
    return None
R["crossings_random"] = {L: crossing(PB, [R["bias_random"][L][pb] for pb in PB]) for L in [1, 2, 4]}
for key in ["bias_trained", "bias_gpt2"]:
    d = R[key]
    if len(d) == 5:
        R[f"crossing_{key}"] = crossing(PB, [d[pb]["slope"][0] for pb in PB])

# ---------------- figure: additive bias ----------------
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.15))
x = np.array(PB)
for c, L in zip(CAT, [1, 2, 4]):
    y = np.array([R["bias_random"][L][pb] for pb in PB]); rr = np.array([R["bias_random_range"][L][pb] for pb in PB])
    ax[0].errorbar(x, y, yerr=[y - rr[:, 0], rr[:, 1] - y], color=c, marker="o", ms=3, capsize=2, label=f"random, $L={L}$")
    ax[0].plot(x, y[0] + 2 * x, color=c, ls=(0, (3, 2)), lw=0.8)
ax[0].axhline(-1, color=INK2, lw=0.7, ls=":"); ax[0].set_ylim(-2.4, 0.3)
ax[0].set_xlabel(r"bias strength $\lambda'$"); ax[0].set_ylabel("late KL exponent")
ax[0].set_title("(a) random Transformers"); ax[0].legend(loc="lower right")
for c, key, lab in [(CAT[0], "bias_trained", "trained (4 layers)"), (CAT[1], "bias_gpt2", "GPT-2")]:
    d = R[key]
    if not d: continue
    pbs = sorted(d); y = np.array([d[p]["slope"][0] for p in pbs]); lo = np.array([d[p]["slope"][1] for p in pbs]); hi = np.array([d[p]["slope"][2] for p in pbs])
    ax[1].errorbar(pbs, y, yerr=[y - lo, hi - y], color=c, marker="o", ms=3, capsize=2, label=lab)
    ax[1].plot(pbs, y[0] + 2 * np.array(pbs), color=c, ls=(0, (3, 2)), lw=0.8)
ax[1].axhline(-1, color=INK2, lw=0.7, ls=":"); ax[1].set_ylim(-2.6, 1.1)
ax[1].set_xlabel(r"bias strength $\lambda'$"); ax[1].set_title(r"(b) trained and pretrained"); ax[1].legend(loc="lower right")
d = R["bias_trained"]
def binned(t, y, k=24):
    e = np.unique(np.logspace(np.log10(t[0]), np.log10(t[-1]), k).astype(int)); tc, yc = [], []
    for a, b in zip(e[:-1], e[1:]):
        s = (t >= a) & (t < b)
        if s.any(): tc.append(np.sqrt(a * b)); yc.append(y[s].mean())
    return np.array(tc), np.array(yc)
for c, pb in zip(SEQ[1:], sorted(d)):
    y = np.array(d[pb]["curve"]); t = np.arange(64, 64 + len(y)); tc, yc = binned(t, y)
    ax[2].loglog(tc, yc, color=c, label=fr"$\lambda'={pb:g}$")
ax[2].set_xlabel("context length $t$"); ax[2].set_title("(c) per-step KL, trained decoder"); ax[2].legend(loc="lower left", ncol=2)
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_bias.pdf"); plt.close(fig)

# ---------------- figure: Kakutani with order parameter ----------------
d2 = json.load(open(RES_THEORY + "exp2.json"))
V, g0 = 8, 3.0; C = g0 ** 2 / (4 * V)
def neglogrho(lam, n=10 ** 7):
    tot, start = 0.0, 2
    while start <= n:
        t = np.arange(start, min(start + 10 ** 6, n + 1), dtype=np.float64)
        a = t ** (2 * lam) / (t ** (2 * lam) + t - 1); g = g0 * a
        tot += -np.log((2 * np.exp(g / 2) + V - 2) / (np.exp(g) + V - 1)).sum(); start = int(t[-1]) + 1
    return tot + C * n ** (4 * lam - 1) / (1 - 4 * lam)
lams = np.array([0.0, 0.05, 0.1, 0.15, 0.18, 0.2, 0.22, 0.23, 0.24, 0.245, 0.248])
nl = np.array([neglogrho(l) for l in lams]); R["rho"] = dict(lam=lams.tolist(), neglogrho=nl.tolist(), C=C,
                                                             scaled=((1 - 4 * lams) * nl).tolist())
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
for c, (lam, rows) in zip(SEQ, d2.items()):
    r = np.array(rows); lam = float(lam); lw = 2.0 if abs(lam - 0.25) < 1e-9 else 1.2
    ax[0].semilogx(r[:, 0], np.exp(r[:, 1]), color=c, lw=lw, label=fr"$\lambda={lam:.2f}$")
    ax[1].loglog(r[:, 0], r[:, 2], color=c, lw=lw)
ax[0].set_xlabel("generated tokens $n$"); ax[0].set_ylabel(r"affinity $\rho_n$"); ax[0].set_title("(a) Hellinger affinity")
ax[1].legend(*ax[0].get_legend_handles_labels(), loc="upper left", ncol=2, fontsize=5.5)
ax[1].set_xlabel("generated tokens $n$"); ax[1].set_title("(b) cumulative KL")
ax[2].plot(lams, (1 - 4 * lams) * nl, color=CAT[0], marker="o", ms=3, label=r"exact $(1-4\lambda)\,[-\ln\rho(\lambda)]$")
ax[2].axhline(C, color=INK2, ls=(0, (3, 2)), lw=0.9, label=r"predicted limit $C=9/32$")
ax[2].set_xlim(0, 0.262); ax[2].set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25]); ax[2].set_ylim(0.24, 0.29); ax[2].axvline(0.25, color=INK2, lw=0.7, ls=":")
ax[2].set_xlabel(r"$\lambda$"); ax[2].set_title(r"(c) essential singularity at $\lambda_c$"); ax[2].legend(loc="lower right")
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_kakutani.pdf"); plt.close(fig)

json.dump(R, open(RES_THEORY + "rev_summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
for k, v in R.items():
    if k.startswith(("trained_", "ssmax", "pre_", "crossing")) or k in ("crossings_random",):
        print(k, json.dumps(v, default=str)[:600])
for key in ["bias_trained", "bias_gpt2"]:
    for pb, rec in R[key].items():
        print(key, pb, "slope", np.round(rec["slope"], 3).tolist(), "tail512", round(rec["tail512"], 3), "+-", round(rec["tail512_se"], 3), "n", rec["n"])
print("rho scaled", np.round(R["rho"]["scaled"], 4).tolist())
