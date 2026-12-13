"""Turn trained-decoder experiment outputs into numbers and figures."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = FIG
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "legend.frameon": False, "font.family": "serif"})
m = 64
summary = {}

def binned(t, y, k=28):
    e = np.unique(np.logspace(np.log10(t[0]), np.log10(t[-1]), k).astype(int))
    tc, yc = [], []
    for a, b in zip(e[:-1], e[1:]):
        s = (t >= a) & (t < b)
        if s.any(): tc.append(np.sqrt(a * b)); yc.append(y[s].mean())
    return np.array(tc), np.array(yc)

def slope(t, y, lo=128):
    s = t >= lo
    return float(np.polyfit(np.log(t[s]), np.log(y[s]), 1)[0])

# ---------------- prompt thermalization ----------------
e1 = json.load(open(RES_TRAINED + "e1.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
names = {"std": "standard attention", "ssmax": "length-scaled attention"}
for c, v in zip(CAT, ["std", "ssmax"]):
    r = e1[v]; kl = np.array(r["kl"]); tv = np.array(r["tv"]); t = np.arange(m, m + len(kl))
    tc, kc = binned(t, kl); _, vc = binned(t, tv)
    ax[0].loglog(tc, kc, color=c, label=f"KL, {names[v]}")
    ax[0].loglog(tc, vc, color=c, ls=(0, (3, 2)), label=f"TV, {names[v]}")
    cum = np.cumsum(kl)
    ax[1].semilogx(t, cum, color=c, label=names[v])
    summary[v] = dict(kl_slope=slope(t, kl), tv_slope=slope(t, tv), cumKL=float(cum[-1]),
                      frac_after_256=float((cum[-1] - cum[256 - m]) / cum[-1]),
                      cumTV=float(np.sum(tv)), tv_frac_after_256=float(np.sum(tv[256 - m:]) / np.sum(tv)),
                      lemma_ok=r["lemma_ok"], cum_sd=float(np.std(r["cumkl_per_seq"]) / np.sqrt(len(r["cumkl_per_seq"]))))
ax[0].set_xlabel("context length $t$"); ax[0].set_title("(a) per-step KL and TV")
ax[0].legend(loc="lower left", fontsize=5.5)
ax[1].set_xlabel("context length $t$"); ax[1].set_title(r"(b) cumulative KL"); ax[1].legend(loc="upper left")
for c, v in zip(CAT, ["std", "ssmax"]):
    f = f"{RES_TRAINED}e2_{v}.json"
    try:
        e2 = json.load(open(f))
    except FileNotFoundError:
        continue
    Ts = np.array(sorted(float(k) for k in e2)); mean = np.array([np.mean(e2[str(T) if str(T) in e2 else f"{T}"]["cum"]) for T in Ts])
    se = np.array([np.std(e2[str(T)]["cum"]) / np.sqrt(len(e2[str(T)]["cum"])) for T in Ts])
    ax[2].errorbar(Ts, Ts ** 2 * mean, yerr=Ts ** 2 * se, color=c, marker="o", ms=3, capsize=2, label=names[v])
    summary[v]["T2cum"] = dict(zip(Ts.tolist(), (Ts ** 2 * mean).tolist()))
    summary[v]["T2cum_se"] = dict(zip(Ts.tolist(), (Ts ** 2 * se).tolist()))
ax[2].set_xscale("log"); ax[2].set_xticks([0.5, 1, 2, 4, 8]); ax[2].set_xticklabels(["0.5", "1", "2", "4", "8"]); ax[2].minorticks_off(); ax[2].set_xlabel("temperature $T$"); ax[2].set_ylabel(r"$T^2\times$ cumulative KL")
ax[2].set_title(r"(c) temperature law"); ax[2].legend(loc="lower left", bbox_to_anchor=(0.5, 0.6), handlelength=1.2)
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_trained_prompt.pdf"); plt.close(fig)

# ---------------- window crossover ----------------
try:
    e3 = json.load(open(RES_TRAINED + "e3.json"))
    Ws = [16, 32, 64, 128, 256]; Ts = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4]
    def rep_frac(xs, W, k=4):
        # fraction of positions whose k-gram already occurred within the preceding window
        B, n = xs.shape; tot = 0; hit = 0
        for b in range(B):
            x = xs[b]; seen = {}
            for t in range(k - 1, n):
                g = tuple(x[t - k + 1:t + 1])
                last = seen.get(g)
                if t >= W:
                    tot += 1
                    if last is not None and t - last <= W - k: hit += 1
                seen[g] = t
        return hit / tot
    def tau_int(series, maxlag=400):
        s = series - series.mean(1, keepdims=True)
        var = (s ** 2).mean()
        ac = [1.0] + [float((s[:, :-k] * s[:, k:]).mean() / var) for k in range(1, maxlag)]
        tau = 0.5
        for a in ac[1:]:
            if a <= 0.05: break
            tau += a
        return tau
    R, ENT = {}, {}
    for W in Ws:
        for T in Ts:
            xs = np.load(f"{RES_TRAINED}e3_W{W}_T{T}.npy").astype(np.int64)
            R[(W, T)] = rep_frac(xs, W)
            ENT[(W, T)] = e3[f"{W}_{T}"]["ent"]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
    for c, W in zip(SEQ[1:], Ws):
        ax[0].plot(Ts, [ENT[(W, T)] for T in Ts], color=c, marker="o", ms=2.5, label=f"$W={W}$")
        ax[1].plot(Ts, [R[(W, T)] for T in Ts], color=c, marker="o", ms=2.5, label=f"$W={W}$")
    ax[0].set_xlabel("$T$"); ax[0].set_title("(a) entropy rate (nats/token)"); ax[0].legend(loc="upper left", ncol=1)
    ax[1].set_xlabel("$T$"); ax[1].set_title("(b) repetition order parameter")
    Ta = np.array(Ts)
    chi_h = [np.max(np.abs(np.diff([ENT[(W, T)] for T in Ts]) / np.diff(Ta))) for W in Ws]
    chi_r = [np.max(np.abs(np.diff([R[(W, T)] for T in Ts]) / np.diff(Ta))) for W in Ws]
    ax[2].semilogx(Ws, np.array(chi_h) / chi_h[0], color=CAT[0], marker="o", ms=3, label=r"max $|\partial h/\partial T|$")
    ax[2].semilogx(Ws, np.array(chi_r) / chi_r[0], color=CAT[1], marker="o", ms=3, label=r"max $|\partial r/\partial T|$")
    ax[2].set_ylim(0, 1.6); ax[2].set_xticks(Ws); ax[2].set_xticklabels([str(w) for w in Ws]); ax[2].minorticks_off(); ax[2].set_xlabel("window $W$"); ax[2].set_ylabel("relative to $W=16$")
    ax[2].set_title("(c) peak susceptibility"); ax[2].legend(loc="lower left")
    summary["chi_h"] = dict(zip(Ws, map(float, chi_h))); summary["chi_r"] = dict(zip(Ws, map(float, chi_r)))
    fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_trained_window.pdf"); plt.close(fig)
    summary["window"] = {f"{W}_{T}": dict(rep=R[(W, T)], ent=ENT[(W, T)]) for W in Ws for T in Ts}
except FileNotFoundError:
    pass
json.dump(summary, open(RES_TRAINED + "summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "window"}, indent=1, default=str))
