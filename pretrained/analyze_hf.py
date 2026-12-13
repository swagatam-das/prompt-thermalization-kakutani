import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = RES_PRE; OUT = FIG
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "legend.frameon": False, "font.family": "serif"})
MODELS = [("gpt2", "GPT-2 (124M)", "#f47230"), ("pythia-70m", "Pythia-70M", "#84b9f3"),
          ("pythia-160m", "Pythia-160M", "#2370cd"), ("pythia-410m", "Pythia-410M", "#0e3d7e"),
          ("Qwen2.5-0.5B", "Qwen2.5-0.5B", "#00b894")]
m = 64
S = {}

def binned(t, y, k=30):
    e = np.unique(np.logspace(np.log10(t[0]), np.log10(t[-1]), k).astype(int)); tc, yc = [], []
    for a, b in zip(e[:-1], e[1:]):
        s = (t >= a) & (t < b)
        if s.any(): tc.append(np.sqrt(a * b)); yc.append(y[s].mean())
    return np.array(tc), np.array(yc)

def slope(t, y, lo, hi):
    s = (t >= lo) & (t < hi)
    return float(np.polyfit(np.log(t[s]), np.log(y[s]), 1)[0]) if s.sum() > 10 else None

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.15))
for name, lab, col in MODELS:
    f = R + f"e1_{name}.json"
    if not os.path.exists(f): continue
    r = json.load(open(f))["1.0"]
    KL = np.load(R + f"e1_{name}_KL.npy"); TV = np.load(R + f"e1_{name}_TV.npy")
    kl, tv = KL.mean(0), TV.mean(0); t = np.arange(m, m + len(kl)); N = t[-1] + 1
    tc, kc = binned(t, kl); ax[0].loglog(tc, kc, color=col, label=lab)
    ckl = np.cumsum(kl) / kl.sum(); ctv = np.cumsum(tv) / tv.sum()
    ax[1].semilogx(t, ckl, color=col, label=lab); ax[1].semilogx(t, ctv, color=col, ls=(0, (3, 2)), lw=1.0)
    rec = dict(N=int(N), nseq=int(KL.shape[0]), cumKL=float(KL.sum(1).mean()), cumKL_se=float(KL.sum(1).std() / np.sqrt(KL.shape[0])),
               kl_after256=float(kl[t >= 256].sum() / kl.sum()), tv_after256=float(tv[t >= 256].sum() / tv.sum()),
               kl_after1024=float(kl[t >= 1024].sum() / kl.sum()) if N > 1024 else None,
               tv_after1024=float(tv[t >= 1024].sum() / tv.sum()) if N > 1024 else None, lemma_ok=r["lemma_ok"])
    for lo, hi in [(128, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096)]:
        if hi <= N:
            rec[f"kl_{lo}"] = slope(t, kl, lo, hi); rec[f"tv_{lo}"] = slope(t, tv, lo, hi)
    S[name] = rec
ax[0].set_xlabel("context length $t$"); ax[0].set_title("(a) per-step KL between two prompts"); ax[0].legend(loc="lower left")
ax[1].set_xlabel("context length $t$"); ax[1].set_title("(b) cumulative KL (solid), TV (dashed)")
ax[1].set_ylabel("fraction of total at horizon")
f = R + "e2_pythia-160m.json"
if os.path.exists(f):
    e2 = json.load(open(f)); Ts = np.array(sorted(float(k) for k in e2))
    mean = np.array([np.mean(e2[str(T)]["cum"]) for T in Ts]); se = np.array([np.std(e2[str(T)]["cum"]) / np.sqrt(len(e2[str(T)]["cum"])) for T in Ts])
    ax[2].errorbar(Ts, Ts ** 2 * mean, yerr=Ts ** 2 * se, color="#2370cd", marker="o", ms=3, capsize=2, label="Pythia-160M")
    S["T2law_p160"] = dict(T=Ts.tolist(), T2cum=(Ts ** 2 * mean).tolist(), se=(Ts ** 2 * se).tolist(), cum=mean.tolist())
    ax[2].set_xscale("log"); ax[2].set_xticks([0.5, 1, 2, 4, 8]); ax[2].set_xticklabels(["0.5", "1", "2", "4", "8"]); ax[2].minorticks_off()
    ax[2].set_xlabel("temperature $T$"); ax[2].set_ylabel(r"$T^2\times$ cumulative KL"); ax[2].set_title("(c) temperature law"); ax[2].legend(loc="upper right")
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_pretrained.pdf"); plt.close(fig)

# ---------- window (coarse + fine grids) ----------
def rep_frac(xs, W, k=4):
    B, n = xs.shape; tot = hit = 0
    for bb in range(B):
        x = xs[bb]; seen = {}
        for t in range(k - 1, n):
            g = tuple(x[t - k + 1:t + 1]); last = seen.get(g)
            if t >= min(W, 256):
                tot += 1
                if last is not None and t - last <= W - k: hit += 1
            seen[g] = t
    return hit / tot
if os.path.exists(R + "e3_pythia-70m.json"):
    Ws = [16, 64, 256, 1024]; ENT, REP = {}, {}
    for tag in ["e3", "e3fine"]:
        f = R + f"{tag}_pythia-70m.json"
        if not os.path.exists(f): continue
        d = json.load(open(f))
        for key, v in d.items():
            W, T = key.split("_"); W = int(W); T = float(T)
            ENT[(W, T)] = v["ent"]; REP[(W, T)] = rep_frac(np.load(R + f"{tag}_pythia-70m_W{W}_T{T}.npy"), W)
    seq = ["#84b9f3", "#519ced", "#1757ac", "#0e3d7e"]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1)); info = {}
    for c, W in zip(seq, Ws):
        Ts = sorted(T for (w, T) in ENT if w == W)
        h = np.array([ENT[(W, T)] for T in Ts]); r = np.array([REP[(W, T)] for T in Ts]); Ta = np.array(Ts)
        ax[0].plot(Ta, h, color=c, marker="o", ms=2, label=f"$W={W}$")
        ax[1].plot(Ta, r, color=c, marker="o", ms=2, label=f"$W={W}$")
        fine = (Ta >= 0.79) & (Ta <= 1.31); tf, hf, rf = Ta[fine], h[fine], r[fine]
        if len(tf) >= 5:
            dh = np.diff(hf) / np.diff(tf); i = int(np.argmax(dh))
            # crossover temperature: where r crosses 1/2 (linear interpolation on the full grid)
            j = np.where((r[:-1] >= 0.5) & (r[1:] < 0.5))[0]
            Tr = float(Ta[j[0]] + (r[j[0]] - 0.5) * (Ta[j[0] + 1] - Ta[j[0]]) / (r[j[0]] - r[j[0] + 1])) if len(j) else None
            info[W] = dict(T_star=float((tf[i] + tf[i + 1]) / 2), chi_h=float(dh[i]), T_half=Tr,
                           chi_r=float(np.max(-np.diff(rf) / np.diff(tf))))
    ax[0].set_xlabel("$T$"); ax[0].set_title("(a) entropy rate (nats/token)"); ax[0].legend(loc="upper left")
    ax[1].set_xlabel("$T$"); ax[1].set_title("(b) repetition order parameter")
    Wd = [W for W in Ws if W in info]
    ax[2].semilogx(Wd, [info[W]["chi_h"] for W in Wd], color="#257de0", marker="o", ms=3, label=r"peak $\partial h/\partial T$")
    ax2b = ax[2]
    ax[2].set_xticks(Wd); ax[2].set_xticklabels([str(w) for w in Wd]); ax[2].minorticks_off()
    ax[2].set_xlabel("window $W$"); ax[2].set_ylabel("nats per token per unit $T$")
    ax[2].set_title("(c) peak entropy susceptibility"); ax[2].set_ylim(0, 80); ax[2].legend(loc="lower right")
    fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_pretrained_window.pdf"); plt.close(fig)
    S["window_p70"] = dict(info={str(k): v for k, v in info.items()})
    print("window info", json.dumps(S["window_p70"], indent=1))
json.dump(S, open(R + "summary_pretrained.json", "w"), indent=1)
print(json.dumps({k: v for k, v in S.items() if k != "window_p70"}, indent=1))

