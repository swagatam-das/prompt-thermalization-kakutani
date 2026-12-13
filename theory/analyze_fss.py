"""Finite-size scaling of the sliding-window crossover in Pythia-70M (hf_rev.py e3x) and
robustness checks of the pretrained thermalization results. Writes fss_summary.json and
figures/fig_pretrained_window.pdf."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
exec(open(THEORY_SRC + "analyze_rev.py").read().split("rng = np.random")[0])   # shared style (CAT, INK2, GRID, ...)
H = RES_PRE
OUTF = FIG
rng = np.random.default_rng(5)
S = {}

# ------------------------------------------------------------------ finite-size scaling
def logistic(T, lo, hi, T0, w):
    return lo + (hi - lo) / (1 + np.exp(-(T - T0) / w))

def fit(Ts, h):
    p0 = [h.min(), h.max(), Ts[np.argmin(np.abs(h - (h.min() + h.max()) / 2))], 0.05]
    p, _ = curve_fit(logistic, Ts, h, p0=p0, bounds=([-1, 0, 0.6, 0.003], [5, 12, 1.6, 1.0]), maxfev=20000)
    lo, hi, T0, w = p
    return dict(T0=T0, w=w, chi=(hi - lo) / (4 * w), lo=lo, hi=hi)

def rep_chain(x, W, k=4):
    tot = hit = 0; seen = {}
    for t in range(k - 1, len(x)):
        g = tuple(x[t - k + 1:t + 1]); last = seen.get(g)
        if t >= min(W, 256):
            tot += 1
            if last is not None and t - last <= W - k: hit += 1
        seen[g] = t
    return hit / tot

f = H + "e3x_pythia-70m.json"
if os.path.exists(f):
    d = json.load(open(f))
    Ws = sorted({int(k.split("_")[0]) for k in d})
    Ts = np.array(sorted({float(k.split("_")[1]) for k in d}))
    E, Rp = {}, {}
    for W in Ws:
        if not all(f"{W}_{T}" in d for T in Ts): continue
        E[W] = np.array([d[f"{W}_{T}"]["ent_chain"] for T in Ts])            # (nT, chains)
        Rp[W] = np.array([[rep_chain(x, W) for x in np.load(H + f"e3x_pythia-70m_W{W}_T{T}.npy")] for T in Ts])
    Ws = sorted(E)
    fss = {}
    for W in Ws:
        h = E[W]; nc = h.shape[1]
        base = fit(Ts, h.mean(1))
        bs = []
        for _ in range(1000):
            ix = rng.integers(0, nc, nc)
            try: bs.append(fit(Ts, h[:, ix].mean(1)))
            except Exception: pass
        rec = {}
        for k in ["T0", "w", "chi"]:
            v = np.array([b[k] for b in bs]); rec[k] = [float(base[k]), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        # nonparametric peak of the finite-difference susceptibility
        dh = np.diff(h.mean(1)) / np.diff(Ts); i = int(np.argmax(dh))
        rec["chi_fd"] = float(dh[i]); rec["T_fd"] = float((Ts[i] + Ts[i + 1]) / 2)
        # chain-to-chain fluctuation susceptibility: variance of the time-averaged entropy across chains
        var = h.var(1); rec["var_peak"] = float(var.max()); rec["T_var"] = float(Ts[int(np.argmax(var))])
        r = Rp[W].mean(1); j = np.where((r[:-1] >= 0.5) & (r[1:] < 0.5))[0]
        rec["T_half_rep"] = float(Ts[j[0]] + (r[j[0]] - 0.5) * (Ts[j[0] + 1] - Ts[j[0]]) / (r[j[0]] - r[j[0] + 1])) if len(j) else None
        rec["n_chains"] = int(nc); rec["boot_ok"] = len(bs)
        fss[W] = dict(rec=rec, bs=bs)
    # scaling exponents: log w and log chi against log W, bootstrap by resampling each W independently
    lW = np.log(np.array(Ws, float))
    def sl(y): return float(np.polyfit(lW, np.log(y), 1)[0])
    out = {}
    for k in ["w", "chi"]:
        y0 = np.array([fss[W]["rec"][k][0] for W in Ws]); v = []
        for b in range(1000):
            v.append(sl(np.array([fss[W]["bs"][rng.integers(0, len(fss[W]["bs"]))][k] for W in Ws])))
        out[f"slope_{k}"] = [sl(y0), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    T0s = np.array([fss[W]["rec"]["T0"][0] for W in Ws]); out["T0_range"] = [float(T0s.min()), float(T0s.max())]
    S["fss"] = dict(W=Ws, per_W={str(W): fss[W]["rec"] for W in Ws}, **out)
    # Kac chain reference: growth of the peak susceptibility with W
    kd = json.load(open(RES_THEORY + "exp3.json"))["b"]; Tk = np.array(kd["T"]); kw, kchi = [], []
    for Wk, v in kd["runs"].items():
        m = np.sqrt(np.array(v["m2"])); kw.append(int(Wk)); kchi.append(float((-np.gradient(m, Tk)).max()))
    S["kac_ref"] = dict(W=kw, chi=kchi, slope=float(np.polyfit(np.log(kw), np.log(kchi), 1)[0]))
    print(json.dumps({k: v for k, v in S["fss"].items() if k != "per_W"}, indent=1))
    for W in Ws: print(W, {k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in fss[W]["rec"].items()})
    print("kac", S["kac_ref"])

    # ---------------- figure ----------------
    seq = ["#cfe3fb", "#a3cbf6", "#6eaaee", "#3f86e0", "#1f63c0", "#134591", "#0b2a5c"][-len(Ws):]
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.95))
    Tf = np.linspace(Ts[0], Ts[-1], 200)
    for c, W in zip(seq, Ws):
        h = E[W].mean(1); se = E[W].std(1) / np.sqrt(E[W].shape[1])
        ax[0].errorbar(Ts, h, yerr=1.96 * se, color=c, marker="o", ms=2, lw=0, elinewidth=0.6, label=f"{W}")
        b = fit(Ts, h); ax[0].plot(Tf, logistic(Tf, b["lo"], b["hi"], b["T0"], b["w"]), color=c, lw=1)
    ax[0].set_xlabel("$T$"); ax[0].set_ylabel("entropy rate (nats)"); ax[0].set_title("(a) entropy rate")
    ax[0].legend(title="$W$", fontsize=5.5, title_fontsize=6, loc="upper left", handlelength=0.8, ncol=3, columnspacing=0.5, frameon=False); ax[0].set_ylim(-0.3, 12.5); ax[0].set_yticks([0, 2, 4, 6, 8])
    for k, a_, lab, ttl in [("T0", ax[1], r"$T^\ast$", "(b) crossover location"), ("w", ax[2], "width $w$", "(c) crossover width"),
                            ("chi", ax[3], r"$\chi^\ast=\Delta\bar s/4w$", "(d) peak susceptibility")]:
        y = np.array([fss[W]["rec"][k][0] for W in Ws]); lo = np.array([fss[W]["rec"][k][1] for W in Ws]); hi = np.array([fss[W]["rec"][k][2] for W in Ws])
        a_.errorbar(Ws, y, yerr=[y - lo, hi - y], color=CAT[0], marker="o", ms=3, lw=1, elinewidth=0.8, capsize=1.5)
        a_.set_xscale("log"); a_.set_xticks(Ws); a_.set_xticklabels([str(w) if w in (16, 64, 256, 1024) else "" for w in Ws]); a_.minorticks_off()
        a_.set_xlabel("window $W$"); a_.set_ylabel(lab); a_.set_title(ttl)
        if k != "T0": a_.set_yscale("log")
    # what a transition would look like: Kac-chain growth exponent of the peak susceptibility, drawn from the W=16 point
    y16 = fss[Ws[0]]["rec"]["chi"][0]; sk = S["kac_ref"]["slope"]
    ax[3].plot(Ws, [y16 * (W / Ws[0]) ** sk for W in Ws], color=INK2, lw=0.8, ls="--", label=f"Kac chain, $W^{{{sk:.2f}}}$")
    ax[3].legend(fontsize=5.5, loc="upper left", handlelength=1.5)
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    ax[2].yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2])); ax[2].yaxis.set_major_formatter(FixedFormatter(["0.05", "0.1", "0.2"]))
    ax[3].yaxis.set_major_locator(FixedLocator([10, 30, 100, 300])); ax[3].yaxis.set_major_formatter(FixedFormatter(["10", "30", "100", "300"]))
    ax[2].set_ylim(0.04, 0.25)
    for a_ in ax[2:]: a_.yaxis.set_minor_formatter(NullFormatter())
    for a_ in ax: a_.grid(True, which="major")
    fig.tight_layout(pad=0.3, w_pad=0.5); fig.savefig(OUTF + "fig_pretrained_window.pdf"); fig.savefig(FIG + "preview_fig_pw.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ robustness of thermalization
def slope(t, y, lo, hi):
    s = (t >= lo) & (t < hi) & (y > 0)
    return float(np.polyfit(np.log(t[s]), np.log(y[s]), 1)[0])
def ratio_ci(K, T, lo, hi, B=1000):
    t = np.arange(64, 64 + K.shape[1]); hi = min(hi, t[-1] + 1); n = len(K); v = []
    for _ in range(B):
        ix = rng.integers(0, n, n); v.append(slope(t, K[ix].mean(0), lo, hi) / slope(t, T[ix].mean(0), lo, hi))
    return [slope(t, K.mean(0), lo, hi) / slope(t, T.mean(0), lo, hi), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def summary(K, T):
    t = np.arange(64, 64 + K.shape[1])
    return dict(n=int(len(K)), horizon=int(t[-1] + 1), cum=float(K.sum(1).mean()), cum_se=float(K.sum(1).std() / np.sqrt(len(K))),
                fkl=float(K.mean(0)[t >= 256].sum() / K.mean(0).sum()), ftv=float(T.mean(0)[t >= 256].sum() / T.mean(0).sum()),
                kl=slope(t, K.mean(0), 256, 512), tv=slope(t, T.mean(0), 256, 512),
                ratio=ratio_ci(K, T, 128, 1024), ratio_windows=[ratio_ci(K, T, lo, hi, 1)[0] for lo, hi in [(85, 683), (128, 1024), (192, 1536)]])
R = {}
for tag, kf in [("gut_gpt2", "gut_gpt2"), ("gut_pythia-160m", "gut_pythia-160m")]:
    if os.path.exists(H + kf + "_KL.npy"):
        R[tag] = summary(np.load(H + kf + "_KL.npy"), np.load(H + kf + "_TV.npy"))
for name in ["gpt2", "pythia-70m", "pythia-160m", "Qwen2.5-0.5B"]:
    R["brown_" + name] = summary(np.load(H + f"e1_{name}_KL.npy"), np.load(H + f"e1_{name}_TV.npy"))
if os.path.exists(H + "more2_Qwen2.5-0.5B_KL.npy"):
    K2 = np.load(H + "more2_Qwen2.5-0.5B_KL.npy"); T2 = np.load(H + "more2_Qwen2.5-0.5B_TV.npy")
    K1 = np.load(H + "e1_Qwen2.5-0.5B_KL.npy")[:, :K2.shape[1]]; T1 = np.load(H + "e1_Qwen2.5-0.5B_TV.npy")[:, :K2.shape[1]]
    R["qwen_new8_2048"] = summary(K2, T2)
    R["qwen_all12_2048"] = summary(np.concatenate([K1, K2]), np.concatenate([T1, T2]))
S["robust"] = R
for k, v in R.items(): print(k, {a: (np.round(b, 3).tolist() if isinstance(b, (list, float)) else b) for a, b in v.items()})
json.dump(S, open(RES_THEORY + "fss_summary.json", "w"), indent=1)
