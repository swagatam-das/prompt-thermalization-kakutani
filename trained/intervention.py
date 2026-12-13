"""Multiplicative length scaling at inference (Appendix B, Fig. 8): the scores of the trained
standard decoder are multiplied by 1 + c ln i, with the same c in every head, for
c in {0, 0.05, 0.1, 0.2, 0.4}; 8 prompt pairs x 4 continuations (evaluate.e1 defaults).
Needs checkpoints/std.pkl. Writes results/trained/interv.json, interv_c*_KL.npy and
figures/fig_intervention.pdf.

    python trained/intervention.py           # run and plot
    python trained/intervention.py plot      # plot from saved results"""
import json
import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import CKPT, RES_TRAINED, FIG, THEORY_SRC  # noqa: E402

CS = [0.0, 0.05, 0.1, 0.2, 0.4]


def run():
    import evaluate as ev
    std = pickle.load(open(CKPT + "std.pkl", "rb"))
    res = {}
    for c in CS:
        if c == 0:
            v = "std"
        else:
            p = dict(std, layers=[dict(l, ss=np.full(ev.H, np.log(np.expm1(c)), np.float32)) for l in std["layers"]])
            pickle.dump(p, open(CKPT + "interv.pkl", "wb"))
            v = "interv"
        KL, TV, OSC = ev.e1(v)
        t = np.arange(64, 64 + KL.shape[1])
        tail = lambda lo: KL[:, t >= lo].sum(1)
        res[str(c)] = dict(nll=ev.model_stats(v)["val_nll"], cum=float(KL.sum(1).mean()),
                           tail256=float(tail(256).mean()), tail256_se=float(tail(256).std() / np.sqrt(len(KL))),
                           tail512=float(tail(512).mean()), tail512_se=float(tail(512).std() / np.sqrt(len(KL))))
        np.save(f"{RES_TRAINED}interv_c{c}_KL.npy", KL)
        print(c, res[str(c)], flush=True)
    json.dump(res, open(RES_TRAINED + "interv.json", "w"), indent=1)


def plot():
    exec(open(THEORY_SRC + "analyze_rev.py").read().split("rng = np.random")[0], globals())   # shared style
    res = json.load(open(RES_TRAINED + "interv.json"))
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.7))
    seq = ["#a3cbf6", "#6eaaee", "#3f86e0", "#1f63c0", "#0b2a5c"]
    for col, c in zip(seq, CS):
        KL = np.load(f"{RES_TRAINED}interv_c{c}_KL.npy"); t = np.arange(64, 64 + KL.shape[1]); y = KL.mean(0)
        e = np.unique(np.geomspace(t[0], t[-1] + 1, 24).astype(int))
        mid = [np.sqrt(a * b) for a, b in zip(e[:-1], e[1:]) if ((t >= a) & (t < b)).any()]
        val = [y[(t >= a) & (t < b)].mean() for a, b in zip(e[:-1], e[1:]) if ((t >= a) & (t < b)).any()]
        ax[0].loglog(mid, val, color=col, lw=1, label=f"$c={c}$")
    ax[0].set_xlabel("context length $t$"); ax[0].set_ylabel("per-step KL (nats)"); ax[0].set_title("(a) prompt influence")
    ax[0].set_ylim(3e-6, 3); ax[0].legend(fontsize=5.5, frameon=False, loc="lower left", handlelength=1.2, ncol=2, columnspacing=0.6)
    y = [res[str(c)]["tail512"] for c in CS]; se = [res[str(c)]["tail512_se"] for c in CS]
    ax[1].errorbar(CS, y, yerr=se, color=CAT[0], marker="o", ms=3, lw=1, capsize=1.5)
    offs = [(5, -8), (5, -6), (-20, 4), (-20, 4), (-20, 2)]   # label positions clear of the line
    for (c, yy), o in zip(zip(CS, y), offs):
        ax[1].annotate(f"{res[str(c)]['nll']:.2f}", (c, yy), textcoords="offset points", xytext=o, fontsize=5.5, color=INK2)
    ax[1].set_yscale("log"); ax[1].set_xlabel("$c$"); ax[1].set_ylabel("KL after $t=512$ (nats)"); ax[1].set_title("(b) late influence")
    for a in ax: a.grid(True, which="major")
    fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(FIG + "fig_intervention.pdf"); fig.savefig(FIG + "preview_fig_intervention.png", dpi=200)


if __name__ == "__main__":
    if sys.argv[1:] != ["plot"]:
        run()
    plot()
