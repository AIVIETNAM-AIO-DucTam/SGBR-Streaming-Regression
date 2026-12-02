#!/usr/bin/env python3
"""Figures and numbers for the course poster (A2, Vietnamese labels, the deck's colours).

From the reproduction runs (no new runs needed):
  poster_w1.png    weakness 1 (spec K-2): left, prediction / target = 1 + (1-lr) + ... + (1-lr)^9 against lr;
                   middle and right, E4 R̄² against R² = 1 - (c-1)^2 (1 + mu^2/sigma^2), which uses only the
                   target's mean and standard deviation (lr 0.5 and 1.5, 75 % features)
  poster_w2.png    weakness 2 (spec K-3): wall time Oza(Sgbt) / Sgb(Oza) per dataset, E1 against paper Tab. 4
From the demonstrations (exp/run_demo.py), when they have run:
  poster_d_w1.png  R² as coded against R² with lr applied at prediction, per dataset and lr
  poster_d_w2.png  Oza(Sgbt) against Oza(RepeatByWeight(Sgbt)): wall time ratio and R̄² change per dataset
The statistics behind the first two figures go to results/summary/poster_numbers.json ("K2_E4", "K3_E1").

Usage: python3 exp/plot_poster.py [--results results] [--out results/figures/poster]
"""

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.dont_write_bytecode = True
import run_matrix as rm  # noqa: E402
from summarize_e1 import DATASETS, TAB4  # noqa: E402

FONT = "DejaVu Sans"
for folder in (Path("/mnt/c/Windows/Fonts"), Path("/usr/share/fonts/truetype/msttcorefonts")):
    if (folder / "arial.ttf").is_file():
        for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf"):
            if (folder / name).is_file():
                font_manager.fontManager.addfont(str(folder / name))
        FONT = "Arial"
        break
GREEN, ORANGE, NAVY = "#01BF63", "#E07A2F", "#1F2A44"
INK, MUTED, GRID, AXIS = "#110E06", "#555555", "#E3E3E3", "#9A9A9A"
plt.rcParams.update({"font.family": FONT, "font.size": 17, "text.color": INK, "axes.labelcolor": MUTED,
                     "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 14,
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY, "savefig.dpi": 200, "savefig.transparent": True,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
SHORT = {"FriedmanGra": "FrGra", "FriedmanGsg": "FrGsg", "FriedmanLea": "FrLea", "MetroTraffic": "Metro",
         "ailerons": "ailer", "elevators": "elev", "NZEnergy": "NZEn", "DemandF": "DemF"}
S = 10


def c(lr):
    return sum((1 - lr) ** s for s in range(S))


def target_stats(path):
    """Mean and standard deviation of the last attribute of an ARFF file."""
    n, total, squares, data = 0, 0.0, 0.0, False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("%"):
                continue
            if not data:
                data = text.lower().startswith("@data")
                continue
            value = float(text.rsplit(",", 1)[1])
            n, total, squares = n + 1, total + value, squares + value * value
    mu = total / n
    return mu, math.sqrt(squares / n - mu * mu)


def completed(results, exp):
    for path in (results / "raw" / exp).glob("*/*/*/record.json"):
        record = json.loads(path.read_text())
        if record.get("status") == "completed":
            yield record


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)
    print("wrote", out / name)


def fig_w1(results, out, data, numbers):
    e4 = defaultdict(list)
    for r in completed(results, "E4"):
        lr, features = r["method_key"].split("_")[2:4]
        e4[(r["dataset"], float(lr), features.split("(")[0])].append(r["r2"])
    if not e4:
        print("skip poster_w1.png (no E4 runs)")
        return
    stats = {d: target_stats(data.get(d)[0]) for d in sorted({k[0] for k in e4})}

    def pairs(lr, features):
        out_ = []
        for d, (mu, sigma) in stats.items():
            if (d, lr, features) in e4:
                out_.append((d, 1 - (c(lr) - 1) ** 2 * (1 + (mu / sigma) ** 2), st.fmean(e4[(d, lr, features)])))
        return out_

    numbers["K2_E4"] = {"target_mean_sd": {d: list(v) for d, v in stats.items()}}
    for lr in (0.5, 1.5):
        for features in ("25", "75", "100"):
            p = pairs(lr, features)
            if len(p) > 2:
                numbers["K2_E4"][f"lr{lr:g}_f{features}"] = {
                    "datasets": len(p), "pearson_r": st.correlation([x[1] for x in p], [x[2] for x in p]),
                    "mean_abs_error": st.fmean(abs(x[1] - x[2]) for x in p),
                    "measured_below_theory": sum(x[2] < x[1] for x in p)}
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.9), gridspec_kw={"width_ratios": [1, 1.12, 1.12]})
    fig.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.2, wspace=0.42)
    ax = axes[0]
    xs = [0.05 + i * 0.005 for i in range(381)]
    ax.plot(xs, [c(x) for x in xs], color=NAVY, lw=2.2)
    ax.axhline(1, color=AXIS, lw=1.1, ls="--")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for lr, col, mk, xy in ((0.5, ORANGE, "o", (0.62, 2.75)), (1.0, GREEN, "D", (1.05, 1.6)), (1.5, NAVY, "s", (1.08, 0.18))):
        ax.plot([lr], [c(lr)], mk, ms=9, color=col, mec="white", mew=1.3, zorder=3)
        ax.annotate(f"×{c(lr):.2f}", (lr, c(lr)), xy, fontsize=14, color=INK, arrowprops=dict(arrowstyle="-", color=AXIS, lw=1))
    ax.set_xlabel("learning rate")
    ax.set_ylim(0, 4.2)
    ax.set_xlim(0, 2)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xticklabels(["0", ".5", "1", "1.5", "2"])
    ax.set_title("ŷ / y lý thuyết (S = 10)", loc="left")
    for ax, lr, mk, lim, labels in ((axes[1], 0.5, "o", (-18.5, 0.5), {"hyperA", "abalone", "MetroTraffic"}),
                                    (axes[2], 1.5, "s", (-1.6, 1.0), {"hyperA", "bike", "elevators"})):
        p = pairs(lr, "75")
        for d, theory, measured in p:
            ax.plot([theory], [measured], mk, ms=9, color=ORANGE if lr == 0.5 else NAVY, mec="white", mew=1.1, zorder=3)
            if d in labels:
                ax.annotate(SHORT.get(d, d), (theory, measured), (-34, 4) if d == "bike" else (5, -16),
                            textcoords="offset points", fontsize=13, color=MUTED)
        ax.plot(lim, lim, color=AXIS, ls="--", lw=1.1, zorder=1)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if lr == 1.5:
            ax.set_xticks([-1, -0.5, 0, 0.5])
            ax.set_xticklabels(["−1", "−.5", "0", ".5"])
        r = st.correlation([x[1] for x in p], [x[2] for x in p]) if len(p) > 2 else float("nan")
        ax.set_title(f"lr {lr:g} · r = {r:.3f}", loc="left")
        ax.set_xlabel("R² theo công thức")
    axes[1].set_ylabel("R²adj đo (E4)", labelpad=2)
    axes[2].text(0.97, 0.04, "y = x", transform=axes[2].transAxes, ha="right", fontsize=12, color=MUTED)
    save(fig, out, "poster_w1.png")


def fig_w2(results, out, numbers):
    wall = defaultdict(list)
    for r in completed(results, "E1"):
        wall[(r["method_key"], r["dataset"])].append(r["moa_wall_seconds"])
    rows = []
    for d in DATASETS:
        a, b = wall.get(("Oza(SGBT(FIRTDD))", d)), wall.get(("SGBT(Oza(FIRTDD))", d))
        if a and b:
            i = DATASETS.index(d)
            rows.append((d, st.fmean(a) / st.fmean(b), TAB4["Oza(Sgbt)"][i] / TAB4["Sgb(Oza)"][i]))
    if not rows:
        print("skip poster_w2.png (no E1 runs of both nestings)")
        return
    rows.sort(key=lambda t: t[1])
    numbers["K3_E1"] = {d: {"ours": o, "paper_tab4": p} for d, o, p in rows}
    fig, ax = plt.subplots(figsize=(9.5, 3.7))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.85, bottom=0.22)
    x = range(len(rows))
    ax.axhline(1, color=AXIS, ls="--", lw=1.3)
    ax.text(len(rows) - 0.6, 1.08, "×1: chi phí ngang nhau", ha="right", va="bottom", fontsize=14, color=MUTED)
    ax.plot(x, [t[2] for t in rows], "o", ms=13, mfc="none", mec=ORANGE, mew=2.2, label="bài (Tab. 4)")
    ax.plot(x, [t[1] for t in rows], "D", ms=10, color=GREEN, mec="white", mew=1.2, label="nhóm (E1, TB 5 seed)")
    ax.set_xticks(list(x))
    ax.set_xticklabels([SHORT.get(t[0], t[0]) for t in rows], rotation=40, ha="right", fontsize=14)
    ax.set_ylabel("Oza(Sgbt) / Sgb(Oza)")
    ax.set_ylim(0, 4.8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, fontsize=15, handletextpad=0.3, bbox_to_anchor=(0, 1.2))
    save(fig, out, "poster_w2.png")


def fig_d_w1(results, out):
    cells = defaultdict(list)
    for r in completed(results, "D-W1"):
        d = r.get("demo") or {}
        cells[(r["dataset"], float(r["method_key"].split("_")[2]))].append((d.get("r2_as_coded"), d.get("r2_lr_at_prediction")))
    if not cells:
        print("skip poster_d_w1.png (no D-W1 runs)")
        return
    lrs = sorted({k[1] for k in cells})
    datasets = sorted({k[0] for k in cells})
    fig, axes = plt.subplots(1, len(lrs), figsize=(9.5, 3.9), sharey=False, squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.84, bottom=0.2, wspace=0.35)
    for ax, lr in zip(axes[0], lrs):
        for i, d in enumerate(datasets):
            if (d, lr) not in cells:
                continue
            coded = st.fmean(v[0] for v in cells[(d, lr)])
            fixed = st.fmean(v[1] for v in cells[(d, lr)])
            ax.plot([coded, fixed], [i, i], color=GRID, lw=2, zorder=1)
            ax.plot([coded], [i], "o", ms=8, color=ORANGE, mec="white", zorder=3)
            ax.plot([fixed], [i], "D", ms=8, color=GREEN, mec="white", zorder=3)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(range(len(datasets)))
        ax.set_yticklabels([SHORT.get(d, d) for d in datasets] if ax is axes[0][0] else [], fontsize=12)
        ax.set_title(f"lr {lr:g}", loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=12)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="R² theo mã"),
                        plt.Line2D([], [], marker="D", ls="", color=GREEN, label="R² khi nhân lr lúc dự đoán")],
               loc="upper left", ncol=2, fontsize=14, bbox_to_anchor=(0.08, 1.0))
    save(fig, out, "poster_d_w1.png")


def fig_d_w2(results, out):
    runs = {(r["dataset"], r["method_key"], r["seed"]): r for r in completed(results, "D-W2repeat")}
    base, wrapped = "Oza(SGBT(FIRTDD))", "Oza(RepeatByWeight(SGBT(FIRTDD)))"
    rows = []
    for d in sorted({k[0] for k in runs}):
        pairs = [(runs[(d, base, s)], runs[(d, wrapped, s)]) for s in sorted({k[2] for k in runs})
                 if (d, base, s) in runs and (d, wrapped, s) in runs]
        if pairs:
            rows.append((d, st.fmean(w["moa_wall_seconds"] / b["moa_wall_seconds"] for b, w in pairs),
                         st.fmean(w["r2"] - b["r2"] for b, w in pairs)))
    if not rows:
        print("skip poster_d_w2.png (no D-W2repeat pairs)")
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.7))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.85, bottom=0.25, wspace=0.3)
    x = range(len(rows))
    names = [SHORT.get(t[0], t[0]) for t in rows]
    left.bar(x, [t[1] for t in rows], color=NAVY, width=0.6)
    left.axhline(1, color=AXIS, ls="--", lw=1.1)
    left.axhline(1 / (1 - math.exp(-1)), color=ORANGE, ls=":", lw=1.6)
    left.text(0.98, 1 / (1 - math.exp(-1)) + 0.04, "×1.58 nếu chi phí do lặp", ha="right", fontsize=12, color=ORANGE,
              transform=left.get_yaxis_transform())
    left.set_ylim(0, max(1.9, max(t[1] for t in rows) * 1.15))
    left.set_title("wall lặp k lần / Oza(Sgbt)", loc="left")
    right.bar(x, [t[2] for t in rows], color=GREEN, width=0.6)
    right.axhline(0, color=AXIS, lw=1)
    right.set_title("Δ R̄² (lặp k − Oza(Sgbt))", loc="left")
    for ax in (left, right):
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=13)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    save(fig, out, "poster_d_w2.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, help="Default: <results>/figures/poster")
    parser.add_argument("--toolchain", type=Path, default=Path.home() / "sgbr" / "toolchain.json")
    args = parser.parse_args(argv)
    out = args.out or args.results / "figures" / "poster"
    out.mkdir(parents=True, exist_ok=True)
    tools = json.loads(args.toolchain.read_text())
    data = rm.DataCache(Path(tools["upstream"]), args.toolchain.parent / "data")
    numbers_path = args.results / "summary" / "poster_numbers.json"
    numbers = json.loads(numbers_path.read_text()) if numbers_path.is_file() else {}
    fig_w1(args.results, out, data, numbers)
    fig_w2(args.results, out, numbers)
    fig_d_w1(args.results, out)
    fig_d_w2(args.results, out)
    numbers_path.parent.mkdir(parents=True, exist_ok=True)
    numbers_path.write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
