#!/usr/bin/env python3
"""Tables for the poster demonstrations (exp/run_demo.py) and the numbers the poster quotes.

Reads results/raw/D-*/ and, for the sanity checks, results/raw/E1 and E4 when present. Writes to
results/summary/:
  demo_w1_runs.csv, demo_w1.md   weakness 1: mean prediction / mean target against theory, and R²
                                 as coded against R² with lr applied at prediction, per dataset x lr
  demo_w2_count.md               weakness 2(a): FIMTDD training calls per instance, both nestings
  demo_w2_repeat.md              weakness 2(b): Oza(Sgbt) against Oza(RepeatByWeight(Sgbt))
  demo_w2_profile.md             weakness 2(c): share of CPU samples per method
  poster_numbers.json            every demonstration number used on the poster, with its source runs

R² from the prediction files is the textbook 1 - SSE/SST over the whole stream, computed from the
predictions MOA prints (3 decimals). MOA's own adjusted R² of the same run is listed beside it.

Usage: python3 exp/summarize_demo.py [--results results]
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

S = 10  # boosting steps in Sgb(Oza) (10, 10)


def theory_ratio(lr):
    """Prediction / target if every boosting step fitted its target exactly (spec K-2)."""
    return sum((1 - lr) ** s for s in range(S))


def records(results, exp):
    out = []
    for path in sorted((results / "raw" / exp).glob("*/*/*/record.json")):
        record = json.loads(path.read_text())
        if record.get("status") == "completed":
            record["_path"] = str(path.parent)
            out.append(record)
    return out


def reference_r2(results, exp, dataset, method, seed):
    path = results / "raw" / exp / dataset / method / f"seed={seed}" / "record.json"
    if path.is_file():
        record = json.loads(path.read_text())
        return record.get("r2") if record.get("status") == "completed" else None
    return None


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def fmt(value, digits=3):
    return "–" if value is None else f"{value:.{digits}f}"


def lr_of(method):
    return float(method.split("_")[2])


def w1(results, out, numbers):
    runs = records(results, "D-W1")
    if not runs:
        return
    rows = []
    for r in runs:
        d = r.get("demo") or {}
        e4 = reference_r2(results, "E4", r["dataset"], r["method_key"], r["seed"])
        rows.append({"dataset": r["dataset"], "lr": lr_of(r["method_key"]), "seed": r["seed"],
                     "ratio": d.get("ratio_mean_prediction_to_mean_target"), "theory_ratio": theory_ratio(lr_of(r["method_key"])),
                     "r2_adj_moa": r["r2"], "r2_as_coded": d.get("r2_as_coded"), "r2_lr_at_prediction": d.get("r2_lr_at_prediction"),
                     "e4_r2_adj_same_run": e4, "run": r["_path"]})
    with (out / "demo_w1_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cells = defaultdict(list)
    for row in rows:
        cells[(row["dataset"], row["lr"])].append(row)
    lines = ["# Weakness 1 (K-2): learning rate at prediction", "",
             "Sgb(Oza) (10, 10), 75 % features, the authors' E4 learner string; mean over the seeds run.",
             "Ratio = mean prediction / mean target; theory = 1 + (1-lr) + ... + (1-lr)^9.",
             "R² as coded and with lr at prediction are recomputed from the same predictions.", "",
             "| Dataset | lr | Seeds | Ratio | Theory | R̄² MOA | R² as coded | R² with lr at prediction | Max abs(R̄² − E4 same run) |",
             "|---|---|---|---|---|---|---|---|---|"]
    by_lr = defaultdict(list)
    for (dataset, lr), group in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        diffs = [abs(g["r2_adj_moa"] - g["e4_r2_adj_same_run"]) for g in group if g["e4_r2_adj_same_run"] is not None]
        cell = {k: mean(g[k] for g in group) for k in ("ratio", "r2_adj_moa", "r2_as_coded", "r2_lr_at_prediction")}
        by_lr[lr].append(cell)
        lines.append(f"| {dataset} | {lr:g} | {len(group)} | {fmt(cell['ratio'])} | {fmt(theory_ratio(lr))} | "
                     f"{fmt(cell['r2_adj_moa'])} | {fmt(cell['r2_as_coded'])} | {fmt(cell['r2_lr_at_prediction'])} | "
                     f"{fmt(max(diffs), 2) if diffs else 'no E4 run'} |")
    lines += ["", "| lr | Datasets | Mean ratio | Theory | Mean R² as coded | Mean R² with lr at prediction |", "|---|---|---|---|---|---|"]
    summary = {}
    for lr, group in sorted(by_lr.items()):
        summary[f"{lr:g}"] = {
            "datasets": len(group), "mean_ratio": mean(g["ratio"] for g in group), "theory_ratio": theory_ratio(lr),
            "mean_r2_as_coded": mean(g["r2_as_coded"] for g in group),
            "mean_r2_lr_at_prediction": mean(g["r2_lr_at_prediction"] for g in group)}
        s = summary[f"{lr:g}"]
        lines.append(f"| {lr:g} | {len(group)} | {fmt(s['mean_ratio'])} | {fmt(s['theory_ratio'])} | "
                     f"{fmt(s['mean_r2_as_coded'])} | {fmt(s['mean_r2_lr_at_prediction'])} |")
    (out / "demo_w1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["D-W1"] = {"per_lr": summary, "runs": len(rows), "source": "results/raw/D-W1, results/summary/demo_w1_runs.csv"}


def w2_count(results, out, numbers):
    runs = records(results, "D-W2count")
    if not runs:
        return
    lines = ["# Weakness 2(a) (K-3): FIMTDD training calls per instance", "",
             "FIMTDD replaced by CountingFIMTDD (java/src), otherwise the authors' E1 learner strings.", "",
             "| Dataset | Method | Seed | Calls per instance | Theory | Calls with weight ≠ 1 | R̄² | E1 R̄² same seed |",
             "|---|---|---|---|---|---|---|---|"]
    items = []
    for r in runs:
        d = r.get("demo") or {}
        e1 = reference_r2(results, "E1", r["dataset"], r["method_key"], r["seed"])
        share = d["calls_weight_not_1"] / d["learn_calls"] if d.get("learn_calls") else None
        lines.append(f"| {r['dataset']} | {r['method_key']} | {r['seed']} | {fmt(d.get('learn_calls_per_instance'), 2)} | "
                     f"{fmt(d.get('theory_calls_per_instance'), 2)} | {fmt(share and 100 * share, 1)} % | {fmt(r['r2'], 4)} | {fmt(e1, 4)} |")
        items.append({"dataset": r["dataset"], "method": r["method_key"], "seed": r["seed"],
                      "calls_per_instance": d.get("learn_calls_per_instance"), "share_weight_not_1": share,
                      "r2": r["r2"], "e1_r2": e1, "run": r["_path"]})
    (out / "demo_w2_count.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["D-W2a"] = {"theory_calls_per_instance": 10 * 10 * (1 - math.exp(-1)), "runs": items}


def w2_repeat(results, out, numbers):
    runs = records(results, "D-W2repeat")
    if not runs:
        return
    by = {(r["dataset"], r["method_key"], r["seed"]): r for r in runs}
    base, wrapped = "Oza(SGBT(FIRTDD))", "Oza(RepeatByWeight(SGBT(FIRTDD)))"
    lines = ["# Weakness 2(b) (K-3, [ADAPT] ablation): Oza(Sgbt) learning each instance k times", "",
             "Wall time ratio and R̄² difference are paired by seed (same machine, same batch, runs alternated).",
             "If repeated training were the cost of Bag(Sgbt) (paper p. 14), the wrapped variant would be the slow one;",
             "the expected extra training is E[k | k > 0] = 1/(1 - 1/e) ≈ 1.58.", "",
             "| Dataset | Seeds | Wall Oza(Sgbt) s | Wall repeat-k s | Ratio | R̄² Oza(Sgbt) | R̄² repeat-k | Δ R̄² |",
             "|---|---|---|---|---|---|---|---|"]
    table = {}
    for dataset in sorted({k[0] for k in by}):
        pairs = [(by[(dataset, base, s)], by[(dataset, wrapped, s)]) for s in sorted({k[2] for k in by})
                 if (dataset, base, s) in by and (dataset, wrapped, s) in by]
        if not pairs:
            continue
        ratio = mean(w["moa_wall_seconds"] / b["moa_wall_seconds"] for b, w in pairs)
        delta = mean(w["r2"] - b["r2"] for b, w in pairs)
        table[dataset] = {"seeds": len(pairs), "wall_base": mean(b["moa_wall_seconds"] for b, _ in pairs),
                          "wall_repeat": mean(w["moa_wall_seconds"] for _, w in pairs), "ratio": ratio,
                          "r2_base": mean(b["r2"] for b, _ in pairs), "r2_repeat": mean(w["r2"] for _, w in pairs), "delta_r2": delta}
        t = table[dataset]
        lines.append(f"| {dataset} | {len(pairs)} | {fmt(t['wall_base'], 1)} | {fmt(t['wall_repeat'], 1)} | {fmt(ratio, 2)} | "
                     f"{fmt(t['r2_base'])} | {fmt(t['r2_repeat'])} | {fmt(delta, 3)} |")
    (out / "demo_w2_repeat.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["D-W2b"] = {"per_dataset": table, "source": "results/raw/D-W2repeat"}


FAMILIES = {  # method names (class.method) whose inclusive share is reported
    "FIMTDD training": "moa.classifiers.trees.FIMTDD.trainOnInstanceImpl",
    "FIMTDD prediction": "moa.classifiers.trees.FIMTDD.getVotesForInstance",
    "SGBT sub-instance building": "moa.classifiers.meta.StreamingGradientBoostedTrees.getSubInstance",
    "Instance copies": "com.yahoo.labs.samoa.instances.InstanceImpl.copy",
    "OzaBag member training": "moa.classifiers.meta.OzaBag.trainClassifierOnInstance",
}


def w2_profile(results, out, numbers):
    runs = records(results, "D-W2profile")
    if not runs:
        return
    lines = ["# Weakness 2(c): where the CPU time goes (Java Flight Recorder)", "",
             "Share of execution samples with the method anywhere on the stack (inclusive).", "",
             "| Dataset | Method | Wall s | " + " | ".join(FAMILIES) + " |", "|---|---|---|" + "---|" * len(FAMILIES)]
    found = {}
    for r in runs:
        path = Path(r["_path"]) / "profile_top.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            share = {row["method"]: float(row["total_share"]) for row in csv.DictReader(handle)}
        values = {name: share.get(method, 0.0) for name, method in FAMILIES.items()}
        found[f"{r['dataset']}|{r['method_key']}"] = values
        lines.append(f"| {r['dataset']} | {r['method_key']} | {fmt(r['moa_wall_seconds'], 1)} | "
                     + " | ".join(f"{100 * v:.0f} %" for v in values.values()) + " |")
    lines += ["", "Full per-method tables: profile_top.csv in each run folder."]
    (out / "demo_w2_profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    numbers["D-W2c"] = found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    out = args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    numbers = {}
    for step in (w1, w2_count, w2_repeat, w2_profile):
        step(args.results, out, numbers)
    path = out / "poster_numbers.json"
    old = json.loads(path.read_text()) if path.is_file() else {}
    old.update(numbers)
    path.write_text(json.dumps(old, indent=1), encoding="utf-8")
    print("Demonstration tables in", out, "-", ", ".join(numbers) or "no demonstration runs yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
