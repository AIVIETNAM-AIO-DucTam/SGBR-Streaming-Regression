#!/usr/bin/env python3
"""Log the results to a public Weights & Biases project, so every number on the poster can cite a run.

Two kinds of W&B runs, kept apart by tags:
  per-run   (--what runs)     one W&B run per MOA run folder (results/raw/<exp>/<dataset>/<method>/seed=<s>):
                              config = the exact command, seed, commit, jar and dataset digests;
                              summary = R̄², wall time, peak memory, and the demonstration statistics.
  summaries (--what summary)  one W&B run per experiment with every run as a table, plus the files in
                              results/summary/ (tables and poster_numbers.json) as an artifact. The poster's
                              aggregate numbers (means, correlations) cite these.
Tags: "reproduction" for E1-E5, "demonstration" plus "demo-w1" / "demo-w2" for D-*.

What has been logged is kept in results/wandb_ledger.json (key -> run URL), so an interrupted upload
continues where it stopped and the ledger is the list of links to cite. Ledgers from other machines,
unpacked as results/wandb_ledger_<host>_<date>.json, are merged in first, so several people can upload
their own runs and the runs are not uploaded twice. Only records with status
"completed" are logged.

Setup once: pip install wandb && wandb login   (in ~/sgbr/venv; the project must be public)
Usage:
  python3 exp/log_wandb.py --project sgbr-reproduction --entity <team> --what summary
  python3 exp/log_wandb.py --project sgbr-reproduction --entity <team> --what runs --exp D-W1 D-W2count
Test without an account: WANDB_MODE=offline python3 exp/log_wandb.py ... (nothing is uploaded)
"""

import argparse
import fcntl
import json
from pathlib import Path

DEMO_TAGS = {"D-W1": ["demonstration", "demo-w1"], "D-W2count": ["demonstration", "demo-w2"],
             "D-W2repeat": ["demonstration", "demo-w2"], "D-W2profile": ["demonstration", "demo-w2"]}
SUMMARY_KEYS = ("r2", "moa_wall_seconds", "external_wall_seconds", "peak_rss_bytes", "processed_instances")
CONFIG_KEYS = ("exp", "dataset", "method_key", "seed", "command_line", "upstream_commit", "jar_sha256",
               "dataset_sha256", "config_sha256", "demo_sources_sha256", "xmx", "paper_xmx", "concurrency",
               "cpu_model", "host", "started_at", "finished_at")


def tags_for(exp):
    return DEMO_TAGS.get(exp, ["reproduction"]) + [exp]


def load_records(results, exps):
    for exp in exps:
        for path in sorted((results / "raw" / exp).glob("*/*/*/record.json")):
            record = json.loads(path.read_text())
            if record.get("status") == "completed":
                yield path.parent, record


def flatten(prefix, value, out):
    """{"a": {"b": 1}} -> {"<prefix>a.b": 1}"""
    for key, item in value.items():
        if isinstance(item, dict):
            flatten(f"{prefix}{key}.", item, out)
        else:
            out[f"{prefix}{key}"] = item
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True)
    parser.add_argument("--entity", help="W&B team or user name owning the public project")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--what", choices=["summary", "runs"], default="summary")
    parser.add_argument("--exp", nargs="+", help="Default: every results/raw/* folder")
    args = parser.parse_args(argv)
    import wandb  # imported here so --help works without it

    exps = args.exp or sorted(p.name for p in (args.results / "raw").iterdir() if p.is_dir())
    ledger_path = args.results / "wandb_ledger.json"
    ledger = {}
    # Ledgers packed on other machines (exp/run_demo.py pack) are merged in, so their runs are not
    # uploaded twice and results/wandb_ledger.json ends up with every link.
    for path in sorted(args.results.glob("wandb_ledger_*.json")) + [ledger_path]:
        if path.is_file():
            ledger.update({k: v for k, v in json.loads(path.read_text()).items()
                           if str(v).startswith("http") or k not in ledger})

    def remember(key, run):
        """Add one link. Two uploads may run at once (e.g. E1-E5 and D-*), so the file is locked,
        re-read and merged before it is written."""
        ledger[key] = run.url if getattr(run, "url", None) else f"offline:{run.id}"
        with open(ledger_path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {}
            current.update({k: v for k, v in ledger.items() if str(v).startswith("http") or k not in current})
            ledger.update(current)
            ledger_path.write_text(json.dumps(current, indent=1, sort_keys=True))

    if args.what == "runs":
        for folder, record in load_records(args.results, exps):
            key = str(folder.relative_to(args.results))
            if str(ledger.get(key, "")).startswith("http"):  # offline test runs are logged again online
                continue
            name = f"{record['exp']}/{record['dataset']}/{record['method_key']}/seed={record['seed']}"
            run = wandb.init(project=args.project, entity=args.entity, name=name, group=record["exp"],
                             job_type="moa-run", tags=tags_for(record["exp"]), reinit=True,
                             config={k: record.get(k) for k in CONFIG_KEYS})
            summary = {k: record.get(k) for k in SUMMARY_KEYS}
            summary.update(flatten("demo.", record.get("demo") or {}, {}))
            run.summary.update({k: v for k, v in summary.items() if v is not None})
            run.finish()
            remember(key, run)
            print("logged", name)
    else:
        summary_dir = args.results / "summary"
        for exp in exps:
            key = f"summary/{exp}"
            rows = [(str(folder.relative_to(args.results)), r) for folder, r in load_records(args.results, [exp])]
            if not rows:
                continue
            run = wandb.init(project=args.project, entity=args.entity, name=f"{exp} summary", group=exp,
                             job_type="summary", tags=tags_for(exp) + ["summary"], reinit=True,
                             config={"exp": exp, "runs": len(rows), "upstream_commit": rows[0][1].get("upstream_commit")})
            demo_keys = sorted({k for _, r in rows for k in flatten("demo.", r.get("demo") or {}, {})})
            columns = ["folder", "dataset", "method", "seed", *SUMMARY_KEYS, *demo_keys, "per_run_url"]
            table = wandb.Table(columns=columns)
            for folder, r in rows:
                demo = flatten("demo.", r.get("demo") or {}, {})
                table.add_data(folder, r["dataset"], r["method_key"], r["seed"], *[r.get(k) for k in SUMMARY_KEYS],
                               *[demo.get(k) for k in demo_keys], ledger.get(folder))
            run.log({"runs": table})
            if summary_dir.is_dir():
                artifact = wandb.Artifact(f"{exp}-summary", type="results")
                for path in sorted(summary_dir.iterdir()):
                    if path.is_file():
                        artifact.add_file(str(path))
                run.log_artifact(artifact)
            run.finish()
            remember(key, run)
            print("logged", key, len(rows), "runs")
    print("ledger:", ledger_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
