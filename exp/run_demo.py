#!/usr/bin/env python3
"""Poster demonstrations: experiments designed for the two weaknesses on the poster.

They run beside the reproduction, never instead of it. Each run uses the authors' own learner and
evaluator strings from the pinned configs; what is added is stated per demonstration and recorded in
every run's record.json. Results go to results/raw/D-*/, one folder per run, and finished runs are
skipped on rerun, so a laptop can stop and continue. Slices by --datasets or --seeds can run on
different machines; their folders merge by unpacking the archives from "pack" in one repository.

  w1          Weakness 1 (learning rate not applied at prediction, spec K-2). Sgb(Oza) (10, 10) with 75 %
              of the features, as in the authors' E4 config, at lr 0.25 / 0.5 / 1.0 / 1.5, plus MOA's
              own prediction output (-o). The summary compares mean prediction / mean target with the
              theory and recomputes R² with every prediction multiplied by lr. In the authors' SGBT the
              prediction is the unscaled sum of the step outputs, starting from 0, while training adds
              lr times each step output, so lr x (logged prediction) is exactly the prediction of the
              same trained model with lr applied at prediction time.
  w2-count    Weakness 2(a) (spec K-3). Sgb(Oza) and Oza(Sgbt) from the E1 config with FIMTDD replaced
              by CountingFIMTDD (java/src), which counts training calls and their weights and
              otherwise is FIMTDD. Theory: about 10 x 10 x (1 - 1/e) = 63.2 calls per instance for both.
  w2-repeat   Weakness 2(b) [ADAPT ablation]. Oza(Sgbt) from E1 against Oza(RepeatByWeight(Sgbt)),
              where each member learns an instance k times instead of once. Runs alternate between
              the two variants so laptop load affects both alike.
  w2-profile  Weakness 2(c). Sgb(Oza) and Oza(Sgbt) under Java Flight Recorder; profile_top.csv lists
              the share of CPU samples per method.
  build       Compile java/src into <work>/sgbrdemo/sgbrdemo.jar (done automatically when needed).
  pack        Put results/raw/D-* (and the W&B ledger, if any) into demo_results_<host>_<date>.tgz,
              to copy to another machine.

Usage (Linux or WSL, after exp/toolchain.py):
  python3 exp/run_demo.py w1 --datasets abalone bike --jobs 4
  python3 exp/run_demo.py w2-repeat --jobs 2
  python3 exp/run_demo.py w1 --status
"""

import argparse
import concurrent.futures as futures
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
import run_matrix as rm  # noqa: E402
from toolchain import UPSTREAM_COMMIT  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
JAVA_SRC = REPO / "java" / "src"
DEMO_PACKAGE = "moa.classifiers.sgbrdemo"
E4_BASE = "SGBT_10_0.5_75(Oza_10)"
SGB_OZA, OZA_SGBT = "SGBT(Oza(FIRTDD))", "Oza(SGBT(FIRTDD))"
E4_DATASETS = ["House8L", "MetroTraffic", "abalone", "ailerons", "bike", "elevators", "fried",
               "FriedmanGra", "FriedmanGsg", "FriedmanLea"]  # E4 without hyperA (about 50 min per run)
W2_DATASETS = ["abalone", "bike", "elevators", "ailerons", "House8L", "MetroTraffic"]
COUNTS = re.compile(r"SGBRDEMO_COUNTS (\{.*\})")


def log(message):
    rm.log(message)


# ------------------------------------------------------------------ demo jar
def source_digest():
    digest = hashlib.sha256()
    for path in sorted(JAVA_SRC.rglob("*.java")):
        digest.update(path.relative_to(JAVA_SRC).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_demo_jar(java, moa_jar, work):
    """Compile java/src against the pinned MOA jar. Rebuilt when the sources change."""
    out = work / "sgbrdemo"
    jar_path, stamp = out / "sgbrdemo.jar", out / "sources.sha256"
    digest = source_digest()
    if jar_path.is_file() and stamp.is_file() and stamp.read_text().strip() == digest:
        return jar_path, digest
    bin_dir = Path(java).parent
    classes = out / "classes"
    shutil.rmtree(classes, ignore_errors=True)
    classes.mkdir(parents=True)
    sources = [str(p) for p in sorted(JAVA_SRC.rglob("*.java"))]
    subprocess.run([str(bin_dir / "javac"), "-encoding", "UTF-8", "-cp", str(moa_jar), "-d", str(classes), *sources],
                   check=True)
    subprocess.run([str(bin_dir / "jar"), "cf", str(jar_path), "-C", str(classes), "."], check=True)
    stamp.write_text(digest + "\n")
    log(f"built {jar_path}")
    return jar_path, digest


# ------------------------------------------------------------------ learner strings
def config_learner(config, name):
    for entry in config["learners"]:
        if entry[0] == name:
            return entry[1], entry[2]
    raise KeyError(f"{name} is not in the authors' config")


def wrap_option(learner, target, wrapper):
    """Wrap the nested learner that starts with `target` inside `-l (...)` as `-l (wrapper -l (target ...))`."""
    start = learner.index(f"-l ({target}")
    open_at = start + 3
    depth = 0
    for i in range(open_at, len(learner)):
        depth += {"(": 1, ")": -1}.get(learner[i], 0)
        if depth == 0:
            return f"{learner[:open_at]}({wrapper} -l {learner[open_at:i + 1]}){learner[i + 1:]}"
    raise ValueError("Unbalanced parentheses in " + learner)


def lr_label(lr):
    """As in the E4 method names: 0.25, 0.5, 1.0, 1.5."""
    return "1.0" if lr == 1.0 else f"{lr:g}"


def make_cells(args, configs):
    """(exp, dataset, method, config_name, seed_flag, learner, seed, extra) in run order."""
    cells = []
    if args.demo == "w1":
        flag, base = config_learner(configs["E4"][0], E4_BASE)
        if " -L 0.5 " not in base:
            raise ValueError("Unexpected E4 learner string: " + base)
        for dataset in args.datasets or E4_DATASETS:
            for lr in args.lrs:
                learner = base.replace(" -L 0.5 ", f" -L {lr_label(lr)} ")
                method = f"SGBT_10_{lr_label(lr)}_75(Oza_10)"
                for seed in args.seeds:
                    cells.append(("D-W1", dataset, method, "E4", flag, learner, seed,
                                  {"task": " -o predictions.csv", "lr": lr}))
    elif args.demo == "w2-count":
        for dataset in args.datasets or ["abalone"]:
            for name in (SGB_OZA, OZA_SGBT):
                flag, base = config_learner(configs["E1"][0], name)
                learner = base.replace("(trees.FIMTDD ", f"({DEMO_PACKAGE}.CountingFIMTDD ")
                for seed in args.seeds:
                    cells.append(("D-W2count", dataset, name, "E1", flag, learner, seed, {}))
    elif args.demo == "w2-repeat":
        flag, base = config_learner(configs["E1"][0], OZA_SGBT)
        variants = [(OZA_SGBT, base),
                    ("Oza(RepeatByWeight(SGBT(FIRTDD)))",
                     wrap_option(base, "meta.StreamingGradientBoostedTrees", f"{DEMO_PACKAGE}.RepeatByWeight"))]
        for seed in args.seeds:
            for i, dataset in enumerate(args.datasets or W2_DATASETS):
                order = variants if (seed + i) % 2 == 0 else variants[::-1]  # alternate which variant goes first
                for name, learner in order:
                    cells.append(("D-W2repeat", dataset, name, "E1", flag, learner, seed, {}))
    elif args.demo == "w2-profile":
        for dataset in args.datasets or ["House8L"]:
            for name in (SGB_OZA, OZA_SGBT):
                flag, learner = config_learner(configs["E1"][0], name)
                for seed in args.seeds:
                    cells.append(("D-W2profile", dataset, name, "E1", flag, learner, seed,
                                  {"jvm": ["-XX:StartFlightRecording=settings=profile,dumponexit=true,filename=profile.jfr"]}))
    return cells


# ------------------------------------------------------------------ one run
def folder_of(results, cell):
    exp, dataset, method, *_, seed, _ = cell
    return results / "raw" / exp / dataset / method / f"seed={seed}"


def command_of(cell, args, configs):
    exp, dataset, method, config_name, flag, learner, seed, extra = cell
    config = configs[config_name][0]
    classpath = f"{args.jar}:{args.demo_jar}"
    command, paper_xmx = rm.build_command(config, learner, flag, seed, args.java, classpath, args.xmx, exit_on_oom=True)
    command[-1] += extra.get("task", "")
    at = command.index("moa.DoTask")
    command[at:at] = extra.get("jvm", [])
    return command, paper_xmx


def prediction_stats(path, lr):
    """Stream predictions.csv ('<prediction>,<target>' per line; MOA prints the prediction object first)."""
    n = 0
    sp = st = stt = 0.0
    sse_raw = sse_scaled = 0.0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            numbers = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|NaN|-?Infinity", line)
            if len(numbers) < 2:
                continue
            pred, true = float(numbers[-2]), float(numbers[-1])
            n += 1
            sp += pred
            st += true
            stt += true * true
            sse_raw += (true - pred) ** 2
            sse_scaled += (true - lr * pred) ** 2
    if not n:
        return None
    sst = stt - st * st / n
    return {"n": n, "mean_prediction": sp / n, "mean_target": st / n,
            "ratio_mean_prediction_to_mean_target": (sp / n) / (st / n) if st else None,
            "r2_as_coded": 1 - sse_raw / sst, "r2_lr_at_prediction": 1 - sse_scaled / sst}


def finish_w1(folder, cell, record):
    raw = folder / "predictions.csv"
    if not raw.is_file():
        return
    record["demo"] = prediction_stats(raw, cell[7]["lr"])
    with raw.open("rb") as src, gzip.open(folder / "predictions.csv.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    raw.unlink()


def finish_count(folder, cell, record):
    text = (folder / "java.log").read_text(errors="replace")
    found = COUNTS.findall(text)
    if found:
        counts = json.loads(found[-1])
        n = record["expected_instances"]
        counts["learn_calls_per_instance"] = counts["learn_calls"] / n
        counts["theory_calls_per_instance"] = 10 * 10 * (1 - math.exp(-1))
        record["demo"] = counts


def finish_profile(folder, cell, record, args):
    jfr = folder / "profile.jfr"
    if not jfr.is_file():
        return
    subprocess.run([args.java, "-cp", str(args.demo_jar), f"{DEMO_PACKAGE}.JfrTop", str(jfr), str(folder / "profile_top.csv")],
                   check=True, stdout=subprocess.DEVNULL)
    if not args.keep_jfr:
        jfr.unlink()


def run_cell(cell, args, configs, data):
    exp, dataset, method, config_name, flag, learner, seed, extra = cell
    folder = folder_of(args.results, cell)
    record_path = folder / "record.json"
    command, paper_xmx = command_of(cell, args, configs)
    stream, evidence = data.get(dataset)
    identity = rm.run_identity(command)
    if record_path.is_file():
        old = json.loads(record_path.read_text())
        if (old.get("status") == "completed" and rm.run_identity(old.get("command", [])) == identity
                and old.get("dataset_sha256") == evidence["sha256"] and old.get("demo_sources_sha256") == args.demo_sha):
            return old, True
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("evaluation.csv", "java.log", "stream.arff", "predictions.csv", "profile.jfr"):
        (folder / name).unlink(missing_ok=True)
    os.symlink(stream, folder / "stream.arff")
    env = {k: v for k, v in os.environ.items() if k not in rm.JAVA_OPTION_VARIABLES}
    record = {
        "exp": exp, "dataset": dataset, "method_key": method, "seed": seed, "command": command,
        "command_line": shlex.join(command), "learner_from": f"{rm.CONFIGS[config_name]} (authors' config)",
        "config_sha256": configs[config_name][1], "upstream_commit": UPSTREAM_COMMIT, "jar_sha256": args.jar_sha,
        "demo_sources_sha256": args.demo_sha, "xmx": f"-Xmx{args.xmx}", "paper_xmx": paper_xmx,
        "dataset_sha256": evidence["sha256"], "expected_instances": evidence["expected_instances"],
        "concurrency": args.jobs, "host": socket.gethostname(), "cpu_model": args.cpu_model, "started_at": rm.now(),
    }
    log(f"start     {exp} {dataset} {method} seed={seed}")
    started = time.monotonic()
    with (folder / "java.log").open("wb") as out:
        process = subprocess.Popen(command, cwd=folder, stdout=out, stderr=subprocess.STDOUT, env=env)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    elapsed = time.monotonic() - started
    (folder / "stream.arff").unlink(missing_ok=True)
    row = rm.final_row(folder / "evaluation.csv")
    processed = int(float(row[rm.SEEN])) if row and row.get(rm.SEEN) else None
    oom = rm.java_oom(folder)
    ok = process.returncode == 0 and processed == evidence["expected_instances"] and not oom
    record.update({
        "finished_at": rm.now(), "exit_code": process.returncode, "external_wall_seconds": elapsed,
        "peak_rss_bytes": usage.ru_maxrss * 1024, "processed_instances": processed,
        "status": "completed" if ok else ("oom" if oom else "failed"),
        "r2": float(row[rm.R2]) if row and ok else None,
        "moa_wall_seconds": float(row[rm.WALL]) if row and ok else None,
    })
    if ok:
        if exp == "D-W1":
            finish_w1(folder, cell, record)
        elif exp == "D-W2count":
            finish_count(folder, cell, record)
        elif exp == "D-W2profile":
            finish_profile(folder, cell, record, args)
    record_path.write_text(json.dumps(record, indent=1))
    log(f"{record['status']:9s} {exp} {dataset} {method} seed={seed} R2={record['r2']} wall={record['moa_wall_seconds']}")
    return record, False


# ------------------------------------------------------------------ main
def pack(results):
    folders = sorted((results / "raw").glob("D-*"))
    if not folders:
        print("No results/raw/D-* folders yet.")
        return 1
    stamp = f"{socket.gethostname()}_{datetime.datetime.now():%Y%m%d_%H%M}"
    name = f"demo_results_{stamp}.tgz"
    ledger = results / "wandb_ledger.json"
    with tarfile.open(name, "w:gz") as archive:
        for folder in folders:
            archive.add(folder, arcname=f"results/raw/{folder.name}")
        if ledger.is_file():
            # W&B links of the runs uploaded from this machine, under a name that cannot overwrite the
            # other machine's ledger; exp/log_wandb.py merges results/wandb_ledger_*.json.
            archive.add(ledger, arcname=f"results/wandb_ledger_{stamp}.json")
    print("wrote", name, "- unpack it in the repository folder of the machine that collects the results")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("demo", choices=["w1", "w2-count", "w2-repeat", "w2-profile", "build", "pack"])
    parser.add_argument("--toolchain", type=Path, default=Path.home() / "sgbr" / "toolchain.json")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data-cache", type=Path, help="Default: data/ next to the toolchain file")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, help="Default: 1 2 3 4 5 (w2-count, w2-profile: 1)")
    parser.add_argument("--lrs", nargs="+", type=float, default=[0.25, 0.5, 1.0, 1.5], help="w1 only")
    parser.add_argument("--jobs", type=int, help="Parallel JVMs. Default 4 (w2-repeat, w2-profile: 2)")
    parser.add_argument("--xmx", default="2g", help="Heap per JVM (default 2g)")
    parser.add_argument("--keep-jfr", action="store_true", help="w2-profile: keep the .jfr recording")
    parser.add_argument("--list", action="store_true", help="Print the runs and exit")
    parser.add_argument("--status", action="store_true", help="Print which runs are finished and exit")
    args = parser.parse_args(argv)

    if args.demo == "pack":
        return pack(args.results)
    if not args.toolchain.is_file():
        parser.error("Run exp/toolchain.py first (it writes ~/sgbr/toolchain.json)")
    tools = json.loads(args.toolchain.read_text())
    args.upstream, args.java, args.jar = Path(tools["upstream"]), tools["java"], Path(tools["jar"])
    args.data_cache = args.data_cache or args.toolchain.parent / "data"
    args.demo_jar, args.demo_sha = build_demo_jar(args.java, args.jar, args.toolchain.parent)
    if args.demo == "build":
        return 0
    args.seeds = args.seeds or ([1] if args.demo in ("w2-count", "w2-profile") else [1, 2, 3, 4, 5])
    args.jobs = args.jobs or (2 if args.demo in ("w2-repeat", "w2-profile") else 4)
    configs = {name: rm.load_config(args.upstream, name) for name in ("E1", "E4")}
    cells = make_cells(args, configs)
    if not cells:
        parser.error("No runs selected")
    log(f"{len(cells)} runs ({args.demo}), {args.jobs} parallel JVMs at -Xmx{args.xmx}")
    if args.list:
        for c in cells:
            print(f"{c[0]} {c[1]:13s} {c[2]:36s} seed={c[6]}")
        return 0
    data = rm.DataCache(args.upstream, args.data_cache)
    if args.status:
        done = 0
        for c in cells:
            path = folder_of(args.results, c) / "record.json"
            state = json.loads(path.read_text()).get("status") if path.is_file() else "not run"
            done += state == "completed"
            if state != "completed":
                print(f"  {state:9s} {c[1]:13s} {c[2]:36s} seed={c[6]}")
        print(f"{done}/{len(cells)} completed")
        return 0
    with open("/proc/cpuinfo") as info:
        args.cpu_model = next((line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), None)
    args.jar_sha = hashlib.sha256(args.jar.read_bytes()).hexdigest()
    counts = {}
    with futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for record, skipped in pool.map(lambda c: run_cell(c, args, configs, data), cells):
            key = "skipped" if skipped else record["status"]
            counts[key] = counts.get(key, 0) + 1
    log(f"done: {counts}")
    return 0 if set(counts) <= {"completed", "skipped"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
