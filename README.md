# SGBR-Streaming-Regression

From-scratch Python reimplementation and reproduction study of "Gradient boosted bagging for evolving data stream regression" (SGBR, DMKD 2025).

This repository currently holds the reproduction harness. It runs the paper's experiments with the
authors' own MOA code, pinned to commit
[`f62f7b4`](https://github.com/nuwangunasekara/SGBR/tree/f62f7b437512e020f57c4bcd03884c4724eda5b1),
using the exact learner, evaluator and JVM settings from their `exp/*.json` configs and their
bias-variance script. Every result is compared with the paper and, where the authors committed them,
with their own per-run results.

## Experiments

| ID | What | Paper | Authors' setup | Runs |
|---|---|---|---|---|
| E1 | 13 methods on 13 datasets, final adjusted R̄² and wall time | Tabs. 3-4, Figs. 4-5 | `exp/exp_config.json` | 686 |
| E2 | Sgb(Oza), SOKNL, ArfReg, OzaReg over time on hyperA (3 abrupt drifts) | Fig. 6 | `exp/exp_config_overTime.json` | 12 |
| E3 | Bias-variance decomposition of Sgbt, Sgb(Oza), Oza(Sgbt) against boosting iterations | Figs. 2, 7, 8 | `exp/Bias_Variance_Decomp/` | 4,200 tasks |
| E4 | Sgb(Oza) (10, 10): learning rate × feature % on 11 datasets | Fig. 9 | `exp/exp_config_SGBT_OZA_parameter_search_LR_FP.json` | 495 |
| E5 | Sgb(Oza): boosting steps × bag size (product 100) on 11 datasets | Tabs. 5-6, Fig. 10 | `exp/exp_config_SGBT_OZA_parameter_search.json` | 495 |

## Layout

```
exp/
  run_all.sh       the whole procedure: setup, all experiments, tables, figures, archive
  toolchain.py     JDK 11 + Maven (checksum-verified), authors' MOA source at f62f7b4, fat-jar build, smoke test
  run_matrix.py    MOA experiments E1, E2, E4, E5: one JVM per (experiment, dataset, method, seed), resumable
  run_e3.py        E3 bias-variance decomposition, resumable
  summarize_e1.py  E1 table vs paper Tabs. 3-4 and the authors' per-seed results
  plot_e1.py       E1 figures (paper Figs. 4-5 and comparisons with the paper)
  plot_e2.py       E2 figure (paper Fig. 6) and drift summary
  plot_e3.py       E3 figures (paper Figs. 2, 7, 8)
  plot_e4_e5.py    E4/E5 tables and figures (paper Fig. 9, Tabs. 5-6)
  plot_deck.py     the same results as slide-sized figures for the team's deck (Vietnamese labels)
  run_demo.py      poster demonstrations D-W1, D-W2 (experiments designed for the two weaknesses), resumable
  summarize_demo.py  demonstration tables and results/summary/poster_numbers.json
  plot_poster.py   poster figures (Vietnamese labels)
  log_wandb.py     upload runs and summaries to a public Weights & Biases project
java/src/          three small classes for the demonstrations, compiled against the pinned MOA jar
requirements.txt   Python packages for E3 and the figures
extra_data/        datasets not in the authors' repository, added when available (see below)
results/
  raw/             one folder per run or task (not committed)
  summary/         tables (CSV and Markdown)
  figures/         PNG figures; figures/deck/ for the slides, figures/poster/ for the poster
  wandb_ledger.json  W&B run links of everything uploaded (the poster cites these)
```

## Running everything on one machine

Requirements: Linux x86_64 with root or sudo (a rented VM or container such as vast.ai is fine),
`git`, `python3` with `venv`, internet access, and at least 20 GB of free disk (toolchain, data and
Python packages take about 1.5 GB; results and logs up to a few GB). More cores make it faster. RAM
needs to cover the parallel runs: most take 1-6 GB, and two NZEnergy runs of E1 need 26 GB each. A
16 vCPU / 64 GB machine or larger is a good fit. On vast.ai, rent an on-demand (not interruptible)
instance with 30 GB of disk or more.

```bash
apt-get update && apt-get install -y git python3-venv tmux     # once, on a fresh machine
git clone https://github.com/AIVIETNAM-AIO-DucTam/SGBR-Streaming-Regression.git
cd SGBR-Streaming-Regression
tmux new -s sgbr                    # keeps running if SSH drops; reattach with: tmux attach -t sgbr
bash exp/run_all.sh                 # setup, E1 E2 E4 E5, E3, figures, archive
```

The first lines printed show `JOBS` and `RAM_GB`. In a container they are read from its CPU and
memory limits; if they do not match what you rented, stop with Ctrl-C and set them (see below).

Follow progress from another shell with `tail -f logs/moa.log` or `tail -f logs/e3.log`, and count
finished runs with `grep -c completed logs/moa.log`. `bash exp/run_all.sh figures pack` at any time
draws what has finished and makes an archive. When it finishes, copy the archive to your own
computer before destroying the machine:

```bash
scp -P <port> root@<host>:SGBR-Streaming-Regression/sgbr_results_*.tgz .
```

`run_all.sh` runs these steps; name one or more to run only those, for example
`bash exp/run_all.sh figures` to redraw everything that has finished so far:

| Step | Does |
|---|---|
| `setup` | Builds the toolchain under `~/sgbr` (JDK 11, Maven, authors' MOA source and jar, about 10 minutes the first time) and the Python environment `~/sgbr/venv` |
| `moa` | E1, E2, E4 and E5 in one queue, longest runs first, as many in parallel as cores and memory allow |
| `e3` | E3 on the 7 datasets that can be rerun |
| `figures` | All tables in `results/summary/` and all figures in `results/figures/` |
| `pack` | `results/` and `logs/` into `sgbr_results_<date>.tgz` |
| `status` | Runs nothing; lists per experiment how many runs are finished and which are not |

Every step resumes. After an interruption or a reboot, run the same command again: finished runs
are skipped, including runs copied in from another machine into `results/raw/`. A run that was in
progress starts again from the beginning, because MOA cannot resume a run.

### Continuing later on another machine

A run is reused when its MOA command (without heap and GC flags), dataset file and config are the
same, wherever it ran. To continue from an archive made by `pack`:

```bash
git clone https://github.com/AIVIETNAM-AIO-DucTam/SGBR-Streaming-Regression.git
cd SGBR-Streaming-Regression
bash exp/run_all.sh setup
tar xzf /path/to/sgbr_results_<date>.tgz      # restores results/ and logs/
bash exp/run_all.sh status                     # what is finished, what is left
```

Then run only the part you want, for example `RETRY_XMX=32g bash exp/run_all.sh moa figures pack` for
MOA runs that ran out of memory, `bash exp/run_all.sh e3 figures pack` for E3, or the SUP command
below once the SUP files are in `extra_data/`.

Settings are environment variables, for example `JOBS=12 RAM_GB=100 bash exp/run_all.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `JOBS` | number of vCPUs (the container's CPU limit, if lower) | parallel runs (each MOA run uses one core) |
| `RAM_GB` | RAM (the container's memory limit, if lower) − 10 GB | memory the parallel runs may reserve; a run starts only if 1.15 × its heap + 256 MiB still fits |
| `EXPERIMENTS` | `E1 E2 E4 E5` | MOA experiments for the `moa` step |
| `MOA_XMX` | `default=6g,NZEnergy:SGBT(SRP(FIRTDD))=26g,NZEnergy:SRP(SGBT(FIRTDD))=26g` | heap per run: a default, then `<dataset>=` or `<dataset>:<method>=` overrides |
| `RETRY_XMX` | `12g` | heap for a second try of any run that ran out of memory |
| `E3_XMX` | `4g` | heap per E3 worker |

The two NZEnergy runs get 26 GB because at 6 GB SGBT(SRP(FIRTDD)) ran out of memory and
SRP(SGBT(FIRTDD)) had not finished after 11 hours.

Time needed. The first estimates (15-20 h for `moa`, 6-16 h for E3) were far too low. Measured on a
shared 30-vCPU vast.ai instance (AMD EPYC 7282), 2026-11:

| Part | CPU-hours at the paper's speed | What we measured |
|---|---|---|
| E1 + E2 + E4 + E5 (`moa`, 13 datasets) | about 168 | more than 2 days of wall time; E1 mean wall times were 1.4-9.3 times the paper's Tab. 4 (shared host, GC contention before commit 816f9b7) |
| E3 (`e3`) | not given in the paper | one fried BagB task (b = 85, one fold) took about 13,500 s; after 124 of 4,200 tasks the rest was estimated at 970-2,060 CPU-hours, so E3 was stopped |

### Adding the missing datasets later

Six datasets used in the paper are not in the authors' repository: SUP2I, SUP3A, SUP3G (E1) and the
scaled-down split files of FriedmanLea, FriedmanGra, FriedmanGsg (E3). Everything else runs
without them. If you obtain them (for example from the authors), copy them into `extra_data/` on the
machine (file names in `extra_data/README.md`) and run

```bash
bash exp/run_all.sh moa e3 figures pack
```

Only the runs that use the new files are added; everything finished is skipped. The SUP files have
81-82 attributes, so their ensembles need much more memory than the 6 GB default (a single Hoeffding
tree on SUP3G already grew to 5.6 GB). What we saw with 12 GB (SUP2I) and 16 GB (SUP3A, SUP3G):

- SUP2I SRP(SGBT(FIRTDD)) finished at `-Xmx12g` in about 12,000 s per seed (peak RSS 13.7-16.8 GiB).
- SUP3A Oza(SGBT(FIRTDD)) seed 2 ran out of memory at `-Xmx16g` after more than 80% of the stream.
- SUP3A and SUP3G SRP(SGBT(FIRTDD)) at `-Xmx16g` were at 89-96% after about 13 hours, with most CPU
  time in the garbage collector, when the run was stopped.

So give the nested ensembles and SOKNL 24-32 GB and retry at the paper's 48 GB (not yet tested):

```bash
X="default=6g,NZEnergy:SGBT(SRP(FIRTDD))=26g,NZEnergy:SRP(SGBT(FIRTDD))=26g,SUP2I=12g,SUP3A=16g,SUP3G=16g"
for d in SUP2I SUP3A SUP3G; do h=32g; [ $d = SUP2I ] && h=24g
  for m in "Oza(SGBT(FIRTDD))" "SRP(SGBT(FIRTDD))" "SGBT(Oza(FIRTDD))" "SGBT(ARFReg(FIRTDD))" \
           "SGBT(SRP(FIRTDD))" "SOKNL(FIRTDD)"; do X="$X,$d:$m=$h"; done; done
MOA_XMX="$X" RETRY_XMX=48g bash exp/run_all.sh moa figures pack
```

The 156 SUP cells take about 91 CPU-hours at the paper's speed (SUP2I 14, SUP3A 39, SUP3G 38); expect
several times that, and only about 6 nested-ensemble runs at a time on 240 GB of RAM. Until then, the
E1 tables and figures cover the 13 shipped datasets, and Fig. 7 shows the three Friedman panels
from the authors' committed results on a shaded background labelled "authors' results, not
reproduced".

Each script can also be run on its own; `--help` lists its options. For example, `python3
exp/run_matrix.py --exp E5 --datasets abalone --seeds 1 --jobs 4` runs one small slice, and
`--list` prints the runs without starting them.

## Outputs

| File | Content |
|---|---|
| `summary/E1_table.md`, `E1_results.csv` | E1 mean R̄² and wall time per method × dataset, against paper Tabs. 3-4 and the authors' per-seed results |
| `figures/fig4_shaffer_r2.png`, `fig5_shaffer_walltime.png` | Like paper Figs. 4-5: average ranks and Shaffer post-hoc test (α = 0.05) on R̄² and on wall time |
| `figures/r2_vs_paper.png`, `r2_delta_heatmap.png`, `avg_rank_vs_paper.png`, `walltime_ratio.png` | E1 compared with paper Tabs. 3-4 |
| `summary/E2_over_time.csv`, `E2_drift.md`, `figures/fig6_over_time.png` | Like paper Fig. 6: windowed R̄² and wall time over hyperA, and R̄² before and after each drift |
| `summary/E3_bias_variance.csv`, `E3_parity.csv` | E3 curves, and their difference from the authors' committed values at every point |
| `figures/fig2_*.png`, `fig7_*.png`, `fig8_*.png` | Like paper Figs. 2, 7, 8; grey lines are the authors' curves. In Fig. 7, Friedman panels without runs of ours are shaded and drawn from the authors' results. `*_authors.png` are drawn from the authors' committed results only |
| `summary/E4_table.md`, `E4_grid.csv`, `figures/fig9_lr_feature.png` | Like paper Fig. 9: average R̄² and wall time per (learning rate, feature %) |
| `summary/E5_table.md`, `E5_grid.csv`, `figures/fig10_steps_bagsize.png` | Like paper Tabs. 5-6 and Fig. 10: R̄² and wall time per (boosting steps, bag size), with avg and avgRank |
| `summary/demo_w1.md`, `demo_w2_*.md`, `poster_numbers.json` | Poster demonstrations (see below) and every number the poster quotes, with its source |
| `figures/poster/poster_*.png` | Poster figures: K-2 theory against E4, Oza(Sgbt) / Sgb(Oza) wall time against Tab. 4, and the demonstration results once they exist |
| `figures/deck/deck_*.png` | Slide-sized versions for the deck, in its colours with Vietnamese labels: Figs. 4-5 (paper above, ours below), the E1 Δ heatmap, Figs. 6, 9, 10 with the paper's values as rings, and wall time / Tab. 4. Drawn at the size they take on a 20 × 11.25 in slide, transparent background; Arial when available (WSL or msttcorefonts), else DejaVu Sans |

The figures use the paper's layout, with two changes for readability: the paper's twin-axis plots
(Figs. 9-10) are drawn as two panels sharing the x axis, and colours replace the paper's black line
styles.

## How each experiment is run and compared

**E1, E2, E4, E5.** `run_matrix.py` takes the learner, evaluator and JVM options verbatim from the
authors' config, replaces only `-Xmx`, and appends the seed (`-Z <seed>`) to the outer learner only,
as the authors' `exp/benchmark_moa.py` does. Learners without a seed option run once per dataset.

- E1 post-hoc test (`plot_e1.py`): Friedman ranks per block with rank 1 for the largest value (for
  wall time rank 1 is the slowest, "higher is better", as in the paper), pairwise z statistics and
  Shaffer's static procedure. Each (dataset, seed) run is one block, matching the authors' post-hoc
  input layout (`exp/post_hoc_new/<dataset>_<seed>/`). Check: `python3 exp/plot_e1.py --source
  post-hoc` draws Figs. 4-5 from the authors' own per-seed results and gives the paper's average
  ranks (1.84, 2.00, 3.29, 3.96, 4.53, 5.39 for R̄²; 1.61, 1.70, 3.34, 3.56, 4.90, 5.89 for wall
  time) and the same groups of non-significant pairs. Our runs cover 13 of the 16 datasets, so our
  ranks can differ slightly even when every run matches.
- E2 (`plot_e2.py`): as in the authors' `exp/StatsOverTime.py`, each point is the mean over seeds
  1-3 of the windowed R̄² (last 10,000 instances) and of the cumulative wall time, written every
  10,000 instances. Drifts are at 125k, 250k and 375k.
- E4 and E5 (`plot_e4_e5.py`): averaged as in the authors' `exp/generateSummaryXls.py`: every row
  of a run's output (MOA writes one every 100,000 instances and one at the end) is averaged per
  configuration and dataset over all seeds; "avg" is the mean over datasets and "avgRank" the mean
  of per-dataset ranks. Only hyperA has more than one row; the final-row values are also kept in the
  CSV. Paper reference values: E4 from the numbers printed on Fig. 9; E5 from Tabs. 5-6. The paper's
  E5 wall times come from other hardware (a Ryzen 7 3700X), so compare their pattern, not seconds.

**E3.** The authors' script `exp/Bias_Variance_Decomp/BVDecompSyntheticLatest.py` wraps MOA
learners for scikit-learn with CapyMOA and runs `mlxtend.evaluate.bias_variance_decomp`. `run_e3.py`
follows the same protocol with the same MOA jar, driven through JPype:

- Methods (labels of the authors' result files): `B` = Sgbt, `BB` = Sgb(Oza) with 5 bagged trees per
  step, `BagB` = Oza(Sgbt) with 5 bagged SGBT models; boosting iterations 5, 10, ..., 100.
- Each dataset is split by `KFold(n_splits=10)` without shuffling. In each fold, 10 models are
  trained on bootstrap samples of the training fold (`num_rounds=10, random_seed=42`) and predict
  the test fold. Bias and variance are averaged over the 10 folds, and their square roots reported.
- The 7 datasets without drift are rerun: House8L, MetroTraffic, abalone, ailerons, bike,
  elevators, fried. The 3 drifting Friedman datasets need 11 scaled-down split files each
  (`<name>_1` ... `<name>_10` for training, `<name>_12` for testing) that are not in the authors'
  repository; `run_e3.py` adds each one whose files are in `extra_data/`. The full 100,000-instance
  Friedman files can be regenerated exactly with River (their ARFF headers give the call), but the
  paper does not give the settings of the scaled-down files, and five plausible guesses did not
  reproduce the authors' values, so they are not generated here.
- Check: on abalone, all three methods at 5 and 10 iterations match the authors' committed values
  to within 2e-15 (floating-point summation order).

## Differences from the authors' setup

| Item | Authors | Here |
|---|---|---|
| Maximum heap | `-Xmx48g` (E1) or `-Xmx12g` (E2, E4, E5) for every run | Per run (`MOA_XMX`, recorded in each `record.json`); runs that run out of memory are retried with `RETRY_XMX`. The heap does not change results |
| Datasets (E1) | 16, including SUP2I, SUP3A, SUP3G | 13. The SUP\* ARFF files are not in the authors' repository; each one put in `extra_data/` is added |
| AXGBr (E1) | All datasets | 10 smaller datasets; NZEnergy alone takes about 1.3e5 s in Tab. 4 |
| JVM flags | as configured | plus `-XX:+ExitOnOutOfMemoryError` so an out-of-memory run stops at once, and `-XX:ParallelGCThreads=2 -XX:ConcGCThreads=1` (also for E3). With the default, each JVM started about 20 garbage-collector threads on a 30-CPU machine, and 16 parallel runs spent most of the CPU in them. The GC does not change results; runs made before this change (first vast.ai run, 2026-11) have inflated wall times |
| Java | not specified in the config | Temurin JDK 11.0.29 (MEKA 1.9.7 in the MOA fork needs Java 11) |
| E3 wrapper | CapyMOA with its `moa.jar` replaced by theirs | JPype calling the same jar directly, same steps; results match theirs |
| E3 datasets | 10, including 3 drifting Friedman sets from split files | 7; the split files are not in their repository (added from `extra_data/` when supplied; until then Fig. 7 shows the authors' results for them, marked) |

The learner strings, evaluators, seeds and the remaining JVM options are unchanged.

## Poster: two weaknesses and the experiments designed for them

The reproduction above runs the authors' code as it is. Reading that code next to the paper shows
two places where they differ; the poster argues each one and tests it with an experiment built for it.
These demonstrations run beside the reproduction (their own `results/raw/D-*` folders and W&B tags) and
change nothing in it.

**Weakness 1: the learning rate is used in training but not at prediction.** In
`StreamingGradientBoostedTrees.SGBT`, training adds lr × (output of step m) to the running score before
step m+1 computes its residual, but `getRawScoreForInstance` returns the plain sum of the step outputs,
starting from 0. If every step fitted its target exactly, step m would output (1-lr)^m · y, so the
prediction would be c · y with c = 1 + (1-lr) + ... + (1-lr)^9: 2.00 at lr 0.5, 0.67 at lr 1.5, 1 only
at lr 1.0 (the paper's setting). R² would then be 1 - (c-1)² (1 + μ²/σ²), with μ, σ the target's mean
and standard deviation. On the E4 runs this formula, which uses no model at all, correlates with the
measured R̄² at r = 0.999 for lr 0.5 (11 datasets, 75 % features), which would explain the collapse at
lr 0.5 in the paper's Fig. 9.
- D-W1 (`run_demo.py w1`): the E4 Sgb(Oza) (10, 10) runs at 75 % features with MOA's prediction output
  (`-o`), at lr 0.25, 0.5, 1.0, 1.5 on the 10 E4 datasets other than hyperA, seeds 1-5. It measures mean
  prediction / mean target against c, and R² with every prediction multiplied by lr. Because the model
  is trained exactly as before and its prediction starts from 0, lr × (logged prediction) is exactly
  the prediction with lr applied: no change to the authors' code is needed.

**Weakness 2: the paper's reason for the cost of Bag(Sgbt) does not match the code.** The paper (p. 14)
says Oza(Sgbt) and Srp(Sgbt) are slow because the bagging λ causes per-instance multiple training
iterations. In the code OzaBag draws k ~ Poisson(1) and makes one training call with weight k, and
StreamingGradientBoostedTrees builds its sub-instances with weight 1, so k never reaches the trees:
inside Oza(Sgbt), bagging only skips instances with k = 0. Both nestings then train their 100 trees
about 10 · 10 · (1 - 1/e) ≈ 63 times per instance, yet Oza(Sgbt) takes 1.7-4.1 × the wall time of
Sgb(Oza) on 12 of 13 datasets in E1 (1.9-3.4 × in the paper's Tab. 4).
- D-W2(a) (`run_demo.py w2-count`): FIMTDD replaced by `CountingFIMTDD`, which counts training calls and
  their weights and is otherwise FIMTDD (R̄² is unchanged). A first local check on abalone, seed 1: 63.27 calls per
  instance in both nestings (theory 63.21); 41 % of the calls carry a weight other than 1 in
  Sgb(Oza), none in Oza(Sgbt).
- D-W2(b) (`run_demo.py w2-repeat`, an ablation): `RepeatByWeight` makes each Oza(Sgbt) member learn an
  instance k times, the mechanism the paper describes. If that were the cost, this variant (about
  1.58 × the training) would be the slow one. 6 small datasets, seeds 1-5, the two variants alternated.
- D-W2(c) (`run_demo.py w2-profile`): Java Flight Recorder on both nestings, to see where the extra time
  goes (for example, building sub-instances per member and step).

```bash
python3 exp/run_demo.py w1 --jobs 4            # 200 runs; --datasets / --seeds select a slice
python3 exp/run_demo.py w2-count --datasets abalone bike House8L
python3 exp/run_demo.py w2-repeat --jobs 2     # timing: keep the machine otherwise idle
python3 exp/run_demo.py w2-profile --datasets abalone House8L
python3 exp/run_demo.py w1 --status            # what is finished
python3 exp/run_demo.py pack                   # results/raw/D-* as one archive for another machine
```

The whole set takes about 13 CPU-hours (estimated from the E4 and E1 wall times on the rented machine), so a laptop with
4 parallel JVMs at `-Xmx2g` (3g for the Friedman datasets) is enough. hyperA is left out of D-W1 by
default (about 50 min per run); `--datasets hyperA --seeds 1` adds it. After the runs,
`bash exp/run_all.sh figures` writes the tables and poster figures, and `exp/log_wandb.py` uploads them.

### Further limitations (not on the poster)

- Seeds reach only the outermost learner. Inner learners keep their default seed 1, so in Sgb(Oza)
  every boosting step's OzaBag draws the same Poisson sequence, and in Oza(Sgbt) all ten SGBT members
  pick the same feature subspaces, in every seed. Diversity is lower than the text suggests.
- SGBT one-hot encodes nominal attributes before passing them to FIMTDD, while FIMTDD on its own
  ignores them. On DemandF and NZEnergy the SGBT-based methods therefore see features that the
  FIMTDD, OzaReg and SrpReg baselines do not.
- Memory was considered as a third weakness and dropped: peak resident memory in E1 does not grow with
  the number of features (Oza(Sgbt): 1.4 GiB on DemandF with 110 one-hot columns, 4.3 GiB on
  FriedmanLea with 10), because JVM memory follows heap growth and stream length, not model size, and
  MOA's model-size column is 0 for these learners.

## Status of the first full run (vast.ai, 2026-11)

Archive `sgbr_results_20261125_1805.tgz` (not committed; `bash exp/run_all.sh status` on it gives the
counts below).

| Part | Done | Not done | Result |
|---|---|---|---|
| E1, 13 shipped datasets | 686 of 686 runs | — | Mean R̄² matches paper Tab. 3 in all 166 cells (13 methods × 13 datasets, AXGBr on 10). Per-seed R̄² of the 6 methods of Figs. 4-5 equals the authors' post-hoc results in all 390 runs (max \|ΔR̄²\| = 0). Mean wall times are 1.4-9.3 × the paper's Tab. 4 (AXGBr, multithreaded on a shared host, 9-147 ×); compare wall-time ranks (Fig. 5), not seconds |
| E1, SUP2I / SUP3A / SUP3G | 0 of 156 runs in the archive | 156 | Files received from the authors and checked (row and attribute counts as Tab. 2; FIRT-DD and HTR R̄² as Tab. 3). Stopped for lack of compute; before that, SUP2I SRP(SGBT(FIRTDD)) seeds 1 and 3 gave R̄² 0.567 and 0.566 (Tab. 3: 0.57) |
| E2 (hyperA, Fig. 6) | 9 of 12 runs | SOKNL seeds 1-3 | SOKNL ran out of memory at `-Xmx12g` (the authors' E2 heap) after about 60%; not retried. Fig. 6 has ArfReg, OzaReg, Sgb(Oza) |
| E3 (Figs. 2, 7, 8) | 124 of 4,200 tasks | 4,076 | Stopped (see the time table above). The 11 complete points (BagB on fried and MetroTraffic) match the authors' values to 9.3e-10; abalone at 5 and 10 iterations to 2e-15. Figs. 7-8 show the authors' committed curves |
| E3, 3 drifting Friedman sets | — | all | Split files not in the authors' repository |
| E4 (Fig. 9) | 495 of 495 runs | — | 9 configurations × 11 datasets |
| E5 (Tabs. 5-6, Fig. 10) | 495 of 495 runs | — | 9 configurations × 11 datasets |

Earlier checks:

- `results/summary/B1_parity.csv`: NZEnergy, SGBT(ARFReg(FIRTDD)), seed 1 (3,100,666 instances)
  reproduces the authors' final R̄² exactly (0.9741708731300197, Δ = 0) on an AMD EPYC 7B12.
- Spot checks on abalone (Oza(SGBT), SGBT(Oza), Oza(FIRTDD), seeds 1-2) also match the authors'
  per-seed results exactly.
- E3 on abalone (3 methods, 5 and 10 iterations) matches the authors' curves to within 2e-15.
