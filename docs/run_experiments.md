# How run_experiments.py works

[run_experiments/run_experiments.py](../run_experiments/run_experiments.py) runs the network-similarity experiments of Soundarajan, Eliassi-Rad & Gallagher (2014) from start to finish. It scores graphs with a set of similarity methods (the paper's 20, or 16 directed methods for curriculum graphs), compares how those methods rank the graphs, and writes tables and figures under `results/`.

It runs three kinds of experiment:

- **Cross-sectional (§5.3, default).** Every network is a reference in turn. Each reference is compared with every other network plus two perturbed copies of itself (baselines).
- **Longitudinal (§5.4, `--longitudinal`).** Each dataset is a time series of snapshots. One reference snapshot per dataset is compared with all its other snapshots plus two baselines.
- **Curriculum (`--network-set ai_majors --methods directed`).** The cross-sectional design on the 53 AI-major prerequisite graphs, scored with directed and curriculum methods, WWL and portrait divergence. Not in the paper; see [Curriculum experiments](#curriculum-experiments).

The script is an orchestrator. The heavy lifting lives in seven other modules:

| Module | What run_experiments.py uses it for |
| --- | --- |
| [run_experiments/methods.py](../run_experiments/methods.py) | The method sets (`METHOD_SETS`): `paper`, the 20 methods (`FEATURE_METHODS`, `SAMPLERS`, `PAIRWISE_SPECS`, `METHOD_ORDER`), and `directed`, the 16 curriculum methods |
| [similarity_measures/similarity_measures.py](../similarity_measures/similarity_measures.py) | The paper's feature extractors and the `svm_similarity` / `match_similarity` scorers |
| [similarity_measures/similarity_measures_curriculum.py](../similarity_measures/similarity_measures_curriculum.py) | Directed NetSimile, directed statistics and LBD, Curricular Analytics metrics |
| [similarity_measures/directed_wwl.py](../similarity_measures/directed_wwl.py) | Directed WWL: a WL label signature per graph, compared in closed form |
| [rankings/ranking_comparisons.py](../rankings/ranking_comparisons.py) | The per-reference step (`cross_sectional_reference`), baselines (`make_baselines`, with directed rewiring), Kendall-Tau, nDCG, Kemeny consensus, heatmap plots |
| [clustering/](../clustering/) | Complete-linkage clustering of methods and dendrogram plots |
| [load_data/load_data.py](../load_data/load_data.py) | Loading the paper's networks, time-series snapshots, and the AI-major curriculum graphs (`load_ai_major_networks`) |

## Inputs and configuration

The graphs come from a **network set**: any function that returns `{name: networkx.Graph}`. Four are built in (`NETWORK_SETS`), and you can point at your own with an import path.

| Network set | Graphs | Default output folder |
| --- | --- | --- |
| `cross_sectional` (default) | amazon, dblp, lj1, lj2, email (`CROSS_SECTIONAL`), loaded by `load_cross_sectional_network` | `results/cross_sectional/` |
| `toy` (`--toy`) | 4 seeded synthetic graphs of 400 nodes: Erdos-Renyi, Barabasi-Albert, Watts-Strogatz, powerlaw-cluster | `results/toy/` |
| `ai_majors` | The 53 verified AI majors, one directed prerequisite graph per program, named `University:Program` (`load_ai_major_networks`, needs the course database) | `results/ai_majors/`, or `results/ai_majors_directed/` with `--methods directed` |
| `toy_dag` | 6 seeded synthetic curricula (random DAGs, 25–60 courses, random `course_type` labels), for testing `--methods directed` | `results/toy_dag_directed/` with `--methods directed` |
| `pkg.module:func` | Whatever `func()` returns | `results/<func>/` |

The output folder is the set's name, plus `_<methods>` for any method set other than `paper`. Each (network set, method set) pair therefore resumes only its own results.

If the set function takes a `names` argument, `--networks` passes the chosen names in so only those load. Otherwise the script loads everything and keeps the names asked for.

The longitudinal mode uses its own config instead:

- `BASES` maps short names (replies, retweets, yahoo) to entries in `load_data.longitudinal_networks`.
- `DATASETS` defines 10 datasets as (base, extra `snapshots()` args, reference rule). There are 3 originals, 4 horizontal windows (7-day, 3-day, 4-day) and 3 cumulative series.
- `REFERENCE_DATES` holds the reference snapshot for each original dataset. All three are currently `None`, so a real run needs `--reference` or `--auto-reference`.

### Command-line options

| Option | Default | Meaning |
| --- | --- | --- |
| `--network-set SET` | cross_sectional | Which graphs to use |
| `--methods SET` | paper | Which methods: `paper` (the 20 undirected methods) or `directed` (16 directed / curriculum methods; needs acyclic DiGraphs) |
| `--networks A B ...` | all | Subset of the set |
| `--toy` | off | Synthetic graphs (or one 8-snapshot series with `--longitudinal`) |
| `--out DIR` | per set | Subfolder of `results/` |
| `--frac` | 0.05 | Fraction of edges deleted / rewired for the baselines |
| `--seed` | 0 | Seed for the baselines |
| `--alpha` | 0.1 | Significance level for Kendall-Tau p-values |
| `--runs` | 1000 | Clustering runs per reference |
| `--min-refs` | 4/7 of #references, min 2 | How many references a cluster must appear in to make Table 4 |
| `--longitudinal` | off | Switch to the longitudinal experiment |
| `--datasets D ...` | all 10 | Longitudinal datasets to run |
| `--reference BASE=LABEL` | none | Reference snapshot for an original dataset, repeatable |
| `--auto-reference` | off | Use the snapshot whose edge count is furthest from the median (log scale) |

Cross-sectional and longitudinal options don't mix: the script errors if you pass `--networks` with `--longitudinal`, or `--datasets` without it. `--longitudinal` also only runs `--methods paper`, because its snapshots are undirected.

## Pipeline walkthrough

Both modes funnel into the same two stages: `run_references` scores, then `analyze` summarises. The modes differ only in where the graphs come from and which graphs act as references.

```mermaid
flowchart TD
    main["main()<br/>parse arguments, check flag combinations<br/>pick the output folder under results/&lt;out&gt;/"]
    cs["Cross-sectional / curriculum: load graphs<br/>network set: cross_sectional, toy, ai_majors, ...<br/>--networks keeps a subset<br/>every graph becomes a reference in turn"]
    lon["Longitudinal: build snapshots<br/>10 datasets from replies, retweets, yahoo<br/>one reference snapshot per dataset, from<br/>--reference, REFERENCE_DATES or auto"]
    rr["run_references(): the expensive step, once per reference<br/>skip it if rankings/&lt;key&gt;.pkl already exists, so a crashed run resumes<br/>compare with every other graph + 2 baselines: 5% of edges deleted, 5% rewired<br/>score with the --methods set (20 paper or 16 directed, features cached),<br/>then Kendall-Tau, nDCG, consensus<br/>save the RankingComparison to rankings/&lt;key&gt;.pkl straight away"]
    subgraph analyze["analyze(): everything after scoring"]
        wt["write_tables()<br/>Table 5, Figure 7 / 22,<br/>per-reference CSVs"]
        wh["write_heatmaps()<br/>Kendall-Tau, nDCG and<br/>significance PNGs"]
        cl["cluster()<br/>1000-run modal dendrogram,<br/>Table 4 recurring clusters"]
    end
    res["results/&lt;out&gt;/<br/>tables/, figures/, rankings/, features/"]
    t5["top5_overlap(): Figure 11<br/>CSV + heatmap per dataset, plus references.csv"]

    main -- default --> cs
    main -- "--longitudinal" --> lon
    cs --> rr
    lon --> rr
    rr --> analyze
    analyze --> res
    analyze -- "--longitudinal only" --> t5
```

Scoring is where nearly all the runtime goes. Everything after it reads only the saved `RankingComparison` objects, so the analysis can be rerun cheaply once rankings exist.

## Key functions and dependencies

### The paper's 20 methods (`--methods paper`)

Methods come from [run_experiments/methods.py](../run_experiments/methods.py) and fall into two kinds:

- **Vector methods (10)**: `FEATURE_METHODS`, graph → feature vector. NetSimile, d-RW-Dist, IMIn, IMKnown, IMIn&Known, Degree, Density, Transitivity, Eigenvalues, LBD. Each wraps a `SimilarityMeasures` method; similarity is 1 − Canberra distance between vectors.
- **Pairwise methods (10)**: `PAIRWISE_SPECS`, (reference, H) → score. Each pairs a sampler (NetSimile, AB, BFS, RW, RWR) with a scorer. `svm_similarity` asks whether an SVM can tell the two graphs' samples apart (NetSimileSVM, AB, BFS, RW, RWR). `match_similarity` takes the least-cost Hungarian matching of samples (the `-Dist` variants).

`METHOD_ORDER` fixes the micro / mezzo / macro order used in every heatmap.

Each method set is a `MethodSet` in `methods.py`: `feature` (vector methods), `samplers` + `pairwise_specs` (per-graph samples, cached, then a scorer per pair), `direct` (methods that score a pair with nothing to cache, such as portrait divergence), `order` (heatmap order) and `directed` (whether graphs must be acyclic DiGraphs). `METHOD_SETS` maps `paper` and `directed` to theirs; the directed set is described under [Curriculum experiments](#curriculum-experiments).

### Functions in run_experiments.py

| Function / class | Role |
| --- | --- |
| `main()` | Parses arguments, picks the network set, method set and output folder, dispatches to `run_experiment` or `run_longitudinal_cli` |
| `resolve_network_set(spec)` | Turns `--network-set` into (function, default folder); accepts a `NETWORK_SETS` key or `module:function` |
| `cross_sectional_networks()` / `toy_networks()` / `toy_dags()` | Built-in network sets; `ai_majors` is `load_data.load_ai_major_networks` |
| `run_experiment(networks, out_dir, ..., methods)` | Whole cross-sectional pipeline: `check_directed_networks` (directed set only), `run_references`, then `analyze`. Callable from Python with any graph dict |
| `check_directed_networks(networks)` | Before any scoring, checks every graph is a DiGraph with no prerequisite cycle; stops with the full list of problems |
| `FeatureCache` | Computes each (method, graph) feature set once, keeps it in memory and pickles it to `features/`. Baselines are keyed by a blake2b hash of their edges since they have no name |
| `cached_methods(tag, cache, methods)` | Wraps every method in the set so it reads from the cache and logs one timed line per call. Pairwise methods cache by sampler, so BFS and BFS-Dist share samples. Errors name the method and graph |
| `run_references(networks, out_dir, frac, seed, references, cache_dir, methods)` | The expensive step. For each reference, calls `cross_sectional_reference` and pickles the `RankingComparison` to `rankings/<key>.pkl` straight away |
| `safe_name(name)` | Turns a network name into a file name (e.g. `University:Program` → `University_Program`) for `rankings/`, `tables/` and `figures/` |
| `analyze(results, ...)` | Everything after scoring: `write_tables`, `write_heatmaps`, `cluster` |
| `write_tables` / `write_reference_tables` | Cross-reference CSVs (Table 5, Figure 7/22) and per-reference matrices |
| `write_heatmaps` | Kendall-Tau, nDCG and significance PNGs per reference, in the method set's order |
| `cluster(results, ...)` | 1000-run modal dendrogram per reference via `CompleteLinkageClustering.modal_tree`, then counts clusters recurring across references (Table 4) |
| `run_longitudinal(...)` | Longitudinal pipeline: builds snapshots per dataset, picks the reference, runs `run_references` with one reference and its own `features/<dataset>/` cache, then `analyze` plus top-5 overlap |
| `resolve_original_references`, `pick_reference`, `auto_reference` | Choose each dataset's reference snapshot (CLI, then `REFERENCE_DATES`, then auto) and map it onto window / cumulative datasets |
| `top5_overlap(r)` | Figure 11: fraction of the 5 most similar snapshots two methods share |

### What happens per reference

`cross_sectional_reference` (in [rankings/ranking_comparisons.py](../rankings/ranking_comparisons.py)) builds the comparison set: every other graph, plus `<ref>-deleted` and `<ref>-rewired` baselines (for directed graphs, rewired with `directed_double_edge_swap`) from `make_baselines` (5% of edges by default). `compare_methods` then scores every method on every comparison graph. The result is a `RankingComparison` holding `scores`, `ranks`, `kendall`, `kendall_p`, `ndcg` and the Kemeny `consensus`.

## Outputs

Everything lands in `results/<out>/`, resolved from the repo root wherever you run the script. Each run folder has four subfolders.

| Path | Contents | Paper artifact |
| --- | --- | --- |
| `features/*.pkl` (longitudinal: `features/<dataset>/*.pkl`) | Cached features / samples per (method, graph); baselines named `baseline-<hash>` | — |
| `rankings/<ref>.pkl` | One pickled `RankingComparison` per reference (or dataset) | — |
| `rankings/<dataset>_reference.json` | Longitudinal only: which snapshot was the reference and how it was chosen | — |
| `tables/table5_closest_to_consensus.csv` | 5 methods closest to the consensus, one column per reference | Table 5 |
| `tables/fig7_distance_to_consensus.csv` | Methods × references, Kendall-Tau distance from consensus | Figure 7 |
| `tables/table4_recurring_clusters.csv` | Method clusters found for at least `min_refs` references | Table 4 |
| `tables/dendrogram_stability.csv` | Modal tree frequency and number of distinct trees per reference | — |
| `tables/{scores,ranks,kendall,kendall_p,ndcg,consensus}_<ref>.csv` | Per-reference matrices | — |
| `figures/{kendall,ndcg,significance,dendrogram}_<ref>.png` | Per-reference heatmaps and dendrogram | — |
| `tables/references.csv` | Longitudinal only: reference per dataset | — |
| `tables/top5_overlap_<dataset>.csv`, `figures/top5_overlap_<dataset>.png` | Longitudinal only | Figure 11 |

In longitudinal mode the three summary tables are named `closest_to_consensus`, `fig22_distance_to_consensus` (Figure 22) and `recurring_clusters` instead. Table 5 is also printed to the terminal at the end of a run.

## Curriculum experiments

`--network-set ai_majors --methods directed` runs the cross-sectional design on the AI-major curricula: each of the 53 programs is a reference in turn, compared with the other 52 plus its two baselines, using 16 methods that respect prerequisite direction. Results go to `results/ai_majors_directed/`, with the same tables and figures as the other runs.

### The graphs

`load_data.load_ai_major_networks()` builds one `DiGraph` per verified AI major from the course database (`database/collections/eaai27.db`, not in the repo). Edges point prerequisite → course, so a course's in-degree is its number of prerequisites and its out-degree the number of courses it unlocks. Each node has a `course_type` label, which WWL uses. Programs are named `University:Program` and stored under file-safe names.

### The 16 directed methods

| Method | Kind | What it compares |
| --- | --- | --- |
| NetSimile-Dir | vector | 12 per-course features split by direction (in/out degree, directed clustering, successor and predecessor neighbourhoods, egonet edges in / leaving / entering), × 5 aggregates |
| NetSimile-DirSVM, NetSimile-Dir-Dist | SVM, matching | The same 12 features, course by course |
| Curricular | vector | Curricular Analytics per course: blocking, delay, centrality, complexity, × 5 aggregates |
| Curricular-SVM, Curricular-Dist | SVM, matching | The same 4 metrics, course by course |
| Degree-Dir | vector | Mean degree, spread of in-degree, spread of out-degree |
| Density-Dir | scalar | Edges / possible directed edges |
| Transitivity-Dir | scalar | Share of 2-step prerequisite chains with a direct shortcut |
| LBD-Dir | vector | Out- and in-degree leadership, bonding (directed transitivity), diversity |
| StructComplexity | scalar | Sum of every course's blocking + delay |
| LongestPath | scalar | Longest prerequisite chain |
| Reachability | scalar | Share of course pairs joined by a prerequisite chain |
| Redundancy | scalar | Share of prerequisite edges implied by longer chains |
| WWL | pairwise | Directed Weisfeiler-Lehman label distributions; a signature per graph is cached |
| Portrait | pairwise (direct) | 1 − portrait divergence; bins depend on both graphs, so nothing is cached |

Vector and scalar methods score 1 − Canberra distance; SVM and matching methods use the paper's `svm_similarity` and `match_similarity`.

### What differs from the paper's runs

- **Acyclic graphs are required.** Curricular metrics, portrait divergence and the rewiring all assume a DAG, so `check_directed_networks` checks every program before scoring and stops with a list of any that have a prerequisite cycle (with the cycle).
- **Directed rewiring.** `directed_double_edge_swap` swaps `a→b, c→d` into `a→d, c→b`, keeping each course's in- and out-degree, and rejects swaps that would create a cycle. On a tiny program with few legal swaps it warns and rewires less instead of failing.
- **No community samplers.** The paper's AB / BFS / RW / RWR are not in the directed set, and directed BFS was dropped.

### Running it

```bash
# quick test on 6 synthetic curricula (seconds)
python -m run_experiments.run_experiments --network-set toy_dag --methods directed --runs 50 --out test_toy_dag

# the real run, in the background
nohup python -m run_experiments.run_experiments --network-set ai_majors --methods directed > curriculum.log 2>&1 &
```

The server needs the course database, `pip install -r requirements.txt` (for `netrd`, `pot`, `duckdb`), and networkx 3.5 or newer: older versions ignore edge direction in WL hashing, and WWL refuses to load.

## How to run it, and gotchas

Run from the repo root as a module, so the package imports resolve:

```bash
# quick end-to-end check on 4 synthetic graphs (~5 min)
python -m run_experiments.run_experiments --toy

# the paper's cross-sectional set
python -m run_experiments.run_experiments

# a subset, written to results/small/
python -m run_experiments.run_experiments --networks amazon email --out small

# your own graphs
python -m run_experiments.run_experiments --network-set my_package.my_module:my_function

# curriculum graphs with the directed methods -> results/ai_majors_directed/
python -m run_experiments.run_experiments --network-set ai_majors --methods directed

# longitudinal
python -m run_experiments.run_experiments --longitudinal --toy
python -m run_experiments.run_experiments --longitudinal --auto-reference --datasets yahoo yahoo-4day
```

From Python, call `run_experiment(my_networks(), os.path.join(RESULTS_DIR, "my_run"))`.

**Gotchas**

- **Stale results after changing a method.** Finished references in `rankings/` and cached features in `features/` are reused on rerun. Delete both folders for that run after editing anything in `methods.py`, `similarity_measures.py` or `similarity_measures_curriculum.py`.
- **Resuming is safe.** Rankings and features are written to a `.tmp` file and then renamed, so a killed job never leaves a half-written pickle. Rerun the same command to pick up where it stopped. Only a method call in progress is lost.
- **Each network set and method set writes to its own folder.** This stops one run's results from being resumed as another's. Reuse `--out` only for the same graphs and methods.
- **Few comparison graphs make dendrograms unstable.** With 5 networks, each reference ranks only 6 graphs, so Kendall-Tau distances take few values and most method pairs tie. The cross-sectional run found 1000 different trees in 1000 clustering runs, so the modal tree and Table 4 depend on tie-breaking. Check `dendrogram_stability.csv`; the curriculum run, with 54 comparisons per reference, should tie far less.
- **Constant scores skip clustering.** If a method gives every network the same score, Kendall-Tau is NaN and that reference is left out of the dendrograms and Table 4. The log names the method.
- **Slow LBD on large graphs.** LBD's dipole count is a pure-Python loop; on an LJ-sized baseline one call took about 18 hours. It only matters for the paper's large networks.
- **Reference dates are unset.** `REFERENCE_DATES` is all `None`. A full longitudinal run fails until you pass `--reference` or `--auto-reference`. The paper ties the Retweets anomaly to the Iranian election (June 2009); the auto rule is a stand-in, so report it as a deviation.
- **Dependencies.** `similarity_measures` imports `netrd` and `directed_wwl` on load, and `directed_wwl` needs networkx 3.5 or newer. Run `pip install -r requirements.txt` on any new machine.
- **Need at least 2 networks.** The cross-sectional run exits otherwise.
- **Figures never open windows.** Matplotlib uses the `Agg` backend, so it is safe on a headless cluster with `nohup ... > log`.
