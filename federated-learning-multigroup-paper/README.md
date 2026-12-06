# Detecting Multiple Colluding Groups in Federated Learning via Multi-Seed Parallel Growing

A NeurIPS-format paper draft (9 pages of main text) on detecting **multiple independent colluding groups** in federated learning, using a **multi-seed parallel growing** algorithm (Boruvka-style MST construction with merge-weight gap cutting).

## The problem

In federated learning, several clients can collude — e.g. by submitting near-identical model updates — to manipulate the global model. Published MST-based defences (FLAC, IJCAI 2025; Ranjan et al., GLOBECOM 2022) cut a single largest edge and therefore only ever find **two** clusters. Real collusion can involve several independent groups at once, which a single cut cannot recover.

## The method

Build a similarity graph over clients (edge weight = distance between model updates, `d = 1 - cosine similarity`), then grow all clusters in parallel, Boruvka-style: every tree adds its cheapest outgoing edge each round and trees merge, recording each merge weight. The merge-weight sequence is then cut at its largest absolute gap — no preset number of clusters, no preset threshold. Clusters that are small, in the minority, and unusually tight are flagged as suspected colluding groups.

The parallel-growing mechanism itself is Boruvka's algorithm (1926), a classical MST algorithm; the contribution is its application to multi-group collusion detection, the merge-weight gap criterion, and the evaluation — the paper states this honestly.

## Key results

Five-hospital case study (real similarity data): merge sequence `0.02, 0.29, 0.32, 0.66`, MST total distance `1.29`, cut at `0.49` gives `{A, B}` and `{C, D, E}`; `{A, B}` flagged as the suspected colluding pair (similarity 0.98 vs next-highest 0.71).

Synthetic multi-group experiments (20 clients, 5 seeds, mean F1):

| Config | Multi-seed (ours) | Single-cut Kruskal | Threshold 0.60 |
|---|---|---|---|
| A: 2 groups (3+4) | 1.00 | 0.63 | 1.00 |
| B: 3 groups (3+3+4) | 1.00 | 0.41 | 1.00 |
| C: noisy, within-group sim ~0.75 | 0.76 | 0.63 | 0.76 |
| D: colluders > 50% (12/20) | 1.00 | 0.53 | 1.00 |

False-positive rate on honest clients is 0 in all 60 runs. Two weaknesses are reported honestly in the paper: on a few seeds the largest-gap cut point falls too low and fragments honest clients (ARI fluctuates on configs B and D), and under noise the flagging rule misses a 4-person group (config C recall 0.66). The 0.60 threshold baseline ties our method on clean synthetic data — our advantage is adaptivity (no preset threshold) and finding all groups in one pass, not higher accuracy there.

## Files

- `main.tex` — paper source (NeurIPS 2025 style; Figure 1 is TikZ code embedded in the source)
- `main.pdf` — compiled paper (14 pages: 9 main + references + appendix + checklist)
- `references.bib` — 12 references
- `neurips_2025.sty` — NeurIPS 2025 style file needed to compile
- `figures/` — `fig2_case.pdf` (five-hospital MST + dendrogram), `fig3_f1.pdf` (F1 bar chart with error bars), `make_figures_v2.py` (figure generation script)
- `experiments/` — canonical experiment code and data (all numbers in the paper come from these runs, seeds 0–4):
  - `canonical_multigroup_experiments.py` — implementation + experiment runner
  - `canonical_results_summary.md` — readable summary of all results
  - `canonical_results_aggregated.csv` — per-config, per-method mean ± std
  - `canonical_results_configA/B/C/D.csv` — per-seed metrics
  - `canonical_results_raw.json` — raw per-run records + five-hospital validation details

## Compile

```sh
latexmk -pdf main.tex
```

Requires a LaTeX distribution with `neurips_2025.sty` in the same directory (included here).
