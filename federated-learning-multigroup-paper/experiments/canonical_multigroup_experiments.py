# -*- coding: utf-8 -*-
"""
Canonical multi-group collusion detection experiments (cloud run).

Method under test: multi-seed parallel growing (Boruvka-style).
  - Build an MST with Boruvka's algorithm, recording merge weights.
  - Sort merge weights, find the SINGLE largest absolute gap, cut there.
  - Clusters = connected components of the MST after removing edges above
    the cut threshold (midpoint of the largest gap).
  - Flag a cluster as colluding if: size >= 2, size < n/2, and its maximum
    within-cluster pairwise distance is < 0.5 * (median of all pairwise
    distances). The median rule is adaptive: a cluster counts as "very
    tight" when its internal spread is less than half the typical
    pairwise distance in the whole network.

Baselines (same flagging rule, for a fair comparison):
  - single-cut Kruskal (FLAC-style): Kruskal MST, cut only the largest edge.
  - similarity threshold: connect pairs with similarity >= 0.60, take
    connected components.

Validation: 5-hospital real data (A, B, C, D, E).
Synthetic configs (seeds 0-4, 5 seeds each, mean +/- std reported):
  - A: n=20, 2 colluding groups (3 + 4), 13 honest.
  - B: n=20, 3 colluding groups (3 + 3 + 4), 10 honest.
  - C: same as A, but colluding within-group similarity ~0.75 (noise stress).
  - D: n=20, 12 colluders in 2 groups (6 + 6), 8 honest (>50% attackers).
Similarity levels: within colluding group ~0.9 (C: ~0.75); between different
colluding groups ~0.3; honest-honest ~0.6; honest-colluding ~0.3.
Gaussian noise std 0.05, clipped to [0, 1]. Diagonal similarity = 1.

All numbers below come from actually running this script. Nothing is
invented. If a configuration fails, it is recorded as a failure.
"""

import csv
import json
import os

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# Union-Find
# ----------------------------------------------------------------------


class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.num_components = n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.num_components -= 1
        return True


# ----------------------------------------------------------------------
# MST builders
# ----------------------------------------------------------------------


def boruvka(dist):
    """Boruvka MST. Returns (mst_edges, merge_weights in merge order)."""
    n = dist.shape[0]
    dsu = DSU(n)
    edges = [(float(dist[u, v]), u, v) for u in range(n) for v in range(u + 1, n)]
    mst_edges = []
    merge_weights = []
    while dsu.num_components > 1:
        cheapest = {}
        for w, u, v in edges:
            ru, rv = dsu.find(u), dsu.find(v)
            if ru == rv:
                continue
            if ru not in cheapest or w < cheapest[ru][0]:
                cheapest[ru] = (w, u, v)
            if rv not in cheapest or w < cheapest[rv][0]:
                cheapest[rv] = (w, u, v)
        cand = {}
        for w, u, v in cheapest.values():
            key = (min(u, v), max(u, v))
            if key not in cand or w < cand[key][0]:
                cand[key] = (w, u, v)
        cand_list = sorted(cand.values(), key=lambda x: x[0])
        merged = False
        for w, u, v in cand_list:
            if dsu.find(u) != dsu.find(v):
                dsu.union(u, v)
                mst_edges.append((u, v, w))
                merge_weights.append(w)
                merged = True
        if not merged:
            break
    return mst_edges, merge_weights


def kruskal(dist):
    """Kruskal MST. Returns mst_edges (u, v, w) in the order added."""
    n = dist.shape[0]
    dsu = DSU(n)
    edges = sorted(
        [(float(dist[u, v]), u, v) for u in range(n) for v in range(u + 1, n)],
        key=lambda x: x[0],
    )
    mst_edges = []
    for w, u, v in edges:
        if dsu.find(u) != dsu.find(v):
            dsu.union(u, v)
            mst_edges.append((u, v, w))
            if len(mst_edges) == n - 1:
                break
    return mst_edges


# ----------------------------------------------------------------------
# Clustering from an MST / threshold, and the flagging rule
# ----------------------------------------------------------------------


def clusters_from_mst(mst_edges, n, threshold):
    """Connected components after removing MST edges with weight > threshold."""
    dsu = DSU(n)
    for u, v, w in mst_edges:
        if w <= threshold:
            dsu.union(u, v)
    comps = {}
    for i in range(n):
        comps.setdefault(dsu.find(i), []).append(i)
    return [sorted(c) for c in comps.values()]


def clusters_from_threshold(sim, threshold=0.60):
    """Connected components of the graph keeping similarity >= threshold."""
    n = sim.shape[0]
    dsu = DSU(n)
    for u in range(n):
        for v in range(u + 1, n):
            if sim[u, v] >= threshold:
                dsu.union(u, v)
    comps = {}
    for i in range(n):
        comps.setdefault(dsu.find(i), []).append(i)
    return [sorted(c) for c in comps.values()]


def median_pairwise_distance(dist):
    n = dist.shape[0]
    triu = dist[np.triu_indices(n, k=1)]
    return float(np.median(triu))


def flag_clusters(clusters, dist, n):
    """Flag clusters that are a tight minority group.

    A cluster is flagged as colluding when:
      - it has at least 2 members (collusion needs a group),
      - it is a minority (size < n/2),
      - its maximum within-cluster pairwise distance is < 0.5 * (median of
        all pairwise distances) -- i.e. it is much tighter than a typical
        pair of clients.
    Returns (flagged_node_set, median_distance, reference_threshold).
    """
    med = median_pairwise_distance(dist)
    ref = 0.5 * med
    flagged = set()
    for cl in clusters:
        if len(cl) < 2 or len(cl) >= n / 2.0:
            continue
        idx = list(cl)
        sub = dist[np.ix_(idx, idx)]
        vals = sub[np.triu_indices(len(idx), k=1)]
        max_intra = float(np.max(vals))
        if max_intra < ref:
            flagged.update(cl)
    return flagged, med, ref


def partition_labels(clusters, n):
    """Turn a list of clusters into a label array (one label per node)."""
    labels = np.empty(n, dtype=int)
    for cid, cl in enumerate(clusters):
        for node in cl:
            labels[node] = cid
    return labels


# ----------------------------------------------------------------------
# The three methods
# ----------------------------------------------------------------------


def method_multiseed(dist):
    """Multi-seed parallel growing (Boruvka) + largest-gap cut."""
    n = dist.shape[0]
    mst_edges, merge_weights = boruvka(dist)
    sw = sorted(merge_weights)
    gaps = [sw[i + 1] - sw[i] for i in range(len(sw) - 1)]
    gi = int(np.argmax(gaps))
    cut = (sw[gi] + sw[gi + 1]) / 2.0
    clusters = clusters_from_mst(mst_edges, n, cut)
    flagged, med, ref = flag_clusters(clusters, dist, n)
    info = {
        "merge_weights": [float(w) for w in merge_weights],
        "sorted_merge_weights": [float(w) for w in sw],
        "largest_gap": float(gaps[gi]),
        "gap_position": (float(sw[gi]), float(sw[gi + 1])),
        "cut_threshold": float(cut),
        "mst_total": float(sum(w for _, _, w in mst_edges)),
        "median_distance": med,
        "flag_ref": ref,
        "n_clusters": len(clusters),
        "clusters": clusters,
    }
    return clusters, flagged, info


def method_single_cut_kruskal(dist):
    """Single-cut Kruskal baseline (FLAC-style): cut only the largest edge."""
    n = dist.shape[0]
    mst_edges = kruskal(dist)
    wmax = max(w for _, _, w in mst_edges)
    # cut just below the largest edge so it is removed and the rest stay
    cut = wmax - 1e-9
    clusters = clusters_from_mst(mst_edges, n, cut)
    flagged, med, ref = flag_clusters(clusters, dist, n)
    info = {
        "largest_edge": float(wmax),
        "cut_threshold": float(cut),
        "mst_total": float(sum(w for _, _, w in mst_edges)),
        "median_distance": med,
        "flag_ref": ref,
        "n_clusters": len(clusters),
        "clusters": clusters,
    }
    return clusters, flagged, info


def method_threshold(sim, threshold=0.60):
    """Similarity-threshold baseline: similarity >= threshold, components."""
    n = sim.shape[0]
    dist = 1.0 - sim
    clusters = clusters_from_threshold(sim, threshold)
    flagged, med, ref = flag_clusters(clusters, dist, n)
    info = {
        "threshold": threshold,
        "median_distance": med,
        "flag_ref": ref,
        "n_clusters": len(clusters),
        "clusters": clusters,
    }
    return clusters, flagged, info


METHODS = {
    "multiseed": lambda sim: method_multiseed(1.0 - sim),
    "single_cut_kruskal": lambda sim: method_single_cut_kruskal(1.0 - sim),
    "threshold_0.60": lambda sim: method_threshold(sim, 0.60),
}

# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------


def compute_metrics(pred_colluding, true_colluding, pred_labels, true_labels, n_honest):
    tp = len(pred_colluding & true_colluding)
    fp = len(pred_colluding - true_colluding)
    fn = len(true_colluding - pred_colluding)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    ari = float(adjusted_rand_score(true_labels, pred_labels))
    nmi = float(normalized_mutual_info_score(true_labels, pred_labels))
    fpr = fp / n_honest if n_honest > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ari": ari,
        "nmi": nmi,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_pred_colluding": len(pred_colluding),
        "n_true_colluding": len(true_colluding),
    }


# ----------------------------------------------------------------------
# Data generation
# ----------------------------------------------------------------------

NAMES5 = ["A", "B", "C", "D", "E"]
SIM5 = np.array(
    [
        [1.00, 0.98, 0.21, 0.26, 0.32],
        [0.98, 1.00, 0.23, 0.29, 0.34],
        [0.21, 0.23, 1.00, 0.71, 0.62],
        [0.26, 0.29, 0.71, 1.00, 0.68],
        [0.32, 0.34, 0.62, 0.68, 1.00],
    ]
)

# config -> (group sizes, within-group similarity mean)
CONFIGS = {
    "A": {"groups": [3, 4], "n_honest": 13, "within": 0.90},
    "B": {"groups": [3, 3, 4], "n_honest": 10, "within": 0.90},
    "C": {"groups": [3, 4], "n_honest": 13, "within": 0.75},
    "D": {"groups": [6, 6], "n_honest": 8, "within": 0.90},
}
NOISE_SD = 0.05
BETWEEN_GROUPS = 0.30
HONEST_HONEST = 0.60
HONEST_COLLUDING = 0.30


def generate_config(name, seed):
    """Generate one synthetic similarity matrix for a config and seed.

    Returns (sim, true_labels, true_colluding_set, n_honest).
    true_labels: colluding group 0,1,2,... ; honest clients share one label.
    """
    cfg = CONFIGS[name]
    rng = np.random.RandomState(seed)
    groups = cfg["groups"]
    n_honest = cfg["n_honest"]
    n = sum(groups) + n_honest
    # node -> group id (0..k-1 colluding, k = honest)
    node_group = []
    for gid, size in enumerate(groups):
        node_group.extend([gid] * size)
    node_group.extend([len(groups)] * n_honest)
    node_group = np.array(node_group)
    true_colluding = set(i for i, g in enumerate(node_group) if g < len(groups))
    sim = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            gi, gj = node_group[i], node_group[j]
            if gi == gj and gi < len(groups):
                mean = cfg["within"]
            elif gi < len(groups) and gj < len(groups):
                mean = BETWEEN_GROUPS
            elif gi == len(groups) and gj == len(groups):
                mean = HONEST_HONEST
            else:
                mean = HONEST_COLLUDING
            val = float(np.clip(rng.normal(mean, NOISE_SD), 0.0, 1.0))
            sim[i, j] = val
            sim[j, i] = val
    return sim, node_group, true_colluding, n_honest


# ----------------------------------------------------------------------
# 5-hospital validation
# ----------------------------------------------------------------------


def validate_five_hospitals():
    dist = 1.0 - SIM5
    n = 5
    true_colluding = {0, 1}  # A, B
    true_labels = np.array([0, 0, 1, 1, 1])  # {A,B} vs {C,D,E}
    out = {}
    for mname, fn in METHODS.items():
        clusters, flagged, info = fn(SIM5)
        pred_labels = partition_labels(clusters, n)
        met = compute_metrics(flagged, true_colluding, pred_labels, true_labels, 3)
        out[mname] = {"clusters": clusters, "flagged": sorted(flagged), "info": info, "metrics": met}
    # checks for the multi-seed method
    ms = out["multiseed"]
    mw = ms["info"]["merge_weights"]
    expected_mw = [0.02, 0.29, 0.32, 0.66]
    merge_ok = all(abs(a - b) < 1e-9 for a, b in zip(mw, expected_mw)) and len(mw) == 4
    total_ok = abs(ms["info"]["mst_total"] - 1.29) < 1e-9
    clusters_ok = sorted([sorted(c) for c in ms["clusters"]]) == [[0, 1], [2, 3, 4]]
    flagged_ok = ms["flagged"] == [0, 1]
    checks = {
        "merge_sequence_matches": bool(merge_ok),
        "mst_total_matches_1.29": bool(total_ok),
        "clusters_are_AB_and_CDE": bool(clusters_ok),
        "flagged_is_AB": bool(flagged_ok),
    }
    return out, checks


# ----------------------------------------------------------------------
# Run all synthetic configs
# ----------------------------------------------------------------------


def run_all(seeds=(0, 1, 2, 3, 4)):
    rows = []
    for cfg_name in ["A", "B", "C", "D"]:
        for seed in seeds:
            sim, true_labels, true_colluding, n_honest = generate_config(cfg_name, seed)
            n = sim.shape[0]
            for mname, fn in METHODS.items():
                clusters, flagged, info = fn(sim)
                pred_labels = partition_labels(clusters, n)
                met = compute_metrics(flagged, true_colluding, pred_labels, true_labels, n_honest)
                row = {
                    "config": cfg_name,
                    "seed": seed,
                    "method": mname,
                    "precision": met["precision"],
                    "recall": met["recall"],
                    "f1": met["f1"],
                    "ari": met["ari"],
                    "nmi": met["nmi"],
                    "fpr": met["fpr"],
                    "tp": met["tp"],
                    "fp": met["fp"],
                    "fn": met["fn"],
                    "n_pred_colluding": met["n_pred_colluding"],
                    "n_true_colluding": met["n_true_colluding"],
                    "n_clusters": info["n_clusters"],
                    "cut_threshold": info.get("cut_threshold", ""),
                    "largest_gap": info.get("largest_gap", ""),
                }
                rows.append(row)
    return rows


def aggregate(rows):
    agg = []
    metrics = ["precision", "recall", "f1", "ari", "nmi", "fpr"]
    for cfg_name in ["A", "B", "C", "D"]:
        for mname in METHODS:
            sub = [r for r in rows if r["config"] == cfg_name and r["method"] == mname]
            entry = {"config": cfg_name, "method": mname, "n_seeds": len(sub)}
            for m in metrics:
                vals = np.array([r[m] for r in sub], dtype=float)
                entry[m + "_mean"] = float(np.mean(vals))
                entry[m + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg.append(entry)
    return agg


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main():
    print("== 5-hospital validation ==")
    val, checks = validate_five_hospitals()
    for mname, res in val.items():
        print(f"[{mname}] clusters={res['clusters']} flagged={res['flagged']}")
        print(f"    info: {json.dumps(res['info'], ensure_ascii=False, default=str)}")
        print(f"    metrics: {res['metrics']}")
    print("checks:", checks)
    print("validation PASS" if all(checks.values()) else "validation FAIL")

    print("\n== synthetic configs (seeds 0-4) ==")
    rows = run_all()
    per_cfg_fields = [
        "config", "seed", "method", "precision", "recall", "f1", "ari", "nmi",
        "fpr", "tp", "fp", "fn", "n_pred_colluding", "n_true_colluding",
        "n_clusters", "cut_threshold", "largest_gap",
    ]
    for cfg_name in ["A", "B", "C", "D"]:
        sub = [r for r in rows if r["config"] == cfg_name]
        write_csv(
            os.path.join(HERE, f"canonical_results_config{cfg_name}.csv"), sub, per_cfg_fields
        )
    agg = aggregate(rows)
    agg_fields = ["config", "method", "n_seeds"]
    for m in ["precision", "recall", "f1", "ari", "nmi", "fpr"]:
        agg_fields += [m + "_mean", m + "_std"]
    write_csv(os.path.join(HERE, "canonical_results_aggregated.csv"), agg, agg_fields)

    # save the raw per-seed rows and validation as JSON for audit
    with open(os.path.join(HERE, "canonical_results_raw.json"), "w", encoding="utf-8") as f:
        json.dump({"validation": val, "checks": checks, "rows": rows, "aggregated": agg},
                  f, ensure_ascii=False, indent=2, default=str)
    print("\n== aggregated (mean +/- std over 5 seeds) ==")
    for e in agg:
        print(
            f"{e['config']} {e['method']:20s} "
            f"P {e['precision_mean']:.3f}+/-{e['precision_std']:.3f} "
            f"R {e['recall_mean']:.3f}+/-{e['recall_std']:.3f} "
            f"F1 {e['f1_mean']:.3f}+/-{e['f1_std']:.3f} "
            f"ARI {e['ari_mean']:.3f}+/-{e['ari_std']:.3f} "
            f"NMI {e['nmi_mean']:.3f}+/-{e['nmi_std']:.3f} "
            f"FPR {e['fpr_mean']:.3f}+/-{e['fpr_std']:.3f}"
        )
    return val, checks, rows, agg


if __name__ == "__main__":
    main()
