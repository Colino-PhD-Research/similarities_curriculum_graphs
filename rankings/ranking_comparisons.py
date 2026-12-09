"""
Compare network-similarity methods through the rankings they produce
(Soundarajan, Eliassi-Rad & Gallagher, "A Guide to Selecting a Network Similarity Method",
Section 4 and the cross-sectional / longitudinal experiments of Section 5).

Pipeline for one reference network G_r and comparison networks H_1..H_k:
    scores      methods x networks     similarity of each H_i to G_r under each method
    kendall     methods x methods      Kendall-Tau distance (0 = same ranking, 0.5 = unrelated, 1 = reversed)
    kendall_p   methods x methods      p-value of each Kendall-Tau correlation
    ndcg        methods x methods      nDCG, averaged over using each ranking as the 'true' one
    consensus   networks               Kemeny-Young consensus ranking
    to_consensus methods               Kendall-Tau distance of each method from the consensus
"""
from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Mapping

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial.distance import canberra
from scipy.stats import kendalltau, rankdata
from sklearn.metrics import ndcg_score

FeatureFn = Callable[[nx.Graph], np.ndarray]          # e.g. SimilarityMeasures().netsimile
PairwiseFn = Callable[[nx.Graph, nx.Graph], float]    # e.g. a future SVM- or matching-based method


# --------------------------------------------------------------------------- scores

# hand-verified
def similarity_scores(
    reference: nx.Graph,
    comparisons: Mapping[str, nx.Graph],
    feature_methods: Mapping[str, FeatureFn] | None = None,
    pairwise_methods: Mapping[str, PairwiseFn] | None = None,
) -> pd.DataFrame:
    """Similarity of every comparison network to the reference, one row per method.

    feature_methods: vector-based methods (graph -> feature vector). Each graph's features are
        computed once, and similarity is 1 - Canberra(F_ref, F_H), the same formula as
        Similarity.find_similarity. Use functools.partial for keyword arguments, e.g.
        partial(sm.infomap, infomap_type="in").
    pairwise_methods: methods that score a pair of graphs directly (classifier- and
        matching-based methods), called as fn(reference, H).
    """
    rows: dict[str, dict[str, float]] = {}
    for name, fn in (feature_methods or {}).items():
        f_ref = np.atleast_1d(fn(reference)).astype(float)
        rows[name] = {
            h: 1.0 - canberra(f_ref, np.atleast_1d(fn(H)).astype(float))
            for h, H in comparisons.items()
        }
    for name, fn in (pairwise_methods or {}).items():
        rows[name] = {h: float(fn(reference, H)) for h, H in comparisons.items()}
    return pd.DataFrame.from_dict(rows, orient="index")[list(comparisons)]


# hand-verified
def rankings(scores: pd.DataFrame) -> pd.DataFrame:
    """Rank position of each network under each method (1 = most similar; ties share the best rank)."""
    return scores.apply(lambda row: pd.Series(rankdata(-row.to_numpy(), method="min"),
                                              index=row.index), axis=1).astype(int)


# --------------------------------------------------------------------------- pairwise comparisons

# hand-verified
def _ndcg(true_scores: np.ndarray, predicted_scores: np.ndarray) -> float:
    """nDCG of one ranking against another treated as ground truth. Relevance is the rank
    position under the 'true' method: k for its most similar network down to 1 for its least."""
    if np.isnan(true_scores).any() or np.isnan(predicted_scores).any():
        return np.nan
    relevance = rankdata(true_scores)          # average ranks for ties
    return float(ndcg_score([relevance], [predicted_scores]))


# hand-verified
def pairwise_correlations(scores: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Kendall-Tau distance, its p-value, and symmetric nDCG for every pair of methods."""
    names = list(scores.index)
    S = scores.to_numpy(dtype=float)
    m = len(names)
    dist = np.zeros((m, m))
    pval = np.full((m, m), np.nan)
    ndcg = np.ones((m, m))
    for a, b in combinations(range(m), 2):
        tau, p = kendalltau(S[a], S[b])
        dist[a, b] = dist[b, a] = (1.0 - tau) / 2.0
        pval[a, b] = pval[b, a] = p
        ndcg[a, b] = ndcg[b, a] = (_ndcg(S[a], S[b]) + _ndcg(S[b], S[a])) / 2.0

    def frame(X):
        return pd.DataFrame(X, index=names, columns=names)

    return {"kendall": frame(dist), "kendall_p": frame(pval), "ndcg": frame(ndcg)}


# --------------------------------------------------------------------------- Kemeny-Young consensus

# hand-verified
def kemeny_consensus(scores: pd.DataFrame) -> pd.Series:
    """Exact Kemeny-Young consensus of the methods' rankings, solved as an integer program.

    P[i, j] = number of methods ranking network i strictly above network j. The consensus is the
    ordering maximizing the sum of P[i, j] over pairs it places i above j. Variables y_ij (i < j)
    are 1 when i is above j; the triangle constraints rule out cycles, so any feasible solution
    is a total order. Returns the consensus position of each network (1 = most similar), sorted.
    """
    items = list(scores.columns)
    k = len(items)

    # if we only have one item there's not ranking to do, that item will always be 1
    if k == 1:
            return pd.Series([1], index=items, name="consensus_rank")

    # Otherwise let's calculate our P matrix
    S = scores.to_numpy(dtype=float) # shape (m. k): methods x networks
    # S[:, :, None] -> shape (m, k, 1)
    # S[:, None, :] -> shape (m, 1, k)
    # (S[:, :, None] > S[:, None, :]) -> shape (m, k, k)
    P = (S[:, :, None] > S[:, None, :]).sum(axis=0) # shape (k, k): network x network

    # test all possible rankings and calculate a score for each ranking (later we will compare them)
    pairs = list(combinations(range(k), 2))
    var = {pair: idx for idx, pair in enumerate(pairs)}
    # maximize sum (P_ij - P_ji) y_ij  ->  minimize the negative
    c = np.array([-(P[i, j] - P[j, i]) for i, j in pairs], dtype=float)

    rows, cols, vals, upper = [], [], [], []
    r = 0
    # for each triple i < j < l, there are exactly two possible cycles, and each one gets a constraint
    # this is needed because we want to forbid the solver from making cycles which ruin the meaning of a ranking (ex A > B, B > C, C > A)
    for i, j, l in combinations(range(k), 3):
        # no cycle i>j>l>i:  y_ij + y_jl - y_il <= 1 ; no cycle i>l>j>i:  -y_ij - y_jl + y_il <= 0
        for coeffs, ub in (((1, 1, -1), 1), ((-1, -1, 1), 0)):
            for pair, coef in zip(((i, j), (j, l), (i, l)), coeffs):
                rows.append(r); cols.append(var[pair]); vals.append(coef)
            upper.append(ub)
            r += 1

    constraints = []
    # if there are constraints from the previous step (r > 0)
    if r:
        # build sparse matrix from the triplets
        A = coo_matrix((vals, (rows, cols)), shape=(r, len(pairs)))
        constraints.append(LinearConstraint(A, -np.inf, np.array(upper, dtype=float))) # matrix, lower bound, upper bound

    # integrality makes sure every variable is an integer
    # bounds set to be between 0 and 1 to make every variable binary
    # solve problem with our constraints
    res = milp(c, constraints=constraints, integrality=np.ones(len(pairs)), bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError(f"Kemeny MILP failed: {res.message}")

    # round because solver can return floats like 0.9999
    y = np.round(res.x).astype(int)
    wins = np.zeros(k, dtype=int)      # number of networks each one is placed above
    for (i, j), idx in var.items():
        if y[idx]:
            wins[i] += 1
        else:
            wins[j] += 1
    position = k - wins      # 1 = top of the consensus (position 1 is index 0)
    return pd.Series(position, index=items, name="consensus_rank").sort_values()


# hand-verified
def distance_to_consensus(scores: pd.DataFrame, consensus: pd.Series) -> pd.Series:
    """Kendall-Tau distance between each method's ranking and the consensus, smallest first."""
    # similarity- higher is more similar
    # consensus - lower is more similar
    target = -consensus.reindex(scores.columns).to_numpy(dtype=float)   #  make so higher = more similar
    out = {}
    for name, row in scores.iterrows():
        tau, _ = kendalltau(row.to_numpy(dtype=float), target)
        out[name] = (1.0 - tau) / 2.0
    return pd.Series(out, name="kendall_to_consensus").sort_values()


# --------------------------------------------------------------------------- one reference network

# hand-verified
@dataclass
class RankingComparison:
    scores: pd.DataFrame        # methods x networks
    kendall: pd.DataFrame       # methods x methods, Kendall-Tau distance
    kendall_p: pd.DataFrame     # methods x methods, p-values
    ndcg: pd.DataFrame          # methods x methods
    consensus: pd.Series        # network -> consensus position
    to_consensus: pd.Series     # method -> Kendall-Tau distance from consensus

    @property
    def ranks(self) -> pd.DataFrame:
        return rankings(self.scores)

    def significant(self, alpha: float = 0.1) -> pd.DataFrame:
        """Boolean methods x methods matrix of correlations significant at alpha (paper: 0.1)."""
        return self.kendall_p < alpha

    def closest_to_consensus(self, n: int = 5) -> list[str]:
        """The n methods nearest the consensus: one column of the paper's Table 5."""
        return list(self.to_consensus.index[:n])


# hand-verified
def compare_methods(
    reference: nx.Graph,
    comparisons: Mapping[str, nx.Graph],
    feature_methods: Mapping[str, FeatureFn] | None = None,
    pairwise_methods: Mapping[str, PairwiseFn] | None = None,
) -> RankingComparison:
    scores = similarity_scores(reference, comparisons, feature_methods, pairwise_methods)
    corr = pairwise_correlations(scores)
    consensus = kemeny_consensus(scores)
    return RankingComparison(scores=scores, consensus=consensus,
                             to_consensus=distance_to_consensus(scores, consensus), **corr)


# --------------------------------------------------------------------------- experiment helpers

# hand-verified
def make_baselines(G: nx.Graph, frac: float = 0.05, seed: int = 0) -> dict[str, nx.Graph]:
    """Section 5.3 baselines: delete a random frac of edges, and rewire a random frac of edges
    with degree-preserving double edge swaps (each swap rewires two edges)."""
    rng = random.Random(seed)
    m = G.number_of_edges()

    deleted = G.copy()
    deleted.remove_edges_from(rng.sample(list(G.edges()), int(round(frac * m))))

    """
    Note: the paper doesn't mention HOW the rewiring is done. With this in mind, we 
    go the simpler route of swapping edges as this does count as rewiring and makes it much simpler to keep node degrees fixed
    According to Claude, this method of double edge swap is known as the Maslov-Sneppen method and is rather standard when randomizing graphs while maintaining node degrees
    """
    rewired = G.copy()
    nswap = max(1, math.ceil(frac * m / 2))
    if G.is_directed():
        # double_edge_swap is undirected-only; see directed_double_edge_swap below
        directed_double_edge_swap(rewired, nswap=nswap, max_tries=100 * nswap, seed=seed)
    else:
        # double edge swap does "swap two edges int the graph while keeping the node degrees fixed" https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.swap.double_edge_swap.html
        nx.double_edge_swap(rewired, nswap=nswap, max_tries=100 * nswap, seed=seed)
    return {"deleted": deleted, "rewired": rewired}


def directed_double_edge_swap(G: nx.DiGraph, nswap: int = 1, max_tries: int = 100,
                              seed: int = 0) -> nx.DiGraph:
    """Directed version of nx.double_edge_swap, in place: pick edges a -> b and c -> d, replace
    them with a -> d and c -> b. Every node keeps its in- and out-degree.

    A swap is rejected if it would create a self-loop, an edge that already exists, or (when G
    starts acyclic) a directed cycle, so a prerequisite DAG stays a DAG; the curriculum
    measures and portrait divergence need that. Edge attributes move with their tail node's
    old edge. If max_tries runs out before nswap swaps are done, warns and keeps the swaps
    made so far (small curricula can have very few legal swaps).
    """
    rng = random.Random(seed)
    keep_acyclic = nx.is_directed_acyclic_graph(G)
    done = tries = 0
    while done < nswap and tries < max_tries:
        tries += 1
        edges = list(G.edges())
        if len(edges) < 2:
            break
        (a, b), (c, d) = rng.sample(edges, 2)
        if len({a, b, c, d}) < 4 or G.has_edge(a, d) or G.has_edge(c, b):
            continue   # would make a self-loop / parallel edge, or is a no-op
        attrs_ab, attrs_cd = G.edges[a, b], G.edges[c, d]
        G.remove_edges_from([(a, b), (c, d)])
        G.add_edge(a, d, **attrs_ab)
        G.add_edge(c, b, **attrs_cd)
        # a new edge u -> v closes a cycle exactly when v already reaches u
        if keep_acyclic and (nx.has_path(G, d, a) or nx.has_path(G, b, c)):
            G.remove_edges_from([(a, d), (c, b)])             # undo
            G.add_edge(a, b, **attrs_ab)
            G.add_edge(c, d, **attrs_cd)
            continue
        done += 1
    if done < nswap:
        warnings.warn(f"directed_double_edge_swap: only {done} of {nswap} swaps after "
                      f"{tries} tries; the rewired baseline is closer to the original")
    return G


# hand-verified
def cross_sectional_experiment(
    networks: Mapping[str, nx.Graph],
    feature_methods: Mapping[str, FeatureFn] | None = None,
    pairwise_methods: Mapping[str, PairwiseFn] | None = None,
    frac: float = 0.05,
    seed: int = 0,
) -> dict[str, RankingComparison]:
    """Use each network in turn as the reference; rank the others plus its two baselines."""
    return {ref_name: cross_sectional_reference(ref_name, networks, feature_methods,
                                                pairwise_methods, frac, seed)
            for ref_name in networks}


def cross_sectional_reference(
    ref_name: str,
    networks: Mapping[str, nx.Graph],
    feature_methods: Mapping[str, FeatureFn] | None = None,
    pairwise_methods: Mapping[str, PairwiseFn] | None = None,
    frac: float = 0.05,
    seed: int = 0,
) -> RankingComparison:
    """One reference of the cross-sectional experiment: rank every other network in
    `networks` plus the reference's two baselines. Split out so callers can run (and save)
    one reference at a time."""
    G_ref = networks[ref_name]
    comparisons = {name: H for name, H in networks.items() if name != ref_name}
    for kind, H in make_baselines(G_ref, frac, seed).items():
        comparisons[f"{ref_name}-{kind}"] = H
    return compare_methods(G_ref, comparisons, feature_methods, pairwise_methods)


# hand-verified
# returns indices of upper right triangle (excluding the diagonal)
def _upper(df: pd.DataFrame) -> np.ndarray:
    return df.to_numpy()[np.triu_indices(len(df), k=1)]


# hand-verfied
def summarize(results: Mapping[str, RankingComparison], alpha: float = 0.1) -> pd.DataFrame:
    """Statistics pooled over every method pair (upper triangle) of every reference network,
    as in Section 5.3: mean/std Kendall-Tau distance, mean/std nDCG, fraction significant."""
    kd = np.concatenate([_upper(r.kendall) for r in results.values()])
    nd = np.concatenate([_upper(r.ndcg) for r in results.values()])
    pv = np.concatenate([_upper(r.kendall_p) for r in results.values()])
    return pd.DataFrame({
        "mean": [np.nanmean(kd), np.nanmean(nd), np.nanmean(pv < alpha)],
        "std": [np.nanstd(kd), np.nanstd(nd), np.nan],
    }, index=["kendall_distance", "ndcg", f"fraction_significant_p<{alpha}"])

# hand-verified
def average_matrix(results: Mapping[str, RankingComparison], field: str = "kendall") -> pd.DataFrame:
    """Method x method matrix averaged over reference networks (e.g. RW vs RWR across all networks)."""
    frames = [getattr(r, field) for r in results.values()]
    return sum(frames) / len(frames)

# hand-verified
def consensus_table(results: Mapping[str, RankingComparison], n: int = 5) -> pd.DataFrame:
    """Table 5: the n methods closest to the consensus, one column per reference network."""
    return pd.DataFrame({ref: r.closest_to_consensus(n) for ref, r in results.items()})

# hand-verified
def consensus_distance_table(results: Mapping[str, RankingComparison]) -> pd.DataFrame:
    """Figure 7: methods x reference networks, Kendall-Tau distance from each consensus."""
    return pd.DataFrame({ref: r.to_consensus for ref, r in results.items()})


# --------------------------------------------------------------------------- plotting

# hand-verified
def plot_heatmap(matrix: pd.DataFrame, title: str = "", order: list[str] | None = None,
                 vmin: float = 0.0, vmax: float = 1.0, cmap: str = "jet", ax=None):
    """Heatmap in the style of the paper's figures. Pass order to fix the method order."""
    import matplotlib.pyplot as plt

    if order is not None:
        matrix = matrix.loc[order]                      # reorder rows (methods)
        if set(order) == set(matrix.columns):           # square method x method matrix
            matrix = matrix[order]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax,
                   origin="lower", interpolation="nearest")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=90)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_title(title)
    ax.figure.colorbar(im, ax=ax)
    ax.figure.tight_layout()
    return ax

# hand-verified
def plot_significance(result: RankingComparison, alpha: float = 0.1, title: str = "",
                      order: list[str] | None = None, ax=None):
    """Black = significant at alpha, white = not, as in the technical report's figures."""
    return plot_heatmap(result.significant(alpha).astype(float), title=title, order=order,
                        cmap="gray_r", ax=ax)


# --------------------------------------------------------------------------- example

if __name__ == "__main__":
    from functools import partial
    from similarity_measures.similarity_measures import SimilarityMeasures

    sm = SimilarityMeasures()
    feature_methods = {
        "NetSim": sm.netsimile,
        "d-RWDist": sm.rw_distance,
        "IMIn": partial(sm.infomap, infomap_type="in"),
        "IMKnown": partial(sm.infomap, infomap_type="known"),
        "IM-In&Known": partial(sm.infomap, infomap_type="in_and_known"),
        "Degs": sm.degree,
        "Dens": sm.density,
        "Trans": sm.transitivity,
        "Eigs": sm.eigenvalues,
        "LBD": sm.lbd,
    }

    networks = {   # replace with Grad, Undergrad, Amazon, DBLP, LJ1, LJ2, Email
        "ER": nx.gnp_random_graph(300, 0.05, seed=1),
        "BA": nx.barabasi_albert_graph(300, 7, seed=2),
        "WS": nx.watts_strogatz_graph(300, 14, 0.1, seed=3),
        "SBM": nx.stochastic_block_model([100, 100, 100], [[0.12, 0.01, 0.01],
                                                           [0.01, 0.12, 0.01],
                                                           [0.01, 0.01, 0.12]], seed=4),
    }

    results = cross_sectional_experiment(networks, feature_methods)
    print(summarize(results), "\n")
    print(consensus_table(results), "\n")

    import matplotlib.pyplot as plt
    plot_heatmap(results["BA"].kendall, "BA: Kendall-Tau distances")
    plot_heatmap(results["BA"].ndcg, "BA: nDCG")
    plot_significance(results["BA"], title="BA: significant at p = 0.1")
    plt.show()