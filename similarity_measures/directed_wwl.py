"""
directed_wwl.py

Directed Wasserstein Weisfeiler-Lehman (WWL) similarity for labeled DAGs.

Adapted from:
    Togninalli, M., Ghisu, E., Llinares-Lopez, F., Rieck, B., & Borgwardt, K.
    (2019). Wasserstein Weisfeiler-Lehman Graph Kernels. NeurIPS.

The published WWL assumes undirected edges. This version uses networkx's
directed WL refinement, which aggregates predecessor (prerequisite) and
successor labels separately, so edge direction is preserved. Describe it in
a write-up as "WWL adapted to directed graphs."

How the distance is computed
----------------------------
WWL = Wasserstein distance between the two graphs' node embeddings, where a
node's embedding is its WL labels at iterations 0..h and the ground distance
is normalized Hamming distance (paper Eq. 8), with uniform mass per node.

Because WL labels are nested refinements (labels that differ at iteration i
differ at every later iteration), that ground distance is a tree metric, and
the Wasserstein distance has an exact closed form:

    W1 = mean over iterations 0..h of the total variation distance
         between the two graphs' WL label distributions at that iteration.

This matches an exact optimal-transport solver to floating-point precision,
with no OT library needed. NOTE: the closed form is valid ONLY for
categorical labels + Hamming ground distance + uniform node weights. If you
switch to continuous features (one-hot vectors, embeddings) or weight nodes
(e.g. by credit hours), you need a general OT solver (e.g. POT's ot.emd2).

Basic usage
-----------
    from directed_wwl import wwl_similarity
    sim = wwl_similarity(G1, G2, label_attr="course_type", h=2)

    # Many comparisons: hash each graph once, then compare.
    from directed_wwl import wl_signature, similarity_from_signatures
    sigs = {name: wl_signature(G, "course_type", h=2) for name, G in graphs.items()}
    sim = similarity_from_signatures(sigs["prog_a"], sigs["prog_b"])

Requirements
------------
networkx >= 3.5 (earlier versions did not distinguish in- from out-edges
in WL hashing for directed graphs).
"""

import hashlib
import re
import warnings
from collections import Counter

import networkx as nx

MISSING_LABEL = "__missing__"


# ---------------------------------------------------------------------------
# Setup checks
# ---------------------------------------------------------------------------
def _check_networkx_version():
    match = re.match(r"(\d+)\.(\d+)", nx.__version__)
    if match and (int(match.group(1)), int(match.group(2))) < (3, 5):
        raise ImportError(
            f"networkx {nx.__version__} found; >= 3.5 is required because "
            f"earlier versions ignore edge direction in WL hashing."
        )


_check_networkx_version()


def _check_graph(G, name):
    if not isinstance(G, nx.DiGraph) or G.is_multigraph():
        raise TypeError(
            f"{name} must be a networkx DiGraph (not a Graph or MultiDiGraph); "
            f"an undirected graph would discard prerequisite direction."
        )
    if G.number_of_nodes() == 0:
        raise ValueError(f"{name} has no nodes.")
    if not nx.is_directed_acyclic_graph(G):
        warnings.warn(f"{name} is not a DAG; the method still runs, but check your data.")


# ---------------------------------------------------------------------------
# Step 1: initial labels
# ---------------------------------------------------------------------------
def _label_code(value):
    """Map any label value to a fixed-length code.

    networkx joins neighbor labels as plain strings with no separator, so
    variable-length free-text labels could in principle produce ambiguous
    concatenations. Fixed-length codes rule that out. The code depends only
    on the label value, so it is identical across every graph you compare.
    """
    return hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).hexdigest()


def _prepare_graph(G, label_attr):
    """Copy G keeping only structure plus a coded label on each node.

    NO ONE-HOT ENCODING IS NEEDED.
    Categorical WWL only asks whether two labels are equal, so plain values
    such as "ai_required", "ai_elective", "cs_required", "cs_elective" work
    as-is (any value with a stable str() works).

    You WOULD need one-hot (or other numeric vectors) only if you switch to:
      - continuous WWL (paper Eq. 5 averages neighbor feature vectors), or
      - Fused Gromov-Wasserstein (its feature cost is a vector distance).
    Both also require a general OT solver instead of the closed form here.

    If your two facets are in separate attributes (e.g. "dept" and
    "requirement"), combine them into one label before calling, e.g.:
        for n, d in G.nodes(data=True):
            d["course_type"] = f"{d['dept']}_{d['requirement']}"
    """
    H = nx.DiGraph()
    missing = 0
    for n, data in G.nodes(data=True):
        value = data.get(label_attr)
        if value is None:
            missing += 1
            value = MISSING_LABEL
        H.add_node(n, _wl_label=_label_code(value))
    H.add_edges_from(G.edges())  # edge attributes intentionally dropped
    if missing:
        warnings.warn(
            f"{missing} node(s) lack attribute '{label_attr}'; they were "
            f"given the label '{MISSING_LABEL}'."
        )
    return H


# ---------------------------------------------------------------------------
# Step 2: directed WL labels per node (via networkx)
# ---------------------------------------------------------------------------
def wl_signature(G, label_attr="course_type", h=2):
    """Per-iteration WL label distributions for one graph.

    Returns a list of length h + 1. Entry i is a dict mapping each WL label
    at iteration i to the fraction of nodes carrying it.

    Hash each graph once with this function and reuse the result for every
    comparison; hashes are content-based, so signatures from different
    graphs are directly comparable as long as label_attr and h match.
    """
    if h < 0:
        raise ValueError("h must be >= 0")
    _check_graph(G, "graph")
    H = _prepare_graph(G, label_attr)

    with warnings.catch_warnings():
        # networkx >= 3.5 emits a notice that directed hashes changed; expected.
        warnings.simplefilter("ignore", UserWarning)
        node_hashes = nx.weisfeiler_lehman_subgraph_hashes(
            H,
            node_attr="_wl_label",
            iterations=max(h, 1),  # networkx requires >= 1; sliced below for h = 0
            include_initial_labels=True,
        )

    n = H.number_of_nodes()
    signature = []
    for i in range(h + 1):
        counts = Counter(labels[i] for labels in node_hashes.values())
        signature.append({label: c / n for label, c in counts.items()})
    return signature


# ---------------------------------------------------------------------------
# Step 3: closed-form Wasserstein distance between signatures
# ---------------------------------------------------------------------------
def distance_from_signatures(sig1, sig2):
    """Directed WWL distance in [0, 1] from two wl_signature() results."""
    if len(sig1) != len(sig2):
        raise ValueError("Signatures were computed with different h.")
    total = 0.0
    # p is G1's label distribution
    # q is G2's label distribution
    for p, q in zip(sig1, sig2):
        # p.keys() | q.keys() takes union of labels appearing in either graph
        # sum, abs gets total variation distance between the two distributions
        # 0.5 handles mismatch counting twice instead of once
        tv = 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in p.keys() | q.keys())
        total += tv
    # averages mismatch over the h+1 iterations and campls result to [0,1]
    return min(max(total / len(sig1), 0.0), 1.0)


def similarity_from_signatures(sig1, sig2):
    """Directed WWL similarity in [0, 1] from two wl_signature() results."""
    return 1.0 - distance_from_signatures(sig1, sig2)


# ---------------------------------------------------------------------------
# Public API for a single pair
# ---------------------------------------------------------------------------
def wwl_distance(G1, G2, label_attr="course_type", h=2):
    """Directed WWL distance in [0, 1]. 0 = identical WL label distributions."""
    _check_graph(G1, "G1")
    _check_graph(G2, "G2")
    return distance_from_signatures(
        wl_signature(G1, label_attr, h), wl_signature(G2, label_attr, h)
    )


def wwl_similarity(G1, G2, label_attr="course_type", h=2):
    """Directed WWL similarity in [0, 1]. 1 = most similar.

    Defined as 1 - W1, analogous to the matching-based methods in
    Soundarajan et al. (1 minus average matching cost). Ranking by this
    (descending) is identical to ranking by wwl_distance (ascending).
    Isomorphic labeled graphs always score 1.0, but 1.0 does not guarantee
    isomorphism.
    """
    return 1.0 - wwl_distance(G1, G2, label_attr, h)


def wwl_kernel(G1, G2, lam=1.0, label_attr="course_type", h=2):
    """Laplacian kernel exp(-lam * W1), as in the WWL paper (Eq. 10).

    Only needed for kernel methods such as an SVM. It is monotone in the
    distance, so it gives the same rankings as wwl_similarity.
    """
    import math

    return math.exp(-lam * wwl_distance(G1, G2, label_attr, h))


# ---------------------------------------------------------------------------
# Sanity checks / demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    def build(edges, labels):
        G = nx.DiGraph(edges)
        nx.set_node_attributes(G, labels, "course_type")
        return G

    base_labels = {
        "cs1": "cs_required", "cs2": "cs_required", "ai1": "ai_required",
        "ai_el1": "ai_elective", "cs_el1": "cs_elective",
    }
    # Two CS required courses feed AI required, which feeds an AI elective.
    prog_a = build([("cs1", "cs2"), ("cs2", "ai1"), ("ai1", "ai_el1"), ("cs2", "cs_el1")],
                   base_labels)
    # Same structure and labels, different course names -> should be 1.0.
    prog_a_renamed = nx.relabel_nodes(prog_a, {n: n + "_x" for n in prog_a})
    # Same labels, but the AI elective hangs off cs2 instead of ai1.
    prog_b = build([("cs1", "cs2"), ("cs2", "ai1"), ("cs2", "ai_el1"), ("cs2", "cs_el1")],
                   base_labels)

    # Direction test: out-star vs in-star with identical labels.
    star_labels = {"hub": "cs_required", "x": "ai_elective", "y": "ai_elective"}
    out_star = build([("hub", "x"), ("hub", "y")], star_labels)
    in_star = build([("x", "hub"), ("y", "hub")], star_labels)

    print(f"networkx {nx.__version__}")
    print("identical (renamed)   :", round(wwl_similarity(prog_a, prog_a_renamed), 4))
    print("prog_a vs prog_b, h=1 :", round(wwl_similarity(prog_a, prog_b, h=1), 4))
    print("prog_a vs prog_b, h=2 :", round(wwl_similarity(prog_a, prog_b, h=2), 4))
    print("out-star vs in-star   :", round(wwl_similarity(out_star, in_star), 4))
    print("  same, h=0 (labels only, direction irrelevant):",
          round(wwl_similarity(out_star, in_star, h=0), 4))
    print("prog_a vs out-star (different sizes):", round(wwl_similarity(prog_a, out_star), 4))