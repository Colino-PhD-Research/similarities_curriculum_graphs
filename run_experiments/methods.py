"""
The similarity methods the experiments can run, grouped into method sets.

"paper" (default): the 20 methods of Soundarajan, Eliassi-Rad & Gallagher (2014), Table 1,
keyed by the names the paper uses. Undirected.
    FEATURE_METHODS:  vector-based, graph -> feature vector (similarity = 1 - Canberra)
    PAIRWISE_METHODS: classifier- and matching-based, (G_ref, H) -> similarity score
                      (built from SAMPLERS + PAIRWISE_SPECS: which samples, scored how)

"directed": methods for directed curriculum graphs (edges prerequisite -> course), not in the
paper: directed NetSimile, directed statistics and LBD, Curricular Analytics metrics, directed
WWL and portrait divergence. See DIRECTED below.

METHOD_SETS maps each set's name to a MethodSet; run_experiments.py picks one with --methods.
"""
from dataclasses import dataclass, field
from functools import partial
from typing import Callable

import numpy as np

from similarity_measures.directed_wwl import similarity_from_signatures, wl_signature
from similarity_measures.similarity_measures import (Similarity, SimilarityMeasures,
                                                     match_similarity, svm_similarity)
from similarity_measures.similarity_measures_curriculum import SimilarityMeasuresCurriculum

sm = SimilarityMeasures()

FEATURE_METHODS = {
    "NetSimile":    sm.netsimile,
    "d-RW-Dist":    sm.rw_distance,
    "IMIn":         partial(sm.infomap, infomap_type="in"),
    "IMKnown":      partial(sm.infomap, infomap_type="known"),
    "IMIn&Known":   partial(sm.infomap, infomap_type="in_and_known"),
    "Degree":       sm.degree,
    "Density":      sm.density,
    "Transitivity": sm.transitivity,
    "Eigenvalues":  sm.eigenvalues,
    "LBD":          sm.lbd,
}

# The samples each pairwise method is built on: graph -> sample matrix (one row per sampled
# node / community). Each sampler is seeded, so a graph always gets the same samples, and the
# SVM and matching versions of a method share them (e.g. BFS and BFS-Dist both use "BFS").
# netsimile's "svm" and "match" types return the same node sample, so either works here.
SAMPLERS = {
    "NetSimile": partial(sm.netsimile, netsimile_type="svm"),
    "AB": sm.AB, "BFS": sm.BFS, "RW": sm.RW, "RWR": sm.RWR,
}

# pairwise method name -> (key into SAMPLERS, scorer(F_ref, F_H) -> similarity)
PAIRWISE_SPECS = {"NetSimileSVM": ("NetSimile", svm_similarity),
                  "NetSimile-Dist": ("NetSimile", match_similarity)}
for _name in ["AB", "BFS", "RW", "RWR"]:
    PAIRWISE_SPECS[_name] = (_name, svm_similarity)              # classifier-based
    PAIRWISE_SPECS[f"{_name}-Dist"] = (_name, match_similarity)  # matching-based


def _pairwise(sampler, scorer):
    # same as Similarity.find_similarity(G1, G2, "svm" / "match", sampler)
    return lambda G1, G2: scorer(sampler(G1), sampler(G2))


# (G_ref, H) -> similarity, sampling both graphs on every call. run_experiments.py
# builds cached versions from SAMPLERS and PAIRWISE_SPECS instead.
PAIRWISE_METHODS = {name: _pairwise(SAMPLERS[key], scorer)
                    for name, (key, scorer) in PAIRWISE_SPECS.items()}

# fixed order for heatmaps, grouped micro / mezzo / macro as in Table 1
#METHOD_ORDER = [
#    "NetSimile", "NetSimileSVM", "NetSimile-Dist",
#    "d-RW-Dist", "IMIn", "IMKnown", "IMIn&Known",
#    "AB", "BFS", "RW", "RWR", "AB-Dist", "BFS-Dist", "RW-Dist", "RWR-Dist",
#    "Degree", "Density", "Transitivity", "Eigenvalues", "LBD"
#]

METHOD_ORDER = [
    "AB-Dist",  "RW-Dist", "RWR-Dist", "BFS-Dist",
    "Degree", "Density",  "AB", "BFS", "d-RW-Dist", "RW", "RWR", 
    "LBD", "NetSimile", "NetSimileSVM", "NetSimile-Dist",
    "Eigenvalues",  "IMIn", "IMKnown", "IMIn&Known", "Transitivity",
   
]


# =============================================================================================
# Method sets
# =============================================================================================
@dataclass
class MethodSet:
    """Everything run_experiments.py needs to score graphs with one group of methods.

    feature:        name -> fn(G) -> feature vector; similarity = 1 - Canberra(F_ref, F_H)
    samplers:       key -> fn(G) -> per-graph samples (a matrix, or anything a scorer takes)
    pairwise_specs: name -> (sampler key, scorer(S_ref, S_H) -> similarity); samples are
                    computed once per graph and cached, the scorer runs for every pair
    direct:         name -> fn(G_ref, H) -> similarity, for methods with nothing per-graph to
                    cache (e.g. portrait divergence, whose bins depend on both graphs)
    order:          method order for heatmaps
    directed:       True if every graph must be a directed acyclic graph (checked up front)
    """
    feature: dict[str, Callable]
    samplers: dict[str, Callable]
    pairwise_specs: dict[str, tuple[str, Callable]]
    direct: dict[str, Callable] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    directed: bool = False

    def names(self):
        """All method names, in scoring order: feature, then pairwise, then direct."""
        return list(self.feature) + list(self.pairwise_specs) + list(self.direct)


PAPER = MethodSet(feature=FEATURE_METHODS, samplers=SAMPLERS, pairwise_specs=PAIRWISE_SPECS,
                  order=METHOD_ORDER)


# --------------------------------------------------------------------------------------------
# "directed": curriculum graphs (DiGraph, edges prerequisite -> course, acyclic)
# --------------------------------------------------------------------------------------------
smc = SimilarityMeasuresCurriculum()

# WWL label: the course_type node attribute set by utility/program_structure/build_graph_from_db
WWL_LABEL, WWL_H = "course_type", 2


def portrait_similarity(G1, G2):
    """1 - portrait divergence of two DAGs, in [0, 1]; delegates to Similarity._directed_pd.

    Shells run from 0 to the longer of the two graphs' longest paths, so the bins depend on
    both graphs and nothing can be computed per graph ahead of time.
    """
    return Similarity()._directed_pd(G1, G2)


DIRECTED_FEATURE_METHODS = {
    "NetSimile-Dir":       smc.netsimile_directed,          # 12 directed features x 5 aggregates
    "Curricular":          smc.curricular_features,         # blocking, delay, centrality, complexity
    "Degree-Dir":          smc.degree_directed,             # mean degree, std in-degree, std out-degree
    "Density-Dir":         smc.density,                     # |E| / (|V|(|V|-1))
    "Transitivity-Dir":    smc.transitivity_directed,       # closed 2-step prerequisite chains
    "LBD-Dir":             smc.lbd_directed,                # out/in leadership, bonding, diversity
    "StructComplexity":    smc.structural_complexity,       # sum of course complexities
    "LongestPath":         smc.longest_path,                # longest prerequisite chain
    "Reachability":        smc.reachability_density,        # share of course pairs linked by a chain
}

DIRECTED_SAMPLERS = {
    "NetSimile-Dir": partial(smc.netsimile_directed, netsimile_type="svm"),   # per-course rows
    "Curricular":    partial(smc.curricular_features, netsimile_type="svm"),  # per-course rows
    # WL label distributions: computed once per graph, compared in closed form (directed_wwl.py)
    "WL":            partial(wl_signature, label_attr=WWL_LABEL, h=WWL_H),
}

EQUAL_SIZE_DRAWS = 20


def equal_size(scorer, n_draws=EQUAL_SIZE_DRAWS, seed=0):
    """scorer(F1, F2) run on equal-size samples, averaged over n_draws subsamples.

    Curricula differ a lot in size (14 to 160 courses), and both scorers are biased by unequal
    sample counts: the SVM drifts toward predicting the larger graph for every row (which
    scores as "indistinguishable"), and the matching gets to choose the best-fitting subset of
    the larger graph. The paper avoids this by drawing 300 samples from every network.

    Here every row of the smaller matrix is kept and m = len(smaller) rows of the larger are
    drawn without replacement; the score is the mean over n_draws draws. Draws are seeded, so
    a pair always gets the same score. Equal sizes are scored once, as is.
    """
    def scored(F1, F2):
        F1, F2 = np.asarray(F1), np.asarray(F2)
        if len(F1) == len(F2):
            return scorer(F1, F2)
        m = min(len(F1), len(F2))
        rng = np.random.default_rng(seed)

        def draw(F):
            return F if len(F) == m else F[rng.choice(len(F), m, replace=False)]

        return float(np.mean([scorer(draw(F1), draw(F2)) for _ in range(n_draws)]))
    return scored


# Per-course samples differ in size between curricula, so the SVM and matching scorers are
# wrapped in equal_size; WWL compares label distributions, which are already normalized.
DIRECTED_PAIRWISE_SPECS = {
    "NetSimile-DirSVM":  ("NetSimile-Dir", equal_size(svm_similarity)),
    "NetSimile-Dir-Dist": ("NetSimile-Dir", equal_size(match_similarity)),
    "Curricular-SVM":    ("Curricular", equal_size(svm_similarity)),
    "Curricular-Dist":   ("Curricular", equal_size(match_similarity)),
    "WWL":               ("WL", similarity_from_signatures),
}

DIRECTED_DIRECT_METHODS = {"Portrait": portrait_similarity}

DIRECTED = MethodSet(
    feature=DIRECTED_FEATURE_METHODS,
    samplers=DIRECTED_SAMPLERS,
    pairwise_specs=DIRECTED_PAIRWISE_SPECS,
    direct=DIRECTED_DIRECT_METHODS,
    # micro (per course) -> mezzo (communities, neighbourhoods) -> macro (whole curriculum)
    order=["NetSimile-Dir", "NetSimile-DirSVM", "NetSimile-Dir-Dist",
           "Curricular", "Curricular-SVM", "Curricular-Dist",
           "WWL", "Portrait",
           "Degree-Dir", "Density-Dir", "Transitivity-Dir", "LBD-Dir",
           "StructComplexity", "LongestPath", "Reachability"],
    directed=True,
)

METHOD_SETS = {"paper": PAPER, "directed": DIRECTED}
