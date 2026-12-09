"""
Similarity measures for curriculum graphs: directed variants of the paper's
measures plus Curricular Analytics metrics. Not in Soundarajan et al. 2014.

Edges are assumed to point prerequisite -> course, which is how
utility/program_structure/build_graph_from_db.build_graph builds them. So for a course:
    in-degree    = how many prerequisites it has
    out-degree   = how many courses list it as a prerequisite (courses it unlocks)
    predecessors = its prerequisites
    successors   = the courses that require it

Every measure returns a NumPy array, like SimilarityMeasures, so they can be compared the
same way (1 - Canberra distance for vectors, SVM / matching for per-node or per-community
sample matrices).

Layout of this file:
    graph_signature                 aggregate per-node features into one vector
    SimilarityMeasuresCurriculum
        NetSimile variants          netsimile_directed_simple, netsimile_directed
        simple graph statistics     density, degree, degree_directed, transitivity_directed
        LBD                         lbd_directed
        community sampling          BFS_directed (+ overrides _sample_communities)
        Curricular Analytics        curricular_features, structural_complexity, longest_path,
                                    reachability_density, redundancy
"""
from collections import deque   # FIFO queue for the BFS community finder

import networkx as nx
import numpy as np
import random
from netrd.distance.netsimile import feature_extraction   # netrd's 7 per-node NetSimile features
from scipy.stats import kurtosis, skew

from similarity_measures.similarity_measures import SimilarityMeasures


# ---------------------------------------------------------------------------------------------
# Graph signature
#
# NetSimile turns a graph into one fixed-length vector in two steps: compute some features for
# every node (an n_nodes x n_features matrix), then summarise each feature column with five
# statistics. This function does the second step for any number of columns. netrd ships one too,
# but it is hard-coded to exactly 7 columns, which breaks netsimile_directed (12 columns) and
# curricular_features (4 columns).
# ---------------------------------------------------------------------------------------------
def graph_signature(node_features):
    """NetSimile graph signature for any number of feature columns: shape (5 * n_features,)."""
    f = np.asarray(node_features, dtype=float)
    if f.ndim != 2 or len(f) == 0:
        raise ValueError(f"node_features must be a non-empty (n_nodes, n_features) array, got shape {f.shape}")
    # column_stack gives shape (n_features, 5): one row per feature, one column per statistic.
    # ravel() flattens it row by row, so the output is
    #   [mean_0, median_0, std_0, skew_0, kurt_0, mean_1, median_1, ...]
    # i.e. feature k's statistics are at positions 5k .. 5k+4, the same layout as netrd.
    # skew and kurtosis are NaN for a constant column (e.g. every course has clustering 0);
    # callers replace those NaNs with 0.
    return np.column_stack([f.mean(axis=0), np.median(f, axis=0), f.std(axis=0),
                            skew(f, axis=0), kurtosis(f, axis=0)]).ravel()


class SimilarityMeasuresCurriculum(SimilarityMeasures):
    """SimilarityMeasures plus measures that use edge direction and curriculum structure.

    Inherits every method of SimilarityMeasures (the paper's 20 measures), so an instance can
    compute both. Note that _sample_communities is overridden below, which also changes how
    the inherited AB, BFS, RW and RWR methods sample (see that method).
    """

    # -----------------------------------------------------------------------------------------
    # Shared helpers for the NetSimile-style measures
    # -----------------------------------------------------------------------------------------
    @staticmethod
    def _feature_output(f, type, seed):
        """Shared output step for the NetSimile variants.

        f is the per-node feature matrix, shape (n_nodes, n_features).
        "vector": graph signature, 5 aggregates (mean, median, std, skew, kurtosis)
        per feature column, NaNs (e.g. skew of a constant column) set to 0.
        "svm" / "match": per-node rows for a random sample of up to 300 nodes.
        """
        if type == "vector":
            # one vector per graph, compared between graphs with 1 - Canberra distance
            return np.nan_to_num(graph_signature(f), nan=0.0)
        # "svm" / "match": keep individual nodes as samples. Seeded, so the same graph always
        # gives the same sample. Curriculum graphs have well under 300 courses, so in practice
        # this returns every course, in a shuffled order.
        idx = random.Random(seed).sample(range(len(f)), min(300, len(f)))
        return f[idx]

    @staticmethod
    def _check_type(type):
        """Raise if type is not one of the three output kinds the NetSimile variants support."""
        if type not in ("vector", "svm", "match"):
            raise ValueError(f"Feature type {type} invalid. Must be vector, svm, match")

    # -----------------------------------------------------------------------------------------
    # NetSimile variants
    # -----------------------------------------------------------------------------------------
    def netsimile_directed_simple(self, G, netsimile_type="vector", seed=0):
        """netrd's 7 NetSimile features computed on a DiGraph: shape (35,) or (<=300, 7).

        Direction is used inconsistently: degree is in + out, neighbor features and
        egonets follow out-edges only, clustering is directed (Fagiolo).
        Kept as a quick baseline; netsimile_directed below treats direction consistently.
        """
        G = nx.DiGraph(G)   # copy as a simple DiGraph (parallel edges merged)
        self._check_type(netsimile_type)
        # netrd's feature_extraction always returns the same 7 columns as plain NetSimile:
        # degree, clustering, avg neighbour degree, avg neighbour clustering, edges in egonet,
        # edges leaving egonet, neighbours of the egonet
        return self._feature_output(feature_extraction(nx.DiGraph(G)), netsimile_type, seed)

    def netsimile_directed(self, G, netsimile_type="vector", seed=0):
        """Directed NetSimile, each feature split by direction: shape (60,) or (<=300, 12).

        G must be directed; parallel edges are merged and self-loops removed.
        Per-node columns (rows follow sorted(G.nodes())):
            0-1   in-degree, out-degree
            2     directed clustering (Fagiolo)
            3-4   mean total degree of successors, of predecessors
            5-6   mean clustering of successors, of predecessors
            7     directed edges inside the egonet
            8-9   edges leaving the egonet, edges entering it
            10-11 outside nodes the egonet points to, outside nodes pointing into it
        Egonet = node + successors + predecessors. Averages over an empty
        neighbor set are 0. The means of columns 0 and 1 are both |E|/|V|.

        On a curriculum: column 0 = number of prerequisites, column 1 = number of courses the
        course unlocks; columns 3/5 describe the courses it unlocks, 4/6 its prerequisites.
        """
        self._check_type(netsimile_type)
        if not G.is_directed():
            raise ValueError("netsimile_directed needs a directed graph; use netsimile for undirected graphs")

        G = nx.DiGraph(G)                                  # simple copy: parallel edges merged
        G.remove_edges_from(list(nx.selfloop_edges(G)))    # a course can't require itself
        
        # computed once for the whole graph, then looked up per node
        # nx.clustering on a DiGraph uses the directed (Fagiolo 2007) definition
        # Not 0 in a DAG: a chain A->B->C plus the shortcut A->C forms a triangle with no cycle.
        # With no reciprocal edges the maximum is 0.5, not 1. Non-zero values mark courses
        # involved in redundant prerequisites.
        ind, outd, clust = dict(G.in_degree()), dict(G.out_degree()), nx.clustering(G)

        def avg(values):
            # mean that returns 0 for an empty set (e.g. a course with no prerequisites has no
            # predecessors to average over) instead of NaN with a warning
            values = list(values)
            return float(np.mean(values)) if values else 0.0

        rows = []
        for v in sorted(G):   # sorted, so row order is the same every run
            succ, pred = set(G.successors(v)), set(G.predecessors(v))
            ego = succ | pred | {v}   # egonet: v plus everything one edge away in either direction
            # internal edges: every edge u -> w with both ends in the egonet
            inside = sum(w in ego for u in ego for w in G.successors(u))        # internal edges
            # nodes outside the egonet that it points to / that point into it
            out_nbrs = set().union(*(G.successors(u) for u in ego)) - ego
            in_nbrs = set().union(*(G.predecessors(u) for u in ego)) - ego
            rows.append([
                # 0-2: the node itself
                ind[v], outd[v], clust[v],
                # 3-4: how connected its successors / predecessors are (total degree, in + out)
                avg(ind[u] + outd[u] for u in succ), avg(ind[u] + outd[u] for u in pred),
                # 5-6: how clustered its successors / predecessors are
                avg(clust[u] for u in succ), avg(clust[u] for u in pred),
                # 7: edges inside the egonet
                inside,
                # 8-9: edges crossing the egonet boundary, outwards and inwards
                sum(outd[u] for u in ego) - inside,    # every out-edge from ego is internal or leaving
                sum(ind[u] for u in ego) - inside,     # every in-edge into ego is internal or entering
                # 10-11: distinct outside nodes reached by those crossing edges
                len(out_nbrs), len(in_nbrs),
            ])

        return self._feature_output(np.array(rows, dtype=float), netsimile_type, seed)

    # -----------------------------------------------------------------------------------------
    # Simple graph statistics
    # -----------------------------------------------------------------------------------------
    def density(self, G):
        """Undirected: |E| / (|V|(|V|-1)/2). Directed: |E| / (|V|(|V|-1)).

        Same code as SimilarityMeasures.density; nx.density already picks the right
        denominator from G.is_directed(). Redefined here only to document the directed case.
        """
        return np.array(nx.density(G))

    def degree(self, G):
        """Average node degree of G (2|E| / |V| ), as a 0-d np.ndarray.

        On a DiGraph, G.degree() is in + out, so this is still 2|E| / |V|.
        """
        return np.array(sum(d for n, d in G.degree()) / G.number_of_nodes())

    def degree_directed(self, G):
        """[mean degree m/n, std of in-degree, std of out-degree], as np.ndarray.

        Mean in-degree and mean out-degree are always equal (both m/n, since every edge has one
        tail and one head), so only one mean is returned. The two spreads differ: a curriculum
        where a few courses have many prerequisites has a large in-degree std, one where a few
        gateway courses unlock many others has a large out-degree std.
        """
        ind = np.array([d for _, d in G.in_degree()], dtype=float)
        outd = np.array([d for _, d in G.out_degree()], dtype=float)
        return np.array([ind.mean(), ind.std(), outd.std()])

    def transitivity_directed(self, G):
        """Fraction of directed 2-paths A->B->C (A != C) that are closed by an edge A->C, as a 0-d np.ndarray.

        On a prerequisite DAG: the share of two-step prerequisite chains where the
        later course also lists the earlier one directly (redundant prerequisites).
        Self-loops and parallel edges are dropped; 2-paths A->B->A are not counted.
        """
        G = nx.DiGraph(G)
        G.remove_edges_from(list(nx.selfloop_edges(G)))
        if G.number_of_edges() == 0:
            return np.array(0.0)
        # A = adjacency matrix: A[i, j] = 1 when there is an edge i -> j.
        # (A @ A)[i, j] = number of 2-paths i -> k -> j.
        A = nx.to_scipy_sparse_array(G, format="csr", dtype=float)
        A2 = (A @ A).tolil()                       # LIL format, so the diagonal can be edited
        A2.setdiag(0)                              # drop A->B->A (only possible with 2-cycles, e.g. co-reqs)
        A2 = A2.tocsr()
        paths = A2.sum()                           # number of 2-paths A->B->C
        # A2.multiply(A) keeps only 2-paths i -> k -> j where the shortcut i -> j also exists;
        # summing counts the closed ones
        return np.array(A2.multiply(A).sum() / paths if paths else 0.0)

    # -----------------------------------------------------------------------------------------
    # LBD: leadership, bonding, diversity
    # -----------------------------------------------------------------------------------------
    def lbd_directed(self, G):
        """Leadership, bonding, diversity (LBD) for a directed graph, as np.ndarray of length 4:
        [out-degree leadership, in-degree leadership, bonding, diversity].

        G is made simple (parallel edges merged, self-loops removed).
            Leadership: Freeman centralization, sum(d_max - d_i) / (n-1)^2, computed twice:
                on out-degree (one gateway course is a direct prerequisite of every other
                course -> 1) and on in-degree (one capstone requires every other course
                directly -> 1). 0 when all degrees are equal. (n-1)^2 is the maximum for
                directed degree; the undirected version uses (n-1)(n-2) because a star's
                leaves have degree 1.
            Bonding: directed transitivity (see transitivity_directed): fraction of
                2-step chains A->B->C closed by a shortcut A->C.
            Diversity: independent dipoles, i.e. pairs of edges sharing no node with no
                edge in either direction between them. Direction can't change whether two
                pairs are disconnected, so this is is the undirected count on the underlying
                graph (identical for DAGs; reciprocal edges such as co-requisites count once).
        Graphs with fewer than 2 nodes get leadership 0; diversity follows lbd (0 below 4 nodes).
        """
        if not G.is_directed():
            raise ValueError("lbd_directed needs a directed graph; use lbd for undirected graphs")

        G = nx.DiGraph(G)
        G.remove_edges_from(list(nx.selfloop_edges(G)))
        n = G.number_of_nodes()

        def centralization(deg):
            # deg is a (node, degree) view, e.g. G.out_degree(). Freeman centralization: how far
            # every node falls short of the best-connected one, scaled so a perfect star is 1.
            d = np.fromiter((k for _, k in deg), dtype=float, count=n)
            return float((d.max() - d).sum() / (n - 1) ** 2) if n >= 2 else 0.0

        bonding = float(self.transitivity_directed(G))
        diversity = float(self.lbd(G)[2])      # lbd converts to undirected and counts dipoles

        # returns both in and out degree for leadership centralization,
        return np.array([centralization(G.out_degree()),
                        centralization(G.in_degree()),bonding, diversity])

    # -----------------------------------------------------------------------------------------
    # Community sampling
    #
    # The paper's AB / BFS / RW / RWR measures describe a graph by many small "communities"
    # (k connected nodes), each turned into 36 features by SimilarityMeasures._community_features.
    # The directed BFS below grows those communities along prerequisite edges only.
    # -----------------------------------------------------------------------------------------
    def _bfs_community_directed(self, G, k, rng, direction="both"):
            """BFS along requisite edges from a random course, until k courses are visited.

            direction="out": follow successors, so the set is the start course plus courses it unlocks.
            direction="in":  follow predecessors, so the set is the start course plus its requisites.
            direction="both": pick "out" or "in" at random for each sample.
            Returns fewer than k courses if the start reaches fewer than k; the caller rejects those.
            """
            if direction == "both":
                direction = rng.choice(("out", "in"))
            # step(v) lists the nodes one edge away from v in the chosen direction
            step = G.successors if direction == "out" else G.predecessors

            start = rng.choice(list(G.nodes()))
            visited, queue = {start}, deque([start])
            # standard BFS, stopping as soon as k courses are collected
            while queue and len(visited) < k:
                nbrs = list(step(queue.popleft()))
                rng.shuffle(nbrs)   # random order, so ties at the last BFS level are picked at random
                for w in nbrs:
                    if w not in visited:
                        visited.add(w)
                        queue.append(w)
                        if len(visited) == k:
                            break
            return visited

    def BFS_directed(self, G, n_samples=300, k=10, seed=0, direction="both"):
        """BFS communities sampled along edge direction; 36 features each (see _sample_communities).

        Returns a matrix of shape (number of distinct communities found, 36), at most n_samples
        rows; meant for the "svm" / "match" comparisons, like the inherited BFS.
        """
        return self._sample_communities(G, self._bfs_community_directed, n_samples, k, seed,
                                        directed=True, direction=direction)

    def _sample_communities(self, G, finder, n_samples=300, k=10, seed=0, min_samples=20,
                            directed=False, **finder_kwargs):
        """Curriculum version of SimilarityMeasures._sample_communities: distinct communities only.

        Small curricula can't supply 300 distinct size-k communities, and duplicates leak
        across SVM folds. This keeps only distinct, connected, size-k communities and, if
        the attempt limit is reached first, returns what it found (at least min_samples).

        directed=True passes the DiGraph to finder, so sampling follows edge direction.
        Either way, the 36 features are computed on the undirected version of the graph:
        several of them (diameter, information centrality, spanning trees) are only
        defined for undirected graphs.
        Returns a matrix of shape (number found, 36), at most n_samples rows.

        Because this overrides the parent method, the inherited AB, BFS, RW and RWR also use it
        when called on a SimilarityMeasuresCurriculum instance: they get distinct communities
        and may return fewer than n_samples rows, unlike on SimilarityMeasures.
        """
        # U: undirected simple copy, used for the connectivity check and the 36 features
        U = nx.Graph(G)
        U.remove_edges_from(list(nx.selfloop_edges(U)))
        if directed:
            # D: directed simple copy, handed to direction-aware finders such as
            # _bfs_community_directed
            if not G.is_directed():
                raise ValueError("directed sampling needs a directed graph")
            D = nx.DiGraph(G)
            D.remove_edges_from(list(nx.selfloop_edges(D)))
        rng = random.Random(seed)   # seeded, so a graph always gets the same communities

        seen, communities = set(), []   # seen: frozensets of communities already kept
        # at most 100 attempts per wanted sample; small graphs run out of new communities
        # long before that, and the loop stops once n_samples are found
        for _ in range(100 * n_samples):
            if len(communities) == n_samples:
                break
            community = finder(D if directed else U, k, rng, **finder_kwargs)
            # too small: the start course couldn't reach k courses
            if community is None or len(community) != k:
                continue
            key = frozenset(community)   # order-free, so the same set of courses counts once
            # skip duplicates, and communities that fall apart into pieces
            if key in seen or not nx.is_connected(U.subgraph(community)):
                continue
            seen.add(key)
            communities.append(community)

        if len(communities) < min_samples:
            # too few samples for a meaningful SVM / matching comparison
            raise ValueError(
                f"only {len(communities)} distinct connected communities of size {k} "
                f"found with {finder.__name__} (need {min_samples}); try a smaller k"
            )
        # one row of 36 structural features per community (inherited _community_features)
        return np.array([self._community_features(U, c) for c in communities])

    # -----------------------------------------------------------------------------------------
    # Curriculum measures (not in Soundarajan et al.), based on Curricular Analytics
    # (Heileman et al. 2018). Edges are assumed to point prerequisite -> course, and the
    # graph must be acyclic: every measure below starts from _curriculum_dag.
    # -----------------------------------------------------------------------------------------
    @staticmethod
    def _curriculum_dag(G):
        """Simple DiGraph copy of G (parallel edges merged, self-loops removed); must be acyclic."""
        if not G.is_directed():
            raise ValueError("curriculum measures need a directed graph (prerequisite -> course)")
        D = nx.DiGraph(G)
        D.remove_edges_from(list(nx.selfloop_edges(D)))
        # a prerequisite cycle (A needs B, B needs A) would make blocking / delay undefined
        # and topological_sort impossible
        if not nx.is_directed_acyclic_graph(D):
            raise ValueError(
                "curriculum graph has a cycle (often a co-requisite coded in both directions); "
                "keep one direction per requisite before computing curriculum measures"
            )
        return D

    def _curricular_node_features(self, G):
        """Curricular Analytics metrics per course (Heileman et al. 2018), shape (n, 4).

        Rows follow sorted(G.nodes()). Columns:
            0 blocking     number of courses reachable from this course (its descendants)
            1 delay        number of courses on the longest requisite path through this course
            2 centrality   total number of courses on all source-to-sink paths through this
                           course, counting only paths where it is neither source nor sink
            3 complexity   blocking + delay (the course's structural complexity)
        G must already be a simple DAG (see _curriculum_dag).

        Everything is computed with dynamic programming over a topological order (each course
        after all its prerequisites), so no paths are ever listed explicitly; the number of
        source-to-sink paths can grow exponentially with the size of the curriculum.
        """
        order = list(nx.topological_sort(G))

        # longest path, in courses, ending at v (up) and starting at v (down)
        # up[v]: 1 + the longest chain of prerequisites leading into v (forward pass)
        # down[v]: 1 + the longest chain of courses that v leads to (backward pass)
        up, down = {}, {}
        for v in order:
            up[v] = 1 + max((up[u] for u in G.predecessors(v)), default=0)
        for v in reversed(order):
            down[v] = 1 + max((down[w] for w in G.successors(v)), default=0)

        # paths from any source to v: how many (n_to) and their total course count (len_to);
        # same for paths from v to any sink (n_from, len_from). Python ints, so no overflow.
        # A source is a course with no prerequisites, a sink one that nothing requires.
        # Recurrences: a path into v is a path into some predecessor u, extended by v, so
        #   n_to[v]   = sum of n_to[u] over predecessors u (1 if v is a source: the path "v")
        #   len_to[v] = sum of len_to[u] + n_to[v]  (each of those paths gains one course, v)
        # and the mirror image over successors for n_from / len_from.
        n_to, len_to, n_from, len_from = {}, {}, {}, {}
        for v in order:
            preds = list(G.predecessors(v))
            n_to[v] = sum(n_to[u] for u in preds) if preds else 1
            len_to[v] = sum(len_to[u] for u in preds) + n_to[v]
        for v in reversed(order):
            succs = list(G.successors(v))
            n_from[v] = sum(n_from[w] for w in succs) if succs else 1
            len_from[v] = sum(len_from[w] for w in succs) + n_from[v]

        rows = []
        for v in sorted(G.nodes()):   # sorted, so row order is the same every run
            # blocking: courses a student can't take until they pass v
            blocking = len(nx.descendants(G, v))
            # delay: longest chain through v; failing v delays graduation by this chain
            delay = up[v] + down[v] - 1                       # v is on both halves; count it once
            if G.in_degree(v) and G.out_degree(v):            # neither source nor sink
                # each path = (source -> v) + (v -> sink), with v counted once
                # Pairing every incoming path with every outgoing one gives n_to * n_from full
                # paths. Their total length = (sum of incoming lengths) * n_from
                #                             + (sum of outgoing lengths) * n_to
                #                             - n_to * n_from (v was counted in both halves).
                centrality = len_to[v] * n_from[v] + len_from[v] * n_to[v] - n_to[v] * n_from[v]
            else:
                centrality = 0
            rows.append([blocking, delay, centrality, blocking + delay])

        return np.array(rows, dtype=float)

    def curricular_features(self, G, netsimile_type="vector", seed=0):
        """Curricular Analytics node metrics, aggregated NetSimile-style.

        "vector": shape (20,) = 4 metrics (blocking, delay, centrality, complexity)
            x 5 aggregates (mean, median, std, skew, kurtosis), same aggregates as netsimile.
        "svm" / "match": per-course rows for a random sample of up to 300 courses,
            shape (min(300, n), 4).
        """
        if netsimile_type not in ("vector", "svm", "match"):
            raise ValueError(f"feature type {netsimile_type} invalid. Must be vector, svm, match")

        f = self._curricular_node_features(self._curriculum_dag(G))
        # same two output kinds as _feature_output (written out here rather than reused)
        if netsimile_type == "vector":
            return np.nan_to_num(graph_signature(f), nan=0.0)   # skew/kurtosis NaN for constant columns
        idx = random.Random(seed).sample(range(len(f)), min(300, len(f)))
        return f[idx]

    # Whole-curriculum summaries: each returns a single number (0-d array), compared between
    # curricula like the paper's Density or Transitivity.
    def structural_complexity(self, G):
        """Total structural complexity of the curriculum: sum over courses of blocking + delay, as a 0-d np.ndarray."""
        f = self._curricular_node_features(self._curriculum_dag(G))
        return np.array(f[:, 3].sum())   # column 3 = per-course complexity

    def longest_path(self, G):
        """Number of edges on the longest prerequisite chain, as a 0-d np.ndarray.

        The minimum number of terms to finish is this + 1, if every requisite must be
        completed in an earlier term.
        """
        return np.array(float(nx.dag_longest_path_length(self._curriculum_dag(G))))

    def reachability_density(self, G):
        """Fraction of course pairs joined by some requisite chain, in [0, 1], as a 0-d np.ndarray.

        Number of pairs (u, v) with a path u -> v, divided by n(n-1)/2, the most a DAG can have.
        High values mean most courses depend on each other, directly or indirectly.
        """
        D = self._curriculum_dag(G)
        n = D.number_of_nodes()
        if n < 2:
            return np.array(0.0)
        # descendants(v) = every course reachable from v; summing counts each reachable pair once
        reachable = sum(len(nx.descendants(D, v)) for v in D)
        return np.array(reachable / (n * (n - 1) / 2))

    def redundancy(self, G):
        """Fraction of requisite edges implied by other requisites, in [0, 1], as a 0-d np.ndarray.

        1 - |E(transitive reduction)| / |E|: the share of edges A -> C that are redundant
        because a longer chain A -> ... -> C already exists.
        """
        D = self._curriculum_dag(G)
        m = D.number_of_edges()
        if m == 0:
            return np.array(0.0)
        # the transitive reduction keeps the fewest edges that preserve every reachability
        # relation, i.e. it drops exactly the redundant shortcuts
        return np.array(1 - nx.transitive_reduction(D).number_of_edges() / m)
