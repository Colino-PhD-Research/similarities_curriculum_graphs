import argparse
import glob
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)  # so the pickled RankingComparison class can be found

from run_experiments.methods import DIRECTED  # noqa: E402

RANKINGS_DIR = os.path.join(PROJ_ROOT, "results", "ai_curriculum", "rankings")
OUT_DIR = os.path.join(PROJ_ROOT, "results", "ai_curriculum", "stratification")
ATTRIBUTES_CSV = os.path.join(PROJ_ROOT, "ai_universities_attributes.csv")
# methods x references Kendall-Tau distance to the Kemeny consensus, from run_experiments.py
DIST_TO_CONSENSUS_CSV = os.path.join(PROJ_ROOT, "results", "ai_curriculum", "tables",
                                     "fig7_distance_to_consensus.csv")

# short name -> column in ai_universities_attributes.csv
ATTRIBUTES = {
    "research": "CS/ENG research univ or not research",
    "control": "Private vs Public",
    "housed_in": "School Housed In",
}
BASELINE_SUFFIXES = ("-rewired", "-deleted")
CONSENSUS = "Consensus"

# reference palette (dataviz skill, references/palette.md)
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE = "#2a78d6"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
            "#0d366b"]

# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------
def load_similarity_matrices(rankings_dir=RANKINGS_DIR):
    """{method: symmetric DataFrame of raw similarities, NaN on the diagonal}."""
    rows = {}  # reference -> DataFrame (methods x other programs)
    for path in sorted(glob.glob(os.path.join(rankings_dir, "*.pkl"))):
        with open(path, "rb") as f:
            rc = pickle.load(f)
        scores = rc.scores[[c for c in rc.scores.columns if not c.endswith(BASELINE_SUFFIXES)]]
        others = set(scores.columns)
        # the reference is the one program not among its own columns
        rows[path] = (others, scores)

    programs = sorted(set().union(*(o for o, _ in rows.values())))
    if len(rows) != len(programs):
        raise ValueError(f"{len(rows)} ranking files but {len(programs)} programs")

    methods = list(next(iter(rows.values()))[1].index)
    mats = {m: pd.DataFrame(np.nan, index=programs, columns=programs) for m in methods}
    for others, scores in rows.values():
        (ref,) = set(programs) - others
        for m in methods:
            mats[m].loc[ref, scores.columns] = scores.loc[m].values

    for m, M in mats.items():
        A = M.values
        mats[m] = pd.DataFrame((A + A.T) / 2, index=programs, columns=programs)
    return mats


def load_attributes(programs, path=ATTRIBUTES_CSV):
    """DataFrame indexed by program: university + one column per attribute short name."""
    attrs = pd.read_csv(path).set_index("university")
    df = pd.DataFrame({"university": [p.split(":", 1)[0] for p in programs]}, index=programs)
    missing = set(df.university) - set(attrs.index)
    if missing:
        raise ValueError(f"no attributes for: {sorted(missing)}")
    for short, col in ATTRIBUTES.items():
        df[short] = df.university.map(attrs[col].str.strip())
    return df


def ordered_methods(methods):
    order = [m for m in DIRECTED.order if m in methods]
    return order + [m for m in methods if m not in order]




# ------------------------------------------------------------------------------------------
# Consensus and the method closest to it
# ------------------------------------------------------------------------------------------
def distance_to_consensus(path=DIST_TO_CONSENSUS_CSV):
    """Closeness to consensus as defined in the paper (Soundarajan et al. 2014, Sec. 4.3):
    for every reference program, each method's ranking of the other programs (plus the
    deleted/rewired baselines) is compared with the Kemeny consensus ranking by
    Kendall-Tau distance. The experiment pipeline stores that as a methods x references
    table; this averages it over references. Sorted closest (lowest distance) first."""
    d = pd.read_csv(path, index_col=0)
    return (pd.DataFrame({"method": d.index,
                          "mean_distance_to_consensus": d.mean(axis=1).values,
                          "sd": d.std(axis=1).values,
                          "n_references": d.notna().sum(axis=1).values})
            .sort_values("mean_distance_to_consensus").reset_index(drop=True))


# ------------------------------------------------------------------------------------------
# Heatmap
# ------------------------------------------------------------------------------------------
def short_name(u):
    for a, b in [("University of ", "U. "), (" University", " U."), ("University", "U."),
                 (" State ", " St. "), ("-Main Campus", ""), ("-Norman Campus", ""),
                 (" and Agricultural & Mechanical College", " A&M"), ("Institute of Technology", "Inst. Tech.")]:
        u = u.replace(a, b)
    return u


def program_label(p):
    """'University:Program' -> short 'University - Program' for axis labels."""
    uni, prog = p.split(":", 1)
    for a, b in [("Bachelor of Arts or Bachelor of Science in ", "BA/BS "),
                 ("Bachelor of Science in Engineering in ", ""), ("Bachelor of Science in ", ""),
                 ("Bachelor of Arts in ", "BA "), (" Bachelor of Arts", " (BA)"),
                 ("Artificial Intelligence", "AI"), ("Machine Learning", "ML"),
                 ("Data Science", "DS"), ("Information Technology", "IT"),
                 ("Autonomous Systems", "Auton. Sys."), (" and ", " & ")]:
        prog = prog.replace(a, b)
    return f"{short_name(uni)} \u2013 {prog}"


def cluster_order(U):
    """Leaf order from average-linkage clustering on dissimilarity = max(sim) - sim."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    A = U.to_numpy(copy=True)
    D = np.nanmax(A) - A
    np.fill_diagonal(D, 0)
    return list(U.index[leaves_list(linkage(squareform(D, checks=False), "average"))])


def grouped_order(U, groups):
    """Programs grouped by label (groups alphabetically), clustered within each group.
    Returns (order, [(label, start, stop), ...])."""
    order, spans = [], []
    for g in sorted(groups.unique()):
        members = [u for u in U.index if groups[u] == g]
        sub = cluster_order(U.loc[members, members]) if len(members) > 2 else members
        spans.append((g, len(order), len(order) + len(sub)))
        order += sub
    return order, spans


def plot_program_heatmap(U, method, out_path, groups=None, attr=None, outline_pairs=(),
                         clip=(1, 99)):
    """Heatmap of the program x program matrix. Without groups, rows are ordered by
    hierarchical clustering; with groups (Series program -> label), rows are split into
    blocks by label, clustered within each block, with lines between blocks.
    outline_pairs lists (row, col) name pairs whose cells get a dark outline.
    clip = (lo, hi) percentiles of the off-diagonal values bounding the colour scale, so a
    few outlier pairs don't compress everyone else into a narrow band; None = full range."""
    if groups is None:
        order, spans = cluster_order(U), []
    else:
        order, spans = grouped_order(U, groups)
    A = U.loc[order, order].to_numpy()
    n = len(order)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    cmap.set_bad("white")  # empty diagonal reads as background, not as a value

    fig, ax = plt.subplots(figsize=(11.5, 10.5))
    vals = A[~np.isnan(A)]
    vmin, vmax = np.percentile(vals, clip) if clip else (vals.min(), vals.max())
    im = ax.pcolormesh(np.ma.masked_invalid(A), cmap=cmap, vmin=vmin, vmax=vmax,
                       edgecolors="white", linewidth=0.4)
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect("equal")
    labels = [program_label(u) for u in order]
    ax.set_xticks(np.arange(n) + 0.5, labels, rotation=90, fontsize=6.5, color=INK_2)
    ax.set_yticks(np.arange(n) + 0.5, labels, fontsize=6.5, color=INK_2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    pos = {u: i for i, u in enumerate(order)}
    for a, b in outline_pairs:
        for r, c in [(pos[a], pos[b]), (pos[b], pos[a])]:
            ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=False, edgecolor=INK, linewidth=1.4))

    # block boundaries and group names (above the columns, right of the rows)
    for g, a, b in spans:
        if a > 0:
            ax.axhline(a, color=INK, linewidth=1.2)
            ax.axvline(a, color=INK, linewidth=1.2)
        mid = (a + b) / 2
        ax.text(mid, -0.6, f"{g} ({b - a})", ha="center", va="bottom", fontsize=8.5,
                color=INK, clip_on=False)
        ax.text(n + 0.6, mid, f"{g} ({b - a})", ha="left", va="center", rotation=-90,
                fontsize=8.5, color=INK, clip_on=False)

    extend = ("both" if vals.min() < vmin and vals.max() > vmax else
              "min" if vals.min() < vmin else "max" if vals.max() > vmax else "neither")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.06 if spans else 0.02, extend=extend)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK_2, length=0)
    ordinal = lambda n: f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
    clip_note = f"; clipped to {ordinal(clip[0])}\u2013{ordinal(clip[1])} pct" if clip else ""
    cb.set_label(f"{method} similarity (darker = more similar{clip_note})", fontsize=9,
                 color=INK_2)

    title = (f"Program similarity under {method}, ordered by hierarchical clustering"
             if groups is None else
             f"Program similarity under {method}, grouped by {attr}")
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=24 if spans else 10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)

def plot_similarity_distribution(P, method, out_path):
    """Histogram of all unique program-pair similarities (upper triangle), with the median,
    the most similar pair, and the low-outlier tail (below Q1 - 1.5 IQR) annotated."""
    A = P.to_numpy()
    I, J = np.triu_indices_from(A, 1)
    x = A[I, J]
    keep = ~np.isnan(x)
    x, I, J = x[keep], I[keep], J[keep]
    width = 0.1
    bins = np.arange(np.floor(x.min() / width) * width, x.max() + width, width)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts, _, _ = ax.hist(x, bins=bins, color=SEQ_BLUE[3], edgecolor="white", linewidth=1)
    ax.set_ylim(0, counts.max() * 1.16)
    ax.set_xlim(bins[0] - width / 2, bins[-1] + 4.5 * width)  # room for the max label
    arrow = dict(arrowstyle="-", color=INK_2, lw=0.8)

    med = np.median(x)
    ax.axvline(med, color=INK, lw=1.2, ls="--")
    ax.text(med - 0.03, counts.max() * 1.11, f"median {med:.2f}", fontsize=9, color=INK,
            va="top", ha="right")

    k = np.argmax(x)
    (ua, pa), (ub, pb) = (P.index[I[k]].split(":", 1), P.index[J[k]].split(":", 1))
    who = (f"two programs at\n{short_name(ua)}" if ua == ub else
           f"{short_name(ua)}\nvs {short_name(ub)}")
    ax.annotate(f"max {x[k]:.2f}:\n{who}", xy=(x[k], counts.max() * 0.02),
                xytext=(0.99, 0.22), textcoords="axes fraction", fontsize=8.5, color=INK_2,
                ha="right", arrowprops=arrow)

    q1, q3 = np.percentile(x, [25, 75])
    low = x < q1 - 1.5 * (q3 - q1)
    if low.any():
        involved = pd.Series(np.concatenate([I[low], J[low]])).value_counts()
        top, n_top = P.index[involved.index[0]], involved.iloc[0]
        ax.annotate(f"low tail: {low.sum()} pairs below {q1 - 1.5 * (q3 - q1):.2f} (Q1 − 1.5 IQR);\n"
                    f"{n_top} involve {program_label(top)}",
                    xy=(np.median(x[low]), counts.max() * 0.04),
                    xytext=(0.02, 0.45), textcoords="axes fraction", fontsize=8.5,
                    color=INK_2, arrowprops=arrow)

    ax.set_xlabel(f"{method} similarity (higher = more similar)", fontsize=10, color=INK_2)
    ax.set_ylabel("Program pairs", fontsize=10, color=INK_2)
    ax.set_title(f"Distribution of pairwise {method} similarity "
                 f"({len(x):,} pairs, {len(P)} programs)", fontsize=11, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)

# ------------------------------------------------------------------------------------------
# Within- vs between-group similarity (homophily)
# ------------------------------------------------------------------------------------------
def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def _pair_setup(mats, groups, university):
    """Shared setup for the within/between tests, over every program pair.

    mats: {method: program x program DataFrame}; groups: Series program -> label;
    university: Series program -> university. The attributes belong to universities, so
    labels are shuffled per university and a university's programs always move together.
    Every pair is kept, including two programs of the same university (which share every
    attribute, so always count as 'within').

    Returns (methods, labels, I, J, V, shuffle): V is pairs x methods of percentile ranks
    (0 = least similar pair, 1 = most); shuffle(rng) gives one permuted label array."""
    methods = list(mats)
    units = list(next(iter(mats.values())).index)
    blk = university.loc[units].to_numpy()
    I, J = np.triu_indices(len(units), k=1)
    V = np.column_stack([(rankdata(mats[m].loc[units, units].values[I, J]) - 1) / (len(I) - 1)
                         for m in methods])                     # pairs x methods

    labels = groups.loc[units].to_numpy()
    blocks, blk_idx = np.unique(blk, return_inverse=True)
    blk_labels = np.empty(len(blocks), dtype=object)
    blk_labels[blk_idx] = labels                                # one label per university
    if not all(labels[i] == blk_labels[blk_idx[i]] for i in range(len(units))):
        raise ValueError("programs of the same university must share the attribute label")

    def shuffle(rng):
        return rng.permutation(blk_labels)[blk_idx]
    return methods, labels, I, J, V, shuffle


def within_between_test(mats, groups, university, n_perms=10000, seed=0):
    """For every method: mean within-group minus mean between-group similarity over
    pairs, with similarities as percentile ranks within each method
    (0 = least similar pair, 1 = most), so a difference of 0.05 = 5 percentile points.
    Two-sided p from shuffling university labels; q = BH across methods.

    mats: {method: program x program DataFrame}; groups: Series program -> label;
    university: Series program -> university (see _pair_setup).
    """
    methods, labels, I, J, V, shuffle = _pair_setup(mats, groups, university)

    def diff(labels):
        same = labels[I] == labels[J]
        return V[same].mean(0) - V[~same].mean(0)

    same = labels[I] == labels[J]
    obs = diff(labels)
    rng = np.random.default_rng(seed)
    null = np.array([diff(shuffle(rng)) for _ in range(n_perms)])
    p = ((np.abs(null) >= np.abs(obs)).sum(0) + 1) / (n_perms + 1)

    return pd.DataFrame({
        "method": methods,
        "within": V[same].mean(0),
        "between": V[~same].mean(0),
        "within_minus_between": obs,
        "null_2.5%": np.percentile(null, 2.5, axis=0),
        "null_97.5%": np.percentile(null, 97.5, axis=0),
        "p": p,
        "q": bh(p),
        "n_within_pairs": same.sum(),
        "n_between_pairs": (~same).sum(),
    })


def within_by_group_test(mats, groups, university, n_perms=10000, seed=0):
    """Splits 'within' by group. For every method and pair type (each A-A, plus 'between'
    for all mixed pairs) gives the mean percentile similarity, then tests
      A-A minus between  (is group A internally more alike than mixed pairs?)
      A-A minus B-B      (two-group attributes: which group is more cohesive?)
    Two-sided p from shuffling university labels; q = BH across methods per contrast.
    university: Series program -> university (see _pair_setup)."""
    methods, labels, I, J, V, shuffle = _pair_setup(mats, groups, university)
    levels = sorted(groups.unique())

    def stats(labels):
        a, b = labels[I], labels[J]
        between = V[a != b].mean(0)
        within = {g: V[(a == g) & (b == g)].mean(0) for g in levels}
        out = {f"{g}-{g} minus between": within[g] - between for g in levels}
        if len(levels) == 2:
            out[f"{levels[0]}-{levels[0]} minus {levels[1]}-{levels[1]}"] = within[levels[0]] - within[levels[1]]
        return within, between, out

    within, between, obs = stats(labels)
    rng = np.random.default_rng(seed)
    null = {k: [] for k in obs}
    for _ in range(n_perms):
        for k, v in stats(shuffle(rng))[2].items():
            null[k].append(v)

    rows = []
    for k, o in obs.items():
        nl = np.array(null[k])
        p = ((np.abs(nl) >= np.abs(o)).sum(0) + 1) / (n_perms + 1)
        q = bh(p)
        for i, m in enumerate(methods):
            rows.append({"method": m, "contrast": k, "effect": o[i], "p": p[i], "q": q[i]})
    contrasts = pd.DataFrame(rows)

    a, b = labels[I], labels[J]
    counts = {f"{g}-{g}": int(((a == g) & (b == g)).sum()) for g in levels}
    counts["between"] = int((a != b).sum())
    means = pd.DataFrame({**{f"{g}-{g}": within[g] for g in levels}, "between": between},
                         index=methods)
    return means, contrasts, counts


def plot_within_between_means(group_means, group_tests, group_counts, out_path, q_mark=0.1):
    """Grid of mean percentile similarity by pair type: one panel per attribute, one row per
    method, one column per same-group pair type plus 'between' (all mixed pairs). Colour is
    diverging around 50 (blue = more alike than a typical pair, red = less alike); each cell
    is labelled with its value. A '*' marks a same-group column whose 'A-A minus between'
    test has q < q_mark.

    group_means: {attr: methods x pair-type DataFrame of 0-1 percentiles};
    group_tests: {attr: contrasts DataFrame from within_by_group_test};
    group_counts: {attr: {pair type: number of program pairs}}."""
    attrs = list(group_means)
    widths = [group_means[a].shape[1] for a in attrs]
    methods = list(group_means[attrs[0]].index)
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    span = 20  # colour saturates 20 points either side of 50

    fig, axes = plt.subplots(1, len(attrs), figsize=(2.0 + 1.05 * sum(widths), 0.42 * len(methods) + 1.6),
                             gridspec_kw={"width_ratios": widths, "wspace": 0.08})
    for k, (ax, attr) in enumerate(zip(np.atleast_1d(axes), attrs)):
        M = group_means[attr].loc[methods] * 100
        cols = list(M.columns)
        t = group_tests[attr]
        sig = {(r.method, r.contrast.split(" minus ")[0]) for r in t.itertuples()
               if r.contrast.endswith("minus between") and r.q < q_mark}
        im = ax.pcolormesh(M.to_numpy(), cmap=cmap, vmin=50 - span, vmax=50 + span,
                           edgecolors="white", linewidth=1.5)
        for i, m in enumerate(methods):
            for j, c in enumerate(cols):
                v = M.iloc[i, j]
                ink = "white" if abs(v - 50) > 0.7 * span else INK
                mark = "*" if (m, c) in sig else ""
                ax.text(j + 0.5, i + 0.5, f"{v:.0f}{mark}", ha="center", va="center",
                        fontsize=8.5, color=ink, fontweight="bold" if mark else "normal")
        ax.axvline(len(cols) - 1, color=INK, linewidth=1.2)   # within columns | between
        ax.set_xlim(0, len(cols)); ax.set_ylim(len(methods), 0)
        # 'non-research-non-research' -> 'non-research'; pair count underneath
        names = [c if c == "between" else c[:(len(c) - 1) // 2] for c in cols]
        labels = [f"{n}\n{group_counts[attr][c]} pairs" for n, c in zip(names, cols)]
        ax.set_xticks(np.arange(len(cols)) + 0.5, labels, fontsize=8, color=INK_2)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_yticks(np.arange(len(methods)) + 0.5, methods if k == 0 else [],
                      fontsize=8.5, color=INK_2)
        ax.set_title(attr, fontsize=10, color=INK, pad=30, loc="left", fontweight="bold")
        for sp in ax.spines.values():
            sp.set_visible(False)

    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015, extend="both")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK_2, length=0)
    cb.set_label("mean percentile similarity (50 = typical pair)", fontsize=8.5, color=INK_2)
    top = max(ax.get_position().y1 for ax in np.atleast_1d(axes))
    fig.text(0.125, top + 0.085, "Mean similarity of program pairs, by pair type",
             fontsize=12, color=INK, ha="left")
    fig.text(0.125, 0.07, f"Columns left of the line: both programs in that group. 'between': "
             f"the two programs are in different groups. * = group vs between, q < {q_mark}.",
             fontsize=8, color=INK_2, ha="left")
    fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Nearest neighbour per program
# ------------------------------------------------------------------------------------------
def nearest_neighbors(P, info):
    """One row per program: its most similar program, the similarity, whether the match is
    mutual, whether the pair shares each attribute, whether the match is at the same
    university, and the most similar program at a different university (a sibling program
    is an easy match)."""
    university_of = info.university
    nn = P.idxmax(axis=1)
    rows = []
    for u in P.index:
        v = nn[u]
        row = {"program": u, "most_similar": v, "similarity": P.loc[u, v],
               "mutual": nn[v] == u, "same_university": university_of[u] == university_of[v]}
        others = P.loc[u, university_of[P.columns].values != university_of[u]]
        row["most_similar_other_university"] = others.idxmax()
        row["similarity_other_university"] = others.max()
        for a in ATTRIBUTES:
            row[a] = info.loc[u, a]
            row[f"{a}_of_match"] = info.loc[v, a]
            row[f"same_{a}"] = info.loc[u, a] == info.loc[v, a]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("similarity", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------------------------------
# Average similarity for every pair of groups
# ------------------------------------------------------------------------------------------
def group_pair_means(P, groups):
    """Mean similarity over program pairs for every pair of groups (A-A, A-B, ...),
    as raw scores and as percentile ranks among all program pairs (0 = least similar
    pair, 1 = most). Each unordered program pair is counted once."""
    progs = list(P.index)
    I, J = np.triu_indices(len(progs), k=1)
    raw = P.loc[progs, progs].values[I, J]
    pct = (rankdata(raw) - 1) / (len(raw) - 1)
    lab = groups.loc[progs].to_numpy()
    a, b = np.minimum(lab[I], lab[J]), np.maximum(lab[I], lab[J])  # unordered group pair
    df = pd.DataFrame({"group_a": a, "group_b": b, "raw": raw, "percentile": pct})
    out = (df.groupby(["group_a", "group_b"])
           .agg(n_pairs=("raw", "size"), mean_similarity=("raw", "mean"),
                mean_percentile=("percentile", "mean"))
           .reset_index())
    out.insert(2, "pair_type", np.where(out.group_a == out.group_b, "within", "between"))
    return out.sort_values(["pair_type", "mean_percentile"], ascending=[False, False])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", help="use this method instead of the one closest to consensus")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    mats = load_similarity_matrices()
    programs = next(iter(mats.values())).index
    info = load_attributes(programs)

    agree = distance_to_consensus()
    agree.to_csv(os.path.join(OUT_DIR, "consensus_agreement.csv"), index=False)
    print("Mean Kendall-Tau distance to the Kemeny consensus (paper's definition):")
    print(agree.round(3).to_string(index=False))

    method = args.method or agree.method.iloc[0]
    if method not in mats:
        raise ValueError(f"unknown method {method!r}; choose from {list(mats)}")
    print(f"\nUsing {method}")

    # all 53 programs, the pairs of programs at the same university outlined
    P = mats[method]
    P.to_csv(os.path.join(OUT_DIR, f"program_similarity_{method}.csv"))
    same_uni = [tuple(g) for _, g in info.groupby("university").groups.items() if len(g) == 2]
    fig_path = os.path.join(OUT_DIR, f"fig_program_similarity_{method}.png")
    plot_program_heatmap(P, method, fig_path, outline_pairs=same_uni)
    print(f"Program heatmap -> {fig_path}")
    fig_path = os.path.join(OUT_DIR, f"fig_similarity_distribution_{method}.png")
    plot_similarity_distribution(P, method, fig_path)
    print(f"Similarity distribution -> {fig_path}")
    for attr in ATTRIBUTES:
        fig_path = os.path.join(OUT_DIR, f"fig_program_similarity_{method}_by_{attr}.png")
        plot_program_heatmap(P, method, fig_path, groups=info[attr], attr=attr,
                             outline_pairs=same_uni)
        print(f"Program heatmap by {attr} -> {fig_path}")

    nn = nearest_neighbors(P, info)
    out = os.path.join(OUT_DIR, f"nearest_program_{method}.csv")
    nn.to_csv(out, index=False)
    print(f"Nearest program table -> {out}")

    gp = pd.concat([group_pair_means(P, info[a]).assign(attribute=a) for a in ATTRIBUTES])
    gp = gp[["attribute"] + [c for c in gp.columns if c != "attribute"]]
    out = os.path.join(OUT_DIR, f"group_pair_means_{method}.csv")
    gp.to_csv(out, index=False)
    print(f"Group-pair mean similarity -> {out}")

    # within vs between for every method, over all program pairs (labels shuffled per
    # university, since the attributes belong to universities)
    order = ordered_methods(list(mats))
    res = []
    for attr in ATTRIBUTES:
        r = within_between_test(mats, info[attr], info.university)
        r.insert(0, "attribute", attr)
        r["method"] = pd.Categorical(r.method, order, ordered=True)
        res.append(r.sort_values("method"))
    res = pd.concat(res, ignore_index=True)
    out = os.path.join(OUT_DIR, "within_vs_between.csv")
    res.to_csv(out, index=False)

    # one row per method, per attribute: effect in percentile points and q, then pair counts
    wide = res.assign(effect=(100 * res.within_minus_between).round(1), q=res.q.round(3))
    summary = wide.pivot(index="method", columns="attribute", values=["effect", "q"])
    summary.columns = [f"{attr}_{stat}" for stat, attr in summary.columns]
    counts = wide.groupby("attribute")[["n_within_pairs", "n_between_pairs"]].first()
    cols = [f"{a}_{s}" for a in ATTRIBUTES for s in ("effect", "q")]
    summary = summary.loc[order, cols]
    for a in ATTRIBUTES:
        summary[f"{a}_n_within"] = counts.loc[a, "n_within_pairs"]
        summary[f"{a}_n_between"] = counts.loc[a, "n_between_pairs"]
    summary.to_csv(os.path.join(OUT_DIR, "within_vs_between_summary.csv"))
    print("\nWithin- minus between-group similarity (percentile points), program pairs:")
    print(res.pivot(index="method", columns="attribute",
                    values=["within_minus_between", "q"]).round(3).to_string())
    print(f"-> {out}")

    # split 'within' by group, for every attribute
    group_means, group_tests, group_counts = {}, {}, {}
    for attr in ATTRIBUTES:
        means, contrasts, counts = within_by_group_test(mats, info[attr], info.university)
        means = means.loc[order]
        group_means[attr], group_tests[attr], group_counts[attr] = means, contrasts, counts
        means.to_csv(os.path.join(OUT_DIR, f"within_by_group_{attr}_means.csv"))
        out = os.path.join(OUT_DIR, f"within_by_group_{attr}_tests.csv")
        contrasts.to_csv(out, index=False)
        print(f"\n{attr}, mean percentile similarity by pair type (pairs: {counts}):")
        print(means.round(3).to_string())
        for k in ["effect", "q"]:
            print(f"\n{k}:")
            print(contrasts.pivot(index="method", columns="contrast", values=k).loc[order]
                  .round(3).to_string())
        print(f"-> {out}")

    fig_path = os.path.join(OUT_DIR, "fig_within_between_means.png")
    plot_within_between_means(group_means, group_tests, group_counts, fig_path)
    print(f"Within/between means figure -> {fig_path}")

if __name__ == "__main__":
    main()
