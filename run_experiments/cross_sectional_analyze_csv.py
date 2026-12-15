from rankings.ranking_comparisons import summarize, average_matrix, RankingComparison
from database.config import config
import pandas as pd

csv_file_path = config.PROJ_ROOT / "results/cross_sectional/tables"

# rebuild each reference network's RankingComparison from its saved CSVs so the existing
# functions (summarize, average_matrix) can be used on them unchanged
# CSVs are named <field>_<network>.csv, ex. kendall_amazon.csv
def load_results(networks=None):
    to_consensus = pd.read_csv(str(csv_file_path) + "/fig7_distance_to_consensus.csv", index_col=0)
    # fig7 has one column per reference network, so use it as the list of networks
    networks = networks or list(to_consensus.columns)

    read = lambda field, net: pd.read_csv(str(csv_file_path) + f"/{field}_{net}.csv", index_col=0)
    return {net: RankingComparison(scores=read("scores", net),
                                   kendall=read("kendall", net),
                                   kendall_p=read("kendall_p", net),   # diagonal is empty -> NaN, same as when generated
                                   ndcg=read("ndcg", net),
                                   consensus=read("consensus", net)["consensus_rank"],
                                   to_consensus=to_consensus[net].sort_values())
            for net in networks}

results = load_results()

# Q1: Summarize ranking comparisons (already implemented in summarize()), but use data from saved CSVs
q1 = summarize(results)
q1.to_csv(str(csv_file_path) + "/q1_summary.csv")

print(f"Q1:\n{q1}\n")

# Q2: Given two similarity measures, find average kendall-tau distance and average ndcg using existing average_matrix() function and pulling data from CSVs
avg_kendall = average_matrix(results, "kendall")
avg_ndcg = average_matrix(results, "ndcg")

def pair_averages(method1, method2):
    return {"method1": method1, "method2": method2,
            "avg_kendall_distance": avg_kendall.loc[method1, method2],
            "avg_ndcg": avg_ndcg.loc[method1, method2]}

# pairs the paper reports in Section 5.3
q2 = pd.DataFrame([pair_averages("RW", "RWR"), pair_averages("NetSimile", "RWR")])
q2.to_csv(str(csv_file_path) + "/q2_pair_averages.csv", index=False)

print(f"Q2:\n{q2}\n")

# Q3; Given a similarity measure, find it's average kendall-tau distance from the other similarity measures
# drop the diagonal (a measure's distance to itself is always 0) before averaging
def average_distance_to_others(method):
    return avg_kendall.loc[method].drop(method).mean()

q3 = pd.Series({m: average_distance_to_others(m) for m in avg_kendall.index},
               name="avg_kendall_to_others").sort_values()
q3.to_csv(str(csv_file_path) + "/q3_average_kt_from_others.csv")

print(f"Q3:\n{q3}\n")

# Q4: Given a similarity measure, find it's average kendall-tau distance from consensus
q4 = pd.read_csv(str(csv_file_path) + "/fig7_distance_to_consensus.csv", index_col=0).mean(axis=1).sort_values()
q4.to_csv(str(csv_file_path) + "/q4_average_kt_from_consensus.csv")

print(f"Q4:\n{q4}")
