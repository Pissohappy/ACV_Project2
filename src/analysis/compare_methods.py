import pandas as pd


def compare_methods(summary_csv: str):
    return pd.read_csv(summary_csv).sort_values(["Task", "Dataset Pair", "Acc Mean"], ascending=[True, True, False])
