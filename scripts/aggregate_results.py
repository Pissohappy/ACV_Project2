import argparse
import json
from pathlib import Path

import pandas as pd


def collect_rows(root: Path):
    rows = []
    for metrics_path in root.rglob("metrics.json"):
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        parts = metrics_path.parts
        try:
            task = parts[parts.index("outputs") + 1]
        except ValueError:
            task = metrics_path.parents[2].name
        rows.append(
            {
                "Task": task,
                "Dataset Pair": metrics_path.parents[1].name,
                "Method": metrics.get("method", metrics_path.parent.name),
                "Seed": metrics_path.parent.name,
                "Acc": metrics.get("target_acc", metrics.get("accuracy")),
                "Macro-F1": metrics.get("macro_f1"),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = collect_rows(Path(args.input))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No metrics.json files found under input path.")
    summary = (
        df.groupby(["Task", "Dataset Pair", "Method"], as_index=False)
        .agg({"Acc": ["mean", "std"], "Macro-F1": ["mean", "std"]})
    )
    summary.columns = ["Task", "Dataset Pair", "Method", "Acc Mean", "Acc Std", "Macro-F1 Mean", "Macro-F1 Std"]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    summary.to_markdown(output_path.with_suffix(".md"), index=False)
    report_assets = output_path.parent / "report_assets"
    report_assets.mkdir(parents=True, exist_ok=True)
    summary[summary["Task"] == "task1_uda"].to_csv(report_assets / "task1_table.csv", index=False)
    summary[summary["Task"] == "task2_lmm"].to_csv(report_assets / "task2_table.csv", index=False)


if __name__ == "__main__":
    main()
