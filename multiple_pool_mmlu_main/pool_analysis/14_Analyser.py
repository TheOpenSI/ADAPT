import glob
import os

import numpy as np
import pandas as pd

METRICS = ["accuracy", "specialist_recall", "general_recall",
           "balanced_accuracy", "banking77_recall", "clinc_oos_recall"]

rows = []
for file in sorted(glob.glob("K14/*.csv")):
    table = pd.read_csv(file)

    correct = table["is_correct"]
    is_specialist = table["expected_service"] != "general"

    specialist_recall = correct[is_specialist].mean() * 100
    general_recall = correct[~is_specialist].mean() * 100

    rows.append({
        "model": os.path.basename(file).replace(".csv", ""),
        "accuracy": correct.mean() * 100,
        "specialist_recall": specialist_recall,
        "general_recall": general_recall,
        "balanced_accuracy": (specialist_recall + general_recall) / 2,
        "banking77_recall": correct[table["source"] == "banking77"].mean() * 100,
        "clinc_oos_recall": correct[table["source"] == "clinc_oos"].mean() * 100,
    })

k14 = pd.DataFrame(rows).set_index("model")
print(len(rows), "files")          

summary = pd.DataFrame(index=k14.index)
for metric in METRICS:
    summary[metric + "_mean"] = k14[metric]
    summary[metric + "_sd"] = np.nan          

os.makedirs("results", exist_ok=True)
summary.to_csv("results/results_summary_K14.csv")

print(summary[["accuracy_mean", "balanced_accuracy_mean"]].round(2).to_string())