import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../../..")

from constants.mmlu_constants import MMLU_GAP_CONSTANTS

METRICS = ["accuracy", "specialist_recall", "general_recall",
           "balanced_accuracy", "banking77_recall", "clinc_oos_recall"]


def analyse_one_file(file, group_size):
    table = pd.read_csv(file)

    score_columns = [column for column in table.columns if column.endswith("_score")]
    names = [column.replace("_score", "") for column in score_columns]
    scores = table[score_columns].to_numpy()

    c0, c1 = MMLU_GAP_CONSTANTS[table["model_name"].iloc[0]]
    cutoff = c0 + c1 * np.log(len(names))

    gap = scores.max(axis=1) - np.median(scores, axis=1)
    best = np.array(names)[scores.argmax(axis=1)]
    predicted = np.where(gap > cutoff, best, "general")

    correct = predicted == table["expected_service"].to_numpy()
    is_specialist = (table["expected_service"] != "general").to_numpy()

    specialist_recall = correct[is_specialist].mean() * 100
    general_recall = correct[~is_specialist].mean() * 100

    return {
        "K": group_size,
        "model": os.path.basename(file).split("_K" + str(group_size) + "_set")[0],
        "set": int(file.split("_set")[-1].replace(".csv", "")),
        "accuracy": correct.mean() * 100,
        "specialist_recall": specialist_recall,
        "general_recall": general_recall,
        "balanced_accuracy": (specialist_recall + general_recall) / 2,
        "banking77_recall": correct[(table["source"] == "banking77").to_numpy()].mean() * 100,
        "clinc_oos_recall": correct[(table["source"] == "clinc_oos").to_numpy()].mean() * 100,
    }


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    for group_size in [5,8,10,12]:                    # [3, 5, 8, 10, 12]
        label = "K" + str(group_size)

        files = sorted(glob.glob(label + "/*_" + label + "_set*.csv"))
        print("K =", group_size, ":", len(files), "files")      # 70

        rows = []
        for file in files:
            rows.append(analyse_one_file(file, group_size))

        results = pd.DataFrame(rows)
        mean = results.groupby("model")[METRICS].mean()
        sd = results.groupby("model")[METRICS].std()
        summary = pd.concat([mean.add_suffix("_mean"), sd.add_suffix("_sd")], axis=1)
        summary = summary[[m + s for m in METRICS for s in ["_mean", "_sd"]]]

        results.to_csv("results/results_per_set_" + label + ".csv", index=False)
        summary.to_csv("results/results_summary_" + label + ".csv")

        print(summary[["accuracy_mean", "accuracy_sd"]].round(1).to_string())