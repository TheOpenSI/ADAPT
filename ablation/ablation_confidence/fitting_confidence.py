import os
import sys

sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../../..")


import itertools
import glob
import numpy as np
import pandas as pd



FOLDER = "../../fitting_calibration/fitting_data"
KS = [3, 4, 5, 6, 7, 8, 10, 12, 14]
TRAIN_K = np.array([3, 4, 5, 6, 7, 8])
SCORE_TYPES = ["gap", "max", "margin"]


def load_scores():
    files = sorted(os.path.basename(f) for f in glob.glob(f"{FOLDER}/*.csv")
                   if os.path.basename(f).startswith(("bi-encoder_", "colbert_", "cross-encoder_")))
    print(len(files), "files found")

    score_tables = {}
    for file_name in files:
        score_frame = (pd.read_csv(f"{FOLDER}/{file_name}")
                         .filter(like="_score")
                         .drop(columns=["max_score", "median_score"]))
        score_tables[file_name] = score_frame.values
        print(file_name, score_tables[file_name].shape)
    return score_tables


def confidence_value(chosen_scores, score_type):
    if score_type == "gap":
        return chosen_scores.max(axis=1) - np.median(chosen_scores, axis=1)
    if score_type == "max":
        return chosen_scores.max(axis=1)
    if score_type == "margin":
        ordered = np.sort(chosen_scores, axis=1)
        return ordered[:, -1] - ordered[:, -2]
    raise ValueError(f"unknown score_type: {score_type}")


def average_cutoffs(scores, score_type, number_of_specialists=14):
    average_cutoff_for_k = []
    for k in KS:
        cutoffs_for_this_k = []
        for chosen_columns in itertools.combinations(range(number_of_specialists), k):
            chosen_scores = scores[:, list(chosen_columns)]
            value = confidence_value(chosen_scores, score_type)
            cutoffs_for_this_k.append(np.percentile(value, 90))
        average_cutoff_for_k.append(np.mean(cutoffs_for_this_k))
    return average_cutoff_for_k


def fit_log(k, y):
    c1, c0 = np.polyfit(np.log(k), y, 1)
    return c0, c1


if __name__ == "__main__":
    score_tables = load_scores()
    os.makedirs("results_cutoffs", exist_ok=True)

    for score_type in SCORE_TYPES:
        rows = {}
        for model, scores in score_tables.items():
            rows[model] = average_cutoffs(scores, score_type)
            print(score_type, "done:", model)

        table = pd.DataFrame(rows, index=KS).T
        table.columns.name = "K"
        table.to_csv(f"results_cutoffs/measured_cutoffs_{score_type}.csv")

        constants = {}
        for model, row in table.iterrows():
            c0, c1 = fit_log(TRAIN_K, row[TRAIN_K].values)
            constants[model] = {"c0": c0, "c1": c1}
        constants = pd.DataFrame(constants).T
        constants.index.name = "model"
        constants.to_csv(f"results_cutoffs/constants_{score_type}.csv", float_format="%.16g")
        print(constants)