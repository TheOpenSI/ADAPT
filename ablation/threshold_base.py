import numpy as np
import pandas as pd
import os

from abc import ABC, abstractmethod

ROOT = f"{os.path.dirname(os.path.abspath(__file__))}/../multiple_pool_mmlu_main/pool_analysis_retrievals"

class ThresholdBase(ABC):
    tag = "base"

    def __init__(self, model, score_type="gap"):
        self.model = model
        self.score_type = score_type
        self.frame = pd.read_csv(f"{ROOT}/K14/{model}.csv")
        print(model, "rows:", len(self.frame))


    @abstractmethod
    def _get_cutoff(self, specialists):
        pass


    def _get_specialists(self, size, set_number):
        if size == 14:
            labels = self.frame["expected_service"].unique()
        else:
            path = f"{ROOT}/K{size}/{self.model}_K{size}_set{set_number}.csv"
            labels = pd.read_csv(path)["expected_service"].unique()

        specialists = list(labels)
        specialists.remove("general")
        return sorted(specialists)


    def _confidence(self, scores):
        if self.score_type == "gap":
            return scores.max(axis=1) - np.median(scores, axis=1)
        if self.score_type == "max":
            return scores.max(axis=1)
        if self.score_type == "margin":
            ordered = np.sort(scores, axis=1)
            return ordered[:, -1] - ordered[:, -2]
        raise ValueError(f"unknown score_type: {self.score_type}")


    def _predict(self, pool_frame, specialists, cutoff):
        score_columns = [name + "_score" for name in specialists]
        scores = pool_frame[score_columns].to_numpy()

        confidence = self._confidence(scores)

        top_index = scores.argmax(axis=1)
        top_specialist = np.array(specialists)[top_index]

        return np.where(confidence > cutoff, top_specialist, "general")


    def _evaluate(self, specialists):
        keep = self.frame["expected_service"].isin(specialists + ["general"])
        pool_frame = self.frame[keep]

        cutoff = self._get_cutoff(specialists)
        predicted = self._predict(pool_frame, specialists, cutoff)
        correct = predicted == np.array(pool_frame["expected_service"])

        is_general = np.array(pool_frame["expected_service"]) == "general"
        specialist_recall = correct[~is_general].mean() * 100
        off_topic_recall = correct[is_general].mean() * 100
        balanced_acc = (specialist_recall + off_topic_recall) / 2

        return specialist_recall, off_topic_recall, balanced_acc


    def run(self):
        rows = []
        for size in [3, 5, 8, 10, 12, 14]:
            if size == 14:
                set_numbers = [1]
            else:
                set_numbers = [1, 2, 3, 4, 5]

            for set_number in set_numbers:
                specialists = self._get_specialists(size, set_number)
                specialist_recall, off_topic_recall, balanced_acc = self._evaluate(specialists)
                rows.append({
                    "K": size,
                    "set": set_number,
                    "specialist_recall": specialist_recall,
                    "off_topic_recall": off_topic_recall,
                    "balanced_acc": balanced_acc,
                })

        self.table = pd.DataFrame(rows)
        grouped = self.table.groupby("K")[["specialist_recall", "off_topic_recall", "balanced_acc"]]
        self.summary = grouped.mean().round(2).join(grouped.std().round(2), lsuffix="_mean", rsuffix="_sd")

        os.makedirs(f"results_{self.tag}", exist_ok=True)
        self.table.to_csv(f"results_{self.tag}/{self.tag}_per_pool_{self.model}.csv", index=False)
        self.summary.to_csv(f"results_{self.tag}/{self.tag}_summary_{self.model}.csv")