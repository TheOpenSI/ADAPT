import pandas as pd
import os
from abc import ABC, abstractmethod


class AnalyserBase(ABC):
    tag = "base"
    k14_sets = [1]

    def __init__(self, model):
        self.model = model


    @abstractmethod
    def _get_labels(self, size, set_number):
        """Return expected and predicted labels for one pool."""
        pass

    
    def _evaluate(self, expected, predicted):
        correct = predicted == expected
        is_general = expected == "general"

        specialist_recall = correct[~is_general].mean() * 100
        off_topic_recall = correct[is_general].mean() * 100
        balanced_acc = (specialist_recall + off_topic_recall) / 2

        return specialist_recall, off_topic_recall, balanced_acc


    def run(self, sizes=(3, 5, 8, 10, 12, 14)):
        rows = []
        for size in sizes:
            if size == 14:
                set_numbers = self.k14_sets
            else:
                set_numbers = [1, 2, 3, 4, 5]

            for set_number in set_numbers:
                expected, predicted = self._get_labels(size, set_number)
                specialist_recall, off_topic_recall, balanced_acc = self._evaluate(expected, predicted)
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