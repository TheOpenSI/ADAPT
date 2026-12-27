import os
import sys

sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../..")

import numpy as np
import pandas as pd
from ablation.threshold_base import ThresholdBase


class ConfidenceKAware(ThresholdBase):
    def __init__(self, model, score_type, c0, c1):
        super().__init__(model, score_type)
        self.c0 = c0
        self.c1 = c1
        self.tag = f"kaware_{score_type}"

    def _get_cutoff(self, specialists):
        return self.c0 + self.c1 * np.log(len(specialists))


if __name__ == "__main__":
    models = [
        "bi-encoder_BAAI-bge-large-en-v1.5",
        "bi-encoder_Qwen-Qwen3-Embedding-8B",
        "colbert_lightonai-Reason-ModernColBERT",
        "colbert_LiquidAI-LFM2-ColBERT-350M",
        "cross-encoder_Qwen-Qwen3-Reranker-4B",
        "cross-encoder_Qwen-Qwen3-Reranker-8B",
    ]

    for score_type in ["gap", "max", "margin"]:
        constants = pd.read_csv(f"../ablation_confidence/results_cutoffs/constants_{score_type}.csv", index_col=0)
        for model in models:
            c0 = constants.loc[model + ".csv", "c0"]
            c1 = constants.loc[model + ".csv", "c1"]
            run = ConfidenceKAware(model, score_type, c0, c1)
            run.run()
            print(score_type, model)
            print(run.summary)