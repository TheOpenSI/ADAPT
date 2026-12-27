import os
import sys

sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../..")

import numpy as np
import pandas as pd
from ablation.threshold_base import ThresholdBase


class KAwareThreshold(ThresholdBase):
    tag = "kaware"

    def __init__(self, model, c0, c1):
        super().__init__(model)
        self.c0 = c0
        self.c1 = c1

    def _get_cutoff(self, specialists):
        return self.c0 + self.c1 * np.log(len(specialists))


if __name__ == "__main__":
    constants = pd.read_csv("../../constants/constants.csv", index_col=0)

    models = [
        "bi-encoder_BAAI-bge-large-en-v1.5",
        "bi-encoder_Qwen-Qwen3-Embedding-8B",
        "colbert_lightonai-Reason-ModernColBERT",
        "colbert_LiquidAI-LFM2-ColBERT-350M",
        "cross-encoder_Qwen-Qwen3-Reranker-4B",
        "cross-encoder_Qwen-Qwen3-Reranker-8B",
    ]

    for model in models:
        c0 = constants.loc[model + ".csv", "c0"]
        c1 = constants.loc[model + ".csv", "c1"]
        kaware = KAwareThreshold(model, c0, c1)
        kaware.run()
        print(model, "c0:", c0, "c1:", c1)
        print(kaware.summary)