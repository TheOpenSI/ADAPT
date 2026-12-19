import os
import sys

sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../..")

import pandas as pd
from ablation.threshold_base import ThresholdBase

class FixedThreshold(ThresholdBase):
    tag = "fixed"

    def __init__(self, model, cutoff):
        super().__init__(model)
        self.cutoff = cutoff

    def _get_cutoff(self, specialists):
        return self.cutoff


if __name__ == "__main__":
    cutoff_table = pd.read_csv("../../constants/measured_cutoffs_gap.csv", index_col=0)

    models = [
        "bi-encoder_BAAI-bge-large-en-v1.5",
        "bi-encoder_Qwen-Qwen3-Embedding-8B",
        "colbert_lightonai-Reason-ModernColBERT",
        "colbert_LiquidAI-LFM2-ColBERT-350M",
        "cross-encoder_Qwen-Qwen3-Reranker-4B",
        "cross-encoder_Qwen-Qwen3-Reranker-8B",
    ]

    for model in models:
        cutoff = cutoff_table.loc[model + ".csv", "3"]
        fixed = FixedThreshold(model=model, cutoff=cutoff)
        fixed.run()
        print(model, "cutoff:", cutoff)
        print(fixed.summary)