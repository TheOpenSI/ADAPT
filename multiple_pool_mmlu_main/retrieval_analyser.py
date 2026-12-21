import pandas as pd
import numpy as np
from analyser_base import AnalyserBase

ROOT = "pool_analysis_retrievals"
CONSTANTS = pd.read_csv("constants/constants_gap.csv").set_index("model")

class RetrievalAnalyser(AnalyserBase):
    tag = "retrieval"

    def _get_labels(self, size, set_number):
        if size == 14:
            path = f"{ROOT}/K14/{self.model}.csv"
        else:
            path = f"{ROOT}/K{size}/{self.model}_K{size}_set{set_number}.csv"
        frame = pd.read_csv(path)
        print(self.model, size, set_number, "rows:", len(frame))

        expected = frame["expected_service"].to_numpy()
        names = np.array([label for label in frame["expected_service"].unique() if label != "general"])
        score_columns = [f"{name}_score" for name in names]
        scores = frame[score_columns].to_numpy()

        intercept = CONSTANTS.loc[f"{self.model}.csv", "c0"]
        slope = CONSTANTS.loc[f"{self.model}.csv", "c1"]
        cutoff = intercept + slope * np.log(len(names))

        gap = scores.max(axis=1) - np.median(scores, axis=1)
        best = names[scores.argmax(axis=1)]
        predicted = np.where(gap > cutoff, best, "general")

        return expected, predicted


if __name__ == "__main__":
    models = [
        "bi-encoder_BAAI-bge-large-en-v1.5",
        "bi-encoder_Qwen-Qwen3-Embedding-0.6B",
        "bi-encoder_Qwen-Qwen3-Embedding-4B",
        "bi-encoder_Qwen-Qwen3-Embedding-8B",
        "bi-encoder_sentence-transformers-all-MiniLM-L6-v2",
        "colbert_LiquidAI-LFM2-ColBERT-350M",
        "colbert_colbert-ir-colbertv2.0",
        "colbert_lightonai-Reason-ModernColBERT",
        "colbert_mixedbread-ai-mxbai-colbert-large-v1",
        "cross-encoder_BAAI-bge-reranker-v2-m3",
        "cross-encoder_Qwen-Qwen3-Reranker-0.6B",
        "cross-encoder_Qwen-Qwen3-Reranker-4B",
        "cross-encoder_Qwen-Qwen3-Reranker-8B",
        "cross-encoder_mixedbread-ai-mxbai-rerank-large-v2",
    ]

    for model in models:
        run = RetrievalAnalyser(model)
        run.run()
        print(model)
        print(run.summary)