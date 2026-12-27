import pandas as pd
from analyser_base import AnalyserBase

ROOT = "pool_analysis_llms"


class LLMAnalyser(AnalyserBase):
    # tag = "llm"
    tag = "llm_k14"
    k14_sets = [1, 2, 3, 4, 5]


    def __init__(self, model, predicted_column="predicted_label"):
        super().__init__(model)
        self.predicted_column = predicted_column

    def _get_labels(self, size, set_number):
        if size == 14:
            folder = f"{ROOT}/K14_5_runs/run{set_number}/mmlu_test_eval_service_14_300"
        else:
            folder = f"{ROOT}/K{size}_set{set_number}/pool_K{size}_set{set_number}"
        frame = pd.read_csv(f"{folder}/llm_{self.model}.csv")
        print(self.model, size, set_number, "rows:", len(frame))
        print("   unmatched:", (frame[self.predicted_column] == "UNMATCHED").sum())

        expected = frame["expected_service"].to_numpy()
        predicted = frame[self.predicted_column].to_numpy()
        return expected, predicted


if __name__ == "__main__":
    models = [
        "qwen3:32b",
        "llama3.1:8b",
        "phi4:14b",
        "qwen2.5:7b",
        "qwen2.5:14b",
        "qwen2.5:32b",
    ]

    for model in models:
        run = LLMAnalyser(model)
        # run.run(sizes=[3, 5, 8, 10,12])
        run.run(sizes=[14])
        print(model)
        print(run.summary)