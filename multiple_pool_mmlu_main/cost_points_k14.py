import pandas as pd

retrieval_models = [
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
llm_models = ["qwen3:32b", "llama3.1:8b", "phi4:14b", "qwen2.5:7b", "qwen2.5:14b", "qwen2.5:32b"]

rows = []

for model in retrieval_models:
    summary = pd.read_csv(f"results_retrieval/retrieval_summary_{model}.csv")
    balanced = summary[summary["K"] == 14].iloc[0]["balanced_acc_mean"]
    frame = pd.read_csv(f"pool_analysis_retrievals/K14/{model}.csv")
    rows.append([model.split("_")[0], model, balanced,
                 frame["latency_ms"].median(), frame["energy_kwh"].mean() * 1_000_000])

for model in llm_models:
    summary = pd.read_csv(f"results_llm/results_llm_k14/llm_k14_summary_{model}.csv")
    balanced = summary[summary["K"] == 14].iloc[0]["balanced_acc_mean"]
    latencies = []
    energies = []
    for run in range(1, 6):
        frame = pd.read_csv(f"pool_analysis_llms/K14_5_runs/run{run}/mmlu_test_eval_service_14_300/llm_{model}.csv")
        latencies.append(frame["latency_ms"].median())
        energies.append(frame["energy_kwh"].mean() * 1_000_000)
    rows.append(["llm", model, balanced, sum(latencies) / 5, sum(energies) / 5])

points = pd.DataFrame(rows, columns=["family", "model", "balanced_acc", "median_latency_ms", "mean_energy_mwh"])
points.to_csv("cost_points.csv", index=False)
print(points.round(2))