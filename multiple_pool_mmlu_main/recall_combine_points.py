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
    family = model.split("_")[0]
    for size in [3, 14]:
        line = summary[summary["K"] == size].iloc[0]
        rows.append([family, model, size, line["specialist_recall_mean"], line["off_topic_recall_mean"]])

for model in llm_models:
    for size, folder, tag in [(3, "results_llm", "llm"), (14, "results_llm/results_llm_k14", "llm_k14")]:
        summary = pd.read_csv(f"{folder}/{tag}_summary_{model}.csv")
        line = summary[summary["K"] == size].iloc[0]
        rows.append(["llm", model, size, line["specialist_recall_mean"], line["off_topic_recall_mean"]])

points = pd.DataFrame(rows, columns=["family", "model", "K", "specialist_recall", "off_topic_recall"])
points.to_csv("figure_points.csv", index=False)
print(points)