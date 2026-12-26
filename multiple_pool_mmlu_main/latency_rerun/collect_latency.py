import os
import glob
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
POOLS = {"K3_set1": 3, "K5_set1": 5, "K8_set1": 8, "K10_set1": 10, "K12_set1": 12, "K14": 14}

rows = []
for kind in ["retrieval", "llm"]:
    for pool, k in POOLS.items():
        for path in glob.glob(os.path.join(ROOT, kind, pool, "**", "*.csv"), recursive=True):
            df = pd.read_csv(path)
            model = df["model_name"].mode()[0]
            latency = df[df["model_name"] == model]["latency_ms"].astype(float)
            print(model, k, len(latency))
            rows.append({"model": model, "K": k, "median_ms": latency.median()})

table = pd.DataFrame(rows).pivot_table(index="model", columns="K", values="median_ms")
table.to_csv(os.path.join(ROOT, "latency_by_k.csv"), float_format="%.2f")
print()
print(table.round(1).to_string())