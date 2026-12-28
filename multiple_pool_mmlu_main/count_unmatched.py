import os
import glob
import pandas as pd

ROOT = "pool_analysis_llms/K14_5_runs"

rows = []
for path in glob.glob(os.path.join(ROOT, "**", "llm_*.csv"), recursive=True):
    df = pd.read_csv(path)
    rows.append({"model": os.path.basename(path)[4:-4],
                 "queries": len(df),
                 "unmatched": int((df["predicted_label"] == "UNMATCHED").sum())})

out = pd.DataFrame(rows).groupby("model").sum()
out["percent"] = (100 * out["unmatched"] / out["queries"]).round(2)
out.to_csv("unmatched_by_model.csv")