import os
import glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "medmcqa_mmlu_as_general_mmlu_constant")

rows = []
for k in [3, 5, 7, 9]:
    folder = os.path.join(ROOT, f"medmcqa_test_eval_service_{k}_mmlu_general")
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        df = pd.read_csv(path)
        correct = df["predicted_label"] == df["expected_service"]
        is_off = df["expected_service"] == "general"
        spec = correct[~is_off].mean() * 100
        off = correct[is_off].mean() * 100
        rows.append({
            "model": os.path.basename(path)[:-4],
            "K": k,
            "bal_acc": (spec + off) / 2,
            "spec_recall": spec,
            "off_recall": off,
        })

table = pd.DataFrame(rows)
table.to_csv(os.path.join(HERE, "medmcqa_mmlu_constants_summary.csv"), index=False, float_format="%.2f")
print(table.round(2).to_string(index=False))