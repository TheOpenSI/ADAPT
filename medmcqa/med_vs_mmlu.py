import os
import glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = {
    "med": os.path.join(HERE, "medmcqa_mmlu_as_general"),
    "mmlu": os.path.join(HERE, "medmcqa_mmlu_as_general_mmlu_constant"),
}


def recalls(root):
    rows = []
    for k in [3, 9]:
        for folder in glob.glob(os.path.join(root, f"medmcqa_test_eval_service_{k}_*")):
            for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
                df = pd.read_csv(path)
                correct = df["predicted_label"] == df["expected_service"]
                is_off = df["expected_service"] == "general"
                rows.append({
                    "model": os.path.basename(path)[:-4],
                    "K": k,
                    "spec": correct[~is_off].mean() * 100,
                    "off": correct[is_off].mean() * 100,
                })
    return pd.DataFrame(rows)


med = recalls(FOLDERS["med"])
mmlu = recalls(FOLDERS["mmlu"])
table = med.merge(mmlu, on=["model", "K"], suffixes=("_med", "_mmlu"))
table["spec_delta"] = table["spec_mmlu"] - table["spec_med"]
table["off_delta"] = table["off_mmlu"] - table["off_med"]

table.to_csv(os.path.join(HERE, "medmcqa_table4_summary.csv"), index=False, float_format="%.2f")
print(table.round(2).to_string(index=False))