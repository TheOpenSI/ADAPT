import glob
import json
import os

import pandas as pd

DESCRIPTIONS_PATH = "../data/dataset/service_descriptions_14.json"
OUTPUT_DIR = "data_pool/descriptions"

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(DESCRIPTIONS_PATH) as descriptions_file:
    all_descriptions = json.load(descriptions_file)

pool_file_paths = sorted(glob.glob("data_pool/**/pool_K*_set*.csv", recursive=True))
assert len(pool_file_paths) == 25, f"expected 25 pool files, found {len(pool_file_paths)}"

for pool_file_path in pool_file_paths:
    pool_id = os.path.basename(pool_file_path)[len("pool_"):-len(".csv")]
    expected_k = int(pool_id.split("_")[0][1:])

    pool_data = pd.read_csv(pool_file_path)
    pool_services = set(pool_data["expected_service"]) - {"general"}

    assert len(pool_services) == expected_k, f"{pool_id}: found {len(pool_services)} services"
    assert pool_services <= set(all_descriptions), f"{pool_id}: service without description"

    pool_descriptions = {
        service: description
        for service, description in all_descriptions.items()
        if service in pool_services
    }

    output_path = f"{OUTPUT_DIR}/service_descriptions_{pool_id}.json"
    with open(output_path, "w") as output_file:
        json.dump(pool_descriptions, output_file, indent=2, ensure_ascii=False)

    print(pool_id, len(pool_descriptions))