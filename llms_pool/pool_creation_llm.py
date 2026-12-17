import pandas as pd

MASTER_PATH = "mmlu_test_eval_service_14_300.csv"
OUTPUT_DIR = "."

POOLS = {
    # "K3_set1": ["high_school_geography", "anatomy", "world_religions"],
    # "K3_set2": ["high_school_chemistry", "high_school_psychology", "marketing"],
    # "K3_set3": ["business_ethics", "high_school_psychology", "marketing"],
    # "K3_set4": ["marketing", "prehistory", "abstract_algebra"],
    # "K3_set5": ["astronomy", "world_religions", "college_computer_science"],

    "K5_set1": ["high_school_geography", "anatomy", "world_religions", "formal_logic", "high_school_psychology"],
    "K5_set2": ["high_school_chemistry", "high_school_psychology", "marketing", "formal_logic", "business_ethics"],
    "K5_set3": ["business_ethics", "high_school_psychology", "marketing", "world_religions", "formal_logic"],
    "K5_set4": ["marketing", "prehistory", "abstract_algebra", "jurisprudence", "business_ethics"],
    "K5_set5": ["astronomy", "world_religions", "college_computer_science", "prehistory", "marketing"],

    "K8_set1": ["high_school_geography", "anatomy", "world_religions", "formal_logic", "high_school_psychology", "abstract_algebra", "astronomy", "sociology"],
    "K8_set2": ["high_school_chemistry", "high_school_psychology", "marketing", "formal_logic", "business_ethics", "jurisprudence", "world_religions", "abstract_algebra"],
    "K8_set3": ["business_ethics", "high_school_psychology", "marketing", "world_religions", "formal_logic", "abstract_algebra", "anatomy", "sociology"],
    "K8_set4": ["marketing", "prehistory", "abstract_algebra", "jurisprudence", "business_ethics", "college_computer_science", "anatomy", "high_school_geography"],
    "K8_set5": ["astronomy", "world_religions", "college_computer_science", "prehistory", "marketing", "anatomy", "formal_logic", "high_school_psychology"],
    
    "K10_set1": ["high_school_geography", "anatomy", "world_religions", "formal_logic", "high_school_psychology", "abstract_algebra", "astronomy", "sociology", "business_ethics", "high_school_chemistry"],
    "K10_set2": ["high_school_chemistry", "high_school_psychology", "marketing", "formal_logic", "business_ethics", "jurisprudence", "world_religions", "abstract_algebra", "college_computer_science", "sociology"],
    "K10_set3": ["business_ethics", "high_school_psychology", "marketing", "world_religions", "formal_logic", "abstract_algebra", "anatomy", "sociology", "high_school_chemistry", "jurisprudence"],
    "K10_set4": ["marketing", "prehistory", "abstract_algebra", "jurisprudence", "business_ethics", "college_computer_science", "anatomy", "high_school_geography", "high_school_psychology", "formal_logic"],
    "K10_set5": ["astronomy", "world_religions", "college_computer_science", "prehistory", "marketing", "anatomy", "formal_logic", "high_school_psychology", "high_school_geography", "high_school_chemistry"],
    
    "K12_set1": ["high_school_geography", "anatomy", "world_religions", "formal_logic", "high_school_psychology", "abstract_algebra", "astronomy", "sociology", "business_ethics", "high_school_chemistry", "prehistory", "jurisprudence"],
    "K12_set2": ["high_school_chemistry", "high_school_psychology", "marketing", "formal_logic", "business_ethics", "jurisprudence", "world_religions", "abstract_algebra", "college_computer_science", "sociology", "prehistory", "anatomy"],
    "K12_set3": ["business_ethics", "high_school_psychology", "marketing", "world_religions", "formal_logic", "abstract_algebra", "anatomy", "sociology", "high_school_chemistry", "jurisprudence", "high_school_geography", "astronomy"],
    "K12_set4": ["marketing", "prehistory", "abstract_algebra", "jurisprudence", "business_ethics", "college_computer_science", "anatomy", "high_school_geography", "high_school_psychology", "formal_logic", "high_school_chemistry", "astronomy"],
    "K12_set5": ["astronomy", "world_religions", "college_computer_science", "prehistory", "marketing", "anatomy", "formal_logic", "high_school_psychology", "high_school_geography", "high_school_chemistry", "business_ethics", "abstract_algebra"],
}

master = pd.read_csv(MASTER_PATH)
all_services = set(master["expected_service"]) - {"general"}

for pool_id, pool_services in POOLS.items():
    expected_k = int(pool_id.split("_")[0][1:])
    assert len(pool_services) == expected_k, f"{pool_id}: needs {expected_k} services"
    assert len(set(pool_services)) == expected_k, f"{pool_id}: repeated service"
    assert set(pool_services) <= all_services, f"{pool_id}: unknown service"

    keep = master["expected_service"].isin(pool_services) | master["expected_service"].eq("general")
    pool_test_file = master[keep].reset_index(drop=True)
    pool_test_file.to_csv(f"{OUTPUT_DIR}/pool_{pool_id}.csv", index=False)

    print(pool_id, len(pool_test_file), pool_test_file["expected_service"].value_counts().to_dict())