import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from data_collector.BenchmarkRunner import BenchmarkRunner
from services.QueryAnalyser import QueryAnalyser

POOL_DIR = os.path.join(BASE_DIR, "llms_pool", "data_pool")
RESULTS_ROOT = os.path.join(BASE_DIR, "llm_pool_results")

VERBOSE = False

LLM_MODELS = [
    "qwen2.5:7b",
    "llama3.1:8b",
    "qwen2.5:14b",
    "phi4:14b",
    "qwen2.5:32b",
    "qwen3:32b",
]

ALL_POOL_IDS = [f"K{k}_set{s}" for k in (3, 5, 8, 10, 12) for s in range(1, 6)]

# RUN_POOL_IDS = ["K3_set1"]
RUN_POOL_IDS = ALL_POOL_IDS


def get_pool_paths(pool_id):
    k_folder = pool_id.split("_")[0]
    dataset_path = os.path.join(POOL_DIR, k_folder, f"pool_{pool_id}.csv")
    service_desc_path = os.path.join(POOL_DIR, "descriptions", f"service_descriptions_{pool_id}.json")
    return dataset_path, service_desc_path


def run_all():
    os.makedirs(RESULTS_ROOT, exist_ok=True)

    total_runs = len(LLM_MODELS) * len(RUN_POOL_IDS)
    run_num = 0
    succeeded = 0

    for model_name in LLM_MODELS:
        for pool_id in RUN_POOL_IDS:
            run_num += 1
            run_key = f"{model_name}|{pool_id}"

            dataset_path, service_desc_path = get_pool_paths(pool_id)
            results_dir = os.path.join(RESULTS_ROOT, pool_id)

            print(f"\n{'#' * 70}")
            print(f"# RUN {run_num}/{total_runs}: {model_name} on {pool_id}")
            print(f"#   dataset_path:      {dataset_path}")
            print(f"#   service_desc_path: {service_desc_path}")
            print(f"#   results_dir:       {results_dir}")
            print(f"{'#' * 70}\n")

            run_start = time.perf_counter()
            router = None
            runner = None

            try:
                router = QueryAnalyser(
                    service_desc_path=service_desc_path,
                    model_name=model_name,
                    verbose=VERBOSE,
                )
                runner = BenchmarkRunner(dataset_path, router, results_dir=results_dir)
                runner.run_test()
                succeeded += 1
                print("\nBENCHMARK FINISHED")

            except Exception as error:
                print(f"\n[run_benchmark] FAILED: {run_key} — {error}")
                print("[run_benchmark] Skipping to next run.\n")

            finally:
                runner = None
                router = None

            run_time_s = time.perf_counter() - run_start
            print(f"\n[run_benchmark] {run_key} finished in {run_time_s:.1f}s ({run_time_s / 60:.1f} min)")

    print(f"\n{'=' * 70}")
    print(f"BENCHMARK COMPLETE — {succeeded}/{total_runs} runs succeeded")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    run_all()