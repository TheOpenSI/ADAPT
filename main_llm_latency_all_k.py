import os
import sys
import gc
import time
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from data_collector.BenchmarkRunner import BenchmarkRunner
from services.QueryAnalyser import QueryAnalyser

DATA_DIR = os.path.join(BASE_DIR, "data", "dataset")
POOL_DIR = os.path.join(BASE_DIR, "multiple_pool_mmlu_main", "pool_design",
                        "pool_design_llms", "data_pool")
OUT_DIR = os.path.join(BASE_DIR, "multiple_pool_mmlu_main", "latency_rerun", "llm")

VERBOSE = False

# POOL_IDS = ["K14"]
POOL_IDS = [f"K{k}_set1" for k in (3, 5, 8, 10, 12)] + ["K14"]   # all six pools

MODEL_NAMES = ["phi4:14b"]


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_paths(pool_id):
    if pool_id == "K14":
        dataset_path = os.path.join(DATA_DIR, "mmlu_test_eval_service_14_300.csv")
        service_desc_path = os.path.join(DATA_DIR, "service_descriptions_14.json")
    else:
        k_folder = pool_id.split("_")[0]
        dataset_path = os.path.join(POOL_DIR, k_folder, f"pool_{pool_id}.csv")
        service_desc_path = os.path.join(POOL_DIR, "descriptions",
                                         f"service_descriptions_{pool_id}.json")
    return dataset_path, service_desc_path


def run_all():
    total_runs = len(MODEL_NAMES) * len(POOL_IDS)
    run_num = 0
    succeeded = 0

    for model_name in MODEL_NAMES:
        for pool_id in POOL_IDS:
            run_num += 1
            dataset_path, service_desc_path = get_paths(pool_id)

            print(f"\n{'#' * 70}")
            print(f"# RUN {run_num}/{total_runs}: {model_name} on {pool_id}")
            print(f"#   dataset:  {dataset_path}")
            print(f"#   services: {service_desc_path}")
            print(f"{'#' * 70}\n")

            missing = [p for p in (dataset_path, service_desc_path) if not os.path.exists(p)]
            if missing:
                print(f"[missing] {missing}\n")
                continue

            run_start = time.perf_counter()
            router = None
            runner = None

            try:
                router = QueryAnalyser(
                    service_desc_path=service_desc_path,
                    model_name=model_name,
                    verbose=VERBOSE,
                )
                runner = BenchmarkRunner(dataset_path,
                                         router,
                                         results_dir=os.path.join(OUT_DIR, pool_id))
                runner.run_test()
                print("\nBENCHMARK FINISHED")
                succeeded += 1

            except Exception as e:
                print(f"\n[FAILED] {model_name} on {pool_id} — {e}\n")

            finally:
                try:
                    if router is not None and hasattr(router, "unload_model"):
                        router.unload_model()
                except Exception as e:
                    print(f"[cleanup] Model unload warning: {e}")
                runner = None
                router = None
                cleanup_gpu()

            run_time_s = time.perf_counter() - run_start
            print(f"\n[run] {model_name} on {pool_id} finished in {run_time_s:.1f}s "
                  f"({run_time_s/60:.1f} min)")

    print(f"\n{'=' * 70}")
    print(f"BENCHMARK COMPLETE — {succeeded}/{total_runs} runs succeeded")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    run_all()