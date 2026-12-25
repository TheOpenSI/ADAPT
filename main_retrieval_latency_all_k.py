import os
import sys
import gc
import time
import torch


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)


from data_collector.BenchmarkRunner import BenchmarkRunner
from services.SemanticRouter import SemanticRouter
from services.CrossEncoderRouter import CrossEncoderRouter
from services.ColBERTRouter import ColBERTRouter


DATA_DIR = os.path.join(BASE_DIR, "data", "dataset")
POOL_DIR = os.path.join(BASE_DIR, "multiple_pool_mmlu_main", "pool_design",
                        "pool_design_llms", "data_pool")
OUT_DIR = os.path.join(BASE_DIR, "multiple_pool_mmlu_main", "latency_rerun", "retrieval")

VERBOSE = False
APPLY_GATE = True
GATE = "gap"

POOL_IDS = [f"K{k}_set1" for k in (3, 5, 8, 10, 12)] + ["K14"]


MODEL_CONFIGS = [
    dict(cls=SemanticRouter,     model_name="BAAI/bge-large-en-v1.5",
         gap_c0=0.0414378404724972,  gap_c1=0.0258604648943965),
    dict(cls=ColBERTRouter,      model_name="lightonai/Reason-ModernColBERT",
         gap_c0=0.009402908231611,   gap_c1=0.0143608883834988),
    dict(cls=CrossEncoderRouter, model_name="mixedbread-ai/mxbai-rerank-large-v2",
         gap_c0=-0.0659658628073286, gap_c1=0.1814973089698127),
]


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
    total_runs = len(MODEL_CONFIGS) * len(POOL_IDS)
    run_num = 0
    succeeded = 0

    for cfg in MODEL_CONFIGS:
        for pool_id in POOL_IDS:
            run_num += 1
            router_name = cfg["cls"].__name__
            dataset_path, service_desc_path = get_paths(pool_id)
            results_dir = os.path.join(OUT_DIR, pool_id)

            print(f"\n{'#' * 70}")
            print(f"# RUN {run_num}/{total_runs}: {router_name} ({cfg['model_name']}) on {pool_id}")
            print(f"#   dataset: {dataset_path}")
            print(f"#   desc:    {service_desc_path}")
            print(f"{'#' * 70}\n")

            for p in (dataset_path, service_desc_path):
                if not os.path.exists(p):
                    print(f"[missing] {p}")

            run_start = time.perf_counter()
            router = None
            runner = None

            try:
                router = cfg["cls"](
                    service_desc_path=service_desc_path,
                    model_name=cfg["model_name"],
                    verbose=VERBOSE,
                    apply_threshold=APPLY_GATE,
                    gate=GATE,
                    gap_c0=cfg.get("gap_c0"),
                    gap_c1=cfg.get("gap_c1"),
                    margin_c0=cfg.get("margin_c0"),
                    margin_c1=cfg.get("margin_c1"),
                    max_c0=cfg.get("max_c0"),
                    max_c1=cfg.get("max_c1"),
                    fixed_threshold=cfg.get("fixed_threshold"),
                )

                runner = BenchmarkRunner(dataset_path, router, results_dir=results_dir)
                runner.run_test()
                print("\nBENCHMARK FINISHED")
                succeeded += 1

            except Exception as e:
                print(f"\n[FAILED] {router_name} on {pool_id}: {e}")
                print("Skipping to next run.\n")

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
            print(f"\n{router_name} on {pool_id} finished in {run_time_s:.1f}s")

    print(f"\n{'=' * 70}")
    print(f"BENCHMARK COMPLETE: {succeeded}/{total_runs} runs succeeded")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    run_all()