# ADAPT: Adaptive Decision and Abstention with Pool-Size-Aware Thresholds for Service Routing

Code and results for the paper _ADAPT: Adaptive Decision and Abstention with Pool-Size-Aware Thresholds for Service Routing_.

A router sends each query to the best specialist service, or to an off-topic service when no specialist fits. ADAPT uses retrieval models and a gap gate with a threshold that grows with the number of specialists `K`:

```
gap = max score - median score
send to the best specialist if gap > T(K) = c0 + c1 * ln(K), otherwise to the off-topic service
```

## Results

- `multiple_pool_mmlu_main/`: MMLU results and latency
- `medmcqa/`: MedMCQA results
- `ablation/`: threshold and score comparisons

## Run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Hardware

One virtual machine with 10 vCPU, 61 GiB RAM and two NVIDIA A100 80GB GPUs.
