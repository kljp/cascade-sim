# CASCADE Analytical Simulator

Estimate prefill and decode latency, throughput, energy efficiency, and HBM capacity for three MoE models on a single GPU. Runs on a CPU with Python 3.10 or later and the standard library.

## Quick start

```bash
git clone https://github.com/kljp/cascade-sim.git
cd cascade-sim
python3 cascade_sim.py \
  --model gpt-oss-120b \
  --accelerator rubin \
  --input-seq-len 8192 \
  --final-seq-len 100000 \
  --batch-size 8 \
  --run-name rubin-b8 \
  --output-format text
```

| Required argument | Meaning |
| --- | --- |
| `--input-seq-len` | Prompt tokens per request |
| `--final-seq-len` | Prompt plus generated tokens per request, up to 131,072 |
| `--batch-size` | Number of equal-length requests in the batch |

### Models, accelerators, and precision

| `--model` | Default weight storage | Default compute |
| --- | --- | --- |
| `gpt-oss-120b` (default) | MXFP4 expert matrices, BF16 other weights | BF16 |
| `qwen3-30b-a3b` | BF16 | BF16 |
| `glm-4.5-air` | FP8 attention and FFN matrices, BF16 embedding, router, and LM head | BF16 |

Qwen3 supports the extended YaRN context for long-sequence analysis. The GLM profile uses the FP8 checkpoint's weight formats and includes its first dense FFN and one shared expert per MoE layer. It models standard autoregressive decoding. [GPT-OSS configuration](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json) · [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-30B-A3B) · [GLM FP8 configuration](https://huggingface.co/zai-org/GLM-4.5-Air-FP8/blob/main/config.json)

| `--accelerator` | GPU | BF16 / FP8 / FP4 dense TFLOPS | HBM bandwidth / capacity | Power |
| --- | --- | ---: | --- | ---: |
| `rubin` (default) | Rubin | 4,000 / 17,500 / 35,000 | 22 TB/s / 288 GB | 2,300 W |
| `blackwell` | Blackwell B200 SXM | 2,250 / 4,500 / 9,000 | 8 TB/s / 180 GB | 1,000 W |
| `h100` | H100 SXM | 989.5 / 1,979 / unavailable | 3.35 TB/s / 80 GB | 700 W |

Sources: [CASCADE paper, Table 2](https://arxiv.org/html/2611.40808v1) · [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/) · [HGX B200](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [Dense B200 rates](https://docs.cloud.google.com/compute/docs/gpus) · [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)

- `--stored-precision bf16|fp16|fp8|mxfp4` overrides storage for all weight matrices, including embeddings and the LM head. Biases and normalization parameters retain their native formats. FP8 includes a scale per output channel, and MXFP4 includes a scale per 32 weights.
- `--compute-precision bf16|fp16|fp8|fp4` sets the default tensor compute precision. FP16 uses the BF16 rate. FP4 uses the GPU's NVFP4 rate where available.
- `--kv-cache-stored-precision bf16|fp16|fp8|mxfp4` controls persistent K/V capacity and HBM traffic independently of weight storage. It defaults to BF16. FP8 includes one FP32 scale per head vector, and MXFP4 includes one byte per 32 values.
- `--kv-cache-compute-precision bf16|fp16|fp8|fp4` controls the QK and AV matmuls and defaults to the resolved `--compute-precision`. Precision conversions are estimated as vector work. Staged K/V and other activation buffers remain in BF16. In prefill and sliding-window decode, attention can read newly projected K/V from staging while reading older entries in the cache format.

Use `--help` to list hardware overrides and model options. Useful options include:

- `--hbm-tbps` and `--tensor-tflops` to change the hardware profile.
- `--prefill-power-w` and `--decode-power-w` to use different average power for each phase.
- `--prefill-chunk-size` to adjust prefill chunking, which defaults to 2,048 tokens per request.
- `--overlap-prefill-kv-write` to estimate the ideal overlap between full attention and KV cache writes during prefill. Both operations share the same HBM bandwidth.

## Read the results

The terminal summary includes the workload, hardware parameters, model options, and phase results. JSON is the default terminal format. Use `--output-format text` for a table.

Each run saves its own results under `results/<UTC-timestamp>_<run-name>/`. Omit `--run-name` for a timestamp-only directory. Use `--runs-dir` to change the parent directory or `--out-dir` to choose an exact new directory. Existing runs are kept when a name is reused.

| File | Contents |
| --- | --- |
| `summary.json` | Run ID and UTC start time, effective model and GPU settings, precision by component, OOM status, stage metrics, and estimated HBM use |
| `operation_breakdown.csv` | Phase and layer breakdown by operation, including latency, FLOPs, HBM traffic, and bottlenecks |
| `layer_breakdown.csv` | Totals for each Transformer layer, the embedding, and the output head |

Prefill throughput counts input tokens across the batch. Prefill also produces the first generated token, and decode throughput counts subsequent generated tokens. End-to-end throughput counts all generated tokens. Tokens/J uses the configured phase power. The [example reports](example_output/) reproduce the quick-start workload.

If the estimated peak exceeds HBM capacity, the run completes with `status: "oom"`. The report lists the affected phases and the capacity shortfall. CSVs mark the run as OOM, and SVGs label performance as estimates assuming sufficient HBM.

### Save charts

Install the optional plotting dependency with `python3 -m pip install "matplotlib>=3.6"`, then add `--plots` to the run command.

| SVG | Contents |
| --- | --- |
| `phase_metrics.svg` | Prefill, decode, and end-to-end latency, throughput, and tokens/J |
| `operation_breakdown.svg` | Latency shares of the eight largest operations in each phase and the sum of the rest |
| `layer_breakdown.svg` | Per-layer latency with separate colors for full and sliding-window attention |

## Estimation method

Operation latency is the maximum of compute time and HBM transfer time, plus optional launch overhead. The default settings use dense peak rates and fixed phase power. Capacity includes resident weights, KV cache, an activation workspace estimate, and a configurable HBM reserve.

## Source and tests

- [`cascade_sim.py`](cascade_sim.py) contains the CLI, timing model, and report generation.
- [`model_profiles.py`](model_profiles.py) defines the model architectures, operations, precision, and memory traffic.
- [`run_reporting.py`](run_reporting.py) handles run naming and terminal reports. [`run_plots.py`](run_plots.py) generates the optional SVGs.
- [`test_simulator.py`](test_simulator.py) checks timing, capacity, and report accounting.

Run the tests from the repository root:

```bash
python3 -m unittest -v
```

## Citation

If you use this code, please cite our [arXiv paper](https://arxiv.org/abs/2611.40808) and [IEEE CAL paper](https://doi.org/10.1109/LCA.2026.3741584).

```bibtex
@misc{yoon2026cascade_arxiv,
  title         = {Cost-Aware {cHBM}-Array Accelerator for {LLM} Decoding},
  author        = {Yoon, Daegun and Han, Yunki and Wu, Jinlin and Ahn, Soohong
                   and Kim, Jiwan and Kang, Nameun and Rhee, Myunghyun
                   and Yi, Donghyeon and Kang, Mingoo and Kim, Joohyung
                   and Park, Ieryung and Zhou, Minxuan and Joo, Youngpyo
                   and Kim, Hoshik and Sim, Joonseop},
  year          = {2026},
  eprint        = {2611.40808},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2611.40808}
}

@article{yoon2026cascade_cal,
  title   = {{CASCADE}: A Memory-Centric Chiplet-Array Accelerator for Energy-Efficient {LLM} Decoding},
  author  = {Yoon, Daegun and Ahn, Soohong and Rhee, Myunghyun and Kim, Jiwan
             and Han, Yunki and Kang, Mingoo and Kim, Joohyung and Park, Ieryung
             and Sim, Joonseop and Joo, Youngpyo and Kim, Hoshik},
  journal = {IEEE Computer Architecture Letters},
  year    = {2026},
  volume  = {25},
  number  = {2},
  pages   = {448--451},
  doi     = {10.1109/LCA.2026.3741584}
}
```
