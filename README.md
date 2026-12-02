# CASCADE Analytical Simulator

Estimate prefill and decode latency, throughput, and energy efficiency for GPT-OSS-120B on one NVIDIA Rubin GPU. Runs on a CPU with Python 3.10 or later and the standard library.

## Quick start

```bash
git clone https://github.com/kljp/cascade-sim.git
cd cascade-sim
python3 cascade_sim.py \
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
| `summary.json` | Run ID and UTC start time, simulation inputs, phase latency, tokens/s, energy, tokens/J, TTFT, TPOT, and estimated HBM use |
| `operation_breakdown.csv` | Phase and layer breakdown by operation, including latency, FLOPs, HBM traffic, and bottlenecks |
| `layer_breakdown.csv` | Totals for each of the 36 Transformer layers, the embedding, and the output head |

Prefill throughput counts input tokens across the batch. Prefill also produces the first generated token, and decode throughput counts subsequent generated tokens. End-to-end throughput counts all generated tokens. Tokens/J uses the configured phase power. The [example reports](example_output/) reproduce the quick-start workload.

### Save charts

Install the optional plotting dependency with `python3 -m pip install "matplotlib>=3.6"`, then add `--plots` to the run command.

| SVG | Contents |
| --- | --- |
| `phase_metrics.svg` | Prefill, decode, and end-to-end latency, throughput, and tokens/J |
| `operation_breakdown.svg` | Latency shares of the eight largest operations in each phase and the sum of the rest |
| `layer_breakdown.svg` | Per-layer latency with separate colors for full and sliding-window attention |

## Model defaults

The Rubin profile uses 4,000 dense BF16 TFLOPS, 22 TB/s HBM bandwidth, 288 GB of HBM, and 2,300 W per phase. The model estimates operation latency from compute throughput, HBM traffic, and optional launch overhead. It uses BF16 compute and KV cache, MXFP4 MoE weight storage, and alternating full and sliding-window attention. The default results are analytical estimates at peak throughput. [CASCADE Rubin baseline](https://arxiv.org/html/2611.40808v1) · [GPT-OSS-120B configuration](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)

## Source and tests

- [`cascade_sim.py`](cascade_sim.py) contains the CLI, timing model, and report generation.
- [`gpt_oss.py`](gpt_oss.py) defines the GPT-OSS-120B operations and memory traffic.
- [`run_reporting.py`](run_reporting.py) handles run naming and terminal reports. [`run_plots.py`](run_plots.py) generates the optional SVGs.
- [`test_simulator.py`](test_simulator.py) checks timing, capacity, and report accounting.

Run the tests from the repository root:

```bash
python3 -m unittest -v
```

## Citation

If you use this simulator in your research, please cite the CASCADE paper. [Cost-Aware cHBM-Array Accelerator for LLM Decoding](https://arxiv.org/abs/2611.40808)

```bibtex
@misc{yoon2026cascade,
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
```
