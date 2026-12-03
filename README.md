# CASCADE Analytical Simulator

A CPU-only simulator for prefill and decode latency, throughput, energy efficiency, and HBM capacity.

## Install

Use Python 3.10 or later. The requirements include Matplotlib.

```bash
git clone https://github.com/kljp/cascade-sim.git
cd cascade-sim
python3 -m pip install -r requirements.txt
```

## Quick start

Run GPT-OSS-120B on one CASCADE package at batch 32, with 1,024 prompt tokens and a final sequence length of 25,000.

```bash
python3 cascade_sim.py --model gpt-oss-120b --batch-size 32 \
  --input-seq-len 1024 --final-seq-len 25000 --expert-routing expected \
  --run-name cascade-b32 --plots --output-format text
```

Decode runs by default. Add `--prefill on` to include a dedicated Rubin GPU for prefill, the KV handoff, and end-to-end metrics. Use `--context-length N` to measure one decode step with `N` cached tokens before KV append. That mode uses the supplied context in place of the prompt and final lengths and disables prefill.

### Models and precision

| `--model` | Original weight storage |
| --- | --- |
| `gpt-oss-120b` (default) | MXFP4 experts, BF16 elsewhere |
| `qwen3-30b-a3b` | BF16 |
| `glm-4.5-air` | FP8 attention and FFN weights, BF16 elsewhere |

Weights, compute, and KV cache default to BF16. The explicit presets `--precision bf16` and `--precision original` take precedence over individual precision flags. For custom settings, omit the preset and use `--stored-precision`, `--compute-precision`, `--kv-cache-stored-precision`, or `--kv-cache-compute-precision`. Original profiles use BF16 compute and KV cache.

### Accelerators and device counts

| `--accelerator` | `--devices` | Decode mapping |
| --- | --- | --- |
| `cascade` (default) | Number of packages | Selects the fastest feasible of TP, PP, TP+CP, and TP+PP. Multiple packages use PCIe PP and share one internal mode. |
| `rubin` | Number of GPUs | NVLink TP across multiple GPUs |
| `amma+rubin` | `AMMA,RUBIN`, for example `2,1` | AMMA handles attention with TP+CP. Rubin handles FFN. The two masters exchange activations through host-staged PCIe. |
| `blackwell`, `h100` | One GPU | Single-device decode |

CASCADE package size defaults to 16 chiplets. Change it with `--chiplets N`, using a positive multiple of four. CASCADE attention and GEMM tuning flags are listed under `python3 cascade_sim.py --help`. AMMA packages use PCIe P2P within their group, and Rubin GPUs use NVLink within theirs.

## Run comparisons and sweeps

```bash
python3 compare.py --config comparison.example.json
python3 cascade_dse.py
python3 decode_study.py single
python3 decode_study.py multi
```

| Command | Study |
| --- | --- |
| `compare.py` | Compare named configurations on one workload. Set the model and workload in `common` and the accelerator and overrides in each case. Specify hybrid counts as a string such as `"2,1"`. |
| `cascade_dse.py` | Sweep CASCADE's four parallelism modes across models, batch sizes, sequence lengths, and both expert routing policies. |
| `decode_study.py single` | Compare CASCADE and Rubin across batch sizes 1–32 and contexts 12.5K–100K. |
| `decode_study.py multi` | Compare CASCADE, AMMA+Rubin, and Rubin at 1, 2, 4, and 8 decode devices. Strong scaling uses 100K context. Weak scaling uses 100K context tokens per device. |

The decode studies default to BF16 and maximum-distinct expert routing. Each point runs two consecutive steps at a fixed attention context. **TPS uses the interval between their completions.** First-step latency is reported separately and includes pipeline fill. Weak-scaling points beyond a model's context limit are tagged `context_extrapolated`. Use the scripts' `--help` for workload and output options.

## Results

Each invocation writes to a timestamped directory under `results/`. Use `--out-dir` for an exact path. Single runs print JSON by default. Add `--output-format text` for a terminal table and `--plots` for SVG charts.

- Single runs save `summary.json`, `operation_breakdown.csv`, and `layer_breakdown.csv`. CASCADE also writes its candidate and stage reports.
- Configuration comparisons save `comparison.csv`, `comparison.json`, and `comparison.svg`.
- The parallelism sweep saves `dse_results.csv`, `dse_summary.json`, and `parallelism_dse.svg`.
- Decode studies save `results.csv`, `summary.json`, `latency_breakdown.csv`, and throughput, energy efficiency, and latency breakdown charts. `runs/<case-id>/` holds the raw per-layer and per-operation data.

OOM runs retain estimated metrics and carry an OOM status. Study charts mark OOM points. Breakdown times represent service time and can overlap across pipeline stages.

## Source and tests

Root scripts are the command-line entry points. [`cascade_simulator/`](cascade_simulator/) contains the shared simulator, model profiles, and reports. [`cascade_simulator/backends/`](cascade_simulator/backends/) contains accelerator models and link topology.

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
