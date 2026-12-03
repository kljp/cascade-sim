# CASCADE Analytical Simulator

Estimate prefill and decode latency, throughput, energy efficiency, and HBM capacity for three MoE models. The simulator runs on a CPU and supports GPU, CASCADE, and AMMA+Rubin decode configurations.

## Installation

Use Python 3.10 or later. Install all dependencies, including Matplotlib, from [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/kljp/cascade-sim.git
cd cascade-sim
python3 -m pip install -r requirements.txt
```

## Quick start

Run the default accelerator, CASCADE, with GPT-OSS-120B, batch 32, 1,024 prompt tokens, and a final length of 25,000 tokens. The example uses BF16 and the default probabilistic expert routing model and reports decode only.

```bash
python3 cascade_sim.py \
  --model gpt-oss-120b \
  --input-seq-len 1024 \
  --final-seq-len 25000 \
  --batch-size 32 \
  --run-name cascade-b32 \
  --plots \
  --output-format text
```

| Generation run argument | Meaning |
| --- | --- |
| `--input-seq-len` | Prompt tokens per request |
| `--final-seq-len` | Prompt plus generated tokens per request, up to 131,072 |
| `--batch-size` | Number of equal-length requests in the batch |

`--prefill off` is the default. Decode starts with the prompt KV cache and the first generated token available. Add `--prefill on` to include prefill on a dedicated Rubin GPU, the PCIe KV handoff, and end-to-end metrics. The selected accelerator always performs decode.

### Measure fixed-context decode throughput

```bash
python3 cascade_sim.py --model gpt-oss-120b --batch-size 32 --context-length 25000 --output-format text
```

`--context-length N` sets the number of cached tokens per request. Full attention attends to up to `N + 1` tokens after KV append. The simulator runs two consecutive steps at this same length with prefill off, regardless of input or final length flags. The primary decode latency, TPS, and energy metrics describe the interval between the first and second batch completions. Each batch completes when its last microbatch finishes. The CLI also shows first-batch latency, and `decode.replay` in `summary.json` contains the totals for both steps. The breakdown CSVs account for both steps.

## Model and precision options

Omitting precision flags uses BF16 for stored weights, tensor compute, and KV cache storage and compute. An explicit `--precision bf16` forces BF16 for all four settings. An explicit `--precision original` forces the model profile below. Either explicit preset overrides individual weight and KV precision flags regardless of argument order. To apply individual overrides, omit `--precision`.

| `--model` | Original weight storage | Original compute |
| --- | --- | --- |
| `gpt-oss-120b` (default) | MXFP4 expert matrices, BF16 other weights | BF16 |
| `qwen3-30b-a3b` | BF16 | BF16 |
| `glm-4.5-air` | FP8 attention and FFN matrices, BF16 embedding, router, and LM head | BF16 |

Original profiles use BF16 for KV cache storage and compute. Qwen3 supports the extended YaRN context for long-sequence analysis. The GLM profile uses the FP8 checkpoint's weight formats and includes its first dense FFN and one shared expert per MoE layer. It models standard autoregressive decoding. [GPT-OSS configuration](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json) · [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-30B-A3B) · [GLM FP8 configuration](https://huggingface.co/zai-org/GLM-4.5-Air-FP8/blob/main/config.json)

- `--stored-precision bf16|fp16|fp8|mxfp4` overrides storage for all weight matrices, including embeddings and the LM head. Biases and normalization parameters retain their native formats. FP8 includes a scale per output channel, and MXFP4 includes a scale per 32 weights.
- `--compute-precision bf16|fp16|fp8|fp4` sets the tensor compute precision for projections and FFNs. FP16 uses the BF16 rate. FP4 uses the selected accelerator's FP4 rate where available.
- `--kv-cache-stored-precision bf16|fp16|fp8|mxfp4` controls persistent K/V capacity and HBM traffic independently of weight storage. It defaults to BF16. FP8 includes one FP32 scale per head vector, and MXFP4 includes one byte per 32 values.
- `--kv-cache-compute-precision bf16|fp16|fp8|fp4` controls the QK and AV matmuls and defaults to the resolved `--compute-precision`. Precision conversions are estimated as vector work. Staged K/V and other activation buffers remain in BF16. In prefill and sliding-window decode, attention can read newly projected K/V from staging while reading older entries in the cache format.

Projection and KV attention rates are selected independently. Precision conversions use the SIMD engine when required. Activation transfers between packages use BF16. Intra-package context parallel reductions exchange FP32 attention states.

### Expert routing

Single runs and comparisons without a routing override default to `--expert-routing expected`. The parallelism sweep defaults to both routing policies. The expected model assumes each token independently chooses `K` distinct experts uniformly from `E` routed experts. For `N` tokens processed together, the expected number of distinct experts is `E * (1 - (1 - K/E)^N)`. In pipeline modes, the simulator uses the token count of each microbatch. The expected count determines expert weight reads and dequantization work. The number of expert assignments remains `K * N`. Use `--expert-routing max-distinct` to assume the maximum possible number of distinct experts, `min(E, K * N)`.

## Accelerator specifications

These are the simulator defaults per GPU or per package. The energy model uses TDP as the default decode power.

| `--accelerator` | Hardware unit | BF16 / FP8 / FP4 dense TFLOPS | FP32 SIMD TFLOPS | HBM bandwidth | HBM capacity | TDP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cascade` (default) | CASCADE, 16 cHBM chiplets | 352 / 704 / 1,408 | 4.096 | 44 TB/s | 384 GB | 1,052 W |
| `rubin` | Rubin GPU | 4,000 / 17,500 / 35,000 | 130 | 22 TB/s | 288 GB | 2,300 W |
| `blackwell` | Blackwell B200 SXM | 2,250 / 4,500 / 9,000 | 75 | 8 TB/s | 180 GB | 1,000 W |
| `h100` | H100 SXM 80 GB | 989.5 / 1,979 / unavailable | 67 | 3.35 TB/s | 80 GB | 700 W |
| `amma+rubin` | AMMA component, 16 chiplets | 768 / 1,536 / 3,072 | 4.096 | 44 TB/s | 576 GB | 1,440 W |

The AMMA+Rubin configuration uses the values in the AMMA row for each AMMA package and the Rubin row for each Rubin GPU. CASCADE uses 22/44/88 TFLOPS per chiplet for BF16/FP8/FP4. AMMA uses 48/96/192 TFLOPS per chiplet. Their FP8 and FP4 rates are simulator assumptions scaled from the corresponding BF16 rates. [CASCADE hardware and evaluation](https://arxiv.org/html/2611.40808v1) · [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/) · [HGX B200](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [Dense B200 rates](https://docs.cloud.google.com/compute/docs/gpus) · [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)

### Hardware and prefill overrides

- `--hbm-tbps` and `--tensor-tflops` to change the hardware profile. With AMMA+Rubin, the generic decode hardware overrides apply per Rubin GPU.
- `--prefill-power-w` to override the dedicated Rubin GPU's 2,300 W prefill power. Use `--decode-power-w` to override power per decode GPU or CASCADE package.
- `--prefill-chunk-size` to adjust prefill chunking, which defaults to 2,048 tokens per request.
- `--overlap-prefill-kv-write` to estimate the ideal overlap between full attention and KV cache writes during prefill. Both operations share the same HBM bandwidth.

See `python3 cascade_sim.py --help` for the remaining simulator options.

## Compare configurations

`cascade_sim.py` accepts one accelerator profile per run. Use `compare.py` to run several configurations of the same workload. The [example config](comparison.example.json) compares 16-chiplet CASCADE, 36-chiplet CASCADE, and Rubin.

```bash
python3 compare.py --config comparison.example.json --out-dir results/package-comparison
```

Set the model and workload in `common`. Each named entry in `cases` selects one accelerator and can override shared settings such as precision and hardware rates. Put `context-length` in `common` to compare the fixed-context completion interval, TPS, and energy efficiency for each case. The comparison table and CSV also include first-batch latency.

| Case accelerator | JSON device setting |
| --- | --- |
| `cascade` | `"devices": 4` for four CASCADE packages |
| `rubin` | `"devices": 4` for four Rubin GPUs |
| `amma+rubin` only | `"devices": "2,2"` for two AMMA packages and two Rubin GPUs, in that order. Different group sizes are valid, such as `"2,1"`. |
| `blackwell` | `"devices": 1` for one B200 GPU |
| `h100` | `"devices": 1` for one H100 GPU |

Set `devices` per case when mixing accelerators. The comma-separated string is specific to AMMA+Rubin. Blackwell and H100 also default to one GPU when `devices` is omitted.

Use CLI option names without the leading `--`. Use JSON arrays for multi-value flags such as `host-chiplets`, `"on"` or `"off"` for `prefill`, and `true` for switches such as `plots`. Set an inherited option to `null` to clear it. For example, clear a shared `precision` preset before adding independent weight or KV precision flags. Shared CASCADE chiplet and D2D options apply to CASCADE cases. Shared `amma-d2d-gbps` and `amma-d2d-hop-ns` apply to AMMA+Rubin cases. Each case writes to a subdirectory named after the case.

The runner reads each case's `summary.json` and writes `comparison.csv`, `comparison.json`, and `comparison.svg` in the comparison directory. The SVG compares decode latency, throughput, and energy efficiency, plus prefill and end-to-end metrics for cases with prefill enabled. OOM and unsupported configurations appear as statuses. Failed configurations are reported individually, and remaining cases still run.

To redraw the comparison using the saved results, run `python3 compare.py --replot results/package-comparison`.

## CASCADE parallelism sweep

Run a design space exploration across the three models and six batch sizes (1, 2, 4, 8, 16, 32). By default, the sweep runs two consecutive decode steps at each cached context length (12,500, 25,000, 50,000, 100,000). Both steps use the same context. Each batch completes when its final microbatch completes.

```bash
python3 cascade_dse.py --chiplets 16
python3 cascade_dse.py --chiplets 16 --context-length
python3 cascade_dse.py --chiplets 16 --final-seq-len
```

Both modes use the same four preset lengths. `--context-length` ranks candidates by the interval between the first and second batch completions. It computes TPS as batch size divided by that interval and reports first-batch latency separately. The candidate CSV includes `first_step_ms` for first-batch latency and `last_step_ms` and `last_step_tps` for the completion interval and its throughput. Candidate `decode_latency_ms` and `decode_tps` describe the complete two-step run.

`--final-seq-len` uses each length as the final sequence length and measures the entire decode interval from a 1,024-token prompt. The final length includes prompt and generated tokens. The flags are mutually exclusive. The SVG shows completion-interval TPS in context mode and mean decode TPS in final-sequence mode.

The sweep defaults to BF16 and both the `expected` and `max-distinct` routing policies. It reports the policies side by side in the terminal and shows them in the SVG. The full grid contains 144 workload-policy results and 576 candidate rows. Outputs are `dse_summary.json`, `dse_results.csv`, and `parallelism_dse.svg`. The SVG shows OOM candidates as gaps. Pass `--model` to limit the sweep to one model, `--expert-routing` to use one policy, or `--precision original` to use the models' original storage formats. Attention and GEMM tile flags apply to both timing modes.

## Decode performance studies

```bash
python3 decode_study.py single
python3 decode_study.py multi
```

Both studies default to all three models, BF16, maximum-distinct expert routing, and decode-only timing. Use `--model` to limit a study to one model, `--precision original` for checkpoint precision, or `--expert-routing expected` for probabilistic routing. Use `--run-name`, `--runs-dir`, or `--out-dir` to locate results. Use `--output-format json` for a machine-readable terminal summary.

| Study | Accelerators | Sweep |
| --- | --- | --- |
| `single` | CASCADE and Rubin | Batch sizes 1, 2, 4, 8, 16, 32 at 100K/100K/25K context, and context lengths 12.5K, 25K, 50K, 100K at batch sizes 32/32/8 for GPT-OSS, Qwen3, and GLM, respectively |
| `multi` | CASCADE, AMMA+Rubin, and Rubin | Strong scaling at 100K context and weak scaling at 100K tokens per device, with 1, 2, 4, and 8 total decode devices and batch sizes 32/32/8 |

The multi-device study divides hybrid devices equally between AMMA and Rubin. The one-device point is N/A for that configuration. Weak-scaling points beyond a model's native context are tagged `context_extrapolated` and represent hardware timing and capacity estimates.

Each point runs two consecutive decode steps at a fixed attention context, including the current token. Throughput is the batch size divided by the interval between the first and second completions. The first-step latency is reported separately and includes pipeline fill. CASCADE applies its usual HBM feasibility checks and selects the mode with the lowest completion interval for this study. Tokens/J uses the total decode-device power.

| File | Contents |
| --- | --- |
| `results.csv`, `summary.json` | Workload, mapping, capacity status, step latency, throughput, and Tokens/J |
| `latency_breakdown.csv` | Per-layer service time in milliseconds per step and percentage by operation category |
| `runs/<case-id>/` | Full operation and layer breakdowns, case settings, and CASCADE candidate and stage data |
| `throughput.svg`, `energy_efficiency.svg`, `latency_breakdown.svg` | Sweep charts with OOM and unavailable points marked |

The stacked bars use each case's total Transformer layer service time as their denominator. QKV includes Q/K normalization, RoPE, and KV append. Experts includes the dense and shared FFNs. Communication includes collectives, inter-device activation transfers, and CASCADE pipeline boundary and feedback service. Embedding and the LM head are included in the raw case data. Pipeline overlap can make the sum of layer service times differ from elapsed step latency. OOM rows retain modeled estimates in the CSVs and appear as gaps in the performance charts.

## Read the results

The terminal summary includes the workload, hardware parameters, model options, and phase results. JSON is the default terminal format. Use `--output-format text` for a table.

Each run saves its own results under `results/<UTC-timestamp>_<run-name>/`. Omitting `--run-name` automatically creates `results/<UTC-timestamp>/` and leaves the run name unset in the summary. The directory name serves as the run ID. A numeric suffix keeps directory names unique on collisions. Use `--runs-dir` to change the parent directory or `--out-dir` to choose an exact new directory.

| File | Contents |
| --- | --- |
| `summary.json` | Run ID and UTC start time, effective model and GPU settings, precision by component, OOM status, stage metrics, and estimated HBM use |
| `operation_breakdown.csv` | Phase and layer breakdown by operation, including latency, FLOPs, HBM traffic, and bottlenecks |
| `layer_breakdown.csv` | Totals for each Transformer layer, the embedding, and the output head |
| `parallelism_candidates.csv` | Full-decode results for the four CASCADE modes and the selected mode |
| `cascade_stages.csv` | CASCADE stage busy and idle time, collective and boundary service time, peak local HBM, and weight dequantization SIMD time |

In generation runs, decode throughput counts generated tokens after the first token. With prefill enabled, its throughput counts input tokens across the batch and end-to-end throughput counts all generated tokens. Tokens/J uses the configured phase power. The [example reports](example_output/) show a decode-only Rubin run and a summary with prefill overlap enabled.

If the estimated peak exceeds HBM capacity, the run completes with `status: "oom"`. The report lists the affected phases and the capacity shortfall. CSVs mark the run as OOM, and SVGs label performance as estimates assuming sufficient HBM.

### Save charts

Use `--plots` to save the following charts for an individual run.

| SVG | Contents |
| --- | --- |
| `phase_metrics.svg` | Latency, throughput, and tokens/J for each enabled phase |
| `operation_breakdown.svg` | Service-time shares of the eight largest operations in each phase and the sum of the rest |
| `layer_breakdown.svg` | Per-layer service time with separate colors for full and sliding-window attention |
| `parallelism_dse.svg` | CASCADE's four mode results for this workload |
| `amma_rubin_breakdown.svg` | AMMA and Rubin operation time and the four communication paths |

## Multi-device systems

Set `--devices N` to model several Rubin GPUs or CASCADE decode packages as one system. Omit the option for one device. For AMMA+Rubin, supply both counts with `--devices AMMA,RUBIN`. The batch size is global for all configurations.

| Decoder | Parallelism | Default inter-device bandwidth per direction |
| --- | --- | ---: |
| `rubin` | TP across all decode GPUs | NVLink, 1,800 GB/s per GPU |
| `cascade` | PP across packages, with one common intra-package mode | PCIe, 128 GB/s per boundary |
| `amma+rubin` | Attention–FFN disaggregation with independent TP degrees | PCIe P2P within AMMA, NVLink within Rubin, and host-staged PCIe between masters |

The defaults use the directional rates in [CASCADE Table 2](https://arxiv.org/html/2611.40808v1). Standalone Rubin uses a logical ring for NVLink collectives. The model checks peak memory per GPU, shards the FFNs and attention heads, and replicates KV heads when the TP degree exceeds the number of KV heads. The operation breakdown reports NVLink bytes per rank and time for embedding and layer All-Reduce operations and the final token-candidate All-Gather.

CASCADE distributes consecutive layers across the packages. Each candidate applies one mode (TP, PP, TP+CP, or TP+PP) to every package. Its total PP degree is the package count multiplied by the PP degree within each package. The simulator selects the mode with the shortest full decode duration, including PCIe transfers and pipeline fill and drain, among modes that fit in HBM on every chiplet. A mode is unsupported if any package has fewer layers than the mode requires pipeline stages.

Activations cross PCIe when the next stage is on a different package. Token IDs travel back along the chain for the next decode step. Transfers include local D2D routes between the stages and PCIe ports. TP and CP collectives stay inside each package. The stage and system summaries report inter-package PCIe service time during decode.

With `--prefill on`, the dedicated Rubin GPU is in addition to the `--devices` decoders. The prompt KV handoff assumes a shared 128 GB/s PCIe source link. For GPU decoders, it carries each rank's KV shard, including replicas. CASCADE distributes KV from its ingress chiplets over D2D. The handoff is reported separately from decode. Decode energy uses the sum of the participating decode device powers.

| Link | Default bandwidth per direction | Default fixed latency | Overrides |
| --- | ---: | ---: | --- |
| CASCADE D2D | 128 GB/s | 15 ns per hop | `--d2d-hop-ns`, `--d2d-gbps` |
| AMMA D2D | 1,500 GB/s | 15 ns per hop | `--amma-d2d-hop-ns`, `--amma-d2d-gbps` |
| NVLink | 1,800 GB/s | 900 ns per collective round | `--nvlink-hop-ns`, `--nvlink-gbps` |
| PCIe | 128 GB/s | 1,500 ns per hop | `--pcie-hop-ns`, `--pcie-gbps` |

The simulator adds fixed latency to bandwidth time. For a D2D collective round, the fixed cost uses the longest routed path.

```bash
python3 cascade_sim.py --accelerator rubin --devices 4 \
  --input-seq-len 1024 --final-seq-len 12500 --batch-size 32 --output-format text

python3 cascade_sim.py --accelerator cascade --devices 4 \
  --input-seq-len 1024 --final-seq-len 12500 --batch-size 32 --output-format text
```

### AMMA+Rubin decode

Use `--accelerator amma+rubin --devices AMMA,RUBIN` with two positive device counts. For example, `--devices 2,1` uses two AMMA attention packages and one Rubin FFN GPU. In a comparison config, use the case option `"devices": "2,1"`.

```bash
python3 cascade_sim.py --accelerator amma+rubin --devices 2,1 \
  --model gpt-oss-120b --batch-size 32 --context-length 25000 --plots --output-format text
```

AMMA runs attention normalization, QKV projection, RoPE, KV append, attention, and output projection. Rubin runs embedding, attention residual, FFN normalization, routing, dense or expert FFNs, and the LM head. AMMA packages divide the KV heads evenly by TP. Within each package, TP assigns one KV head per chiplet group and CP shards its sequence across the group's chiplets. With two AMMAs, GPT-OSS and GLM use TP4 × CP4 per package and Qwen3 uses TP2 × CP8. Rubin shards the FFN and vocabulary evenly across its GPUs. Incompatible partitions are reported as unsupported.

Each AMMA package has 16 chiplets in a 4 × 4 nearest-neighbor mesh with 24 D2D links. The AMMA D2D overrides apply to this mesh during decode and prompt KV distribution. CASCADE's parallelism sweep, package-size overrides, and attention and GEMM tile flags apply only to CASCADE.

The AMMA attention model uses 12 cores per chiplet. The 32 KiB SRAM assumption is represented by model-specific KV block presets of 32 tokens for GPT-OSS, 16 for Qwen3, and 8 for GLM. The Tensor array prices score-wise softmax at 24 TOPS per chiplet. FP32 SIMD updates the running state once per subsequent block. Smaller blocks increase the update count for the same KV read volume, so SIMD can limit attention throughput. The model overlaps eligible HBM, Tensor, and SIMD work and reports the dominant resource and each operation's service time. [AMMA architecture](https://arxiv.org/abs/2604.26103) · [CASCADE evaluation, Sections 6.2 and 7.3](https://arxiv.org/html/2611.40808v1)

Every decode layer sends the hidden activation from the master Rubin through host memory to the master AMMA. The AMMA master broadcasts it over PCIe P2P. After attention, each AMMA sends its output projection partial sum back to the AMMA master, which reduces the results and returns the activation through host memory. The Rubin master broadcasts it over NVLink before FFN. The FFN All-Reduce makes the next activation available on the Rubin master.

The model assumes a P2P-capable PCIe switch for the AMMA group and sums peer messages sharing the master port. Each host-staged direction uses two serial PCIe DMA legs. `--pcie-gbps` and `--pcie-hop-ns` set the bandwidth per direction and fixed latency per DMA leg. `--nvlink-gbps` and `--nvlink-hop-ns` apply when the Rubin group has multiple GPUs. With prefill enabled, the dedicated Rubin hands the prompt KV to the AMMA group via the master AMMA.

Decode latency covers one batch at a time and sums the exposed operation and transfer times over every decode step. The summary records AMMA chiplet and Rubin GPU capacity separately. Tokens/J uses the sum of all participating decode devices' TDPs. The operation CSV reports the executor and link-specific byte, latency, and DMA-leg counts. D2D bytes count chiplet link traffic on the critical collective, and NVLink bytes use the per-rank ring accounting.

## CASCADE execution model

A CASCADE run evaluates TP, PP, TP+CP, and TP+PP. It selects the feasible mode with the shortest full decode duration, with TP+PP preferred on an exact tie. It schedules every decode step and measures through completion of the last micro-batch. In the default 16-chiplet package, TP+CP attention uses TP8/CP2 for GPT-OSS and GLM and TP4/CP4 for Qwen3. Results include peak capacity per chiplet and both full-run and last-step decode throughput.

The default 16-chiplet package uses 20 physical links across four local 2x2 rings and their four group bridges. Each direction has 128 GB/s. The default PCIe ingress chiplets are `(2,1)` and `(3,1)`. In CASCADE runs, decode throughput and capacity overrides apply per chiplet. Link bandwidth and latency are configurable.

### CASCADE decode attention

The attention model streams 128-token KV tiles into two PEs per chiplet. Each PE has 2 MiB of scratchpad and the PEs share the chiplet's HBM bandwidth. A PE reuses each loaded KV head across all of its local query heads for the same request. A single KV group uses sequence sharding across the two PEs, followed by a local merge of the FP32 partial states. TP+CP exchanges FP32 partial states across chiplets before final normalization.

The Tensor array runs QK, score-wise softmax, and AV. SIMD updates the running FP32 sum and output once per block and normalizes the result once at the end. The model charges 11 array operations per score at a default 11 TOPS per chiplet, equivalent to two BF16 matmul FLOPs per score-wise array operation at the 22 TFLOPS peak. The tile schedule tracks the dependencies and alternating buffers for HBM reads, Tensor work, and SIMD updates. It includes pipeline fill and drain. [FuseMax](https://arxiv.org/abs/2406.10491)

| Option | Default | Meaning |
| --- | ---: | --- |
| `--attention-tile-size` | 128 | KV tokens per PE tile |
| `--attention-softmax-tops` | 11 | Score-wise Tensor array operations/s per chiplet in trillions |
| `--attention-reduction-gops` | 128 | SIMD reduction operations/s per chiplet in billions |
| `--attention-special-gops` | 32 | SIMD exponentials or reciprocals/s per chiplet in billions |
| `--attention-conversion-gops` | 128 | SIMD conversions/s per chiplet in billions |
| `--attention-overlap` | `on` | Enable eligible overlap between tiles |

The FP32 SIMD arithmetic peak is 256 GFLOPS per chiplet. The other SIMD rates and FP32 Tensor accumulation are modeling assumptions. These options apply to single runs and `cascade_dse.py`. Use `--attention-softmax-tops` to sweep score-wise array throughput independently of the QK and AV matmul rate.

The operation and layer CSVs report service times for KV reads, QK, softmax, AV, SIMD updates, local merges, and normalization. The `tensor_ms` column includes score-wise softmax. The `tensor_flops` column counts matmul FLOPs. GQA `latency_ms` includes the tile schedule and can be shorter than the sum of resource service times. The candidate CSVs compare each mode's last-step full-attention latency and largest resource service demand on its largest microbatch. This local attention estimate covers a single layer. Whole-decode latency also includes other operations, collectives, and pipeline bubbles.

### CASCADE GEMM tiles

CASCADE decode uses `--gemm-tile-m 16 --gemm-tile-n 64 --gemm-tile-k 64` by default. M controls weight reloads across token tiles. N controls activation reloads across column tiles on each PE. K controls the size of the loaded reduction tile and contributes to the analytical fill and drain costs. Partial tiles use their actual dimensions. The model checks that double-buffered BF16 operands and an FP32 accumulator fit the PE scratchpad. Each output tile is accumulated over K in the scratchpad and stored once.

For grouped MoE GEMMs, the model applies the M tile to each expert's token count. Expected routing uses the per-expert binomial distribution. Maximum-distinct routing distributes the assignments evenly among the maximum number of active experts. Reloads add to the operation's HBM traffic and any applicable weight conversion. Resident weight capacity is calculated from the stored shard.

### PP stage boundaries

In single- and multi-package CASCADE runs, each candidate splits the batch into `min(batch size, total PP degree)` microbatches. Microbatch sizes differ by at most one request. For example, batch 3 with PP4 uses three one-request microbatches, and batch 8 with TP+CP across eight packages uses eight one-request microbatches.

An activation is relayed to the next stage and broadcast to its TP ranks along the physical links. The schedule reserves directed D2D or PCIe hops and endpoint DMA for reads and writes. A microbatch starts at the later of its arrival and the receiving stage's availability. Endpoint DMA uses one PE's share of the chiplet HBM rate. Its reservations share a calendar with other messages at the same endpoint. The stage-level timing approximates contention with PE memory traffic and intra-stage collectives.

The DSE and single-run reports include the sum of isolated boundary service times and the change in decode makespan when forward boundary transfers are set to zero. Token feedback follows the same policy in both schedules. `cascade_stages.csv` also reports each stage's endpoint DMA service and waits for incoming transfers. Stage-local wait times can overlap elsewhere in the pipeline.

### Package size

Use `--chiplets N` on `cascade_sim.py` or `cascade_dse.py` to size one CASCADE package. The default is 16, and `N` must be a positive multiple of four. The simulator arranges the `N/4` groups in a rectangular grid using the closest pair of factors. For example, 36 chiplets form a 6x6 chiplet grid with nine 2x2 groups.

Each group keeps its four-chiplet ring. Adjacent groups share one physical link. Alternating group orientations assign each external link to a different corner chiplet, giving each chiplet at most three D2D links. Expanded TP+PP uses a serpentine stage order and routes token feedback over the physical links. Expanded package-wide TP uses a tree for All-Reduce. The scheduler accounts for shared directed links among pipeline transfers. Candidates with incompatible head, vocabulary, or layer partitions are reported as `unsupported` and are ineligible for selection.

Package tensor and SIMD peak rates, HBM capacity and bandwidth, and default decode power scale with chiplet count. D2D bandwidth is specified per link direction and PCIe bandwidth is specified for the package handoff. For expanded layouts the default PCIe ingress is the pair of chiplets nearest the midpoint of the west edge. Use `--host-chiplets` to give two one-indexed coordinates. The summary records the chosen ingress, physical links, package totals, and pipeline hop counts. Use `--decode-power-w` to override the package's total decode power.

## Estimation method

Most operation latencies use the maximum of compute time and HBM transfer time, plus optional launch overhead. CASCADE decode GQA uses the tile schedule described above. The default settings use dense peak rates and fixed phase power. Capacity includes resident weights, KV cache, an activation workspace estimate, and a configurable HBM reserve.

CASCADE analytically estimates critical-rank operation costs and schedules stage and boundary-link availability across micro-batches. The raw operation times are service times and can overlap across stages. The decode summary uses the pipeline makespan. The CASCADE KV handoff assumes streaming and takes the maximum of the applicable PCIe, D2D, and HBM write times. Handoff energy uses the configured power of the prefill GPU and the decode devices.

## Source and tests

| Location | Contents |
| --- | --- |
| Repository root | [Simulator CLI](cascade_sim.py), [decode studies](decode_study.py), [parallelism sweep](cascade_dse.py), and [configuration comparison](compare.py) |
| [`cascade_simulator/`](cascade_simulator/) | [Simulation driver](cascade_simulator/simulator.py), [model profiles](cascade_simulator/model_profiles.py), attention and GEMM kernels, reports, and plots |
| [`cascade_simulator/backends/`](cascade_simulator/backends/) | CASCADE, Rubin, and AMMA+Rubin backend timing and network models |
| [`tests/`](tests/) | Timing, HBM capacity, and report regression tests |

Run the tests from the repository root.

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
