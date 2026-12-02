# CASCADE Analytical Simulator

GPT-OSS-120B를 단일 NVIDIA Rubin GPU에서 실행할 때의 지연 시간, 처리량과 에너지 효율을 추정합니다. Python 3.10 이상과 표준 라이브러리로 동작합니다. GPU, 모델 체크포인트, Excel 파일은 실행에 필요하지 않습니다.

## 실행

압축을 푼 뒤 `CASCADE_analytical_simulator` 디렉터리에서 실행합니다.

```bash
python3 cascade_sim.py \
  --input-seq-len 8192 \
  --final-seq-len 100000 \
  --batch-size 8 \
  --out-dir results/rubin_b8
```

같은 워크로드에서 KV 쓰기 오버랩 추정치를 구하려면 `--overlap-prefill-kv-write`를 추가합니다. `--help`에서 전체 설정을 확인할 수 있습니다.

```bash
python3 -m unittest -v
```

다른 스크립트에서는 `from cascade_sim import GPU, Options, Workload, simulate`로 불러옵니다. `simulate(Workload(8192, 100000, 8))`는 요약 딕셔너리와 연산별 breakdown 행 목록을 반환합니다.

## 입력과 기본값

| 입력 | 의미 또는 기본값 |
| --- | --- |
| `--input-seq-len` | 요청당 프롬프트 토큰 수 |
| `--final-seq-len` | 요청당 프롬프트와 생성 토큰의 합. 최대 131,072 토큰 |
| `--batch-size` | 같은 길이로 동시에 처리되는 요청 수. Prefill과 decode에서 동일 |
| `--tensor-tflops` | 4,000 dense BF16 TFLOPS |
| `--vector-tops` | 130 TOPS. Rubin의 FP32 peak로 벡터 연산률 근사 |
| `--hbm-tbps`, `--hbm-gb` | 22 TB/s, 288 GB |
| `--prefill-power-w`, `--decode-power-w` | 각각 2,300 W. CASCADE 논문 baseline TDP를 단계별 평균 전력의 대용치로 사용 |
| `--tensor-efficiency`, `--vector-efficiency`, `--hbm-efficiency` | 각각 1.0. 실측이 있다면 유효 처리율로 보정 |
| `--launch-us` | 모델링한 연산 그룹 호출당 고정 오버헤드. 기본 0 μs |
| `--prefill-chunk-size` | 요청당 한 prefill 호출의 최대 토큰 수. 기본 2,048 |
| `--prefill-query-tile` | Prefill attention에서 한 타일이 함께 처리하는 query row 수. 기본 64 |
| `--reserve-gb` | 분석한 workspace 밖에서 런타임 등에 확보할 HBM. 기본 2 GB |
| `--overlap-prefill-kv-write` | Full-attention prefill에서 KV 캐시 쓰기와 attention의 이상적인 오버랩. 기본 꺼짐 |

대역폭과 용량에는 십진 단위 TB/s와 GB를 사용합니다.

## 출력

| 파일 | 내용 |
| --- | --- |
| `summary.json` | 입력과 하드웨어 설정, prefill·decode latency/TPS/energy/tokens per joule, TTFT, 평균·첫·마지막 decode step latency, end-to-end 생성 처리량과 HBM 추정 용량 |
| `operation_breakdown.csv` | 단계별·레이어별 연산의 지연 시간, tensor FLOPs, vector ops, HBM 트래픽(가중치·activation·KV 읽기·KV 쓰기), 자원별 시간, 병목 분류, 오버랩 절감량 |
| `layer_breakdown.csv` | 36개 Transformer 레이어와 embedding·출력 head의 단계별 합계 |

출력 디렉터리와 관계없이 요약은 표준 출력에 표시됩니다. CSV의 시간과 트래픽은 해당 단계 전체의 누적치입니다. 각 단계에서 `latency_ms`를 합산하면 요약의 단계 지연 시간이 됩니다. `tensor_ms`, `vector_ms`, `hbm_ms`는 자원별 작업 시간으로, 적용된 roofline 때문에 이 열들의 합과 최종 지연 시간은 일반적으로 다릅니다.

- **Prefill TPS**는 전체 배치의 입력 토큰 수를 prefill 시간으로 나눕니다. TTFT는 마지막 프롬프트 위치의 LM head와 greedy token selection을 포함합니다.
- **Decode TPS**는 첫 생성 토큰 이후 생성한 토큰 수를 decode 시간으로 나눕니다. 입력 길이 `P`, 최종 길이 `F`에서 실제 생성이 있으면 prefill이 첫 토큰을 생성합니다. 나머지 `F-P-1`개는 decode에서 생성하며 attention context는 `P+1`부터 `F-1`까지 늘어납니다.
- **End-to-end TPS**는 첫 생성 토큰을 포함한 전체 생성 토큰 수를 두 단계의 시간 합으로 나눕니다.
- **Tokens/J**는 토큰 수를 에너지로 나눕니다. 단계 에너지는 단계 지연 시간과 입력한 평균 전력의 곱입니다.
- **Prefill-only**는 최종 길이를 입력 길이와 같게 설정합니다. 출력 head와 decode가 생략됩니다. 생성 토큰이 하나인 경우 prefill 출력 head까지 실행하며, decode TPS와 TPOT는 JSON에서 `null`입니다.

## 계산 방법

- **연산 지연 시간**은 `max(tensor_time + vector_time, HBM_time) + launch_overhead`입니다. Tensor 시간은 BF16 matmul의 FLOPs, vector 시간은 정규화·online softmax·dequantization 등 연산 수의 근사치로 계산합니다. `gqa_attention`은 QK, online softmax, AV를 한 fused 연산으로 집계합니다. GPU 커널 내부의 실제 타일·파이프라인 타이밍은 측정하지 않습니다.
- **Attention**은 sliding-window와 full-attention 레이어를 교대로 적용합니다. Sliding-window는 현재 토큰을 포함해 최대 128개 위치를 참조합니다. Prefill FLOPs는 마스크에서 허용된 query-key 쌍을, HBM 읽기는 각 query 타일에서 참조하는 KV 위치의 합집합을 사용합니다. 여덟 Q head가 한 KV head의 읽기를 공유한다고 가정합니다. Decode FLOPs와 KV 읽기는 매 step의 context 길이에 따라 계산합니다. L2에서의 타일 간 KV 재사용과 마스킹된 tile 연산은 별도로 모델링하지 않습니다.
- **MoE**는 서로 다른 4개 expert를 토큰마다 선택합니다. 토큰 간 균일하고 독립적인 라우팅을 가정하면 토큰이 `n`개인 호출에서 평균 활성 expert 수는 `128 * (1 - (1 - 4/128)**n)`입니다. HBM으로부터 호출당 활성 expert의 가중치를 한 번 읽고 BF16 matmul을 수행한다고 가정합니다. MoE 행렬의 MXFP4 가중치는 32개 값당 1바이트 scale을 포함합니다. Dequantization을 읽은 값당 하나의 vector op로 근사합니다. 실제 라우팅 분포 및 GEMM 타일링으로 인한 재로딩과 활용률은 별도 보정이 필요합니다.
- **용량**은 resident weight + persistent BF16 KV cache + 활성화 workspace 근사값 + reserve로 추정합니다. Sliding-window 캐시는 최근 window만 유지합니다. 마지막 생성 토큰은 다음 forward의 입력으로 들어가지 않으므로 해당 KV를 제외합니다. 구한 peak가 HBM 용량을 넘으면 추정을 중단합니다. 페이지 단위 캐시 할당이나 프레임워크별 workspace는 reserve와 별도로 측정해야 합니다.
- **오버랩**을 켜면 full-attention prefill에서 attention이 기존 prefix와 현재 chunk의 staging K/V를 읽고, 별도의 KV 캐시 쓰기가 같은 staging K/V를 disjoint append 영역에 기록한다고 가정합니다. 다음 chunk는 기록이 끝난 뒤 시작합니다. 두 작업의 HBM 시간은 더해 한 개의 대역폭 한도를 적용합니다. 가능한 지연 시간은 `max(attention_compute, attention_HBM + KV_write_HBM)`에 두 launch overhead를 더한 값입니다. 절감분은 breakdown의 KV 캐시 쓰기 행에 표시됩니다. 이 수치는 커널 동시 실행이 가능하다고 가정한 분석적 상한 절감량입니다.
- **실행 범위**는 고정 배치와 단일 GPU입니다. Attention·MoE 사이의 의존성 및 chunk 간 의존성에 따라 비용을 순차 합산합니다. GPU 간 통신, 장치 간 파이프라이닝, continuous batching, 호스트·런타임 지연은 이 버전의 계산 범위 밖입니다.

`example_output/`에 배치 8, 입력 8,192, 최종 길이 100,000의 기본 실행 결과와 오버랩 옵션을 켠 요약을 포함합니다.

## 사양 출처

- [OpenAI GPT-OSS-120B 모델 설정](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
- [OpenAI GPT-OSS 참조 구현](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)
- [OpenAI 체크포인트 인덱스](https://huggingface.co/openai/gpt-oss-120b/blob/main/original/model.safetensors.index.json)
- [OCP MX 형식 규격](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- [CASCADE 논문 Table 2](https://arxiv.org/html/2611.40808v1)
- [NVIDIA HGX Rubin GPU 사양](https://www.nvidia.com/ko-kr/data-center/hgx/)
