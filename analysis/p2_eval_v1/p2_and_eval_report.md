# NemoChonk Nano Stage A-D Evaluation Report (P2 Selection, Sealed Fresh KL, 128-Item Task Benchmark, Physical Compaction)

- **Timestamp (UTC)**: `2026-12-18T04:03:47Z`
- **Model load**: `358.05 s` | **Total GPU wall clock**: `4983.37 s`

## Stage A: P2 Selection Split (`selection_v1`, 20,470 pos) & Targeted Boundary-Swap Search

| Config | Dropped | Est. Saved | Natural-4 KL | `tools_official` KL | Official-5 KL | Route Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_freq_uniform_k448` | 1,792 | -5.58 GiB | 0.06815 | 1.30298 | 0.31512 | 96.69% |
| `hybrid_freq_layerwise_k448` | 1,792 | -5.58 GiB | 0.06731 | 1.04986 | 0.26382 | 96.86% |
| `reap_only_layerwise_k448` | 1,792 | -5.58 GiB | 0.05306 | 1.16959 | 0.27637 | 95.73% |
| `razor_only_layerwise_k448` | 1,792 | -5.58 GiB | 0.13701 | 1.44638 | 0.39889 | 89.27% |
| `composite_no_gram_layerwise_k448` | 1,792 | -5.58 GiB | 0.06524 | 1.18274 | 0.28874 | 95.53% |
| `composite_gram_layerwise_k448` | 1,792 | -5.58 GiB | 0.05780 | 1.25866 | 0.29797 | 93.86% |
| `hybrid_freq_layerwise_k416` | 2,688 | -8.37 GiB | 0.10475 | 1.23355 | 0.33051 | 93.75% |
| `reap_only_layerwise_k416` | 2,688 | -8.37 GiB | 0.09184 | 1.46616 | 0.36671 | 91.79% |
| `razor_only_layerwise_k416` | 2,688 | -8.37 GiB | 0.26936 | 1.93831 | 0.60315 | 82.47% |
| `composite_no_gram_layerwise_k416` | 2,688 | -8.37 GiB | 0.09893 | 1.35136 | 0.34942 | 91.96% |
| `composite_gram_layerwise_k416` | 2,688 | -8.37 GiB | 0.08452 | 1.44678 | 0.35697 | 89.59% |

- **Targeted Boundary-Swap Search (`K=448`)**: trials=`6`, accepted=`4`, reverted=`2`, Official-5 KL `0.29797` -> `0.28788` (search GPU time=`354.38 s`, extra chunk forwards=`60`).

## Stage B: Sealed Final Fresh KL Split (`final_fresh_kl_v1`, 36,846 pos — `tools_official` vs `tools_legacy` separated)

| Config | Dropped | Natural-4 KL | Natural-4 Top-1 | **`tools_official` KL** | **`tools_legacy` KL** | Official-5 KL | Official-5 ΔNLL | Official-5 Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_freq_uniform_k448` | 1,792 | 0.07459 | 90.92% | **1.30633** | 1.53997 | 0.32094 | -0.0434 | 95.99% |
| `hybrid_freq_layerwise_k448` | 1,792 | 0.07393 | 90.95% | **1.07625** | 1.41180 | 0.27439 | -0.0013 | 95.99% |
| `reap_only_layerwise_k448` | 1,792 | 0.06938 | 90.49% | **1.23693** | 1.45260 | 0.30289 | -0.0359 | 94.38% |
| `razor_only_layerwise_k448` | 1,792 | 0.14555 | 86.60% | **1.49355** | 1.71215 | 0.41515 | -0.0105 | 88.67% |
| `composite_no_gram_layerwise_k448` | 1,792 | 0.08400 | 90.22% | **1.16935** | 1.46512 | 0.30107 | -0.0182 | 94.10% |
| `composite_gram_layerwise_k448` | 1,792 | 0.08005 | 89.73% | **1.29401** | 1.46472 | 0.32284 | -0.0146 | 92.18% |
| `boundary_refined_k448` | 1,792 | 0.08195 | 89.76% | **1.25154** | 1.45984 | 0.31587 | -0.0118 | 92.60% |
| `hybrid_freq_layerwise_k416` | 2,688 | 0.13172 | 87.99% | **1.28562** | 1.61153 | 0.36250 | +0.0172 | 91.95% |
| `reap_only_layerwise_k416` | 2,688 | 0.12135 | 87.46% | **1.54338** | 1.74809 | 0.40575 | -0.0601 | 89.36% |
| `composite_gram_layerwise_k416` | 2,688 | 0.11939 | 87.47% | **1.50071** | 1.61172 | 0.39565 | +0.0090 | 87.08% |
| `hybrid_freq_layerwise_k384` | 3,584 | 0.19533 | 85.40% | **1.47140** | 1.62920 | 0.45055 | +0.0363 | 87.27% |
| `reap_only_layerwise_k384` | 3,584 | 0.19785 | 84.19% | **2.02256** | 3.02349 | 0.56279 | -0.1323 | 83.74% |
| `composite_gram_layerwise_k384` | 3,584 | 0.17890 | 84.83% | **1.85638** | 2.62750 | 0.51439 | -0.0828 | 81.54% |

## Stage C: Real 4-Domain Generation Task Benchmark (`128` items = 32 × 4, Greedy, Official Mistral v15)

| Config | Overall | `ja` (Belebele) | `code` (MBPP) | `en_math` (GSM8K) | `tools_official` (Name / Full) | Mean Tok | Trunc | Non-Inf Verdict (1 pt) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_512` | 87.5% (112/128) | 87.5% | 68.8% | 93.8% | 100.0% / 100.0% | 143.1 | 11.7% | `BASELINE` |
| `hybrid_freq_layerwise_k448` | 89.1% (114/128) | 90.6% | 71.9% | 93.8% | 100.0% / 100.0% | 142.8 | 11.7% | `INCONCLUSIVE_UNDERPOWERED` |
| `reap_only_layerwise_k448` | 88.3% (113/128) | 87.5% | 71.9% | 93.8% | 100.0% / 100.0% | 146.4 | 10.2% | `INCONCLUSIVE_UNDERPOWERED` |
| `composite_gram_layerwise_k448` | 89.1% (114/128) | 90.6% | 71.9% | 93.8% | 100.0% / 100.0% | 148.2 | 10.2% | `INCONCLUSIVE_UNDERPOWERED` |

## Stage D: Non-Destructive In-Memory Physical Compaction (`K=448`, 1,792 dropped slots)

- **GPU VRAM**: baseline `54.08 GiB` -> compacted `48.492 GiB` (actual saved **`-5.588 GiB`** vs weight estimate `-5.578 GiB`)
- **Masked vs Physical max abs logit diff**: `0.000000e+00` (bit-exact)
- **Prefill 2,048 tok**: `810.8 tok/s` -> `831.1 tok/s`
- **Decode batch**: `21.11 tok/s` -> `21.73 tok/s`
