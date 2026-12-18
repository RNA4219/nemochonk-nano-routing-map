# Interim Evaluation Report: Stage A (P2 Selection + Boundary Swap), Stage B (Sealed Fresh KL), and Stage C (`baseline_512`)

- **Status**: Stage A & Stage B `COMPLETE`; Stage C `baseline_512` `COMPLETE` (pruned configs + `hope_razor_v2` + Stage D `IN_PROGRESS` on DGX Spark).
- **Stage A GPU time**: `708.83 s` (`selection_v1`, `20,470` positions)
- **Stage B GPU time**: `715.68 s` (`final_fresh_kl_v1`, `36,846` next-token positions across 6 separated tracks)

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

- **Targeted Boundary-Swap Search (`K=448`, start=`composite_gram_layerwise_k448`)**: trials=`6`, accepted=`4`, reverted=`2`, Official-5 KL `0.29797` -> `0.28788` (search GPU time=`354.38 s`, extra chunk forwards=`60`).

## Stage B: Sealed Final Fresh KL Split (`final_fresh_kl_v1`, 36,846 pos — `tools_official` vs `tools_legacy` separated)

| Config | Dropped | Natural-4 KL | Natural-4 Top-1 | `ja` KL | `code` KL | `en_math` KL | `zh_multi` KL | **`tools_official` KL** | **`tools_legacy` KL** | Official-5 KL | Official-5 ΔNLL | Official-5 Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_freq_uniform_k448` | 1,792 | 0.07459 | 90.92% | 0.10722 | 0.07034 | 0.05009 | 0.07072 | **1.30633** | 1.53997 | 0.32094 | -0.0434 | 95.99% |
| `hybrid_freq_layerwise_k448` | 1,792 | 0.07393 | 90.95% | 0.09586 | 0.05505 | 0.04962 | 0.09517 | **1.07625** | 1.41180 | 0.27439 | -0.0013 | 95.99% |
| `reap_only_layerwise_k448` | 1,792 | 0.06938 | 90.49% | 0.09492 | 0.05367 | 0.05320 | 0.07571 | **1.23693** | 1.45260 | 0.30289 | -0.0359 | 94.38% |
| `razor_only_layerwise_k448` | 1,792 | 0.14555 | 86.60% | 0.26177 | 0.08158 | 0.12626 | 0.11260 | **1.49355** | 1.71215 | 0.41515 | -0.0105 | 88.67% |
| `composite_no_gram_layerwise_k448` | 1,792 | 0.08400 | 90.22% | 0.09554 | 0.05689 | 0.04718 | 0.13639 | **1.16935** | 1.46512 | 0.30107 | -0.0182 | 94.10% |
| `composite_gram_layerwise_k448` | 1,792 | 0.08005 | 89.73% | 0.12226 | 0.05348 | 0.07193 | 0.07253 | **1.29401** | 1.46472 | 0.32284 | -0.0146 | 92.18% |
| `boundary_refined_k448` | 1,792 | 0.08195 | 89.76% | 0.12791 | 0.05609 | 0.06917 | 0.07461 | **1.25154** | 1.45984 | 0.31587 | -0.0118 | 92.60% |
| `hybrid_freq_layerwise_k416` | 2,688 | 0.13172 | 87.99% | 0.11561 | 0.08300 | 0.07402 | 0.25423 | **1.28562** | 1.61153 | 0.36250 | +0.0172 | 91.95% |
| `reap_only_layerwise_k416` | 2,688 | 0.12135 | 87.46% | 0.17658 | 0.09107 | 0.09258 | 0.12516 | **1.54338** | 1.74809 | 0.40575 | -0.0601 | 89.36% |
| `composite_gram_layerwise_k416` | 2,688 | 0.11939 | 87.47% | 0.14176 | 0.08381 | 0.10749 | 0.14449 | **1.50071** | 1.61172 | 0.39565 | +0.0090 | 87.08% |
| `hybrid_freq_layerwise_k384` | 3,584 | 0.19533 | 85.40% | 0.16393 | 0.12271 | 0.12245 | 0.37224 | **1.47140** | 1.62920 | 0.45055 | +0.0363 | 87.27% |
| `reap_only_layerwise_k384` | 3,584 | 0.19785 | 84.19% | 0.31739 | 0.13998 | 0.14030 | 0.19373 | **2.02256** | 3.02349 | 0.56279 | -0.1323 | 83.74% |
| `composite_gram_layerwise_k384` | 3,584 | 0.17890 | 84.83% | 0.20628 | 0.13573 | 0.16065 | 0.21292 | **1.85638** | 2.62750 | 0.51439 | -0.0828 | 81.54% |

## Stage C: Real 4-Domain Generation Task Benchmark (`128` items = 32 × 4, Greedy, Official Mistral v15)

| Config | Status | Overall | `ja` (Belebele) | `code` (MBPP) | `en_math` (GSM8K) | `tools_official` (Full Exact) | Trunc | Eval Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_512` | `COMPLETE` | **87.5%** (112/128) | 87.5% (28/32) | 68.8% (22/32) | 93.8% (30/32) | **100.0%** (32/32) | 11.7% | 843.2 s |
| `hybrid_freq_layerwise_k448` | `IN_PROGRESS` | — | — | — | — | — | — | — |
| `reap_only_layerwise_k448` | `IN_PROGRESS` | — | — | — | — | — | — | — |
| `composite_gram_layerwise_k448` | `IN_PROGRESS` | — | — | — | — | — | — | — |
| `hope_razor_v2_layerwise_k448` | `IN_PROGRESS` | — | — | — | — | — | — | — |

## Key Empirical Findings (So Far)

1. **HOPE Signed Gram Interaction Shines at Aggressive Pruning (`K=416, K=384`)**: On sealed Natural-4 (`ja/code/en_math/zh_multi`), `composite_gram_layerwise` achieves the lowest KL at both `K=416` (`0.11939`, `-9.4%` vs `hybrid_freq_layerwise` `0.13172`) and `K=384` (`0.17890`, `-8.4%` vs Freq `0.19533`, `-9.6%` vs REAP `0.19785`).
2. **REAP Wins Natural-4 at `K=448` (`0.06938`), While Unweighted RAZOR RMS Fails (`0.14555`, 2x worse)**: Because conditional RAZOR RMS divides out firing frequency `hits/N`, rare spiky experts outrank frequent workhorses. This shows that frequency-weighted expected squared error is required when blending RAZOR with REAP/Frequency.
3. **`tools_official` vs `tools_legacy` Separated Clearly**: Official Mistral v15 `ChatCompletionRequest` format (`tools_official` KL `1.076–1.494`) is lower than legacy string-concat (`tools_legacy` KL `1.412–1.712`), yet still much higher than Natural-4; `hybrid_freq_layerwise_k448` preserves `tools_official` best among v1 methods (`1.07625`) due to balanced phase weighting.
4. **Targeted Boundary-Swap Generalized**: 6 trials (32 slots/swap) on `selection_v1` lowered `composite_gram_layerwise_k448` Official-5 KL from `0.29797` -> `0.28788` (4 accepted / 2 reverted) and generalized to sealed `final_fresh_kl_v1` (`0.32284` -> `0.31587`, `tools_official` `1.29401` -> `1.25154`).
5. **`baseline_512` Official v15 Generation Sanity**: `tools_official` scored **100.0% (32/32)** exact tool name + JSON arguments, GSM8K test **93.8%**, Belebele JA **87.5%**, MBPP sanitized **68.8%** (overall **87.5%**).

