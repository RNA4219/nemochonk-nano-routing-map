# NemoChonk Nano Overnight Multi-Metric Pruning Report

- **Collection status**: `COMPLETE`
- **Quality status**: `NOT_EVALUATED` (unpruned single-pass statistics only; post-pruning quality requires separate evaluation)
- **Algorithm version**: `nemochonk-composite-pruner/v1`
- **Model revision**: `9cd610c3f4de49ebdaed5ca745acee74757713d6`
- **MoE layers**: `28` layers × `512` experts (`top-10`, `latent=768`, `scale=3.16`)

## Per-(Phase, Domain) Observations & Metric Correlations

| Bucket | Positions | Freq vs REAP (Spearman) | Freq vs RAZOR (Spearman) | REAP vs RAZOR (Spearman) |
| --- | ---: | ---: | ---: | ---: |
| `decode:code` | 4,080 | 0.908 | 0.1643 | 0.5875 |
| `decode:en_math` | 4,080 | 0.9229 | 0.2638 | 0.6632 |
| `decode:ja` | 4,080 | 0.9069 | 0.1094 | 0.5295 |
| `decode:tools_reasoning` | 4,080 | 0.9323 | 0.2515 | 0.6362 |
| `prefill:code` | 151,552 | 0.9325 | 0.2233 | 0.512 |
| `prefill:en_math` | 114,688 | 0.9335 | 0.169 | 0.4581 |
| `prefill:ja` | 133,120 | 0.9422 | 0.1562 | 0.4315 |
| `prefill:tools_reasoning` | 63,488 | 0.9254 | 0.1778 | 0.4662 |
| `prefill:zh_multi` | 22,528 | 0.9185 | 0.0768 | 0.4436 |

## Generated Candidate Maps (CPU Model-Free)

| Map | Strategy | Target K | Status | Kept Slots | Dropped | Est. MXFP4 Saved |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `hybrid_freq_uniform_k480` | `hybrid_freq_uniform` | 480 | `REACHED` | 13,440 | 896 | -2.79 GiB |
| `hybrid_freq_layerwise_k480` | `hybrid_freq_layerwise` | 480 | `REACHED` | 13,440 | 896 | -2.79 GiB |
| `reap_only_layerwise_k480` | `reap_only_layerwise` | 480 | `REACHED` | 13,440 | 896 | -2.79 GiB |
| `razor_only_layerwise_k480` | `razor_only_layerwise` | 480 | `REACHED` | 13,440 | 896 | -2.79 GiB |
| `composite_no_gram_layerwise_k480` | `composite_no_gram` | 480 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |
| `composite_gram_layerwise_k480` | `composite_with_gram` | 480 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |
| `hybrid_freq_uniform_k448` | `hybrid_freq_uniform` | 448 | `REACHED` | 12,544 | 1,792 | -5.58 GiB |
| `hybrid_freq_layerwise_k448` | `hybrid_freq_layerwise` | 448 | `REACHED` | 12,544 | 1,792 | -5.58 GiB |
| `reap_only_layerwise_k448` | `reap_only_layerwise` | 448 | `REACHED` | 12,544 | 1,792 | -5.58 GiB |
| `razor_only_layerwise_k448` | `razor_only_layerwise` | 448 | `REACHED` | 12,544 | 1,792 | -5.58 GiB |
| `composite_no_gram_layerwise_k448` | `composite_no_gram` | 448 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |
| `composite_gram_layerwise_k448` | `composite_with_gram` | 448 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |
| `hybrid_freq_uniform_k416` | `hybrid_freq_uniform` | 416 | `REACHED` | 11,648 | 2,688 | -8.37 GiB |
| `hybrid_freq_layerwise_k416` | `hybrid_freq_layerwise` | 416 | `REACHED` | 11,648 | 2,688 | -8.37 GiB |
| `reap_only_layerwise_k416` | `reap_only_layerwise` | 416 | `REACHED` | 11,648 | 2,688 | -8.37 GiB |
| `razor_only_layerwise_k416` | `razor_only_layerwise` | 416 | `REACHED` | 11,648 | 2,688 | -8.37 GiB |
| `composite_no_gram_layerwise_k416` | `composite_no_gram` | 416 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |
| `composite_gram_layerwise_k416` | `composite_with_gram` | 416 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |
| `hybrid_freq_uniform_k384` | `hybrid_freq_uniform` | 384 | `REACHED` | 10,752 | 3,584 | -11.16 GiB |
| `hybrid_freq_layerwise_k384` | `hybrid_freq_layerwise` | 384 | `REACHED` | 10,752 | 3,584 | -11.16 GiB |
| `reap_only_layerwise_k384` | `reap_only_layerwise` | 384 | `REACHED` | 10,752 | 3,584 | -11.16 GiB |
| `razor_only_layerwise_k384` | `razor_only_layerwise` | 384 | `REACHED` | 10,752 | 3,584 | -11.16 GiB |
| `composite_no_gram_layerwise_k384` | `composite_no_gram` | 384 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |
| `composite_gram_layerwise_k384` | `composite_with_gram` | 384 | `BUDGET_UNREACHED` | 14,197 | 139 | -0.43 GiB |

## Offline 9-Subset Co-Occurrence Check (`cooccurrence_9subset_heuristic`)

- Available: `True` (full Shapley attribution: `False`)
- Mean unique 10-set ratio: `0.91154`, mean shared 9-subset ratio: `0.03199`
