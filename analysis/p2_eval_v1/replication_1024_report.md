# Truncation-Free Replication (`max_new_tokens=1024`) & Aggressive Pruning Stress Test

- **Timestamp (UTC)**: `2026-12-18T06:58:50Z`
- **Control-item reproduction check (11 non-truncated items)**: 0 mismatches across all configs

## Part 1: Full 128-Item Paired Results (`max_new_tokens=1024` on all 21 previously truncated items)

| Config | Overall (128) | `ja` (32) | `code` (32) | `en_math` (32) | `tools_official` (32) | Trunc Rate | Paired Wins (b) / Losses (c) | Non-Trunc Flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `baseline_512` | **96.9%** (124/128) | 93.8% | 96.9% | 96.9% | 100.0% | 0.8% | BASELINE | 0 |
| `hybrid_freq_layerwise_k448` | **96.1%** (123/128) | 93.8% | 93.8% | 96.9% | 100.0% | 1.6% | 0 / 1 | 0 |
| `reap_only_layerwise_k448` | **96.1%** (123/128) | 93.8% | 93.8% | 96.9% | 100.0% | 0.8% | 1 / 2 | 1 |
| `composite_gram_layerwise_k448` | **96.1%** (123/128) | 93.8% | 93.8% | 96.9% | 100.0% | 1.6% | 0 / 1 | 0 |

## Part 2: 32-Item Hard+Control Stress Test (`K=448`, `K=416`, `K=384` at `max_new_tokens=1024`)

| Config | Accuracy (32) | Hard-21 Acc | Control-11 Acc | Trunc (32) | Mean Tok | Wins/Losses vs Base | Non-Trunc Losses |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `baseline_512` | **90.6%** (29/32) | 85.7% (18/21) | 100.0% (11/11) | 3.1% | 316.7 | BASELINE | 0 |
| `hybrid_freq_layerwise_k448` | **87.5%** (28/32) | 81.0% (17/21) | 100.0% (11/11) | 6.2% | 319.3 | 0 / 1 | 0 |
| `reap_only_layerwise_k448` | **87.5%** (28/32) | 81.0% (17/21) | 100.0% (11/11) | 3.1% | 349.3 | 1 / 2 | 1 |
| `composite_gram_layerwise_k448` | **87.5%** (28/32) | 81.0% (17/21) | 100.0% (11/11) | 6.2% | 337.9 | 0 / 1 | 0 |
| `composite_gram_layerwise_k416` | **78.1%** (25/32) | 66.7% (14/21) | 100.0% (11/11) | 18.8% | 404.4 | 0 / 4 | 1 |
| `composite_gram_layerwise_k384` | **78.1%** (25/32) | 66.7% (14/21) | 100.0% (11/11) | 18.8% | 491.2 | 0 / 4 | 0 |
