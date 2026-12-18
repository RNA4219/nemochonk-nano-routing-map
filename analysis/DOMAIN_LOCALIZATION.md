# NemoChonk Nano — Layer-by-Layer Domain Localization Map

Quantitative analysis of domain specialization across all 28 MoE layers (`L03–L37`, 512 routed experts/layer) computed from [`results/expert_map.json`](../results/expert_map.json) (544,736 observed tokens) and [`metadata/layer_id_mapping.json`](../metadata/layer_id_mapping.json), with **per-domain normalization (uniform domain prior)** so token-count imbalance never biases specialization scores.

![Layer-by-Layer Domain Localization Heatmap](domain_localization_heatmap.svg)

## Key Findings

1. **Clear 4-stage depth hierarchy (`L03 -> L37`)**:
   - **Shallow (`L03–L08`)**: 231–377 universal shared experts per layer; low domain separation (JSD `0.15–0.37 bits`).
   - **Early-Mid (`L09–L15`)**: `code` separates earliest (`41.6% -> 79.6%` specialist share; `ja <-> code` cosine drops to `0.078`), forming a near-orthogonal island of 100–132 experts/layer.
   - **Late-Mid (`L17–L25`)**: A shared CJK pool (`ja + zh_multi`) peaks at `L15–L22`, while `L22` (`full_attention`) marks peak specialization for both `code` (`83.4%`) and mid-layer `tools_reasoning` (`55.4%`).
   - **Deep (`L27–L37`)**: CJK sharing collapses (`0` shared-only CJK experts at `L34`) and every domain splits into dedicated specialists — **`ja` concentrates 72.5–85.1% of traffic into just 14–19 experts (45–48% in top-5 alone!)**, while `en_math` surges to `56–60%` at `L34–L37` (peak separation at `L34`: JSD `1.336 bits`, NMI `57.6%`).
2. **No clustering along Expert ID index (`0..511`)**: Across 8 contiguous bins of 64 experts, all 5 domains are statistically indistinguishable from uniform (`chi2(df=7) = 2.08–11.70`, lag-1 autocorrelation `|r| <= 0.0135`). Specialization lives strictly on the **layer-depth axis**, not contiguous expert-ID ranges.
3. **`full_attention` MoE layers spike above adjacent `linear_attention` layers in 8/8 cases** (mean `+0.0968 bits`, peaking at `L22` with `+0.236 bits`).

## Domain Summary by Depth Band

| Domain | Top Peak Layers (`count / traffic %`) | Shallow `L03-08` | Early-Mid `L09-15` | Late-Mid `L17-25` | Deep `L27-37` |
| --- | --- | ---: | ---: | ---: | ---: |
| `ja` | `L37` (15 / **85.1%**), `L34` (19 / 83.4%) | 9.2 / 13.3% | 19.3 / 29.3% | 20.8 / 28.8% | 20.7 / 64.9% |
| `code` | `L22` (125 / **83.4%**), `L33` (103 / 81.6%) | 28.8 / 14.8% | 104.0 / 64.4% | 118.6 / 74.3% | 105.8 / 73.9% |
| `en_math` | `L34` (83 / **59.9%**), `L36` (89 / 56.3%) | 3.2 / 2.1% | 16.2 / 9.7% | 21.5 / 12.9% | 56.8 / 37.8% |
| `tools_reasoning` | `L34` (113 / **56.0%**), `L22` (84 / 55.4%) | 5.4 / 3.0% | 51.0 / 28.8% | 66.2 / 42.5% | 90.9 / 45.2% |
| `zh_multi` | `L36` (28 / **66.8%**), `L34` (31 / 59.1%) | 5.0 / 4.4% | 22.0 / 26.4% | 25.2 / 26.5% | 34.7 / 48.6% |

## Spatial Uniformity Test Across Expert IDs (`0..511`)

| Domain | Total Specialists (28L) | 8-Bin (64-expert) Counts | chi2 (df=7) | Mean Lag-1 Autocorr |
| --- | ---: | --- | ---: | ---: |
| `ja` | 514 | `[60, 68, 65, 59, 69, 65, 59, 69]` | 2.08 | `+0.0027` |
| `code` | 2669 | `[337, 309, 321, 357, 344, 345, 335, 321]` | 5.16 | `-0.0065` |
| `en_math` | 796 | `[99, 91, 87, 89, 100, 93, 113, 124]` | 11.70 | `-0.0135` |
| `tools_reasoning` | 1681 | `[213, 225, 204, 185, 230, 189, 212, 223]` | 9.08 | `+0.0028` |
| `zh_multi` | 671 | `[79, 97, 76, 89, 85, 93, 82, 70]` | 6.74 | `-0.0092` |

## Reproduce
```bash
python analyze_domain_localization.py --expert-map results/expert_map.json --layer-mapping metadata/layer_id_mapping.json --out-dir analysis
```

Full Japanese report with all 28 layers: [`DOMAIN_LOCALIZATION_JA.md`](DOMAIN_LOCALIZATION_JA.md). Structured JSON: [`domain_localization.json`](domain_localization.json).
