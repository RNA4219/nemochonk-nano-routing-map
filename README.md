# Mistral 5 — NemoChonk Nano (95B-A7B MXFP4) Expert Routing Map

**Mistral 公式 MXFP4 原版チェックポイント (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)** に対する、**544,736 実観測トークン（総ルーティング 152,526,080 回）** の多ドメイン MoE Expert ルーティング実測地図・再現スクリプト・集計キット一式です。

- **対象モデル**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`revision: 9cd610c3f4de49ebdaed5ca745acee74757713d6`, 公式 MXFP4 原版・全 4 シャード + `tekken.json` SHA256 検証済み)
- **アーキテクチャ実測構成**: 全 40 デコーダブロック中 **28 MoE 層** × **512 routed experts**（`top-10`, score-space load-balancing bias, `routed_scale = 3.16`, `latent_dim = 768`, `expert_hidden_dim = 4096`）
  - 実 MoE ブロック ID (`layer_ids`, vLLM `MistralLarge5Model` 物理層番号順):
    `[3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]`
  - Dense 層 (`0, 1, 38, 39`)・FFN なし GDP 専用層 (`2, 6, 11, 16, 21, 26, 31, 35`)・shared expert・MTP (`mtp_layers.*`) は厳密に除外済み。全層とチェックポイント副層番号 (`layers.5..66`) の対応は [`metadata/layer_id_mapping.json`](metadata/layer_id_mapping.json) を参照。
- **計測環境**: NVIDIA DGX Spark (GB10 / SM121 / 128 GB Unified Memory) 上で、`mistral/Mistral5-NemoChonk-Preview` (`16916ca8`) の実装（Wide Residual 3-stream / 3-Householder GDP + FLA Triton / NoPE Sparse MQA / Latent Shortcut MoE + Triton MXFP4 E8M0 デクォント）を忠実再現した [`ml5_capture.py`](ml5_capture.py) により、54.05 GiB 全載せで計測（GPU 単体テスト 7/7 および英語数学・日本語の実生成サニティ検証通過）。
- **集計ツール**: 同梱キット [`route_map.py`](route_map.py) により、各トレースの全不変条件（ID 範囲 `0–511`、top-10 重複なし、`sum == tokens × 10`、prefill/decode 分離）を検証したうえで集計。

---

## 主な実測結果

### 1. 計測規模とコーパス内訳（総トークン数 `544,736` / 総ルーティング `152,526,080` 回）

| フェーズ / ドメイン | 観測トークン数 | 構成比 | 備考 |
| --- | ---: | ---: | --- |
| **Prefill 合計** | **536,576** | 98.50% | 262 chunks × 2,048 tok（Dev 90%: `485,376` / Holdout 10%: `51,200`） |
| **Decode 合計** | **8,160** | 1.50% | 32 プロンプト実自己回帰生成（`temperature=1.0, top_p=1.0, min_p=0.005`） |
| ├ `code` | 169,976 | 31.20% | Apache-2.0 / MIT OSS コード（Python / C++ / CUDA / Rust 等） |
| ├ `ja` | 149,496 | 27.44% | `wikimedia/wikipedia` (`20231101.ja`) + 日本語 decode |
| ├ `en_math` | 129,016 | 23.68% | `wikimedia/wikipedia` (`20231101.en`) + `openai/gsm8k` + 数学 decode |
| ├ `tools_reasoning` | 71,672 | 13.16% | `glaiveai/glaive-function-calling-v2` (400件) + `gsm8k` Mistral v15 `[THINK]` 形式 |
| └ `zh_multi` | 24,576 | 4.51% | `wikimedia/wikipedia` (`zh` / `fr` / `de`) |

> 配布物には入力本文・生成本文・鍵を一切含めず、トークナイズ済みチャンクの SHA256 と出典メタデータのみを [`metadata/corpus_manifest.json`](metadata/corpus_manifest.json) に記録しています。

### 2. 低頻度・未観測エキスパート（全 14,336 枠 = 28 層 × 512 枠）

- **完全 0 ヒット（未観測）**: **19 枠**（全体の 0.133%）
  - `L5`: `[83, 167, 213]`, `L8`: `[160]`, `L9`: `[7, 55, 209]`, `L10`: `[251]`, `L12`: `[136, 201]`, `L15`: `[354]`, `L17`: `[107, 391, 480]`, `L18`: `[176, 485]`, `L20`: `[174]`, `L23`: `[268]`, `L25`: `[429]`
- **1–99 ヒット（< 0.002%）**: **76 枠**（全体の 0.530%）
- **各層下位 K 枠の合計ルーティングシェア（全体 544K トークン）**:
  - 下位 `32 / 512` (6.25%): **0.455%**
  - 下位 `64 / 512` (12.50%): **1.520%**
  - 下位 `96 / 512` (18.75%): **3.103%**
  - 下位 `128 / 512` (25.00%): **5.212%**
  - 下位 `192 / 512` (37.50%): **10.939%**

> **注意**: 0 ヒットは「本コーパスで未観測」であることを示すものであり、モデル全体として永久に不要な Expert であることの証明ではありません。実運用での剪定・オフロード配置は必ず対象ランタイムでの PPL/KL・遅延実測と組み合わせて判断してください。

### 3. Held-out ルーティングカバー率と MXFP4 VRAM 予算見積もり

Dev 90%（485,376 prefill トークン）の **ドメイン均等スコア** のみで上位 K 枠を選定し、未見の **Holdout 10%（51,200 トークン）** および **実 Decode（8,160 トークン）** に対するカバー率を検証した結果です（1 routed expert = `3,342,336 B = 3.1875 MiB/層`、全 512 枠 × 28 層 = `44.62 GiB`）：

| 保持枠 (`K/512`) | MXFP4 Routed 容量 | 削減 VRAM | Holdout 全体 | `ja` | `code` | `en_math` | `tools_reasoning` | `zh_multi` | **Decode 実測** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **480 / 512** (93.75%) | 41.84 GiB | -2.79 GiB | **99.48%** | 99.68% | 99.46% | 99.51% | 99.58% | 97.93% | **97.20%** |
| **448 / 512** (87.50%) | 39.05 GiB | -5.58 GiB | **98.31%** | 98.99% | 98.03% | 98.37% | 98.57% | 94.54% | **94.10%** |
| **416 / 512** (81.25%) | 36.26 GiB | -8.37 GiB | **96.52%** | 97.83% | 95.76% | 96.48% | 96.91% | 92.37% | **90.02%** |
| **384 / 512** (75.00%) | 33.47 GiB | -11.16 GiB | **94.05%** | 96.23% | 92.64% | 93.85% | 94.63% | 89.53% | **85.47%** |
| **320 / 512** (62.50%) | 27.89 GiB | -16.73 GiB | **87.39%** | 92.17% | 84.27% | 86.66% | 87.92% | 81.70% | **75.17%** |
| **256 / 512** (50.00%) | 22.31 GiB | -22.31 GiB | **78.55%** | 86.79% | 73.14% | 77.02% | 78.93% | 72.20% | **63.31%** |

### 4. 本計測で明らかになった 2 つの構造的特徴

1. **層深度による強い偏り（Gini 係数が浅層 0.26 → 深層 0.63 へ急増）**:
   - 浅層 MoE (`L3–L8`) は比較的均一にルーティングされます（`Gini = 0.263–0.322`、上位 384/512 のカバー率 `87.7%–90.2%`）。
   - 深層 MoE (`L22–L37`) は極めて強く特化します（`Gini = 0.566–0.626`、上位 384/512 で **`96.4%–97.8%`**、上位 448/512 で **`99.3%–99.6%`** をカバー）。
   - したがって VRAM 制約下での静的ピン留めや剪定では、全層一律の `K` ではなく **浅層に厚く・深層を絞る層別配分** が大幅に有利になります。
2. **Prefill と Decode の分布シフト（全層平均 Pearson `r = 0.394`）**:
   - 特に中間層 (`L15–L25`) で Prefill と Decode の相関が低下（`L20` で最小 `r = 0.049`）し、Prefill のみで順位付けした `keep_448` は Holdout Prefill で `98.31%` を維持する一方、実 Decode（`[THINK]` 推論含む）では `94.10%` へ低下します。
   - **Prefill 集計のみで Decode 時の配置・剪定を断定せず、Decode 実測を分離評価すべき**ことがデータ上裏付けられました。

---

## 同梱ファイル一覧

### 実測ルーティング地図データ
- [`results/expert_map.json`](results/expert_map.json) — `route_map.py` 出力（全体・フェーズ別・ドメイン別・フェーズ×ドメイン別の全 28 層 × 512 枠カウント、0観測・低頻度IDs、マニフェスト行単位の累積カバレッジ）
- [`results/expert_counts.tsv`](results/expert_counts.tsv) — 同じ集計のタブ区切り明細表（生ヒット数・トークン数・層内比率）
- [`analysis/expert_counts.txt`](analysis/expert_counts.txt) — `layer_id c0 c1 ... c511` 形式の生ヒット数表（Abyss 等への流用互換）
- [`analysis/cold_experts_summary.json`](analysis/cold_experts_summary.json) — 0 ヒット・100 ヒット未満一覧、全 28 層 Gini / パーセンタイル統計、Prefill vs Decode 相関
- [`analysis/holdout_coverage_report.json`](analysis/holdout_coverage_report.json) — Holdout 10% ＆ Decode に対するカバー率曲線・MXFP4 VRAM 削減見積もり・コーパス概要
- [`analysis/keep_{480,448,416,384,320}_balanced.json`](analysis/) / [`analysis/unused_{32,64,96,128,192}_per_layer.json`](analysis/) — Dev 90% ドメイン均等ランキングに基づく保持／オフロード候補一覧（自動適用は行いません）
- [`metadata/layer_id_mapping.json`](metadata/layer_id_mapping.json) — MoE 配列軸 (0–27) ↔ vLLM デコーダブロック番号 (3–37) ↔ チェックポイント副層番号 (5–66) ↔ ミキサ種別 (`full_attention` / `linear_attention`) 対応表
- [`metadata/corpus_manifest.json`](metadata/corpus_manifest.json) — コーパス出典・トークン数・全 262 チャンクの SHA256 ハッシュ（本文なし）

### 採取・集計・検証ツール
- [`route_map.py`](route_map.py) / [`unpack_vllm.py`](unpack_vllm.py) / [`test_route_map.py`](test_route_map.py) — 同梱のルーティング集計キット本体とテスト
- [`ml5_capture.py`](ml5_capture.py) / [`test_ml5_capture.py`](test_ml5_capture.py) — Mistral 5 Nano MXFP4 忠実 PyTorch/Triton 採取エンジン（GB10 SM121 等で動作）と数学的一致性テスト
- [`analyze_routing_map.py`](analyze_routing_map.py) — `route_map.py` 出力から holdout カバレッジ曲線・VRAM 見積もり・候補 JSON を生成
- [`build_corpus.py`](build_corpus.py) / [`enrich_tools.py`](enrich_tools.py) — 公開データセットからの 536K トークン多ドメインコーパス構築スクリプト
- [`CAPTURE_JA.md`](CAPTURE_JA.md) / [`KIT_README.md`](KIT_README.md) — 採取仕様書・キット原仕様

---

## 検証・再集計コマンド

```bash
# キット＆採取エンジンの単体テスト
python -m unittest -v test_route_map.py test_ml5_capture.py

# 採取済みマニフェストからの再集計例
python route_map.py manifest_all.jsonl results_new --experts 512 --top-k 10 --low-hits 100
```

## ライセンス

Apache License 2.0（[`LICENSE`](LICENSE) 参照）。実測対象チェックポイントのライセンスは `mistralai/NemoChonk-Nano-95B-A7B-Preview` の公式ライセンスに従います。
