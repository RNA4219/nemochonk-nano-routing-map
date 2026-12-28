# NemoChonk Expert Routing Map / 集計器

**採取済みの実トレースを検査・集計する道具です。NemoChonk実測データは同梱していません。** DGXや3090への接続、モデル取得、インストール、デーモン起動は行いません。

## 入力

Python 3.10+ / NumPy。ランタイムが返した論理Expert IDを、各リクエスト・フェーズごとに整数 `.npy` へ保存（軸は token × MoE layer × Top-K、512 Expertなら `uint16`）。`layer_ids` は推論器から確認した物理層番号を配列列順で指定し、軸位置を層番号と決め打ちしない。選択されないshared expertは別枠で、ここには混ぜない。Prefillとdecodeはランタイムが示す境界で分け、境界が不明なデータを推測で混ぜない。

1行に1観測のJSONL（以下は形式の例。層番号・トレースは架空）:

```json
{"trace_id":"sample-ja-001-prefill","npy":"ja-001-prefill.npy","phase":"prefill","domain":"ja","layer_ids":[3,8],"provenance":{"model_revision":"PINNED_MODEL_REVISION","runtime_revision":"PINNED_RUNTIME_GIT_SHA","run_id":"run-001","data_kind":"model_trace"}}
```

プロンプト本文や生成文は不要。一つの集計でモデル・ランタイム・run・層対応を混ぜない。合成fixtureは `data_kind: synthetic` と明記する。

```bash
python route_map.py manifest.jsonl output-new --experts 512 --top-k 10 --low-hits 100
python -m unittest -v
```

## 出力

* `expert_counts.tsv`: 全体／各フェーズ／各ドメイン／フェーズ×ドメインの各層・Expertごとの生ヒット数とルーティング比率。
* `expert_map.json`: 同じ集計、0観測と低頻度（1～しきい値）のIDs、マニフェスト行単位の累積カバレッジ。全層の総ルーティング数は tokens × 観測MoE層数 × Top-K と照合。0観測≠未使用。配置・枝刈りは自動適用しない。

## 最初の実測

対象モデルで2～3リクエストを収録し、冗長なpadding、speculation、prefix-cacheで再利用されたトークンなどを観測数に重複算入しない。MoE層・512 IDの範囲と各トークン各層10選択を確認してから、言語・コード・長文などを追加。分布が安定するまで観測を増やし、GPU配置の候補は別コーパスで検証する。キャッシュの時系列再生には集計表ではなく順序付き原トレースを使う。

vLLM本流の [Routed Experts Return](https://docs.vllm.ai/en/v0.33.0/training/routed_experts/) が入口候補。Mistralの [NemoChonk用フォーク](https://github.com/mistral/Mistral5-NemoChonk-Preview) での取得可否・フェーズ境界はここでは未検証。
