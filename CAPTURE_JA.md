# NemoChonk Nano: ルーティング実測の採取手順
**この資料は採取仕様であり、NemoChonkの実測データではありません。**

1. DGX Spark上で既存のNemoChonk Nano実行環境と空きメモリを確認。モデルのリビジョン、重みの形式、ランタイムのコミット、バックエンドを固定する。現行Qwen/DeepSeekサービスの停止や更新はしない。別プロセス分の余裕がない場合は採取保留。実行環境がない場合、勝手にインストールやモデル再取得を行わない。
2. Mistralの対応フォークで、既存のrouted-expert出力が当該モデル・カーネルでも有効か短い2入力で確認する。未対応ならルーターが実際に選択した最終top-k IDを採取側で記録する。shared ExpertとMTPは本体の集計から除外。物理IDへ再配置するバックエンドでは、論理IDが取れていることを確認する。重みそのものは変更しない。
3. 軸は [観測トークン, 実MoE層, top-k]、論理Expert IDは0–511、top-kは10。同一トークン同一層で10 IDは重複しない。実層IDはランタイムから取得し、dense層や未観測行を空埋めして数えない。prefillとdecode、ドメイン、開発用とholdoutを分ける。MTPを使う場合は別ランとして比較する。
4. パイロットは日本語・コード・英語/数学の3レーン。各レーン約1万入力トークンを目安にして、decodeは別集計。再利用されたキャッシュ区間を新規ルーティングとして数えない。生成APIによっては末尾の生成トークンがまだforwardされていないので、応答のtoken数を分母にせず、観測済み行数を数える。各層の合計が観測トークン×10と一致することを確認する。
5. その後、本採取は50万入力トークン級を目安に拡張。入力テキスト、生成本文、鍵は配布物に入れず、データセットの版とハッシュを残す。0件は「このコーパスで未観測」であって、不要Expertの断定ではない。
6. 将来GSQ-RCOが出たら同じ入力を別ランで採取する。元版の順位は初期候補に使えるが、量子化後のルーティングの一致は仮定しない。配置の最終決定は対象ランタイムのVRAM・遅延実測で行う。

一次資料:
- 参考実測地図: https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781
- Mistral公式フォーク: https://github.com/mistral/Mistral5-NemoChonk-Preview
- vLLMのrouted-expert出力仕様: https://docs.vllm.ai/en/v0.33.0/training/routed_experts/
- 対応をうたうフラグが全MoEカーネルで有効とは限らない例: https://github.com/vllm-project/vllm/issues/44116

## 同梱ツール
Python 3 + NumPy。モデル・入力コーパス同梱なし。実測接続前に使うのは、実測ログを集計する部分のみ。

- `unpack_vllm.py response.json trace01/ --layer-ids 1,3,...`: バージョン文書どおりのbase64 .npyを返す非ストリーミングvLLM互換応答向け。1,3は例で、実際のMoE層番号は要確認。ログはローカルのみ。
- `route_map.py manifest.jsonl results/`: レーン別・全体のヒット数をTSVとJSONへ。実測用マニフェストは、非空のphaseごとに次の形の1行を書く。1,3は例。

```json
{"phase":"prefill","domain":"ja","trace_id":"ja-0001-prefill","npy":"trace01/prefill.npy","layer_ids":[1,3],"provenance":{"model_revision":"PINNED_REVISION","runtime_revision":"PINNED_RUNTIME","run_id":"nemo-nano-mxfp4-01","data_kind":"model_trace"}}
```

マップは重みの配置案そのものではない。後でファイル上の重みサイズと組み合わせ、未使用のVRAM予算に対するルーティングカバー率を見積もる。
