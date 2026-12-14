# D04 Implementation Plan

## Phase 0 — セットアップ

1. ルール受諾、データ取得 → `input/raw/`
2. HTML / D01 を読み、評価と制約を固定
3. `B01` で提出パイプラインを通す

## Phase 1 — 理解

1. `E01` で分布・タイポ・プロンプト構造
2. OOF 混同行列で sibling ペアを列挙
3. GroupKFold vs random split の CV 差を実測（leakage audit）

## Phase 2 — 表現強化

1. Frozen embedding + 線形頭
2. （任意）外部公開 pool の品質確認
3. LoRA / two-stage を小さく試す

## Phase 3 — 統合

1. OOF log-prob ブレンド
2. centering / Sinkhorn は弱めに ablation
3. 最終2本: 最良 CV と後処理控えめ

## 提出前チェック

- [ ] Internet OFF で再現
- [ ] 9h 以内
- [ ] ラベル文字列が 18 語彙と完全一致
- [ ] `submission.parquet` の id 完全一致・重複なし
