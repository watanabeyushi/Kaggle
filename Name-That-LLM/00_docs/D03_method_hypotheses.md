# D03 Method Hypotheses

効果的と見られる仮説。実験で検証する。

## H1: トピック漏洩が CV を膨らませる

- 対策: GroupKFold、fold 内のみの特徴学習
- 期待: LB と相関する現実的な CV

## H2: ラボ間は表面特徴、sibling は深い表現が必要

- 表面: char/word n-gram、句読点、em-dash、引用符の形
- 深い: LoRA / frozen LLM hidden / sequence classifier
- 期待: 家族 BA は高く、残り誤差の大半が sibling

## H3: Prompt-centering は条件付きで有効

- クラスタサイズが大きいときスタイル残差が取りやすい
- 高スコア帯や小クラスタでは過補正になりうる
- 期待: 弱めの補助ブランチとして効く / 単体強制は危険

## H4: 外部 pool + two-stage 学習が伸びしろ

- stage1: 公開追加データ
- stage2: 公式 2,699
- 注意: ラベル品質・ルーティング誤り・重複

## H5: 後処理は控えめが Private に強い

- Sinkhorn / Hungarian / 強い prior 合わせは Public 最適化になりやすい
- 最終2提出の一方は「後処理弱め」を残す
