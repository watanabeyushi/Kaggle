# D05 Experiment Progress

実験結果・Public LB・次アクションの一覧。値が確定したら追記する。

## スコア表

| ID | 内容 | CV (BA) | Public LB | 備考 |
| --- | --- | --- | --- | --- |
| B01 | TF-IDF + Logistic (GroupKFold) | — | — | starter 相当 |
| — | — | — | — | — |

## 次に試すこと

1. EDA: 長さ分布、タイポ特徴（quotes / em-dash）、クラスバランス
2. Baseline 提出で parquet・ラベル文字列を確定
3. Frozen embedding（小さめ）で sibling 混同の変化を見る

## メモ

- CV は必ず `prompt_id` グループ。できればプロンプトあたり少数サンプルの stress CV も記録する
- Public 比率への合わせ込みは Private リスクとして別枠で管理する
