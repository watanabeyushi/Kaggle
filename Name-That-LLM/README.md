# Name That LLM

[Kaggle: Name That LLM](https://www.kaggle.com/competitions/name-that-llm) — 18 frontier LLM の著者推定（authorship attribution）。

調査メモ・ベースライン・実験を、ROGII と同じ ID 規約で整理します。

## ID の読み方

- `D`: Document。調査メモ、設計、進捗記録
- `E`: EDA。データ理解とリーク監査
- `B`: Baseline。比較基準となるモデル
- `X`: Experiment。baseline から派生した比較実験
- `F`: Final candidate。固定条件で再現できた提出候補

## 最初に読むファイル

1. [`00_docs/competition_overview.html`](00_docs/competition_overview.html): コンペ概要・有効手法・議論の整理（HTML）
2. [`00_docs/D01_competition_notes.md`](00_docs/D01_competition_notes.md): 公式情報の要約と着手チェックリスト
3. [`00_docs/D05_experiment_progress.md`](00_docs/D05_experiment_progress.md): 実験結果と Public LB の一覧（追記用）

## フォルダ構成

```text
Name-That-LLM/
├── 00_docs/                 # 調査メモ・HTML・進捗
├── 01_eda/                  # EDA / leakage audit
├── 02_baseline/             # 基準モデル
├── 03_experiments/          # 比較実験
├── 04_final/                # 提出候補
├── input/raw/               # 公式データ（gitignore 想定）
├── outputs/
│   ├── submissions/         # submission.parquet
│   ├── oof/                 # out-of-fold 予測
│   └── models/              # 学習済み重み・LoRA
├── src/                     # 再利用モジュール
└── README.md
```

## 課題の要点（超要約）

- 入力: 40–250 語程度の短文。出力: 18 モデル名のいずれか
- 評価: **Balanced Accuracy**（クラスごとの recall の平均）
- 検証: **`prompt_id` の GroupKFold**（テストは未見プロンプト）
- 提出: Notebook で `submission.parquet`（internet off、≤ 9h）

## 注意

- Public / Private でモデル混在比率が違う。クラス比率合わせだけに賭けない
- Sibling（同ラボ内の兄弟モデル）の誤分類が主戦場
- CV と LB の乖離が起きやすい。OOF はリークのない評価にすること
