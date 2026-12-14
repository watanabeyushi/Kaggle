# D01 Competition Notes — Name That LLM

公式 Overview（2026-12-14 閲覧）と公開情報の要約。

## タスク

- 短文（約 40–250 語）から、著者モデルを 18 クラス分類
- テストのプロンプトは train に出現しない
- Code competition: Notebook 再実行で hidden test（約 4,000）を採点

## タイムライン

| 日付 (UTC) | 内容 |
| --- | --- |
| 2026-10-14 | Start |
| 2027-01-06 | Entry / Team merger deadline |
| 2027-01-13 | Final submission deadline |

## 評価

- Balanced Accuracy（18 モデルの per-class recall 平均）
- Public / Private でモデル混在が異なる

## データ

| ファイル | メモ |
| --- | --- |
| `train.csv` | 2,699 rows / 150 prompts / `id, prompt_id, text, model` |
| `test.csv` | 対話時はサンプル数行。提出時は hidden 全量 |
| `sample_submission.parquet` | `id, model` |

入力パス（Kaggle）: `/kaggle/input/competitions/name-that-llm/`

## 提出

- ファイル名: `submission.parquet`
- 列: `id`, `model`（null・重複・未知ラベル禁止）
- Internet OFF、CPU/GPU ≤ 9h
- 公開外部データ・事前学習モデルは可（ルール確認）

## 着手チェックリスト

- [ ] ルール受諾・データ取得 → `input/raw/`
- [ ] GroupKFold ベースの metric 関数を固定
- [ ] Starter 相当（TF-IDF）で提出 1 回
- [ ] 混同行列で sibling ペアを把握
- [ ] 外部 pool / 公開重みのライセンス確認
