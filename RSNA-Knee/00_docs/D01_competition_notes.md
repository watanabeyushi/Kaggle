# RSNA Knee Abnormality Detection — コンペ概要

- コンペ: [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
- slug: `rsna-knee-abnormality-detection`
- 主催: Radiological Society of North America (RSNA)
- 種別: Research Code Competition
- 賞金総額: $77,000（Main Leaderboard + Efficiency Track）

## タスク

膝 MRI から、臨床上重要な **12 種類の異常** を検出する。RSNA AI Challenge として初めて、全検査に元の放射線レポートが付くため、画像とテキストの両方を学習に使える。

対象ラベル:

- ACL Tear
- MCL Tear
- Medial Meniscus Injury
- Lateral Meniscus Injury
- Medial Osteoarthritis
- Lateral Osteoarthritis
- Patellofemoral Osteoarthritis
- Joint Effusion
- Synovitis
- Baker's Cyst
- Bone Contusion
- Fracture

学習側のラベルは疎。Discussion 上では訓練検査が 4,400 件超、gold-standard は 58 件程度と報告されている。レポートから弱ラベルを作る方針が有力。

## 評価

12 ターゲットそれぞれについて予測スコアと実測の ROC-AUC を取り、その平均（macro-average ROC-AUC）。

提出形式の詳細はデータページと `sample_submission.csv` を確認する。

## 日程

| 日付 | 内容 |
|------|------|
| 2026-07-30 | Start |
| 2026-10-15 | Entry Deadline / Team Merger Deadline |
| 2026-10-22 | Final Submission Deadline |
| 2026-11-05 | Winners' Requirement Deadline（学習コード・動画・手法説明） |

## 次の作業

- B01 を T4×2 で提出し、基準スコアを `D02` に書く
- X01 を同じ条件で提出し、外側半月板 overlay の差を見る
