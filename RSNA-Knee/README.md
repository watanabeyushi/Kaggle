# RSNA-Knee notebook index

[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) の調査・モデル・比較実験を、役割別の ID で整理した索引です。

Kaggle slug: `rsna-knee-abnormality-detection`

## ID の読み方

- `D`: Document。調査メモ、設計、進捗記録
- `E`: EDA。データ理解と独立した探索パイプライン
- `B`: Baseline。比較基準となるモデル
- `X`: Experiment。baseline から派生した比較実験
- `F`: Final candidate。固定条件で再現できた提出候補

番号は同じ分類内での概ねの作成・比較順です。Public LB の最高値だけで `F` を決めず、再現性も考慮しています。

## 最初に読むファイル

1. [`D01_competition_notes.md`](00_docs/D01_competition_notes.md): コンペ概要・評価・日程
2. [`D02_experiment_plan.md`](00_docs/D02_experiment_plan.md): 0.937 からの実験一覧
3. [`B01_0937_weak_label_dinov2_meniscus`](02_baseline/B01_0937_weak_label_dinov2_meniscus/): 公開ノート 0.937
4. [`X01_lateral_meniscus_t30_r60_b10`](03_experiments/X01_lateral_meniscus_t30_r60_b10/): 外側半月板にも同じ bag overlay
5. [`X02_medial_bag20`](03_experiments/X02_medial_bag20/): 内側 bag 0.10→0.20

## 00_docs

- `D01_competition_notes.md`: タスク、12 ラベル、評価指標、日程のメモ
- `D02_experiment_plan.md`: B01 を基準にしたスコア実験の一覧

## 01_eda

（未着手）

## 02_baseline

- `B01_0937_weak_label_dinov2_meniscus/`: 公開ノート [renta0426/rsna-knee-0-937-weak-label-dinov2-meniscus-resid](https://www.kaggle.com/code/renta0426/rsna-knee-0-937-weak-label-dinov2-meniscus-resid) のコピー。Kaggle Kernel として push / 提出する

## 03_experiments

- `X01_lateral_meniscus_t30_r60_b10/`: B01 に加え、外側半月板も T30/R60/bag10。採点待ち
- `X02_medial_bag20/`: 内側半月板だけ bag 0.20。X01 とは独立。未提出

## 04_final

（未着手）

## ディレクトリ構成

```text
RSNA-Knee/
├─ README.md
├─ .gitignore
├─ 00_docs/              # 調査メモ・設計
├─ 01_eda/               # EDA ノートブック
├─ 02_baseline/          # 比較基準モデル
├─ 03_experiments/       # ablation・派生実験
├─ 04_final/             # 提出候補
├─ input/raw/            # ローカルデータ（git 管理外）
├─ sample_code/          # 公開ノート原本（原則編集しない）
├─ src/                  # 共通コード
└─ outputs/              # 提出物・ログ（git 管理外）
```

## データ取得

コンペ規則をサイトで承諾したうえで:

```bash
kaggle competitions download rsna-knee-abnormality-detection -p RSNA-Knee/input/raw
```

または Python:

```python
import kagglehub
path = kagglehub.competition_download("rsna-knee-abnormality-detection")
```
