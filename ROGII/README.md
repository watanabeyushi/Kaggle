# ROGII notebook index

ROGII - Wellbore Geology Prediction の調査・モデル・比較実験を、役割別の ID で整理した索引です。

## ID の読み方

- `D`: Document。調査メモ、設計、進捗記録
- `E`: EDA。データ理解と独立した探索パイプライン
- `B`: Baseline。比較基準となるモデル
- `X`: Experiment。baseline から派生した比較実験
- `F`: Final candidate。固定条件で再現できた提出候補

番号は同じ分類内での概ねの作成・比較順です。Public LB の最高値だけで `F` を決めず、再現性も考慮しています。

## 最初に読むファイル

1. [`D05_experiment_progress.md`](00_docs/D05_experiment_progress.md): 実験結果と Public LB の一覧
2. [`D02_baseline_summary.md`](00_docs/D02_baseline_summary.md): 基準モデルの仕組み
3. [`B01_feature_rich_baseline.ipynb`](02_baseline/B01_feature_rich_baseline.ipynb): モデル実装本体
4. [`F01_confidence_wpf_fixed_reproduce.ipynb`](04_final/F01_confidence_wpf_fixed_reproduce.ipynb): 安定した提出候補
5. [`E03_wiggle_oracle_analysis.ipynb`](01_eda/E03_wiggle_oracle_analysis.ipynb): trajectory wiggle 仮説のoracle検証
6. [`F02_trend_wiggle_decomposition.ipynb`](04_final/F02_trend_wiggle_decomposition.ipynb): 失敗したtrend/wiggle分解実験
7. [`D01_eda_notes.md`](00_docs/D01_eda_notes.md): データと課題の概要

## 00_docs

- `D01_eda_notes.md`: スターター EDA と leakage-aware pipeline の調査結果
- `D02_baseline_summary.md`: feature-rich baseline の日本語要約
- `D03_model_improvement_notes.md`: validation・特徴量・後処理の改善設計
- `D04_implementation_plan.md`: 改善作業の実装計画
- `D05_experiment_progress.md`: ablation 結果、Public LB、次の候補

## 01_eda

- `E01_eda_starter.ipynb`: データ構造、欠損位置、TVT、GR、Typewell の基礎 EDA
- `E02_leakage_aware_pipeline.ipynb`: リーク管理、GroupKFold、HGB/LGBM、提出生成まで含む独立系統
- `E03_wiggle_oracle_analysis.ipynb`: 複数の平滑化窓で `highpass(TVT)` と `-highpass(Z)` を比較し、free-wiggle仮説を提出前に検証

## 02_baseline

- `B01_feature_rich_baseline.ipynb`: PF・beam・NCC・DTW・formation 特徴と CatBoost/LightGBM/Ridge を組み合わせた比較基準

## 03_experiments

- `X01_all_in_one_v1.ipynb`: fold-safe、診断、adaptive 後処理を一括導入した版。Public LB 10.212
- `X02_ridge_stack_only.ipynb`: 後処理なしの Ridge stack。Public LB 10.275
- `X03_fixed_wpf_postprocess.ipynb`: 固定 `w_pf` 後処理の baseline 再現
- `X04_adaptive_postprocess_only.ipynb`: adaptive postprocess。Public LB 9.984
- `X05_adaptive_smoothing_only.ipynb`: adaptive smoothing。Public LB 10.011
- `X06_confidence_wpf_only.ipynb`: confidence-based `w_pf`。最高記録 9.839 だが再実行で変動
- `X07_adaptive_postprocess_no_clip.ipynb`: adaptive postprocess、clip・smoothing なし
- `X08_confidence_wpf_adaptive_no_clip.ipynb`: confidence `w_pf` と adaptive 処理、clip なし
- `X09_confidence_wpf_adaptive_smoothing.ipynb`: confidence `w_pf` と adaptive smoothing
- `X10_confidence_wpf_fixed_params.ipynb`: 9.839 run の固定 params。Public LB 10.112
- `X11_confidence_wpf_fixed_no_clip.ipynb`: 固定 params、clip・smoothing なし
- `X12_confidence_wpf_fixed_adaptive_smoothing.ipynb`: 固定 params と adaptive smoothing
- `X13_adaptive_postprocess_fixed_no_clip.ipynb`: adaptive 構造、固定 params、clip・smoothing なし
- `X14_highpass_wiggle_target_ablation.ipynb`: E03で確定した窓1001のanchored `-highpass(Z)`を使い、original/adjusted targetを同一LightGBM・特徴量・foldで比較
- `X15_wiggle_residual_calibration.ipynb`: X14 original OOF残差に残るwiggleを、discoveryで推定した単一係数でconfirmation評価する再学習なし診断

## 04_final

- `F01_confidence_wpf_fixed_reproduce.ipynb`: confidence-based `w_pf` の固定再現版。Public LB 9.932
- `F02_trend_wiggle_decomposition.ipynb`: `-delta(Z)`全体をwiggleとして扱った失敗実験。OOF 14.655、Public LB 11.810。直接の再利用はしない

## 系譜

```text
E01 EDA starter
├─ E02 leakage-aware pipeline（独立系統）
├─ E03 wiggle oracle analysis（仮説検証）
└─ B01 feature-rich baseline
   ├─ X01 all-in-one
   ├─ X02-X05 基本 ablation
   ├─ X06-X09 confidence/adaptive ablation
   ├─ X10-X13 固定 params ablation
   ├─ E03 → X14 high-pass wiggle target ablation → X15 residual calibration
   ├─ F01 fixed reproduce（安定提出候補）
   └─ F02 trend/wiggle decomposition（LB 11.810・不採用）
```

## 注意

- `X06` の 9.839 は最高記録ですが、再実行時の変動があり、安定した改善とは断定できません。
- `F01` は固定 params で 9.932 を再現したため提出候補に分類しています。
- `F02` では trajectory-only OOF が 107.49 となり、Z全体をfree wiggleとする仮説は棄却しました。
- `E03` は窓1001でconfirmation gateを通過しました。`X14` はその固定条件だけをtarget ablationとして検証します。
