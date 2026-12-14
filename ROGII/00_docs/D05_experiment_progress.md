# ROGII 進捗報告資料

## 1. 目的

ROGII Wellbore Geology Prediction では、水平坑井の未知区間に対する `TVT` を予測する。  
今回の実験では、[`B01_feature_rich_baseline.ipynb`](../02_baseline/B01_feature_rich_baseline.ipynb) を baseline として、モデル本体・stacking・後処理を段階的に変更し、Kaggle Public LB の RMSE がどう変化するかを確認した。

中心にした予測設計は、絶対 `TVT` を直接予測するのではなく、最後に既知だった `TVT_input` を anchor として、そこからの差分を予測する residual prediction である。

```text
target_delta = TVT - last_known_tvt
prediction  = last_known_tvt + predicted_delta
```

## 2. 実験結果

| 実験 | Public LB RMSE | baseline 差分 | 評価 |
|---|---:|---:|---|
| Confidence w_pf Only | 9.839 | -0.275 | 最大改善。ただし再実行で揺れあり |
| Confidence w_pf Fixed Reproduce | 9.932 | -0.182 | 固定 params で再現できた安定候補 |
| Adaptive Postprocess Only | 9.984 | -0.130 | 後処理の自由度追加が有効 |
| Adaptive Smoothing Only | 10.011 | -0.103 | smoothing 単独でも小幅改善 |
| Confidence w_pf Only | 10.046 | -0.068 | confidence weighting は概ね有効 |
| baseline | 10.114 | 0.000 | 比較基準 |
| Confidence w_pf Fixed Params | 10.112 | -0.002 | Kaggle version 差の疑い |
| Confidence w_pf 再実行 | 10.137 | +0.023 | Optuna 探索のブレを確認 |
| v1 fold-safe/adaptive 全部入り | 10.212 | +0.098 | 一括投入は悪化 |
| Ridge Stack Only | 10.275 | +0.161 | stack 単体は悪化 |

## 3. 何が効いたか

### 最も効果があったもの: confidence-based w_pf

固定の `w_pf` ではなく、井戸・行ごとの信頼度に応じて `model_delta` と `pf_delta` の混ぜ方を変える方針が最も良い結果を出した。

使った主な confidence 指標:

- `pf_ancc_std`: particle filter の不確実性
- `pfx_rmse`: prefix 区間での Typewell alignment の悪さ
- `gr_missing_scale`: `GR` 欠損の影響
- `spatial_scale`: 空間 prior の信頼度

9.839 を出した run の固定パラメータ:

```python
best_pp_params = {
    "alpha": 0.99,
    "tau": 115,
    "w_pf": 0.02664085453513666,
    "pf_std_scale": 0.001022713827327233,
    "pfx_rmse_scale": 0.3576194933500251,
    "gr_missing_scale": 1.4527449645308703,
    "spatial_scale": 0.48385285948248385,
}
```

この設定は `Confidence w_pf Fixed Reproduce` で 9.932 まで再現できており、現時点で最も有望な安定候補である。

### 有効だったもの: adaptive postprocess

`Adaptive Postprocess Only` は 9.984 まで改善した。  
これは、単純な固定 blend よりも、後処理側で井戸や行ごとの状態を見た方が Public LB に効くことを示している。

ただし、全部入り v1 は 10.212 まで悪化したため、adaptive postprocess は単独では有効でも、他の変更と混ぜると悪化する可能性がある。

### 小幅に有効だったもの: adaptive smoothing

`Adaptive Smoothing Only` は 10.011 で、baseline より 0.103 改善した。  
井戸ごとに予測系列を滑らかにする処理は有効だが、confidence-based w_pf と組み合わせた時にさらに伸びるかは追加検証が必要である。

## 4. 効果が薄かった、または悪化したもの

### Ridge Stack Only

`Ridge Stack Only` は 10.275 で悪化した。  
LightGBM / CatBoost の branch を Ridge で混ぜるだけでは、Public LB では改善しなかった。

この結果から、今回の改善余地はモデル本体の stack よりも、`last_known_tvt` anchor に対する後処理側にあると考えられる。

### v1 全部入り

`v1 fold-safe/adaptive 全部入り` は 10.212 で悪化した。  
fold-safe 特徴量、adaptive postprocess、clipping、adaptive smoothing などを一括で入れると、個別には効く要素があっても相互作用で悪化する可能性がある。

そのため、今後も一括投入ではなく ablation で一つずつ足す方針がよい。

## 5. 現時点の結論

今回の実験から言えることは次の通り。

1. スコア改善には、モデル本体より後処理が効いている。
2. 特に `confidence-based w_pf` が最も有望。
3. `adaptive postprocess` と `adaptive smoothing` も改善効果がある。
4. `Ridge stack only` と全部入り v1 は悪化した。
5. Optuna の探索結果は Public LB 上で大きくブレるため、良かった run の params を固定する必要がある。

## 6. 次にやるべきこと

### 優先 1: `Fixed Reproduce` を正本にする

`Confidence w_pf Fixed Reproduce` は 9.932 で、固定パラメータ版としては最も良い。  
今後はこれを次の比較基準にする。

### 優先 2: `Fixed Reproduce` と `Fixed Params` の Kaggle version 差を確認

ローカル上では実装差はほぼなく、差分は `VARIANT_SCORE_NAME` 程度だった。  
それにもかかわらず Kaggle では 9.932 と 10.112 の差が出たため、古い notebook version を提出した可能性が高い。

確認すること:

- Kaggle 上で `study.optimize` が走っていないか
- 固定 params がログに出ているか
- `submission.csv` がモデル予測で上書きされているか

### 優先 3: 固定 params で追加 ablation を試す

作成済みの固定提出候補:

- [`F01_confidence_wpf_fixed_reproduce.ipynb`](../04_final/F01_confidence_wpf_fixed_reproduce.ipynb)
- [`X12_confidence_wpf_fixed_adaptive_smoothing.ipynb`](../03_experiments/X12_confidence_wpf_fixed_adaptive_smoothing.ipynb)
- [`X11_confidence_wpf_fixed_no_clip.ipynb`](../03_experiments/X11_confidence_wpf_fixed_no_clip.ipynb)
- [`X13_adaptive_postprocess_fixed_no_clip.ipynb`](../03_experiments/X13_adaptive_postprocess_fixed_no_clip.ipynb)

まずは `fixed-reproduce` を正本として再提出し、その後 `fixed-adaptive-smoothing` を比較する。

## 7. 報告会での要点

報告では次の順で説明すると分かりやすい。

1. baseline は 10.114。
2. stack 単体や全部入り v1 は悪化した。
3. 後処理系は明確に改善した。
4. 最も良かったのは `confidence-based w_pf` の 9.839。
5. ただし Optuna のブレがあり、固定 params 版では 9.932 まで再現。
6. 次は `Fixed Reproduce` を正本にして、smoothing や no-clip 版を比較する。

## 8. まとめ

今回の改善で最も重要だった発見は、`TVT` 予測ではモデル出力をそのまま使うより、井戸・行ごとの信頼度に応じて `pf_ancc` や model delta を調整する後処理が効くという点である。

今後は新しいモデルを増やすより、`confidence-based w_pf` を安定再現できる形に固定し、その上で smoothing や clipping の有無を小さく比較していく。

## 9. Working Note Award の知見を取り入れた次候補

新しい提出候補として [`F02_trend_wiggle_decomposition.ipynb`](../04_final/F02_trend_wiggle_decomposition.ipynb) を追加した。

F02 は trajectory 由来の高周波変動をモデルに学習させず、次の恒等式で既知成分として扱う。

```text
TVT = (TVT + Z) - Z

trend_target = (TVT + Z) - (last_known_tvt + last_known_z)
prediction   = last_known_tvt + predicted_trend_target - (Z - last_known_z)
```

主な変更:

- 学習対象を full TVT delta から低周波の `delta(TVT + Z)` へ変更
- Savitzky-Golay は最終 TVT ではなく trend delta のみに適用
- trajectory wiggle `-delta(Z)` は平滑化せず最終段で厳密に復元
- 旧モデルは target が異なるため再利用せず、既存 feature artifact のみ再利用
- Public LB を使わず、cross-fit OOF 上で raw / trend smoothing / no-op 候補を選択
- validation fold 間参照の疑いがある formation / dense / spatial 特徴を学習対象から除外
- 厳密な nested stacking を避け、honest OOF が最良の単一 base model を採用
- F02 は実行環境を自動判定し、CUDA が利用可能なら CatBoost、CUDA driver が非互換なら LightGBM CPU 1モデル・3foldを使用
- anchor、trajectory-only、oracle datum、oracle linear trend、row-shuffle、spatial near/far を診断として記録

Kaggle 実行結果:

- OOF: 14.655
- Public LB: 11.810
- trajectory-only OOF: 107.495
- oracle datum: 54.219
- oracle linear trend: 5.964
- spatial near / far RMSE: 10.705 / 20.217

`-delta(Z)` 全体を free wiggle とする設計は不採用とする。`delta(TVT + Z)` の標準偏差が 106.30 まで増え、低周波 trend を簡単にする変換になっていなかった。一方、oracle linear trend が 5.964 であることから、datum 単独よりも井戸ごとの slope 推定が主要課題だと分かった。

## 10. E03: high-frequency wiggle の事前検証

次の提出モデルを作る前に、[`E03_wiggle_oracle_analysis.ipynb`](../01_eda/E03_wiggle_oracle_analysis.ipynb) で free-wiggle 仮説だけを検証する。

実施内容:

- Savitzky-Golay 窓 `51 / 101 / 251 / 501 / 1001`
- train tail 上で `highpass(TVT)` と `-highpass(Z)` を比較
- trajectory wiggle と zero-wiggle のRMSEを比較
- pooled correlation、井戸中央値、井戸勝率、anchor後RMSEを記録
- 井戸を決定論的に discovery / confirmation へ分割し、窓選択と最終判定を分離
- discoveryでは絶対改善量が最大の窓を選び、confirmationでoracle RMSEとanchor後RMSEが2.0以下、絶対改善0.10以上、相対改善10%以上、井戸勝率60%以上、相関0.5以上、入力全井戸に対するカバレッジ95%以上を暫定ゲートに設定

実行結果では discovery が窓1001を選択し、confirmation gateを通過した。confirmationでは zero-wiggle RMSE 1.0393 に対し trajectory-wiggle RMSE 0.6468、絶対改善 0.3925、相対改善 37.77%、anchor後RMSE 0.9203、pooled correlation 0.7856、井戸勝率 94.75% だった。

## 11. X14: high-pass wiggle target ablation

E03の結果を受け、[`X14_highpass_wiggle_target_ablation.ipynb`](../03_experiments/X14_highpass_wiggle_target_ablation.ipynb) を追加した。

```text
free_wiggle    = -(highpass_1001(Z) - highpass_1001(Z)_at_anchor)
adjusted_target = (TVT - last_known_tvt) - free_wiggle
prediction      = last_known_tvt + predicted_adjusted_target + free_wiggle
```

比較条件を揃えるため、original targetとadjusted targetは同じ全特徴量、同じ3-fold GroupKFold、同じLightGBM CPUパラメータで学習する。採用ゲートはPublic LBを使わず、adjustedのOOF改善が0.05以上、3fold中2fold以上で改善、井戸勝率55%以上とした。両候補CSVを保存し、`submission.csv`にはOOFゲートで選ばれた方だけを書き出す。

実行結果はoriginal OOF 10.7449、adjusted OOF 10.8139で、adjustedは0.0690悪化した。改善は3fold中1fold、井戸勝率50.71%でゲート不通過となった。E03のoracle上ではtrajectory wiggleが有効でも、hard target分解は実モデルを改善しない。

## 12. X15: wiggle residual calibration

hard target分解を棄却した後の最終診断として、[`X15_wiggle_residual_calibration.ipynb`](../03_experiments/X15_wiggle_residual_calibration.ipynb) を追加した。X14のoriginal-target OOFを再利用するため、モデル再学習は行わない。

```text
residual  = true_target - original_oof
alpha     = dot(free_wiggle, residual) / dot(free_wiggle, free_wiggle)
corrected = original_oof + alpha * free_wiggle
```

`alpha`はSHA1 discovery井戸だけで推定し、confirmation井戸で一度だけ評価する。confirmation pooled gain 0.02以上、井戸勝率55%以上、井戸bootstrap平均改善の95%区間下限が0より大きいことなどを採用条件とする。X15は診断ファイルだけを保存し、`submission.csv`は生成しない。
