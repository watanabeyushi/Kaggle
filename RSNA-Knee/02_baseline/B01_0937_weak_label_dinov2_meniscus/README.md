# B01 — 公開 0.937 ノートの提出用コピー

原本: [renta0426/rsna-knee-0-937-weak-label-dinov2-meniscus-resid](https://www.kaggle.com/code/renta0426/rsna-knee-0-937-weak-label-dinov2-meniscus-resid)

このコンペは **Notebook 提出** です。CSV を直接 upload できません。

Kaggle 上の自分のコピー:

https://www.kaggle.com/code/ocha4728/rsna-knee-0937-weak-label-dinov2-meniscus

## 注意（CLI 1.7.4.5）

`kaggle kernels push` は GPU を **P100** にしてしまう。このノートは T4 が必要で、P100 だと `cudaErrorNoKernelImageForDevice` で落ちる。

## 提出手順（Kaggle UI）

1. 上のノートを開く → **Edit**
2. 右の Settings:
   - Accelerator: **GPU T4 x2**
   - Internet: **Off**
3. **Save Version** → Save & Run All
4. 完了後、Viewer → Output → **Submit to Competition**

見える test は 3 行。採点時に hidden test へ差し替わる。
