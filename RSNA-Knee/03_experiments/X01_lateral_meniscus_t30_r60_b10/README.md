# X01 — 外側半月板にも T30/R60/bag10

比較基準: `B01`（公開 0.937。内側半月板だけ overlay）

## 仮説

`public0033_bag_raw.csv` には内側・外側の両列がある。B01 は内側だけ
`0.30 Transformer + 0.60 Raptor + 0.10 bag` に差し替えた。外側も同じ弱ラベル穴なら、同じ mix が +0.001 級で効く。

単調変換や温度スケールは AUC を変えないので、やっていない。

## 変えた列

| 列 | B01 | X01 |
|---|---|---|
| Medial Meniscus | T30/R60/B10 | 同じ |
| Lateral Meniscus | 0.936 parent のまま | T30/R60/B10 |
| 他10列 | parent | parent |

## 提出

1. Kaggle で New Notebook、または `kaggle kernels push` 後に **GPU T4 x2 / Internet off**
2. Save & Run All
3. Output → Submit
4. Public LB を B01 の 0.937 と比較

CLI 1.7 の push は P100 になり落ちる。T4 は UI で指定する。

## 判定

- **採用**: LB が 0.937 を安定して上回る
- **棄却**: 同等以下。袋の外側列は使わない
- 次候補: effusion / fracture 用の別 ranker（この bag には無い）
