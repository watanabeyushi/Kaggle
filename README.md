# Kaggle — コンペ挑戦ログ

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competitions-20BEFF.svg)](https://www.kaggle.com/)

> Kaggle コンペの挑戦ログ。画像・表形式・行動予測・ゲームエージェントなど、課題ごとのノート・モデル・改善履歴を収録。

## 概要

機械学習・深層学習をコンペ制約の中で提出可能な形まで落とすための作業リポジトリ。  
手法選定と修正内容を Markdown・コードで追跡できるようにしている。

## 取り組み

| ディレクトリ | 課題タイプ | 見どころ |
|:--|:--|:--|
| `MABe-mouse/` | マウス行動予測 | 1D-CNN、特徴量設計、改善ログ |
| `CSIROBiomass/` | 画像ベース推定 | EfficientNet / DINOv2、解説ノート |
| `japan-ai-cup/` | 表形式 | XGBoost、アンサンブル、特徴量設計 |
| `Pokemon/` | Pokémon TCG エージェント | ルールベース、提出パイプライン |
| `Orbit-Wars/` | RTS 風エージェント | 戦略エージェント v1〜v3 |
| `ROGII/` | 時系列・信号 | EDA、実験ノート、改善計画 |

## 技術スタック

| カテゴリ | 技術 |
|:--|:--|
| 言語 | Python |
| ML / DL | PyTorch / XGBoost / scikit-learn |
| CV | EfficientNet / DINOv2 / CNN |
| 実験 | Jupyter Notebook / Markdown ログ |
| エージェント | ルールベース / ゲーム環境 API |

## 構成

```
Kaggle/
├── MABe-mouse/
├── CSIROBiomass/
├── japan-ai-cup/
├── Pokemon/
├── Orbit-Wars/
└── ROGII/
```

各ディレクトリの README または解説 Markdown から読む。

## はじめ方

### 前提条件

- Python 3.x
- コンペに応じて Kaggle Notebook / GPU、公式データセット

### セットアップ例

```bash
git clone https://github.com/watanabeyushi/Kaggle.git
cd Kaggle

python -m venv .venv
.venv\Scripts\activate
pip install -r Pokemon/requirements.txt
```

学習済み重み・生データは原則 Git 管理外。Kaggle 実行時は各ノートの Input 手順を確認すること。

## 関連リポジトリ

| リポジトリ | 役割 |
|:--|:--|
| [Study](https://github.com/watanabeyushi/Study) | 基礎学習ノート |
| [seminar](https://github.com/watanabeyushi/seminar) | 生成モデル理論のゼミ資料 |

## ライセンス

オリジナルコード・解説・実験メモは [MIT License](LICENSE)。  
公式データ・サンプルコードは Kaggle / 主催者の利用条件に従う。
