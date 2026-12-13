# 改良 Kolmogorov-Arnold Transformer

[English](README.md) | 繁體中文

2025 · PyTorch · 影像分類 · 小組專案

我們從三個方向改良用於影像分類的 Kolmogorov-Arnold Transformer（KAT）：加入局部特徵擷取、替換 GR-KAN 的基底函數，以及在有理函數激活上加一條帶閘門的多項式分支。完整內容請見[報告](reports/2025CV_Final_Report.pdf)。

![動態卷積與自注意力並行的架構，以及加入前後的準確率](assets/kat.svg)

## 結果

| 資料集 | 模型 | Top-1 準確率 | 說明 |
|---|---|---:|---|
| CIFAR-10 | KAT-Tiny | 79.27% | 基準模型，T4，40 epochs |
| CIFAR-10 | KAT-Tiny + DynConv | 87.88% | 比基準模型高 8.61 個百分點 |
| CIFAR-10 | KAT-Tiny + DynConv + RGPB | 88.11–88.15% | 最佳結果 |
| CIFAR-100 | KAT-Tiny + DynConv | 47.69% | |
| FashionMNIST | KAT-Tiny + DynConv + RGPB | 91.32% | |
| SVHN | KAT-Tiny + DynConv + RGPB | 96.98% | |

各個實驗使用的 GPU 和訓練設定不同，只有設定相同的分數才能互相比較。

## 方法

### 基準模型：KAT-Tiny

每個區塊先做自注意力，再經過 GR-KAN 通道混合層，兩者都有 LayerNorm 和殘差連接。GR-KAN 使用有理函數作為激活函數。

### 動態卷積

一條深度卷積分支與自注意力並行，兩者的輸出一起加到殘差上。注意力負責全域的關聯，卷積負責局部結構。一個使用有理函數激活的小型 KAN 路由器，會根據池化後的特徵，決定每張影像如何混合多個專家卷積核。

### 其他基底函數

我們將 GR-KAN 的有理基底函數分別換成 RBF、Mish、Snake、Sine-Fourier 和 GELU。

### RGPB：有理閘控多項式基底

RGPB（Rational Gated Polynomial Base）在有理基底上加一條帶閘門的多項式分支：

```text
base(x) = P(x) / (1 + |Q(x)|)
poly(x) = sum_k c_k x^k
RGPB(x) = base(x) + alpha * sigmoid(g) * poly(x)
```

`alpha` 是暖啟動係數，讓訓練初期的行為接近原本的 GR-KAN，再逐漸引入多項式分支。

## 使用方式

請先到 [PyTorch 網站](https://pytorch.org/get-started/locally/)安裝符合 CUDA 版本的 `torch` 和 `torchvision`。我們使用 `torch==2.9.1+cu128` 測試。

```bash
git clone https://github.com/Yuann4/modification-of-kolmogorov-arnold-transformer.git
cd modification-of-kolmogorov-arnold-transformer
pip install -r requirements.txt
python smoke_test.py
```

`smoke_test.py` 不需要下載資料集，會執行 66 項檢查，從匯入模組到一小段訓練與評估流程。加上 `--quick` 只檢查到前向傳播為止，`--syntax-only` 則是最快的檢查。

訓練程式放在 `scripts/classification/`：

| | 基準模型 | 加入動態卷積 |
|---|---|---|
| 最小範例 | `kat_baseline_minimal.py` | `kat_dynamic_minimal.py` |
| CIFAR-10 | `kat_baseline_cifar10.py` | `kat_dynamic_cifar10.py` |
| FashionMNIST | `kat_baseline_fashionmnist.py` | `kat_dynamic_fashionmnist.py` |

```bash
python scripts/classification/kat_dynamic_cifar10.py
```

## 程式架構

```text
src/kat/
  activations.py     RationalGroupActivation（GR-KAN）
  layers.py          GRKANLayer
  dynamic_conv.py    KANDynamicConv2d
  blocks.py          KATBlock，以 use_dynamic_conv 開關動態卷積
  model.py           PatchEmbed、KATModel
  data.py            SyntheticDataset
scripts/classification/   訓練程式
configs/classification/   實驗設定
reports/                  完整報告
```

實驗名稱的格式為 `cls_<dataset>_<model>_<variant>_<run-id>`，例如 `cls_cifar10_kat_tiny_dynconv_run01`。

## 限制與下一步

- 部分超參數直接寫在程式裡，下一步是改用命令列參數或設定檔。
- 各個程式處理隨機種子的方式不一致。
- 尚未提供預訓練權重和實驗紀錄。
- 目前只涵蓋影像分類。

## 參考文獻

這個專案建立在 Kolmogorov-Arnold Networks、Kolmogorov-Arnold Transformer、Dynamic Convolution 和 LCNet 之上，完整的參考文獻請見[報告](reports/2025CV_Final_Report.pdf)。
