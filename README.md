# Modification of Kolmogorov-Arnold Transformer

English | [繁體中文](README.zh-TW.md)

2025 · PyTorch · Image classification · Group project

We tried to improve the Kolmogorov-Arnold Transformer (KAT) for image classification in three ways: adding local feature extraction, replacing the base function of GR-KAN, and extending the rational activation with a gated polynomial branch. The full write-up is in the [report](reports/2025CV_Final_Report.pdf).

![Dynamic convolution beside self-attention, and the accuracy with and without it](assets/kat.svg)

## Results

| Dataset | Model | Top-1 accuracy | Notes |
|---|---|---:|---|
| CIFAR-10 | KAT-Tiny | 79.27% | Baseline, T4, 40 epochs |
| CIFAR-10 | KAT-Tiny + DynConv | 87.88% | +8.61 points over the baseline |
| CIFAR-10 | KAT-Tiny + DynConv + RGPB | 88.11–88.15% | Best result |
| CIFAR-100 | KAT-Tiny + DynConv | 47.69% | |
| FashionMNIST | KAT-Tiny + DynConv + RGPB | 91.32% | |
| SVHN | KAT-Tiny + DynConv + RGPB | 96.98% | |

The experiments ran on different GPUs with different training settings, so compare scores only within the same setting.

## Method

### Baseline: KAT-Tiny

Each block applies self-attention and then a GR-KAN channel mixer, both with LayerNorm and a residual connection. GR-KAN uses a rational function as its activation.

### Dynamic convolution

A depthwise convolution branch runs in parallel with self-attention, and the two outputs are added to the residual. Attention captures global interactions and the convolution captures local structure. A small KAN router with a rational activation looks at the pooled features and decides how to mix the expert kernels for each image.

### Other base functions

We replaced the rational base function of GR-KAN with RBF, Mish, Snake, Sine-Fourier and GELU.

### RGPB: Rational Gated Polynomial Base

RGPB adds a gated polynomial branch to the rational base:

```text
base(x) = P(x) / (1 + |Q(x)|)
poly(x) = sum_k c_k x^k
RGPB(x) = base(x) + alpha * sigmoid(g) * poly(x)
```

`alpha` is a warm-start coefficient. It keeps early training close to the original GR-KAN and brings in the polynomial branch gradually.

## Usage

Install `torch` and `torchvision` for your CUDA version from the [PyTorch site](https://pytorch.org/get-started/locally/) first. We tested with `torch==2.9.1+cu128`.

```bash
git clone https://github.com/Yuann4/modification-of-kolmogorov-arnold-transformer.git
cd modification-of-kolmogorov-arnold-transformer
pip install -r requirements.txt
python smoke_test.py
```

`smoke_test.py` runs 66 checks without downloading a dataset, from imports to a short training and evaluation loop. Use `--quick` to stop after the forward pass, or `--syntax-only` for the fastest check.

Training scripts are in `scripts/classification/`:

| | Baseline | With dynamic convolution |
|---|---|---|
| Minimal run | `kat_baseline_minimal.py` | `kat_dynamic_minimal.py` |
| CIFAR-10 | `kat_baseline_cifar10.py` | `kat_dynamic_cifar10.py` |
| FashionMNIST | `kat_baseline_fashionmnist.py` | `kat_dynamic_fashionmnist.py` |

```bash
python scripts/classification/kat_dynamic_cifar10.py
```

## Code structure

```text
src/kat/
  activations.py     RationalGroupActivation (GR-KAN)
  layers.py          GRKANLayer
  dynamic_conv.py    KANDynamicConv2d
  blocks.py          KATBlock, with the use_dynamic_conv flag
  model.py           PatchEmbed, KATModel
  data.py            SyntheticDataset
scripts/classification/   training scripts
configs/classification/   experiment settings
reports/                  final report
```

Runs are named `cls_<dataset>_<model>_<variant>_<run-id>`, for example `cls_cifar10_kat_tiny_dynconv_run01`.

## Limitations and next steps

- Some hyperparameters are hard-coded in the scripts. Next: command-line arguments or config loading.
- Seeds are not handled the same way in every script.
- No pretrained checkpoints or experiment logs are provided yet.
- Only classification is covered.

## References

The work builds on Kolmogorov-Arnold Networks, the Kolmogorov-Arnold Transformer, Dynamic Convolution and LCNet. The full bibliography is in the [report](reports/2025CV_Final_Report.pdf).
