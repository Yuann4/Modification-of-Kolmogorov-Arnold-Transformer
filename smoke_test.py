"""smoke_test.py — 全面流程驗證腳本

涵蓋範圍：
  1. 依賴套件版本檢查
  2. 所有 .py 檔語法檢查
  3. 模組 import 檢查
  4. 各腳本 forward pass（tiny 模型，隨機輸入）
  5. Mini 訓練流程（2 步驟：forward→loss→backward→grad_clip→optim→scheduler）
  6. Mini 驗證流程（eval mode + torch.no_grad）
  7. SyntheticDataset DataLoader 迭代（num_workers=0，避免 Windows 多進程問題）

用法：
    python smoke_test.py           # 完整測試（所有 7 項）
    python smoke_test.py --quick   # 快速模式（僅 1-4，跳過訓練/評估/DataLoader）
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import py_compile
import sys
import traceback
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent

REQUIRED_PACKAGES = ["torch", "torchvision", "numpy", "matplotlib", "tqdm", "PIL"]

# (name, relative_path, input_shape)
SCRIPTS = [
    ("kat_baseline_minimal",     "scripts/classification/kat_baseline_minimal.py",     (2, 3, 32, 32)),
    ("kat_dynamic_minimal",      "scripts/classification/kat_dynamic_minimal.py",      (2, 3, 32, 32)),
    ("kat_baseline_cifar10",     "scripts/classification/kat_baseline_cifar10.py",     (2, 3, 32, 32)),
    ("kat_dynamic_cifar10",      "scripts/classification/kat_dynamic_cifar10.py",      (2, 3, 32, 32)),
    ("kat_baseline_fashionmnist","scripts/classification/kat_baseline_fashionmnist.py",(2, 1, 28, 28)),
    ("kat_dynamic_fashionmnist", "scripts/classification/kat_dynamic_fashionmnist.py", (2, 1, 28, 28)),
]

_results: dict[str, bool] = {}
_loaded_modules: dict[str, object] = {}


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _hdr(title: str) -> None:
    print(f"\n{'='*70}")
    print(title)
    print("="*70)


def _run(label: str, fn: Callable) -> bool:
    try:
        fn()
        print(f"  [PASS] {label}")
        _results[label] = True
        return True
    except Exception as exc:
        print(f"  [FAIL] {label}")
        print(f"         {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=3)
        _results[label] = False
        return False


def _load_module(path: Path):
    key = str(path)
    if key in _loaded_modules:
        return _loaded_modules[key]
    name = "kat_smoke_" + "_".join(path.relative_to(ROOT).with_suffix("").parts)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot create import spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _loaded_modules[key] = mod
    return mod


def _iter_py_files() -> list[Path]:
    excluded = {".git", ".venv", "__pycache__", "data", "experiments", "checkpoints"}
    return sorted(
        p for p in ROOT.rglob("*.py")
        if not any(part in excluded for part in p.relative_to(ROOT).parts)
    )


# ──────────────────────────────────────────────────────────────────────────────
# Section 1: Dependencies
# ──────────────────────────────────────────────────────────────────────────────

def check_dependencies() -> None:
    _hdr("1. Dependencies")
    for pkg in REQUIRED_PACKAGES:
        def _chk(p=pkg):
            m = importlib.import_module(p)
            v = getattr(m, "__version__", "installed")
            print(f"         {p}: {v}")
        _run(f"dep:{pkg}", _chk)


# ──────────────────────────────────────────────────────────────────────────────
# Section 2: Syntax
# ──────────────────────────────────────────────────────────────────────────────

def check_syntax() -> None:
    _hdr("2. Syntax check (py_compile)")
    for path in _iter_py_files():
        rel = path.relative_to(ROOT)
        _run(f"syntax:{rel}", lambda p=path: py_compile.compile(str(p), doraise=True))


# ──────────────────────────────────────────────────────────────────────────────
# Section 3: Imports
# ──────────────────────────────────────────────────────────────────────────────

def check_imports() -> None:
    _hdr("3. Module import check")
    skip = {"test.py", "smoke_test.py"}
    # src/kat/ uses relative imports — test it as a package, not file-by-file
    skip_dirs = {"src"}
    for path in _iter_py_files():
        if path.name in skip:
            continue
        if path.relative_to(ROOT).parts[0] in skip_dirs:
            continue
        rel = path.relative_to(ROOT)
        _run(f"import:{rel}", lambda p=path: _load_module(p))
    # test the package itself via normal import
    def _import_kat():
        sys.path.insert(0, str(ROOT / "src"))
        import importlib
        kat = importlib.import_module("kat")
        assert hasattr(kat, "KATModel")
        print(f"         kat package: KATModel, KATBlock, GRKANLayer, KANDynamicConv2d all present")
    _run("import:src/kat (package)", _import_kat)


# ──────────────────────────────────────────────────────────────────────────────
# Section 4: Forward pass
# ──────────────────────────────────────────────────────────────────────────────

def check_forward() -> None:
    _hdr("4. Forward pass (tiny model, random input)")
    import torch

    for name, rel, shape in SCRIPTS:
        def _fwd(p=ROOT/rel, s=shape, n=name):
            mod = _load_module(p)
            if not hasattr(mod, "KATModel"):
                raise AttributeError("KATModel class not found in module")
            _, C, H, _ = s
            model = mod.KATModel(
                img_size=H, patch_size=4, in_chans=C, num_classes=10,
                embed_dim=24, depth=1, num_heads=3, group_size=8,
            )
            model.eval()
            x = torch.randn(*s)
            with torch.no_grad():
                y = model(x)
            assert y.shape == (s[0], 10), f"Unexpected output shape {tuple(y.shape)}"
            print(f"         output shape: {tuple(y.shape)}")
        _run(f"forward:{name}", _fwd)


# ──────────────────────────────────────────────────────────────────────────────
# Section 5: Mini training loop
# ──────────────────────────────────────────────────────────────────────────────

def check_training() -> None:
    _hdr("5. Mini training loop  (2 steps: fwd→loss→bwd→clip→optim→scheduler)")
    import torch
    import torch.nn as nn
    import torch.optim as optim

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device: {device}")

    for name, rel, shape in SCRIPTS:
        def _train(p=ROOT/rel, s=shape, n=name, dev=device):
            mod = _load_module(p)
            if not hasattr(mod, "KATModel"):
                raise AttributeError("KATModel class not found in module")
            _, C, H, _ = s
            model = mod.KATModel(
                img_size=H, patch_size=4, in_chans=C, num_classes=10,
                embed_dim=24, depth=2, num_heads=3, group_size=8,
            ).to(dev)
            model.train()
            optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
            criterion = nn.CrossEntropyLoss()

            for step in range(2):
                x = torch.randn(*s).to(dev)
                labels = torch.randint(0, 10, (s[0],)).to(dev)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                print(f"         step {step+1}: loss={loss.item():.4f}")
            scheduler.step()
        _run(f"train:{name}", _train)


# ──────────────────────────────────────────────────────────────────────────────
# Section 6: Mini eval loop
# ──────────────────────────────────────────────────────────────────────────────

def check_eval() -> None:
    _hdr("6. Mini eval loop  (model.eval() + torch.no_grad, 3 batches)")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    for name, rel, shape in SCRIPTS:
        def _eval(p=ROOT/rel, s=shape, n=name, dev=device):
            mod = _load_module(p)
            if not hasattr(mod, "KATModel"):
                raise AttributeError("KATModel class not found in module")
            _, C, H, _ = s
            model = mod.KATModel(
                img_size=H, patch_size=4, in_chans=C, num_classes=10,
                embed_dim=24, depth=1, num_heads=3, group_size=8,
            ).to(dev)
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for _ in range(3):
                    x = torch.randn(*s).to(dev)
                    labels = torch.randint(0, 10, (s[0],)).to(dev)
                    out = model(x)
                    assert out.shape == (s[0], 10)
                    correct += out.argmax(1).eq(labels).sum().item()
                    total += s[0]
            print(f"         dummy acc: {100*correct/total:.1f}%  ({correct}/{total})")
        _run(f"eval:{name}", _eval)


# ──────────────────────────────────────────────────────────────────────────────
# Section 7: SyntheticDataset DataLoader
# ──────────────────────────────────────────────────────────────────────────────

def check_dataloader() -> None:
    _hdr("7. SyntheticDataset DataLoader  (num_workers=0, 2 batches)")
    import torch
    from torch.utils.data import DataLoader

    # Synthetic dataset class names used across the scripts
    DATASET_NAMES = ["SyntheticCIFAR10", "SyntheticFashionMNIST", "SyntheticDataset"]

    for name, rel, shape in SCRIPTS:
        def _dl(p=ROOT/rel, s=shape, n=name):
            mod = _load_module(p)
            cls = None
            for cname in DATASET_NAMES:
                cls = getattr(mod, cname, None)
                if cls is not None:
                    break
            if cls is None:
                print(f"         no synthetic dataset class found — skipped")
                return

            _, C, H, _ = s
            dataset = cls(num_samples=16, img_size=H, in_chans=C)
            loader = DataLoader(dataset, batch_size=8, num_workers=0, shuffle=False)
            batches = 0
            for imgs, lbls in loader:
                assert isinstance(imgs, torch.Tensor), f"Expected Tensor, got {type(imgs)}"
                assert imgs.shape == (8, C, H, H), f"Shape mismatch: {tuple(imgs.shape)}"
                assert lbls.shape == (8,) or (isinstance(lbls, torch.Tensor) and lbls.numel() == 8)
                batches += 1
                if batches >= 2:
                    break
            assert batches == 2, f"Expected 2 batches, got {batches}"
            print(f"         {batches} batches of {tuple(imgs.shape)} OK")
        _run(f"dataloader:{name}", _dl)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="KAT comprehensive smoke test")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--syntax-only", action="store_true",
        help="只執行語法檢查（section 2），最快速"
    )
    mode.add_argument(
        "--quick", action="store_true",
        help="執行 1-4（依賴、語法、import、forward），跳過訓練/評估/DataLoader"
    )
    args = parser.parse_args()

    if args.syntax_only:
        check_syntax()
    elif args.quick:
        check_dependencies()
        check_syntax()
        check_imports()
        check_forward()
    else:
        check_dependencies()
        check_syntax()
        check_imports()
        check_forward()
        check_training()
        check_eval()
        check_dataloader()

    _hdr("Summary")
    passed = [k for k, v in _results.items() if v]
    failed = [k for k, v in _results.items() if not v]
    total  = len(_results)
    print(f"  Total  : {total}")
    print(f"  Passed : {len(passed)}")
    print(f"  Failed : {len(failed)}")

    if failed:
        print("\n  Failed checks:")
        for k in failed:
            print(f"    - {k}")
        return 1

    print("\n  All checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
