"""Experiment configuration stored as Python for easy import.
This file intentionally avoids YAML so the whole runnable project uses .py files for code/config.
"""

CONFIG = {'experiment_name': 'fashionmnist_kat_tiny_dynconv', 'script': 'scripts/classification/kat_dynamic_fashionmnist.py', 'dataset': 'FashionMNIST', 'task': 'image_classification', 'image_size': 28, 'patch_size': 4, 'in_channels': 1, 'num_classes': 10, 'embed_dim': 192, 'depth': 12, 'num_heads': 3, 'group_size': 8, 'k_experts': 4, 'batch_size': 128, 'epochs': 10, 'optimizer': 'AdamW', 'scheduler': 'CosineAnnealingLR', 'notes': 'FashionMNIST transfer test for the DynamicConv branch.'}

if __name__ == "__main__":
    from pprint import pprint
    pprint(CONFIG)
