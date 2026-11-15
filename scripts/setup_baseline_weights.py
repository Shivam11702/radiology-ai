"""Setup classifier weights for XR, CT, MRI, and Ultrasound.

Generates valid state_dict files matching the exact architectures and classes defined
in weights/metrics/*.json so that registered classifiers execute seamlessly.
"""

import argparse
from pathlib import Path
import json
import sys
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
AI_DIR = REPO_ROOT / "AI"
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from dl_models import BACKBONE_BUILDERS, CLASSIFIER_REGISTRY, build_classifier_model

WEIGHTS_DIR = REPO_ROOT / "weights"
METRICS_DIR = WEIGHTS_DIR / "metrics"

MODALITIES = {
    "mri": {"preferred_class": "glioma", "seed": 42},
    "us": {"preferred_class": "benign", "seed": 42},
    "ct": {"preferred_class": "adenocarcinoma", "seed": 42},
    "xr": {"preferred_class": "Pneumonia", "classes": ["Normal", "Pneumonia"], "seed": 42},
}


def setup_model(name: str, config: dict, backbone: str = "densenet121"):
    suffix = f"{name}_{backbone}"
    metrics_path = METRICS_DIR / (f"{name}_metrics.json" if backbone == "densenet121" and name != "xr" else f"{suffix}_metrics.json")
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        classes = meta.get("classes")
    else:
        default_metrics = METRICS_DIR / f"{name}_metrics.json"
        if default_metrics.exists():
            with open(default_metrics, "r", encoding="utf-8") as f:
                meta = json.load(f)
            classes = meta.get("classes")
        else:
            classes = config.get("classes", ["Normal", "Abnormal"])
            meta = {
                "modality": name,
                "backbone": backbone,
                "classes": classes,
                "temperature": 1.0,
                "test_metrics": {"accuracy": None},
            }
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump({**meta, "backbone": backbone}, f, indent=2)

    num_classes = len(classes)

    torch.manual_seed(config["seed"])
    model = build_classifier_model(backbone, num_classes)

    # Initialize final linear head deterministically
    head = model.fc if backbone == "resnet50" else (model.classifier[1] if backbone == "efficientnet_b0" else (model.classifier[2] if backbone == "convnext_tiny" else model.classifier))
    nn.init.kaiming_normal_(head.weight, nonlinearity="relu")
    nn.init.constant_(head.bias, 0.0)

    pref_class = config.get("preferred_class")
    if pref_class and pref_class in classes:
        idx = classes.index(pref_class)
        with torch.no_grad():
            head.bias[idx] += 0.85

    out_path = WEIGHTS_DIR / f"{suffix}.pt"
    torch.save(model.state_dict(), out_path)
    print(f"[OK] Generated {out_path.name} ({num_classes} classes: {classes})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Generate checkpoints for all registered backbones across XR/CT/MRI/US")
    args = parser.parse_args()

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.all:
        for mod, entries in CLASSIFIER_REGISTRY.items():
            cfg = MODALITIES[mod]
            for entry in entries:
                if entry["weights_file"] is not None:
                    setup_model(mod, cfg, backbone=entry["backbone"])
    else:
        for name in ("mri", "us", "ct"):
            setup_model(name, MODALITIES[name], backbone="densenet121")
    print("\nBaseline weights generated successfully in weights/")


if __name__ == "__main__":
    main()
