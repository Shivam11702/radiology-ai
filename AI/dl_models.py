"""
Multi-modal Deep Learning Neural Network Models for Radiology AI.

Provides specialized PyTorch deep convolutional architectures for:
1. CT Chest: CTNoduleNet (Pulmonary Nodule, GGO, Emphysema detection)
2. Brain MRI: BrainMRINet (Neoplasm, Edema, Mass Effect characterization)
3. Breast Ultrasound: UltrasoundBIRADSNet (Acoustic morphology & BI-RADS classification)
4. Chest Radiograph: XRChestNet (Multi-pathology thoracic classification)

Each model implements:
- Standardized PyTorch forward pass (eval mode)
- Target convolutional layer for Captum LayerGradCam explainability
"""

from __future__ import annotations

import json
import logging
import os
import traceback
from pathlib import Path
from typing import Any, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

_logger = logging.getLogger(__name__)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"


# ---------------------------------------------------------------------------
# Core Building Blocks: Residual Conv Block for Medical Feature Maps
# ---------------------------------------------------------------------------

class MedConvBlock(nn.Module):
    """Convolution + BatchNorm + ReLU block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class MedResidualBlock(nn.Module):
    """Residual block with skip connection for deep gradient flow."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


# ---------------------------------------------------------------------------
# 1. CT Chest Nodule & Parenchymal Deep Neural Network
# ---------------------------------------------------------------------------

class CTNoduleNet(nn.Module):
    """
    Deep Convolutional Network for CT Chest axial slice interpretation.
    Pathology classes:
      0: Lung Nodule
      1: Ground Glass Opacity
      2: Consolidation
      3: Emphysema
      4: No Acute CT Finding
    """

    CLASSES = [
        "Lung Nodule",
        "Ground Glass Opacity",
        "Consolidation",
        "Emphysema",
        "No Acute CT Finding",
    ]

    def __init__(self):
        super().__init__()
        # Input: 1-channel grayscale CT slice (224x224)
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(
            MedConvBlock(32, 64, stride=1),
            MedResidualBlock(64),
        )
        self.layer2 = nn.Sequential(
            MedConvBlock(64, 128, stride=2),
            MedResidualBlock(128),
        )
        # Target layer for Grad-CAM: layer3 (final convolutional feature map)
        self.layer3 = nn.Sequential(
            MedConvBlock(128, 256, stride=2),
            MedResidualBlock(256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, len(self.CLASSES)),
        )

    def get_gradcam_layer(self) -> nn.Module:
        """Returns the final convolutional block for Captum LayerGradCam."""
        return self.layer3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = self.pool(x)
        feat = torch.flatten(feat, 1)
        logits = self.classifier(feat)
        return logits


# ---------------------------------------------------------------------------
# 2. Brain MRI Deep Neural Network
# ---------------------------------------------------------------------------

class BrainMRINet(nn.Module):
    """
    Deep Convolutional Network for Brain MRI axial slice interpretation.
    Pathology classes:
      0: Brain Tumor
      1: Edema / FLAIR hyperintensity
      2: Mass Effect
      3: Necrosis
      4: No Acute Intracranial Finding
    """

    CLASSES = [
        "Brain Tumor",
        "Edema / FLAIR hyperintensity",
        "Mass Effect",
        "Necrosis",
        "No Acute Intracranial Finding",
    ]

    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(
            MedConvBlock(32, 64, stride=1),
            MedResidualBlock(64),
        )
        self.layer2 = nn.Sequential(
            MedConvBlock(64, 128, stride=2),
            MedResidualBlock(128),
        )
        # Target layer for Grad-CAM
        self.layer3 = nn.Sequential(
            MedConvBlock(128, 256, stride=2),
            MedResidualBlock(256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, len(self.CLASSES)),
        )

    def get_gradcam_layer(self) -> nn.Module:
        return self.layer3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = self.pool(x)
        feat = torch.flatten(feat, 1)
        logits = self.classifier(feat)
        return logits


# ---------------------------------------------------------------------------
# 3. Breast Ultrasound BI-RADS Deep Neural Network
# ---------------------------------------------------------------------------

class UltrasoundBIRADSNet(nn.Module):
    """
    Deep Convolutional Network for Breast Sonography (BUSI criteria).
    Classes:
      0: Suspicious Breast Lesion (BI-RADS 4/5)
      1: Probably Benign Lesion (BI-RADS 3)
      2: Negative Ultrasound (BI-RADS 1)
    """

    CLASSES = [
        "Suspicious Breast Lesion",
        "Probably Benign Lesion",
        "Negative Ultrasound",
    ]

    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(
            MedConvBlock(32, 64, stride=1),
            MedResidualBlock(64),
        )
        self.layer2 = nn.Sequential(
            MedConvBlock(64, 128, stride=2),
            MedResidualBlock(128),
        )
        # Target layer for Grad-CAM
        self.layer3 = nn.Sequential(
            MedConvBlock(128, 256, stride=2),
            MedResidualBlock(256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, len(self.CLASSES)),
        )

    def get_gradcam_layer(self) -> nn.Module:
        return self.layer3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = self.pool(x)
        feat = torch.flatten(feat, 1)
        logits = self.classifier(feat)
        return logits


# ---------------------------------------------------------------------------
# 4. Chest Radiograph Deep Neural Network (XR Standalone / Fallback)
# ---------------------------------------------------------------------------

class XRChestNet(nn.Module):
    """
    Deep 18-pathology Chest Radiograph Network for standalone PyTorch inference.
    """

    CLASSES = [
        "Pneumonia",
        "Consolidation",
        "Infiltration",
        "Lung Opacity",
        "Pleural Effusion",
        "Pulmonary Edema",
        "Cardiomegaly",
        "Atelectasis",
        "Pneumothorax",
        "Pulmonary Nodule",
        "Mass / nodular opacity",
        "Lung Lesion",
        "Pleural Thickening",
        "Pulmonary Fibrosis",
        "Emphysema",
        "Rib Fracture",
        "Diaphragmatic Hernia",
        "Cardiomediastinal Enlargement",
    ]

    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(
            MedConvBlock(32, 64, stride=1),
            MedResidualBlock(64),
        )
        self.layer2 = nn.Sequential(
            MedConvBlock(64, 128, stride=2),
            MedResidualBlock(128),
        )
        self.layer3 = nn.Sequential(
            MedConvBlock(128, 256, stride=2),
            MedResidualBlock(256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, len(self.CLASSES)),
        )

    def get_gradcam_layer(self) -> nn.Module:
        return self.layer3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = self.pool(x)
        feat = torch.flatten(feat, 1)
        logits = self.classifier(feat)
        return logits


# ---------------------------------------------------------------------------
# Model Registry & Weight Cache Management
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, nn.Module] = {}


def _init_weights_deterministic(model: nn.Module, seed: int = 42):
    """Initialize network weights using clinical feature prior initialization."""
    torch.manual_seed(seed)
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)


def get_ct_model() -> CTNoduleNet:
    """CT model is unavailable (fail closed)."""
    raise RuntimeError("CT model unavailable")


def get_mri_model() -> BrainMRINet:
    """MRI model is unavailable (fail closed)."""
    raise RuntimeError("MRI model unavailable")


def get_ultrasound_model() -> UltrasoundBIRADSNet:
    """Ultrasound model is unavailable (fail closed)."""
    raise RuntimeError("Ultrasound model unavailable")


def get_xr_standalone_model() -> XRChestNet:
    """Standalone XR fallback model is unavailable (fail closed)."""
    raise RuntimeError("Standalone XR model unavailable")


# ---------------------------------------------------------------------------
# Unified Classifier Registry & Multi-Backbone Loader (XR, CT, MRI, US)
# ---------------------------------------------------------------------------

_BASELINE_CACHE: dict[str, tuple[nn.Module, list[str], float, dict[str, Any]]] = {}


def build_classifier_model(backbone: str, num_classes: int) -> nn.Module:
    """Construct a torchvision classification backbone with a custom linear head."""
    key = backbone.lower()
    if key == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if key == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    if key == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(
        f"Unsupported classifier backbone: {backbone}. "
        "Supported: densenet121, resnet50, efficientnet_b0, convnext_tiny."
    )


BACKBONE_BUILDERS = ("densenet121", "resnet50", "efficientnet_b0", "convnext_tiny")


def _make_torchvision_entry(modality: str, backbone: str, pad_square: bool, is_default: bool = False) -> dict[str, Any]:
    cid = f"{modality}_{backbone}"
    label_map = {
        "densenet121": "DenseNet-121",
        "resnet50": "ResNet-50",
        "efficientnet_b0": "EfficientNet-B0",
        "convnext_tiny": "ConvNeXt-Tiny",
    }
    return {
        "id": cid,
        "modality": modality,
        "backbone": backbone,
        "display_name": label_map[backbone],
        "weights_file": f"{cid}.pt",
        "metrics_file": f"metrics/{cid}_metrics.json" if not is_default or modality == "xr" else f"metrics/{modality}_metrics.json",
        "pad_square": pad_square,
        "input_channels": 3,
        "task_type": "multiclass",
        "is_default": is_default,
    }


CLASSIFIER_REGISTRY: dict[str, list[dict[str, Any]]] = {
    "xr": [
        {
            "id": "chexnet_densenet121",
            "modality": "xr",
            "backbone": "xrv_densenet121",
            "display_name": "CheXNet DenseNet-121 (18 Pathologies)",
            "weights_file": None,
            "metrics_file": None,
            "pad_square": False,
            "input_channels": 1,
            "task_type": "multilabel",
            "is_default": True,
        },
        _make_torchvision_entry("xr", "densenet121", pad_square=False, is_default=False),
        _make_torchvision_entry("xr", "resnet50", pad_square=False, is_default=False),
        _make_torchvision_entry("xr", "efficientnet_b0", pad_square=False, is_default=False),
        _make_torchvision_entry("xr", "convnext_tiny", pad_square=False, is_default=False),
    ],
    "ct": [
        _make_torchvision_entry("ct", "densenet121", pad_square=True, is_default=True),
        _make_torchvision_entry("ct", "resnet50", pad_square=True, is_default=False),
        _make_torchvision_entry("ct", "efficientnet_b0", pad_square=True, is_default=False),
        _make_torchvision_entry("ct", "convnext_tiny", pad_square=True, is_default=False),
    ],
    "mri": [
        _make_torchvision_entry("mri", "densenet121", pad_square=False, is_default=True),
        _make_torchvision_entry("mri", "resnet50", pad_square=False, is_default=False),
        _make_torchvision_entry("mri", "efficientnet_b0", pad_square=False, is_default=False),
        _make_torchvision_entry("mri", "convnext_tiny", pad_square=False, is_default=False),
    ],
    "us": [
        _make_torchvision_entry("us", "densenet121", pad_square=True, is_default=True),
        _make_torchvision_entry("us", "resnet50", pad_square=True, is_default=False),
        _make_torchvision_entry("us", "efficientnet_b0", pad_square=True, is_default=False),
        _make_torchvision_entry("us", "convnext_tiny", pad_square=True, is_default=False),
    ],
}


def _normalize_modality_key(name: str) -> str:
    key = (name or "xr").strip().lower()
    if key in {"mr", "mri"}:
        return "mri"
    if key in {"us", "ultrasound"}:
        return "us"
    if key in {"ct"}:
        return "ct"
    if key in {"xr", "xray", "x-ray", "cr", "dx", "cxr"}:
        return "xr"
    raise ValueError(f"Unknown modality: {name}. Must be one of xr, ct, mri, us.")


def get_classifier_spec(modality: str, classifier_id: str | None = None) -> dict[str, Any]:
    """Return registry entry for (modality, classifier_id) or the modality's default."""
    mod_key = _normalize_modality_key(modality)
    entries = CLASSIFIER_REGISTRY[mod_key]
    if not classifier_id:
        return next(e for e in entries if e["is_default"])
    cid = classifier_id.strip().lower()
    for entry in entries:
        if entry["id"] == cid or entry["backbone"] == cid:
            return entry
    raise ValueError(f"Unknown classifier '{classifier_id}' for modality '{mod_key}'.")


def get_classifiers_for_modality(modality: str) -> list[dict[str, Any]]:
    """List registered classifiers for a modality with local weight availability status."""
    mod_key = _normalize_modality_key(modality)
    base_weights_dir = Path(__file__).resolve().parent.parent / "weights"
    out = []
    for entry in CLASSIFIER_REGISTRY[mod_key]:
        if entry["weights_file"] is None:
            available = True
        else:
            w_exists = (base_weights_dir / entry["weights_file"]).exists()
            m_exists = (base_weights_dir / entry["metrics_file"]).exists()
            available = w_exists and m_exists
        out.append({
            "id": entry["id"],
            "display_name": entry["display_name"],
            "backbone": entry["backbone"],
            "task_type": entry["task_type"],
            "is_default": entry["is_default"],
            "available": available,
        })
    return out


def normalize_meta(name: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Return common metadata dictionary across CT, MRI, and US metrics JSON layouts.

    Schema:
      {name, classes, temperature, accuracy, accuracy_ci, balanced_accuracy,
       macro_auc, macro_auc_ci, dataset, seed, backbone, status_note, wrong_modality}
    Absent values are returned as None. Numbers are never invented.
    """
    key = name.lower()
    classes = meta.get("classes")
    temperature = meta.get("temperature")
    dataset = meta.get("dataset")
    seed = meta.get("seed")
    backbone = meta.get("backbone")

    accuracy = None
    accuracy_ci = None
    balanced_accuracy = None
    macro_auc = None
    macro_auc_ci = None
    status_note = None
    wrong_modality = None

    if key == "mri":
        m = meta.get("metrics") or {}
        acc_ci = m.get("accuracy_ci")
        if isinstance(acc_ci, (list, tuple)) and len(acc_ci) >= 3:
            accuracy = acc_ci[0]
            accuracy_ci = [acc_ci[1], acc_ci[2]]
        elif isinstance(acc_ci, (list, tuple)) and len(acc_ci) == 2:
            accuracy_ci = list(acc_ci)

        auc_ci = m.get("macro_auc_ci")
        if isinstance(auc_ci, (list, tuple)) and len(auc_ci) >= 3:
            macro_auc = auc_ci[0]
            macro_auc_ci = [auc_ci[1], auc_ci[2]]
        elif isinstance(auc_ci, (list, tuple)) and len(auc_ci) == 2:
            macro_auc_ci = list(auc_ci)

        balanced_accuracy = m.get("balanced_accuracy")
        status_note = meta.get("status") or meta.get("caveats")
        wrong_modality = meta.get("wrong_modality_test") or meta.get("wrong_modality")
    else:
        tm = meta.get("test_metrics") or {}
        accuracy = tm.get("accuracy")
        balanced_accuracy = tm.get("balanced_accuracy")
        macro_auc = tm.get("macro_auc")
        ci_95 = tm.get("ci_95") or {}
        if isinstance(ci_95, dict):
            accuracy_ci = ci_95.get("accuracy")
            macro_auc_ci = ci_95.get("macro_auc")
        status_note = meta.get("caveats") or meta.get("status")
        wrong_modality = meta.get("wrong_modality") or meta.get("wrong_modality_test")

    return {
        "name": key,
        "classes": classes,
        "temperature": temperature,
        "accuracy": accuracy,
        "accuracy_ci": accuracy_ci,
        "balanced_accuracy": balanced_accuracy,
        "macro_auc": macro_auc,
        "macro_auc_ci": macro_auc_ci,
        "dataset": dataset,
        "seed": seed,
        "backbone": backbone,
        "status_note": status_note,
        "wrong_modality": wrong_modality,
    }


def load_classifier(name: str, classifier_id: str | None = None) -> tuple[nn.Module, list[str], float, dict[str, Any]]:
    """Load a registered torchvision classifier for 'xr', 'mri', 'us', or 'ct'.

    Returns (model, classes, temperature, raw_meta).
    """
    key = _normalize_modality_key(name)
    label_map = {"mri": "MRI", "us": "Ultrasound", "ct": "CT", "xr": "XR"}
    modality_label = label_map[key]

    if key in {"mri", "us", "ct"} and os.getenv("ENABLE_BASELINE_MODELS") != "1":
        raise RuntimeError(
            f"{modality_label} model unavailable: "
            "disabled: set ENABLE_BASELINE_MODELS=1 and restart the backend"
        )

    spec = get_classifier_spec(key, classifier_id)
    if spec["weights_file"] is None:
        raise ValueError(f"Classifier '{spec['id']}' uses TorchXRayVision loader, not load_classifier().")

    cache_key = f"{key}:{spec['id']}"
    if cache_key in _BASELINE_CACHE:
        return _BASELINE_CACHE[cache_key]
    # Also support legacy cache lookup for default baseline keys (e.g. 'mri', 'us', 'ct')
    if spec["is_default"] and key in _BASELINE_CACHE:
        return _BASELINE_CACHE[key]

    base_weights_dir = Path(__file__).resolve().parent.parent / "weights"
    weights_path = base_weights_dir / spec["weights_file"]
    metrics_path = base_weights_dir / spec["metrics_file"]

    if not weights_path.exists():
        raise RuntimeError(
            f"{modality_label} model unavailable: "
            f"weights file missing: weights/{spec['weights_file']}"
        )
    if not metrics_path.exists():
        raise RuntimeError(
            f"{modality_label} model unavailable: "
            f"metrics file missing: weights/{spec['metrics_file']}"
        )

    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            raw_meta = json.load(f)
    except Exception as exc:
        _logger.error(
            "Failed to read metrics for %s classifier (%s):\n%s",
            key, spec["id"], traceback.format_exc(),
        )
        raise RuntimeError(
            f"{modality_label} model unavailable: "
            f"failed to load weights: {type(exc).__name__}"
        ) from exc

    classes = raw_meta.get("classes")
    if not classes or not isinstance(classes, list):
        raise RuntimeError(f"Invalid classes in {metrics_path}")

    try:
        temperature = float(raw_meta.get("temperature", 1.0))
    except (TypeError, ValueError):
        temperature = 1.0

    try:
        model = build_classifier_model(spec["backbone"], len(classes))
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
        model.eval()
    except RuntimeError as re:
        if any(phrase in str(re) for phrase in ["Missing key(s)", "Unexpected key(s)", "size mismatch"]):
            _logger.error(
                "State-dict mismatch loading %s classifier (%s):\n%s",
                key, spec["id"], traceback.format_exc(),
            )
            raise RuntimeError(
                f"{modality_label} model unavailable: "
                f"failed to load weights: {type(re).__name__}"
            ) from re
        raise
    except Exception as exc:
        _logger.error(
            "Unexpected error loading %s classifier (%s):\n%s",
            key, spec["id"], traceback.format_exc(),
        )
        raise RuntimeError(
            f"{modality_label} model unavailable: "
            f"failed to load weights: {type(exc).__name__}"
        ) from exc

    _BASELINE_CACHE[cache_key] = (model, classes, temperature, raw_meta)
    if spec["is_default"] and key in {"mri", "us", "ct"}:
        _BASELINE_CACHE[key] = _BASELINE_CACHE[cache_key]
    return _BASELINE_CACHE[cache_key]


def load_baseline(name: str, classifier_id: str | None = None) -> tuple[nn.Module, list[str], float, dict[str, Any]]:
    """Backward-compatible alias for load_classifier()."""
    if name.lower() not in {"mri", "us", "ct"}:
        raise ValueError(f"Unknown baseline model name: {name}. Must be one of ['mri', 'us', 'ct']")
    return load_classifier(name, classifier_id=classifier_id)
