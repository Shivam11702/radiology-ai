import json
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
AI_DIR = REPO_ROOT / "AI"
BACKEND_DIR = REPO_ROOT / "backend"
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dl_models import (
    BACKBONE_BUILDERS,
    CLASSIFIER_REGISTRY,
    build_classifier_model,
    get_classifier_spec,
    get_classifiers_for_modality,
)
from preprocessing import preprocess_for


def test_classifier_registry_covers_all_four_modalities():
    for mod in ("xr", "ct", "mri", "us"):
        assert mod in CLASSIFIER_REGISTRY
        entries = get_classifiers_for_modality(mod)
        assert len(entries) >= 4
        defaults = [e for e in entries if e["is_default"]]
        assert len(defaults) == 1


@pytest.mark.parametrize("backbone", list(BACKBONE_BUILDERS))
def test_backbone_builders_forward_pass(backbone):
    model = build_classifier_model(backbone, num_classes=4)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 4)


def test_preprocess_for_xr():
    img = Image.new("RGB", (200, 300), (120, 120, 120))
    tensor = preprocess_for("xr", img)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


def test_get_classifier_spec_defaults_and_overrides():
    assert get_classifier_spec("xr")["id"] == "chexnet_densenet121"
    assert get_classifier_spec("xr", "xr_resnet50")["backbone"] == "resnet50"
    assert get_classifier_spec("ct")["id"] == "ct_densenet121"
    assert get_classifier_spec("mr", "mri_convnext_tiny")["backbone"] == "convnext_tiny"
    assert get_classifier_spec("us", "us_efficientnet_b0")["backbone"] == "efficientnet_b0"


def test_modalities_endpoint_includes_classifiers():
    from app.main import app

    client = TestClient(app)
    resp = client.get("/api/v1/modalities")
    assert resp.status_code == 200
    data = resp.json()
    assert "classifiers" in data
    for mod in ("XR", "CT", "MR", "US"):
        assert mod in data["classifiers"]
        assert len(data["classifiers"][mod]) >= 4
