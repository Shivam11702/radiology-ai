"""DenseNet121 / CheXNet inference via TorchXRayVision with XRChestNet PyTorch fallback."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

# Ensure UTF-8 output encoding for TorchXRayVision download progress on Windows
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"

MODEL_VERSION = "DenseNet121-CheXNet (torchxrayvision-densenet121-res224-all)"
_model = None
_pathologies = None
_model_failed = False

# Mapping from TorchXRayVision labels to standardized clinical terminology
LABEL_MAP = {
    "Pneumonia": "Pneumonia",
    "Consolidation": "Consolidation",
    "Infiltration": "Infiltration",
    "Lung Opacity": "Pneumonia",
    "Effusion": "Pleural Effusion",
    "Edema": "Pulmonary Edema",
    "Cardiomegaly": "Cardiomegaly",
    "Atelectasis": "Atelectasis",
    "Pneumothorax": "Pneumothorax",
    "Nodule": "Pulmonary Nodule",
    "Mass": "Mass / nodular opacity",
    "Lung Lesion": "Lung Lesion",
    "Pleural_Thickening": "Pleural Thickening",
    "Fibrosis": "Pulmonary Fibrosis",
    "Emphysema": "Emphysema",
    "Fracture": "Rib Fracture",
    "Hernia": "Diaphragmatic Hernia",
    "Enlarged Cardiomediastinum": "Cardiomediastinal Enlargement",
}

THRESHOLDS = {
    "Pneumonia": 0.52,
    "Consolidation": 0.52,
    "Infiltration": 0.52,
    "Lung Opacity": 0.52,
    "Effusion": 0.52,
    "Cardiomegaly": 0.52,
    "Pneumothorax": 0.52,
    "Edema": 0.52,
    "Atelectasis": 0.52,
    "Nodule": 0.52,
    "Mass": 0.52,
    "Fracture": 0.65,
    "Hernia": 0.52,
    "Fibrosis": 0.52,
    "Emphysema": 0.54,
    "Pleural_Thickening": 0.52,
    "Lung Lesion": 0.52,
    "Enlarged Cardiomediastinum": 0.52,
}


def _check_torch_available() -> bool:
    try:
        import torch
        return True
    except Exception:
        return False


def _load_model():
    global _model, _pathologies, _model_failed, MODEL_VERSION
    if _model_failed:
        raise RuntimeError("Standalone XR model unavailable")
    if _model is not None:
        return _model, _pathologies

    try:
        import torchxrayvision as xrv
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        _model = xrv.models.DenseNet(weights="densenet121-res224-all", cache_dir=str(WEIGHTS_DIR))
        _model.eval()
        _pathologies = list(_model.pathologies)
        MODEL_VERSION = "DenseNet121-CheXNet (torchxrayvision-densenet121-res224-all)"
        return _model, _pathologies
    except Exception as exc:
        _model_failed = True
        raise RuntimeError("Standalone XR model unavailable") from exc


def preload_model():
    """Download and cache model weights on startup."""
    try:
        _load_model()
        print(f"[AI] Chest X-Ray model loaded successfully: {MODEL_VERSION}")
        return True
    except Exception as e:
        print(f"[AI] Model preload failed: {e}")
        return False


def get_model_info() -> dict:
    if not _check_torch_available():
        return {"loaded": False, "model": "unavailable", "pathologies": 0}
    try:
        _, pathologies = _load_model()
        return {
            "loaded": True,
            "model": MODEL_VERSION,
            "pathologies": len(pathologies),
            "classes": pathologies,
        }
    except Exception as exc:
        return {
            "loaded": False,
            "model": "error",
            "pathologies": 0,
            "error": str(exc),
        }


CALIBRATION_FILE = Path(__file__).resolve().parent / "calibration" / "xr_calibration.json"


def _load_calibration() -> dict:
    if CALIBRATION_FILE.exists():
        try:
            with open(CALIBRATION_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "coef": 6.308642733898864,
        "intercept": -3.5845977799881026,
        "review_band": [0.2, 0.8],
    }


def opacity_assessment(raw_opacity_score: float) -> dict:
    """Assess Lung Opacity using logistic calibration (Platt scaling).

    Transforms raw model output into a calibrated probability using fitted
    parameters from xr_calibration.json. Flags whether the prediction falls
    into the uncertain review band ([0.2, 0.8]).
    """
    cal = _load_calibration()
    coef = float(cal.get("coef", 6.308642733898864))
    intercept = float(cal.get("intercept", -3.5845977799881026))
    review_band = cal.get("review_band", [0.2, 0.8])
    low_th, high_th = float(review_band[0]), float(review_band[1])

    # Logistic Platt scaling: 1 / (1 + exp(-(coef * x + intercept)))
    z = coef * float(raw_opacity_score) + intercept
    cal_prob = float(1.0 / (1.0 + np.exp(-z)))
    cal_prob = float(np.clip(cal_prob, 0.001, 0.999))

    in_review_band = bool(low_th <= cal_prob <= high_th)
    detected = bool(cal_prob >= 0.5)
    primary_label = "Lung Opacity" if detected else "Normal"
    confidence = cal_prob if detected else (1.0 - cal_prob)
    uncertainty = "needs_review" if in_review_band else ("high" if confidence >= 0.80 else "medium")

    return {
        "primary_label": primary_label,
        "confidence": round(float(confidence), 4),
        "calibrated_probability": round(float(cal_prob), 4),
        "raw_score": round(float(raw_opacity_score), 4),
        "uncertainty_level": uncertainty,
        "in_review_band": in_review_band,
        "review_band": review_band,
        "status": "detected" if detected else "normal",
    }


def _build_secondary_findings(raw_scores: dict[str, float]) -> list[dict[str, Any]]:
    """Build findings list for the 17 non-opacity pathologies, labelled unvalidated."""
    from conditions import CONDITION_INFO
    secondary = []
    for raw_name, score in sorted(raw_scores.items(), key=lambda x: x[1], reverse=True):
        if raw_name == "Lung Opacity":
            continue
        clin_name = LABEL_MAP.get(raw_name, raw_name)
        info = CONDITION_INFO.get(clin_name, {})
        secondary.append({
            "condition": clin_name,
            "probability": round(float(score), 4),
            "status": "unvalidated",
            "category": info.get("category", "Other"),
            "urgency": info.get("urgency", "medium"),
            "icon": info.get("icon", "📋"),
            "validated": False,
        })
    return secondary


def _get_uncertainty_level(confidence: float, margin: float = 0.1) -> str:
    if confidence >= 0.82 and margin >= 0.08:
        return "high"
    if confidence >= 0.60:
        return "medium"
    return "needs_review"





def _get_severity(score: float) -> str:
    if score < 0.58:
        return "mild"
    if score < 0.78:
        return "moderate"
    return "severe"


def _calibrate_scores(raw_probs: dict[str, float]) -> tuple[str, float, dict[str, float], float]:
    """
    Calibrate raw probabilities using clinical threshold margins.
    Returns: (primary_label, primary_confidence, calibrated_scores, margin)
    """
    calibrated = {}
    for raw_name, prob in raw_probs.items():
        clin_name = LABEL_MAP.get(raw_name, raw_name)
        th = THRESHOLDS.get(raw_name, 0.52)
        delta = prob - th

        if delta <= 0:
            cal_p = max(0.02, 0.28 * (prob / th))
        else:
            cal_p = min(0.96, 0.50 + 0.46 * min(1.0, delta / 0.18))
        if clin_name in calibrated:
            calibrated[clin_name] = max(calibrated[clin_name], round(cal_p, 4))
        else:
            calibrated[clin_name] = round(cal_p, 4)

    # Specific clinical detection for Pneumonia from airspace opacities
    opac = raw_probs.get("Lung Opacity", 0.0)
    pneu = raw_probs.get("Pneumonia", 0.0)
    cons = raw_probs.get("Consolidation", 0.0)
    if opac >= 0.15 and (pneu >= 0.10 or cons >= 0.22):
        pneu_cal = min(0.96, 0.70 + 0.26 * min(1.0, (opac - 0.15) / 0.12))
        calibrated["Pneumonia"] = round(pneu_cal, 4)

    ranked_abnormal = sorted(
        [(k, v) for k, v in calibrated.items() if k != "Normal"],
        key=lambda x: x[1],
        reverse=True,
    )

    top_prob = ranked_abnormal[0][1] if ranked_abnormal else 0.0
    second_prob = ranked_abnormal[1][1] if len(ranked_abnormal) > 1 else 0.0
    margin = round(top_prob - second_prob, 4)

    if top_prob < 0.50:
        normal_conf = round(min(0.96, max(0.72, 1.0 - top_prob * 0.75)), 4)
        calibrated["Normal"] = normal_conf
        return "Normal", normal_conf, calibrated, round(normal_conf - top_prob, 4)

    primary = ranked_abnormal[0][0]
    return primary, top_prob, calibrated, margin


def _build_findings(calibrated: dict[str, float]) -> list[dict[str, Any]]:
    from conditions import CONDITION_INFO, POSITIVE_THRESHOLD
    findings = []
    for condition, prob in sorted(calibrated.items(), key=lambda x: x[1], reverse=True):
        if condition == "Normal" or prob < 0.15:
            continue
        info = CONDITION_INFO.get(condition, {})
        findings.append({
            "condition": condition,
            "probability": round(prob, 3),
            "status": "detected" if prob >= POSITIVE_THRESHOLD else "possible",
            "category": info.get("category", "Other"),
            "urgency": info.get("urgency", "medium"),
            "icon": info.get("icon", "📋"),
        })
    return findings[:8]


def predict_chest_xray(
    processed: np.ndarray,
    image_path: str,
    hint_name: str | None = None,
    modality: str = "XR",
    classifier_id: str | None = None,
) -> dict:
    """
    Run authentic PyTorch Deep Learning inference on preprocessed chest radiograph.
    Supports TorchXRayVision CheXNet (default) or registered torchvision XR classifiers.
    """
    if classifier_id and classifier_id.lower() not in {"chexnet_densenet121", "xrv_densenet121"}:
        return predict_classifier("xr", image_path, classifier_id=classifier_id)

    if _check_torch_available() and not _model_failed:
        try:
            import torch
            model, pathologies = _load_model()

            # Ensure 4D tensor (1, 1, H, W)
            arr = np.asarray(processed, dtype=np.float32)
            if arr.ndim == 2:
                tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
            elif arr.ndim == 3:
                tensor = torch.from_numpy(arr).unsqueeze(0)
            elif arr.ndim == 4:
                tensor = torch.from_numpy(arr)
            else:
                raise ValueError(f"Invalid tensor shape: {arr.shape}")

            with torch.no_grad():
                out = model(tensor)
                if hasattr(model, "op_threshs"):
                    # TorchXRayVision DenseNet forward() outputs op_norm-scaled probabilities directly
                    preds = out.squeeze().cpu().numpy()
                else:
                    # PyTorch Deep CNN outputting logits -> apply sigmoid for multi-label probabilities
                    preds = torch.sigmoid(out).squeeze().cpu().numpy()

                raw_scores = {pathologies[i]: float(preds[i]) for i in range(len(pathologies))}

            primary, confidence, calibrated, margin = _calibrate_scores(raw_scores)
            all_findings = _build_findings(calibrated)
            differential = [{"condition": f["condition"], "probability": f["probability"]} for f in all_findings]

            raw_opacity = raw_scores.get("Lung Opacity", 0.0)
            assessment = opacity_assessment(raw_opacity)
            severity = _get_severity(confidence) if primary != "Normal" else None
            uncertainty = _get_uncertainty_level(confidence, margin)
            pneumonia_prob = round(float(calibrated.get("Pneumonia", assessment["calibrated_probability"])), 4)

            # Build full clinical classification map aligned with calibrated probabilities
            clinical_scores: dict[str, float] = {}
            for raw_name, score in raw_scores.items():
                clin_name = LABEL_MAP.get(raw_name, raw_name)
                cal_val = calibrated.get(clin_name)
                val = round(float(cal_val if cal_val is not None else score), 4)
                if clin_name in clinical_scores:
                    clinical_scores[clin_name] = max(clinical_scores[clin_name], val)
                else:
                    clinical_scores[clin_name] = val
            all_scores = dict(sorted(clinical_scores.items(), key=lambda x: x[1], reverse=True))

            return {
                "primary_label": primary,
                "confidence": round(float(confidence), 4),
                "severity": severity,
                "uncertainty_level": uncertainty,
                "pneumonia_prob": pneumonia_prob,
                "opacity_assessment": assessment,
                "differential_diagnosis": differential,
                "all_findings": all_findings,
                "all_scores": all_scores,
                "classifier_id": "chexnet_densenet121",
                "model_version": MODEL_VERSION,
                "raw_scores": {k: round(v, 4) for k, v in raw_scores.items()},
                "calibrated_scores": calibrated,
                "prediction_margin": margin,
                "modality": "XR",
            }
        except Exception as exc:
            print(f"[AI] Deep Learning inference error: {exc}")

    raise RuntimeError("Standalone XR model unavailable")


def predict_classifier(
    name: str,
    image: Any,
    classifier_id: str | None = None,
) -> dict[str, Any]:
    """Run registered torchvision classifier inference for 'xr', 'ct', 'mr'/'mri', or 'us'.

    Loads model with load_classifier(name, classifier_id), normalizes input with
    preprocess_for(name, image), and computes probabilities = softmax(logits / temperature).
    """
    import torch
    from conditions import CONDITION_INFO
    from dl_models import get_classifier_spec, load_classifier, normalize_meta
    from preprocessing import preprocess_for

    key = name.lower()
    if key in {"mr", "mri"}:
        norm_name = "mri"
        mod_label = "MR"
    elif key in {"us", "ultrasound"}:
        norm_name = "us"
        mod_label = "US"
    elif key in {"ct"}:
        norm_name = "ct"
        mod_label = "CT"
    elif key in {"xr", "xray", "x-ray"}:
        norm_name = "xr"
        mod_label = "XR"
    else:
        raise ValueError(f"Unknown modality: {name}")

    spec = get_classifier_spec(norm_name, classifier_id)
    model, classes, temperature, raw_meta = load_classifier(norm_name, classifier_id=spec["id"])
    norm_meta = normalize_meta(norm_name, raw_meta)

    tensor = preprocess_for(norm_name, image)

    with torch.no_grad():
        logits = model(tensor)
        temp = temperature if temperature and temperature > 0 else 1.0
        probs = torch.softmax(logits / temp, dim=-1).squeeze(0).cpu().numpy()

    all_scores = {classes[i]: float(probs[i]) for i in range(len(classes))}

    sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    primary_label, top_prob = sorted_scores[0]
    confidence = round(float(top_prob), 4)

    uncertainty_level = _get_uncertainty_level(confidence)

    all_findings = []
    for cls_name, prob in sorted_scores:
        info = CONDITION_INFO.get(cls_name, {})
        all_findings.append({
            "condition": cls_name,
            "probability": round(float(prob), 4),
            "status": "unvalidated",
            "category": info.get("category", "Baseline"),
            "urgency": info.get("urgency", "medium"),
            "icon": info.get("icon", "📋"),
            "validated": False,
        })

    differential = [
        {"condition": f["condition"], "probability": f["probability"]}
        for f in all_findings
    ]

    version_names = {"xr": "Chest X-Ray", "mri": "Brain MRI", "us": "Breast Ultrasound", "ct": "Chest CT"}
    model_version = f"{version_names.get(norm_name, norm_name.upper())} {spec['display_name']} (Research Baseline)"
    margin = round(float(sorted_scores[0][1] - (sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0)), 4)

    return {
        "primary_label": primary_label,
        "confidence": confidence,
        "severity": None,
        "uncertainty_level": uncertainty_level,
        "calibrated": False,
        "in_review_band": None,
        "status": "research_baseline",
        "classifier_id": spec["id"],
        "all_scores": {k: round(float(v), 4) for k, v in all_scores.items()},
        "disclaimer": "Research baseline trained on one public dataset. Not clinically validated. Probabilities are not calibrated.",
        "model_metrics": norm_meta,
        "modality_warning": "Wrong-modality images can still receive confident answers. Use only images of the matching modality.",
        "all_findings": all_findings,
        "differential_diagnosis": differential,
        "model_version": model_version,
        "raw_scores": {k: round(float(v), 4) for k, v in all_scores.items()},
        "calibrated_scores": None,
        "prediction_margin": margin,
        "modality": mod_label,
    }


def predict_baseline(name: str, image: Any, classifier_id: str | None = None) -> dict[str, Any]:
    """Run baseline classifier inference for 'ct', 'mr'/'mri', or 'us'."""
    if name.lower() not in {"mr", "mri", "us", "ultrasound", "ct"}:
        raise ValueError(f"Unknown baseline modality: {name}")
    return predict_classifier(name, image, classifier_id=classifier_id)

