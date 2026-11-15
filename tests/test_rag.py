import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.rag_service import (
    _is_truncated_reply,
    answer_clinical_query_sync,
)


def test_rag_supported_modalities_query():
    reply = answer_clinical_query_sync("Which modalities are supported?", study_context=None)
    assert "Chest X-Ray" in reply
    assert "Chest CT" in reply
    assert "Brain MRI" in reply
    assert "Breast Ultrasound" in reply
    assert "Hello!" not in reply


def test_rag_report_show_with_study_context():
    ctx = {
        "primary_label": "Pneumonia",
        "confidence": 0.897,
        "modality": "XR",
        "telemetry": {"anatomical_location": "Right Lower Lobe (basilar)", "diameter_mm": 156.9},
        "impression": "<p>Right lower lobe pneumonia; correlate clinically.</p>",
    }
    reply = answer_clinical_query_sync("what does this report show?", study_context=ctx)
    lower_reply = reply.lower()
    assert "pneumonia" in lower_reply
    assert "89.7%" in reply
    assert "right lower lobe" in lower_reply
    assert not _is_truncated_reply(reply, "STOP")


def test_truncated_reply_detection():
    assert _is_truncated_reply("This chest radiograph shows", "MAX_TOKENS") is True
    assert _is_truncated_reply("", "STOP") is True
    assert _is_truncated_reply("This chest radiograph shows right lower lobe pneumonia.", "STOP") is False
