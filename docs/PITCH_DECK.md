# 12-Slide Capstone Presentation Outline

**Title:** Radiology AI Assistant — Explainable Multi-Modality Clinical Decision Support

Copy each slide into PowerPoint for final-year capstone evaluation. Demo X-ray live; show CT/MRI/US as working research baseline pipelines in the same platform.

---

## Slide 1 — Title
**Radiology AI Assistant**  
Computer vision platform with PACS integration and explainable imaging analytics  

Team | Radiology AI 2026  
*Assists radiologists. Does not replace them.*

---

## Slide 2 — Problem
- Imaging volumes rising; radiologist shortage (India ~1 : 100,000)
- Fatigue → missed findings
- Existing AI: black box, no PACS, no reports
- **Need:** triage + detect + **explain** + hospital workflow

---

## Slide 3 — Solution
One platform:
- Upload / PACS DICOM (X-ray, CT, MRI, Ultrasound)
- Modality-specific AI
- Grad-CAM heatmaps + confidence + uncertainty
- Structured report + PDF
- Orthanc PACS, DICOMweb, HL7/FHIR

---

## Slide 4 — Production MVP vs Research Baselines

| Production MVP (XR) | Research Baselines (CT / MR / US) |
|---|---|
| **Chest X-ray** DenseNet121 / CheXNet (`all_scores` across 18 pathologies) | Chest CT (4 histology classes) |
| Calibrated findings + Grad-CAM | Brain MRI (4 tumour classes) |
| Report + PDF + dashboard | Breast Ultrasound (3 BI-RADS/BUSI classes) |
| Orthanc + DICOMweb + FHIR | Selectable backbones (`densenet121`, `resnet50`, `efficientnet_b0`, `convnext_tiny`) |

X-ray serves as the primary clinical workflow, while CT, MRI, and Ultrasound run as live, fail-closed research baseline pipelines in the same product.

---

## Slide 5 — Live Demo (2 min)
1. Login doctor@radiology.ai  
2. Analyze → Pneumonia Case → Run  
3. Show: prediction, confidence, Grad-CAM, 12 findings, PDF  
4. Switch modality to CT / MRI / US and upload a scan  
5. Patients → progression graph  

---

## Slide 6 — Architecture
```
User / PACS → Ingestion (pydicom, CLAHE, windowing)
           → Inference engine (XR DenseNet | CT | MR | US)
           → Explainability (Captum Grad-CAM)
           → CDS (triage, report, FHIR DiagnosticReport)
           → Dashboard + Cornerstone viewer + Orthanc
```

---

## Slide 7 — Tech Stack
AI: PyTorch, TorchXRayVision, Captum, OpenCV  
Future: MONAI, nnU-Net, MedSAM  
Backend: FastAPI, Celery, SQLite, JWT  
Frontend: React, Tailwind, Chart.js, Cornerstone.js  
PACS: Orthanc, DICOMweb QIDO-RS / WADO-RS  
Interop: HL7 FHIR ImagingStudy + DiagnosticReport  
Deploy: Docker Compose

---

## Slide 8 — Datasets & Models
| Modality | Dataset | Model |
|----------|---------|--------|
| X-ray | ChestX-ray14, RSNA Pneumonia | DenseNet121 / CheXNet |
| CT | LIDC-IDRI, DeepLesion | nnU-Net (hooked) |
| MRI | BraTS | 3D U-Net / MONAI (hooked) |
| US | BUSI | MedSAM + BI-RADS (hooked) |

Metrics: Accuracy, Precision, Recall, F1, AUC

---

## Slide 9 — Explainability & Safety
- Grad-CAM overlay (why the AI decided)
- Confidence meter + “Needs human review”
- Severity + differential diagnosis
- Audit logs, RBAC, encrypted images
- Every report: *final interpretation by radiologist required*

---

## Slide 10 — PACS / Hospital
- Orthanc Docker simulation
- DICOM upload → PACS
- DICOMweb QIDO-RS, WADO-RS APIs
- FHIR ImagingStudy + DiagnosticReport
- Cornerstone.js viewer

---

## Slide 11 — Impact & Market
- 30 min report → ~30 sec AI draft
- Rural / tele-radiology
- India imaging market growth
- SaaS hospital + API for telemedicine

---

## Slide 12 — Future Work & Close
Final-year capstone project: working X-ray CDS + multi-modality classifier registry.  
**Future Work:** prospective clinical validation, hospital PACS pilot, and multi-center datasets.  
**Line:** *Assists radiologists with transparent evidence; final interpretation remains with the clinician.*

---

## Capstone Summary Line
> "Our capstone delivers an explainable chest X-ray CDS workflow alongside a unified classifier registry for Chest CT, Brain MRI, and Breast Ultrasound—complete with Orthanc PACS, DICOMweb, HL7 FHIR, and empirical benchmark transparency."
