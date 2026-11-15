import { useState, useEffect } from 'react'
import { patients, studies } from '../api'
import ConfidenceMeter from '../components/ConfidenceMeter'
import DifferentialList from '../components/DifferentialList'
import FindingsPanel from '../components/FindingsPanel'
import PipelineSteps from '../components/PipelineSteps'
import DicomViewer from '../components/DicomViewer'
import { useStudyChat } from '../context/StudyChatContext'

const MODALITIES = [
  { id: 'XR', label: 'X-Ray (MVP)', desc: 'Chest radiograph · 18 thoracic pathologies' },
  { id: 'CT', label: 'CT Chest (Baseline)', desc: 'Research baseline · 4 histology classes' },
  { id: 'MR', label: 'MRI Brain (Baseline)', desc: 'Research baseline · 4 tumour classes' },
  { id: 'US', label: 'Ultrasound (Baseline)', desc: 'Research baseline · 3 breast classes' },
]

const DEMO_CASES = [
  { name: 'Rajesh Kumar', age: 58, sample: 'pneumonia_demo.jpg', label: 'X-Ray Pneumonia', modality: 'XR' },
  { name: 'Priya Sharma', age: 34, sample: 'normal_demo.jpg', label: 'X-Ray Normal', modality: 'XR' },
  { name: 'Amit Singh', age: 62, sample: 'ct_nodule_demo.jpg', label: 'CT Adenocarcinoma', modality: 'CT' },
  { name: 'Meera Iyer', age: 47, sample: 'mri_tumor_demo.jpg', label: 'MRI Glioma', modality: 'MR' },
  { name: 'Ananya Rao', age: 41, sample: 'us_breast_demo.jpg', label: 'Ultrasound Benign', modality: 'US' },
]

export default function Analyze() {
  const [patientName, setPatientName] = useState('')
  const [patientAge, setPatientAge] = useState('')
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [pipelineStep, setPipelineStep] = useState(0)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [modality, setModality] = useState('XR')
  const { setStudyContext } = useStudyChat()

  useEffect(() => {
    if (result?.prediction) {
      setStudyContext({
        patient_name: patientName,
        patient_age: patientAge,
        primary_label: result.prediction.primary_label,
        confidence: result.prediction.confidence,
        severity: result.prediction.severity,
        modality,
        telemetry: result.prediction.volumetrics,
        findings: result.report?.findings,
        impression: result.report?.impression,
        all_findings: result.prediction.differential_diagnosis,
      })
    }
  }, [result, modality, patientName, patientAge, setStudyContext])

  const handleFileChange = (e) => {
    const f = e.target.files[0]
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setError('')
  }

  const loadDemoCase = async (demoCase) => {
    setPatientName(demoCase.name)
    setPatientAge(String(demoCase.age))
    setModality(demoCase.modality || 'XR')
    setError('')
    setResult(null)
    try {
      const token = localStorage.getItem('token')
      let res = await fetch(`/api/v1/demo/samples/${demoCase.sample}`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      })
      if (!res.ok) {
        res = await fetch(`/demo_samples/${demoCase.sample}`)
      }
      if (!res.ok) throw new Error('Could not load clinical demo sample file')
      const blob = await res.blob()
      const f = new File([blob], demoCase.sample, { type: blob.type || 'image/jpeg' })
      setFile(f)
      setPreview(URL.createObjectURL(blob))
    } catch (err) {
      setError(`Failed to load ${demoCase.label}: ${err.message}`)
    }
  }

  const handleAnalyze = async () => {
    if (!file || !patientName) {
      setError('Patient name and scan file are required')
      return
    }
    setLoading(true)
    setError('')
    setPipelineStep(1)
    setResult(null)

    try {
      setPipelineStep(1)
      const { data: patient } = await patients.create({
        name: patientName,
        age: patientAge ? parseInt(patientAge) : null,
      })

      setPipelineStep(2)
      const { data: upload } = await studies.upload(patient.id, file, modality)

      setPipelineStep(3)
      const { data: analysis } = await studies.predict(upload.study_id)

      setPipelineStep(4)
      await new Promise(r => setTimeout(r, 100))

      setPipelineStep(5)
      setResult(analysis)
    } catch (err) {
      const status = err.response?.status
      const detail = err.response?.data?.detail
      if (status === 503) {
        setError(detail || 'This model is not enabled. Baseline models require ENABLE_BASELINE_MODELS=1.')
      } else {
        setError(detail || 'Analysis failed. Verify the backend is running on port 8000.')
      }
    } finally {
      setLoading(false)
    }
  }

  const prediction = result?.prediction
  const report = result?.report
  const study = result?.study
  const tel = prediction?.volumetrics || {}
  const isBaseline = prediction?.status === 'research_baseline' || (modality !== 'XR')

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
        <div>
          <h2 className="page-title">Study Analysis</h2>
          <p className="page-subtitle">Chest Radiography · Chest CT · Brain MRI · Breast Ultrasound</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-sk-muted mr-1">Demo scans:</span>
          {DEMO_CASES.map((d) => (
            <button
              key={d.sample}
              onClick={() => loadDemoCase(d)}
              className="text-xs font-normal px-3 py-1.5 rounded-full border border-sk-quaternary bg-sk-primary text-sk-ink hover:bg-sk-secondary transition-colors"
            >
              {d.label}
            </button>
          ))}
        </div>
      </div>

      <PipelineSteps currentStep={pipelineStep} />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card space-y-5">
          <h3 className="font-display text-xl font-semibold tracking-tight text-sk-ink border-b border-sk-quaternary pb-3">
            Patient & Study Intake
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-sk-ink mb-1">Patient Name</label>
              <input
                type="text"
                value={patientName}
                onChange={(e) => setPatientName(e.target.value)}
                placeholder="e.g. Ramesh Chandra"
                className="input-field"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-sk-ink mb-1">Patient Age</label>
              <input
                type="number"
                value={patientAge}
                onChange={(e) => setPatientAge(e.target.value)}
                placeholder="e.g. 52"
                className="input-field"
              />
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-sk-ink mb-2">Imaging Modality</label>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              {MODALITIES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setModality(m.id)}
                  className={`p-3.5 rounded-xl border text-left transition-colors ${
                    modality === m.id
                      ? 'border-sk-blue bg-sk-primary ring-1 ring-sk-blue'
                      : 'border-sk-quaternary bg-sk-secondary hover:bg-sk-primary'
                  }`}
                >
                  <p className="font-semibold text-sk-ink">{m.label}</p>
                  <p className="text-sk-muted mt-0.5">{m.desc}</p>
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-sk-ink mb-1">Scan (PNG / JPG / DICOM)</label>
            <div className={`border border-dashed rounded-2xl p-4 text-center transition-colors ${
              preview ? 'border-sk-blue bg-sk-primary' : 'border-sk-quaternary bg-sk-secondary hover:border-sk-muted'
            }`}>
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.dcm,.dicom"
                onChange={handleFileChange}
                className="hidden"
                id="file-upload"
              />
              <label htmlFor="file-upload" className="cursor-pointer block">
                {preview ? (
                  <img src={preview} alt="Preview" className="max-h-56 mx-auto rounded-xl" />
                ) : (
                  <div className="text-sk-muted py-8">
                    <svg className="w-10 h-10 mx-auto mb-2 text-sk-subtle" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                        d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                    </svg>
                    <p className="font-medium text-sm text-sk-ink">Select or drop a scan file</p>
                    <p className="text-xs text-sk-muted mt-1">PNG, JPG, DICOM supported</p>
                  </div>
                )}
              </label>
            </div>
          </div>

          {error && (
            <div className="bg-sk-primary border border-sk-red/40 text-sk-red text-sm rounded-xl p-3.5">
              <p className="font-semibold">
                {error.includes('rejected') || error.includes('Invalid') || error.includes('photograph')
                  ? 'Image Rejected'
                  : 'Error'}
              </p>
              <p className="text-xs mt-0.5 leading-relaxed">{error}</p>
            </div>
          )}

          <button
            onClick={handleAnalyze}
            disabled={loading || !file}
            className="btn-primary w-full py-3"
          >
            {loading ? (
              <span className="flex items-center justify-center gap-2">
                <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                Running Analysis...
              </span>
            ) : 'Run Analysis'}
          </button>
        </div>

        <div className="space-y-5">
          {!result ? (
            <div className="card min-h-[400px] flex items-center justify-center">
              <div className="text-center text-sk-muted max-w-xs">
                <p className="font-medium text-sk-ink">Results will appear here</p>
                <p className="text-sm text-sk-muted mt-2">Select a demo scan or upload an image to begin</p>
              </div>
            </div>
          ) : (
            <>
              <div className="card space-y-5">
                {isBaseline && (
                  <div className="bg-sk-primary border border-sk-orange/40 text-sk-orange px-4 py-2.5 rounded-xl text-xs font-medium">
                    Research baseline model — intended for decision support only, not standalone clinical diagnosis.
                  </div>
                )}

                <div className="flex items-center justify-between gap-3">
                  <h3 className="font-display text-lg font-semibold tracking-tight text-sk-ink">
                    {isBaseline ? 'Baseline Classification' : 'Classification Result'}
                  </h3>
                  <span className="text-xs text-sk-muted font-mono">{prediction.model_version?.split('(')[0]}</span>
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <div className={`text-3xl font-display font-semibold tracking-tight ${
                    isBaseline
                      ? 'text-sk-ink'
                      : prediction.primary_label.includes('Normal') || prediction.primary_label.includes('No Acute') || prediction.primary_label.includes('Negative')
                      ? 'text-sk-green'
                      : 'text-sk-red'
                  }`}>{prediction.primary_label}</div>

                  {!isBaseline ? (
                    <span className={
                      prediction.uncertainty_level === 'high' ? 'badge-success' :
                      prediction.uncertainty_level === 'medium' ? 'badge-warn' : 'badge-danger'
                    }>
                      {prediction.uncertainty_level === 'needs_review' ? 'Needs Review' :
                       `${prediction.uncertainty_level} confidence`}
                    </span>
                  ) : (
                    <span className="badge">
                      Score: {(prediction.confidence * 100).toFixed(1)}%
                    </span>
                  )}
                </div>

                {!isBaseline && <ConfidenceMeter confidence={prediction.confidence} />}

                {isBaseline && prediction.model_metrics && (
                  <div className="bg-sk-primary border border-sk-quaternary rounded-xl p-4 text-xs">
                    <div className="font-semibold text-sk-ink uppercase tracking-wider text-[11px] mb-2.5 border-b border-sk-quaternary pb-1.5">
                      Model Benchmark Metrics
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sk-ink">
                      <div>
                        <span className="text-sk-muted font-medium">Test Accuracy: </span>
                        <span className="font-mono font-semibold">
                          {prediction.model_metrics.accuracy !== null && prediction.model_metrics.accuracy !== undefined
                            ? (prediction.model_metrics.accuracy * 100).toFixed(1) + '%'
                            : 'null'}
                        </span>
                        {prediction.model_metrics.accuracy_ci && (
                          <span className="text-sk-subtle text-[10px] ml-1">
                            (95% CI: {(prediction.model_metrics.accuracy_ci[0] * 100).toFixed(1)}%–{(prediction.model_metrics.accuracy_ci[1] * 100).toFixed(1)}%)
                          </span>
                        )}
                      </div>
                      <div>
                        <span className="text-sk-muted font-medium">Macro AUC: </span>
                        <span className="font-mono font-semibold">
                          {prediction.model_metrics.macro_auc !== null && prediction.model_metrics.macro_auc !== undefined
                            ? prediction.model_metrics.macro_auc.toFixed(3)
                            : 'null'}
                        </span>
                        {prediction.model_metrics.macro_auc_ci && (
                          <span className="text-sk-subtle text-[10px] ml-1">
                            (95% CI: {prediction.model_metrics.macro_auc_ci[0].toFixed(3)}–{prediction.model_metrics.macro_auc_ci[1].toFixed(3)})
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {prediction.all_scores && (
                  <div className="bg-sk-primary border border-sk-quaternary rounded-xl p-4 sm:p-5">
                    <div className="text-xs font-semibold text-sk-ink uppercase tracking-wider mb-3.5">
                      All Class Probabilities
                    </div>
                    <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                      {Object.entries(prediction.all_scores).map(([cls, score]) => (
                        <div key={cls} className="flex items-center justify-between gap-4 text-[13px]">
                          <span className={`truncate ${cls === prediction.primary_label ? 'text-sk-ink font-semibold' : 'text-sk-muted'}`}>
                            {cls}
                          </span>
                          <div className="flex items-center gap-3 shrink-0">
                            <div className="w-28 bg-sk-tertiary rounded-full h-2 overflow-hidden border border-sk-quaternary">
                              <div
                                className={`h-2 rounded-full ${cls === prediction.primary_label ? 'bg-sk-blue' : 'bg-sk-ink'}`}
                                style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }}
                              />
                            </div>
                            <span className="font-mono text-xs text-sk-ink w-12 text-right tabular-nums">
                              {(score * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {!isBaseline && tel?.anatomical_location && (
                  <div className="pt-1 flex flex-wrap items-center gap-2 text-xs">
                    <span className="badge">{tel.anatomical_location}</span>
                    {tel.diameter_mm > 0 && <span className="badge">~{tel.diameter_mm} mm span</span>}
                    {tel.volume_mm3 > 0 && <span className="badge">{tel.volume_mm3} mm³ ({tel.mass_g} g)</span>}
                    {tel.volume_ml > 0 && <span className="badge">{tel.volume_ml} mL ({tel.mass_g} g)</span>}
                    {tel.birads && <span className="badge">{tel.birads}</span>}
                  </div>
                )}

                {prediction?.modality_validation?.warning && (
                  <div className="text-sm bg-sk-primary border border-sk-orange/40 text-sk-orange rounded-xl px-4 py-3">
                    {prediction.modality_validation.warning}
                  </div>
                )}
                {(prediction.primary_label === 'Modality Mismatch' || prediction.primary_label === 'Invalid Image Rejected') && (
                  <div className="text-sm bg-sk-primary border border-sk-red/40 text-sk-red rounded-xl px-4 py-3">
                    {prediction?.rejection_reason
                      || prediction?.modality_validation?.warning
                      || prediction?.report_extra
                      || 'The uploaded scan does not match the selected modality or was rejected.'}
                  </div>
                )}
              </div>

              {prediction.heatmap_url && (
                <div className="card">
                  <h3 className="font-display text-lg font-semibold tracking-tight text-sk-ink mb-1">Grad-CAM Localization</h3>
                  <p className="text-xs text-sk-muted mb-3">Image regions contributing to the primary classification</p>
                  <img src={prediction.heatmap_url} alt="Grad-CAM"
                    className="w-full rounded-xl border border-sk-quaternary" />
                </div>
              )}

              {study && (
                <div className="card">
                  <DicomViewer
                    studyId={study.id}
                    fileType={study.file_type}
                    imageUrl={study.image_url}
                    patientName={patientName}
                  />
                </div>
              )}

              {(prediction.all_findings?.length > 0) ? (
                <FindingsPanel
                  findings={prediction.all_findings}
                  primaryLabel={prediction.primary_label}
                  isBaseline={isBaseline}
                />
              ) : prediction.differential_diagnosis?.length > 0 && (
                <div className="card">
                  <h3 className="font-display text-lg font-semibold tracking-tight text-sk-ink mb-3">Differential Diagnosis</h3>
                  <DifferentialList items={prediction.differential_diagnosis} />
                </div>
              )}

              {report && (
                <div className="card">
                  <div className="flex items-center justify-between mb-4">
                    <div>
                      <h3 className="font-display text-lg font-semibold tracking-tight text-sk-ink">Clinical Report</h3>
                      <p className="text-xs text-sk-muted">Structured findings and measurements</p>
                    </div>
                    {report.pdf_url && (
                      <a
                        href={report.pdf_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="btn-primary text-sm flex items-center gap-1.5 text-white no-underline"
                      >
                        Download PDF
                      </a>
                    )}
                  </div>
                  <div className="space-y-4 text-sm bg-sk-primary rounded-xl p-4 border border-sk-quaternary">
                    <div>
                      <p className="font-semibold text-sk-ink uppercase text-xs tracking-wider">Findings</p>
                      <div className="text-sk-ink mt-2 leading-relaxed" dangerouslySetInnerHTML={{ __html: report.findings }} />
                    </div>
                    <div className="border-t border-sk-quaternary pt-4">
                      <p className="font-semibold text-sk-ink uppercase text-xs tracking-wider">Impression</p>
                      <div className="text-sk-ink mt-2 leading-relaxed" dangerouslySetInnerHTML={{ __html: report.impression }} />
                    </div>
                  </div>
                  <p className="text-xs text-sk-muted mt-3">
                    Clinical decision support summary. Final interpretation by a licensed radiologist is required.
                  </p>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  )
}
