const STEPS = [
  { id: 1, label: 'Preprocessing', desc: 'Normalize & resize' },
  { id: 2, label: 'Inference', desc: 'Classifier pass' },
  { id: 3, label: 'Localization', desc: 'Grad-CAM map' },
  { id: 4, label: 'Report', desc: 'Clinical findings' },
  { id: 5, label: 'Complete', desc: 'Results ready' },
]

export default function PipelineSteps({ currentStep }) {
  return (
    <div className="card">
      <div className="flex items-center justify-between gap-2 overflow-x-auto pb-1">
        {STEPS.map((step, i) => {
          const done = currentStep >= step.id
          const active = currentStep === step.id

          return (
            <div key={step.id} className="flex items-center gap-2 flex-1 min-w-0">
              <div className={`flex-shrink-0 w-7 h-7 rounded-full flex items-center justify-center text-xs font-medium transition-colors ${
                done ? 'bg-sk-blue text-white' :
                active ? 'bg-sk-primary text-sk-blue border border-sk-blue' :
                'bg-sk-primary text-sk-subtle border border-sk-quaternary'
              }`}>
                {done && currentStep > step.id ? '✓' : step.id}
              </div>

              <div className="min-w-0 hidden sm:block">
                <p className={`text-xs font-medium truncate ${done ? 'text-sk-ink' : 'text-sk-muted'}`}>
                  {step.label}
                </p>
                <p className="text-[11px] text-sk-subtle truncate">{step.desc}</p>
              </div>

              {i < STEPS.length - 1 && (
                <div className={`flex-1 h-px mx-1 transition-colors ${
                  done ? 'bg-sk-blue' : 'bg-sk-quaternary'
                }`} />
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
