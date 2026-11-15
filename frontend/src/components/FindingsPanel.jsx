const URGENCY_COLORS = {
  critical: 'border-sk-red/30 text-sk-red bg-sk-primary',
  high: 'border-sk-orange/30 text-sk-orange bg-sk-primary',
  medium: 'border-sk-quaternary text-sk-muted bg-sk-primary',
  low: 'border-sk-quaternary text-sk-muted bg-sk-primary',
  none: 'border-sk-green/30 text-sk-green bg-sk-primary',
}

const STATUS_LABELS = {
  detected: { text: 'Detected', class: 'bg-sk-red text-white', bar: 'bg-sk-red' },
  possible: { text: 'Possible', class: 'bg-sk-orange text-white', bar: 'bg-sk-orange' },
  unvalidated: { text: 'Baseline', class: 'bg-sk-muted text-white', bar: 'bg-sk-ink' },
}

export default function FindingsPanel({ findings, primaryLabel, isBaseline = false }) {
  if (!findings?.length) return null

  return (
    <div className="card">
      <h3 className="font-display text-lg font-semibold tracking-tight text-sk-ink mb-1">
        {isBaseline ? 'Classifications' : 'Detected Conditions'}
      </h3>
      <p className="text-xs text-sk-muted mb-4">
        {isBaseline
          ? `${findings.length} baseline classes evaluated`
          : `${findings.length} thoracic conditions above threshold`}
      </p>

      <div className="space-y-2">
        {findings.map((f, i) => {
          const isPrimary = f.condition === primaryLabel
          const status = STATUS_LABELS[f.status] || STATUS_LABELS.possible
          const urgency = URGENCY_COLORS[f.urgency] || URGENCY_COLORS.medium

          return (
            <div
              key={f.condition}
              className={`flex items-center gap-3 p-3 rounded-xl border transition-colors ${
                isPrimary
                  ? 'border-sk-blue bg-sk-primary'
                  : 'border-sk-quaternary bg-sk-secondary'
              }`}
            >
              <span className="text-xs font-medium w-6 text-center text-sk-subtle">{i + 1}</span>
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="font-medium text-sm text-sk-ink">{f.condition}</span>
                  {isPrimary && (
                    <span className="text-[11px] bg-sk-blue text-white px-2 py-0.5 rounded-full font-medium">
                      Primary
                    </span>
                  )}
                  <span className={`text-[11px] px-2 py-0.5 rounded-full ${status.class}`}>{status.text}</span>
                  <span className={`text-[11px] px-2 py-0.5 rounded-full border ${urgency}`}>{f.category}</span>
                </div>
                <div className="flex items-center gap-2 mt-2">
                  <div className="flex-1 h-1.5 bg-sk-quaternary rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${status.bar}`}
                      style={{ width: `${Math.min(100, Math.max(0, f.probability * 100))}%` }}
                    />
                  </div>
                  <span className="text-xs font-medium text-sk-muted w-12 text-right tabular-nums">
                    {(f.probability * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
