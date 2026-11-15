export default function ConfidenceMeter({ confidence }) {
  const pct = Math.round(confidence * 1000) / 10
  const barColor =
    confidence >= 0.85
      ? 'bg-sk-green'
      : confidence >= 0.65
      ? 'bg-sk-orange'
      : 'bg-sk-red'

  return (
    <div>
      <div className="flex justify-between text-sm mb-2">
        <span className="text-sk-muted">Confidence</span>
        <span className="font-display font-semibold text-sk-ink tabular-nums">{pct}%</span>
      </div>
      <div className="w-full h-2 bg-sk-quaternary rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full ${barColor} transition-all duration-500 ease-out`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}
