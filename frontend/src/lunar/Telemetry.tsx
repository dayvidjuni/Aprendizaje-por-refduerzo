import { ACTION_LABEL, ACTION_SHORT, OUTCOME_LABEL, fmt, type LunarEpisode } from '../api'
import { Icon } from '../components/Icon'

export function frameAt(ep: LunarEpisode, index: number) {
  return index >= ep.frames.length ? ep.final : ep.frames[index]
}

export function ActionIndicator({ action }: { action: number | null | undefined }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 4 }} aria-label="Acción seleccionada">
      {ACTION_SHORT.map((a, i) => (
        <div
          key={a}
          title={ACTION_LABEL[i]}
          style={{
            textAlign: 'center',
            padding: '6px 2px',
            borderRadius: 4,
            fontSize: '0.74rem',
            fontFamily: 'var(--font-mono)',
            border: '1px solid',
            borderColor: action === i ? 'var(--terracota-ink)' : 'var(--line)',
            background: action === i ? 'var(--terracota-ink)' : 'var(--paper)',
            color: action === i ? 'var(--ivory)' : 'var(--ink-3)',
            transition: 'background 0.08s',
          }}
        >
          <div style={{ fontSize: '0.62rem', opacity: 0.8 }}>a = {i}</div>
          {a}
        </div>
      ))}
    </div>
  )
}

export function QBars({ q, action }: { q?: number[]; action: number | null | undefined }) {
  if (!q) return <p className="muted" style={{ fontSize: '0.82rem', margin: 0 }}>El agente aleatorio no estima valores Q.</p>
  const max = Math.max(...q.map((v) => Math.abs(v)), 1)
  return (
    <div style={{ display: 'grid', gap: 4 }}>
      {q.map((v, i) => (
        <div key={i} style={{ display: 'grid', gridTemplateColumns: '74px 1fr 56px', alignItems: 'center', gap: 8, fontSize: '0.78rem' }}>
          <span className="mono" style={{ color: 'var(--ink-3)' }}>Q(s, {ACTION_SHORT[i]})</span>
          <div style={{ position: 'relative', height: 10, background: 'var(--sand)', borderRadius: 3 }}>
            <div
              style={{
                position: 'absolute',
                left: v >= 0 ? '50%' : `${50 - (Math.abs(v) / max) * 50}%`,
                width: `${(Math.abs(v) / max) * 50}%`,
                top: 0,
                bottom: 0,
                borderRadius: 3,
                background: i === action ? 'var(--terracota-ink)' : 'var(--line-strong)',
              }}
            />
            <div style={{ position: 'absolute', left: '50%', top: -2, bottom: -2, width: 1, background: 'var(--ink-3)' }} />
          </div>
          <span className="mono" style={{ textAlign: 'right' }}>{fmt(v, 1)}</span>
        </div>
      ))}
    </div>
  )
}

export function Telemetry({ ep, index, compact = false }: { ep: LunarEpisode; index: number; compact?: boolean }) {
  const f = frameAt(ep, index)
  const done = index >= ep.frames.length
  const ret = done ? ep.return : index > 0 ? ep.frames[index - 1].return ?? 0 : 0
  const lastReward = index > 0 ? ep.frames[Math.min(index, ep.frames.length) - 1].reward ?? 0 : 0
  const speed = Math.hypot(f.obs[2], f.obs[3])
  const items: [string, string][] = [
    ['Paso', `${Math.min(index, ep.length)} / ${ep.length}`],
    ['Retorno', fmt(ret, 1)],
    ['Recompensa paso', fmt(lastReward, 2)],
    ['Posición x', fmt(f.obs[0], 2)],
    ['Altura y', fmt(f.obs[1], 2)],
    ['Velocidad', fmt(speed, 2)],
    ['Inclinación', `${fmt((f.angle * 180) / Math.PI, 1)}°`],
    ['Patas', `${f.contact[0] ? 'I' : '·'} ${f.contact[1] ? 'D' : '·'}`],
  ]
  return (
    <div style={{ display: 'grid', gap: 12 }}>
      <div className="readout">
        {(compact ? items.slice(0, 4) : items).map(([k, v]) => (
          <div key={k}>
            <div className="k">{k}</div>
            <div className="v">{v}</div>
          </div>
        ))}
      </div>
      {!compact && <ActionIndicator action={done ? null : f.action} />}
      {done && <OutcomeBanner ep={ep} />}
    </div>
  )
}

export function OutcomeBanner({ ep }: { ep: LunarEpisode }) {
  const good = ep.outcome === 'aterrizaje'
  const tone = good ? 'info' : ep.outcome === 'tiempo_agotado' ? '' : 'warn'
  return (
    <div className={`notice ${tone}`} role="status" style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
      <Icon name={good ? 'check' : ep.outcome === 'tiempo_agotado' ? 'clock' : 'cross'} />
      <div>
        <strong>{OUTCOME_LABEL[ep.outcome]}</strong>
        {good && (ep.on_pad ? ' dentro de la plataforma' : ' fuera de la plataforma')} · retorno {fmt(ep.return, 1)} en {ep.length} pasos
        {ep.success ? ' · supera el umbral de 200 puntos' : ' · no alcanza el umbral de 200 puntos'}
      </div>
    </div>
  )
}
