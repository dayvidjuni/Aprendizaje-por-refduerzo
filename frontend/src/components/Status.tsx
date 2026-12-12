import type { ReactNode } from 'react'
import { Icon } from './Icon'

export function Loading({ label = 'Cargando datos reales del servidor' }: { label?: string }) {
  return (
    <div style={{ display: 'flex', gap: 10, alignItems: 'center', color: 'var(--ink-2)', padding: '12px 0' }}>
      <span className="spinner" />
      {label}
    </div>
  )
}

export function ServerError({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="notice warn" role="alert" style={{ display: 'flex', gap: 12, alignItems: 'center', justifyContent: 'space-between' }}>
      <span style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
        <Icon name="warning" />
        {message}. Verifique que el backend FastAPI esté en ejecución en el puerto 8000.
      </span>
      {onRetry && (
        <button className="btn ghost" onClick={onRetry}>
          <Icon name="reset" size={15} /> Reintentar
        </button>
      )}
    </div>
  )
}

export function Pending({ children }: { children: ReactNode }) {
  return (
    <div className="notice" role="status" style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
      <Icon name="clock" />
      <span>{children}</span>
    </div>
  )
}

export function SectionTitle({ num, title, children }: { num: string; title: string; children?: ReactNode }) {
  return (
    <div className="section-title" style={{ display: 'block' }}>
      <div className="eyebrow">{num}</div>
      <div>
        <h1 style={{ margin: '4px 0 0' }}>{title}</h1>
        {children && <p className="muted" style={{ margin: '6px 0 0', maxWidth: '80ch' }}>{children}</p>}
      </div>
    </div>
  )
}
