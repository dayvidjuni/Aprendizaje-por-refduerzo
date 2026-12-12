import { motion } from 'framer-motion'
import { fmt, money, type InventoryDay, type InventoryEpisode } from '../api'
import type { Phase } from './Warehouse'

export const DAY_NAMES = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
export const PHASE_LABEL = ['Revisión del inventario y pedido', 'Llegada y reposición', 'Demanda y ventas', 'Cierre económico del día']

export function cumulative(ep: InventoryEpisode, day: number, phase: Phase) {
  const upto = ep.days.slice(0, phase === 3 ? day + 1 : day)
  const sum = (k: keyof InventoryDay) => upto.reduce((a, d) => a + (d[k] as number), 0)
  return {
    profit: sum('profit'),
    revenue: sum('revenue'),
    costs: sum('purchase_cost') + sum('order_cost') + sum('holding_cost') + sum('penalty'),
    unmet: sum('unmet'),
    demand: sum('demand'),
    sold: sum('sold'),
  }
}

export function Indicators({ ep, day, phase }: { ep: InventoryEpisode; day: number; phase: Phase }) {
  const d = ep.days[day]
  const c = cumulative(ep, day, phase)
  const shown = (p: Phase, v: string) => (phase >= p ? v : '·')
  const inv = phase === 0 ? d.inventory_start : phase === 1 ? d.available : d.inventory_end
  const items: [string, string, string?][] = [
    ['Día', `${day + 1} / ${ep.days.length}`, DAY_NAMES[d.weekday]],
    ['Inventario', `${inv} u`],
    ['Pedido', `${d.ordered} u`, d.received !== d.ordered ? `recibido ${d.received}` : undefined],
    ['Demanda', shown(2, `${d.demand} u`), `esperada ${fmt(d.expected_demand, 0)}`],
    ['Vendido', shown(2, `${d.sold} u`)],
    ['Faltante', shown(2, `${d.unmet} u`)],
    ['Beneficio del día', shown(3, money(d.profit))],
    ['Beneficio acumulado', money(c.profit)],
    ['Costos acumulados', money(c.costs)],
    ['Nivel de servicio', c.demand ? `${fmt((c.sold / c.demand) * 100, 1)} %` : '—'],
  ]
  return (
    <div className="readout" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(118px, 1fr))' }}>
      {items.map(([k, v, sub]) => (
        <div key={k}>
          <div className="k">{k}</div>
          <div className="v" style={{ color: k === 'Faltante' && phase >= 2 && d.unmet > 0 ? 'var(--bad)' : undefined }}>{v}</div>
          {sub && <div style={{ fontSize: '0.7rem', color: 'var(--ink-3)' }}>{sub}</div>}
        </div>
      ))}
    </div>
  )
}

export function RewardBreakdown({ d, params, visible }: { d: InventoryDay; params: InventoryEpisode['params']; visible: boolean }) {
  const rows: [string, number, string][] = [
    ['Ingresos por ventas', d.revenue, `${d.sold} u × ${params.price}`],
    ['Costo de adquisición', -d.purchase_cost, `${d.received} u × ${params.unit_cost}`],
    ['Costo fijo de pedido', -d.order_cost, d.received > 0 ? 'se pidió mercadería' : 'sin pedido'],
    ['Costo de almacenamiento', -d.holding_cost, `${d.inventory_end} u × ${params.holding_cost}`],
    ['Penalización por faltante', -d.penalty, `${d.unmet} u × ${params.stockout_penalty}`],
  ]
  if (d.salvage) rows.push(['Valor residual del último día', d.salvage, `${d.inventory_end} u × ${params.salvage_value}`])
  const max = Math.max(...rows.map((r) => Math.abs(r[1])), 1)
  return (
    <div style={{ display: 'grid', gap: 6, opacity: visible ? 1 : 0.35, transition: 'opacity 0.3s' }}>
      {rows.map(([k, v, detail]) => (
        <div key={k} style={{ display: 'grid', gridTemplateColumns: '170px 1fr 86px', gap: 10, alignItems: 'center', fontSize: '0.84rem' }}>
          <div>
            <div>{k}</div>
            <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--ink-3)' }}>{detail}</div>
          </div>
          <div style={{ height: 12, background: 'var(--sand)', borderRadius: 3, position: 'relative' }}>
            <motion.div
              animate={{ width: visible ? `${(Math.abs(v) / max) * 100}%` : '0%' }}
              transition={{ duration: 0.4 }}
              style={{ position: 'absolute', left: 0, top: 0, bottom: 0, borderRadius: 3, background: v >= 0 ? 'var(--oliva)' : 'var(--terracota)' }}
            />
          </div>
          <div className="mono" style={{ textAlign: 'right', color: v < 0 ? 'var(--terracota-ink)' : 'var(--oliva-ink)' }}>
            {v >= 0 ? '+' : '−'}
            {fmt(Math.abs(v), 1)}
          </div>
        </div>
      ))}
      <div style={{ display: 'grid', gridTemplateColumns: '170px 1fr 86px', gap: 10, borderTop: '1.5px solid var(--carbon)', paddingTop: 6, fontWeight: 600 }}>
        <div>Recompensa del día</div>
        <div className="muted" style={{ fontWeight: 400, fontSize: '0.8rem' }}>
          beneficio neto que recibe el agente
        </div>
        <div className="mono" style={{ textAlign: 'right' }}>{fmt(d.profit, 1)}</div>
      </div>
    </div>
  )
}
