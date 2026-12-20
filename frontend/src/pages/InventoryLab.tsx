import { memo, useCallback, useEffect, useMemo, useState } from 'react'
import { api, fmt, money, pct, type InventoryEpisode } from '../api'
import { Icon, type IconName } from '../components/Icon'
import { COLORS, Plot } from '../components/Plot'
import { Loading, Pending, ServerError } from '../components/Status'
import { useApi } from '../hooks/useApi'
import { DAY_NAMES, Indicators, PHASE_LABEL, RewardBreakdown } from '../inventory/DayPanels'
import { useDayPlayer } from '../inventory/useDayPlayer'
import { Warehouse } from '../inventory/Warehouse'
import HistoricNotice from '../components/HistoricNotice'

type Mode = 'individual' | 'comparacion' | 'analisis' | 'config'

const MODES: { id: Mode; label: string; icon: IconName }[] = [
  { id: 'individual', label: 'Simulación individual', icon: 'box' },
  { id: 'comparacion', label: 'PPO vs. política (s, S)', icon: 'compare' },
  { id: 'analisis', label: 'Análisis económico', icon: 'coin' },
  { id: 'config', label: 'Configuración de escenarios', icon: 'settings' },
]

interface ScenarioInfo {
  scenarios: { id: string; label: string; lambdas: number[] }[]
  defaults: Record<string, number | string | number[]>
  ss_tuned: Record<string, { s: number; S: number; mean_profit: number }> | null
}

interface Config {
  scenario: string
  seed: number
  ppo_seed: number
  price: number
  unit_cost: number
  holding_cost: number
  order_cost: number
  stockout_penalty: number
  lambdas: number[]
  customSS: boolean
  s: number
  S: number
}

const ECON: { key: keyof Config; label: string; step: number }[] = [
  { key: 'price', label: 'Precio de venta', step: 0.5 },
  { key: 'unit_cost', label: 'Costo de adquisición', step: 0.5 },
  { key: 'holding_cost', label: 'Costo de almacenamiento', step: 0.05 },
  { key: 'order_cost', label: 'Costo fijo de pedido', step: 5 },
  { key: 'stockout_penalty', label: 'Penalización por faltante', step: 0.5 },
]

function requestBody(c: Config, policy: 'PPO' | 'sS') {
  return {
    scenario: c.scenario,
    policy,
    seed: c.seed,
    ppo_seed: c.ppo_seed,
    price: c.price,
    unit_cost: c.unit_cost,
    holding_cost: c.holding_cost,
    order_cost: c.order_cost,
    stockout_penalty: c.stockout_penalty,
    lambdas: c.lambdas,
    s: c.customSS ? c.s : null,
    S: c.customSS ? c.S : null,
  }
}

function Controls({ p, speed, setSpeed, disabled }: { p: ReturnType<typeof useDayPlayer>; speed: number; setSpeed: (n: number) => void; disabled: boolean }) {
  return (
    <div className="controls" style={{ alignItems: 'center' }}>
      {p.playing ? (
        <button className="btn" onClick={p.pause}>
          <Icon name="pause" size={15} /> Pausar
        </button>
      ) : (
        <button className="btn" onClick={p.play} disabled={disabled}>
          <Icon name="play" size={15} /> Iniciar
        </button>
      )}
      <button className="btn ghost" onClick={p.stepDay} disabled={disabled}>
        <Icon name="step" size={15} /> Avanzar un día
      </button>
      <button className="btn ghost" onClick={p.reset} disabled={disabled}>
        <Icon name="reset" size={15} /> Reiniciar
      </button>
      <div className="segmented" role="group" aria-label="Velocidad">
        {[0.5, 1, 2, 4, 8].map((s) => (
          <button key={s} className={s === speed ? 'on' : ''} onClick={() => setSpeed(s)}>
            {s}×
          </button>
        ))}
      </div>
    </div>
  )
}

function PhaseStrip({ phase }: { phase: number }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 4 }}>
      {PHASE_LABEL.map((l, i) => (
        <div
          key={l}
          style={{
            fontSize: '0.75rem',
            padding: '5px 8px',
            borderRadius: 4,
            border: '1px solid',
            borderColor: i === phase ? 'var(--carbon)' : 'var(--line)',
            background: i === phase ? 'var(--carbon)' : i < phase ? 'var(--sand)' : 'var(--paper)',
            color: i === phase ? 'var(--ivory)' : 'var(--ink-2)',
          }}
        >
          <span className="mono">{i + 1}.</span> {l}
        </div>
      ))}
    </div>
  )
}

function Warnings({ ep }: { ep: InventoryEpisode }) {
  if (!ep.warnings.length) return null
  return (
    <div className="notice warn" role="alert" style={{ display: 'flex', gap: 8 }}>
      <Icon name="warning" />
      <div>
        {ep.warnings.map((w) => (
          <div key={w}>{w}</div>
        ))}
        <div className="mono" style={{ fontSize: '0.75rem', marginTop: 4 }}>
          Cambios: {ep.changes.map((c) => c.field).join(', ')}
        </div>
      </div>
    </div>
  )
}

function PolicyCaption({ ep }: { ep: InventoryEpisode }) {
  return (
    <span className="muted" style={{ fontSize: '0.84rem' }}>
      {ep.policy === 'PPO' ? String(ep.detail.model) : `Política (s, S) con s = ${ep.detail.s} y S = ${ep.detail.S}, ${ep.detail.origin}`}
    </span>
  )
}

function SingleMode({ cfg }: { cfg: Config }) {
  const [policy, setPolicy] = useState<'PPO' | 'sS'>('PPO')
  const [ep, setEp] = useState<InventoryEpisode | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [speed, setSpeed] = useState(1)
  const p = useDayPlayer(ep?.days.length ?? 0, speed, ep)
  useEffect(() => {
    let active = true
    setEp(null)
    setError(null)
    api.post<InventoryEpisode>('/api/inventory/simulate', requestBody(cfg, policy))
      .then((next) => { if (active) setEp(next) })
      .catch((e: Error) => { if (active) setError(e.message) })
    return () => { active = false }
  }, [cfg, policy])
  const d = ep?.days[p.day]
  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <div className="controls">
        <div className="field">
          Política
          <div className="segmented">
            <button className={policy === 'PPO' ? 'on' : ''} onClick={() => setPolicy('PPO')}>
              <Icon name="brain" size={14} /> Agente PPO
            </button>
            <button className={policy === 'sS' ? 'on' : ''} onClick={() => setPolicy('sS')}>
              <Icon name="target" size={14} /> Política (s, S)
            </button>
          </div>
        </div>
        {ep && <PolicyCaption ep={ep} />}
      </div>
      {error && <ServerError message={error} />}
      {ep && <Warnings ep={ep} />}
      {!ep && !error && <Loading />}
      {ep && d && (
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.5fr) minmax(320px, 1fr)', gap: 20 }} className="viewer">
          <div className="panel instrument" style={{ display: 'grid', gap: 12 }}>
            <PhaseStrip phase={p.phase} />
            <Warehouse day={d} phase={p.phase} capacity={ep.params.capacity} accent={ep.policy === 'PPO' ? COLORS.ppo : COLORS.ss} title={`${DAY_NAMES[d.weekday]} · día ${p.day + 1}`} />
            <Controls p={p} speed={speed} setSpeed={setSpeed} disabled={!ep} />
          </div>
          <div style={{ display: 'grid', gap: 16, alignContent: 'start' }}>
            <Indicators ep={ep} day={p.day} phase={p.phase} />
            <div className="panel">
              <div className="panel-head">
                <h3>¿Por qué esta recompensa?</h3>
                <span className="eyebrow">día {p.day + 1}</span>
              </div>
              <RewardBreakdown d={d} params={ep.params} visible={p.phase === 3} />
              {p.phase < 3 && <p className="muted" style={{ fontSize: '0.8rem', margin: '8px 0 0' }}>El desglose se completa al cierre del día.</p>}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function CompareMode({ cfg }: { cfg: Config }) {
  const [pair, setPair] = useState<{ PPO: InventoryEpisode; sS: InventoryEpisode } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [speed, setSpeed] = useState(2)
  const p = useDayPlayer(pair?.PPO.days.length ?? 0, speed, pair)
  const episodes = useMemo(() => pair ? [pair.PPO, pair.sS] : [], [pair])
  useEffect(() => {
    let active = true
    setPair(null)
    setError(null)
    api.post<{ PPO: InventoryEpisode; sS: InventoryEpisode }>('/api/inventory/compare', requestBody(cfg, 'PPO'))
      .then((next) => { if (active) setPair(next) })
      .catch((e: Error) => { if (active) setError(e.message) })
    return () => { active = false }
  }, [cfg])
  if (error) return <ServerError message={error} />
  if (!pair) return <Loading />
  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <p className="muted prose" style={{ margin: 0 }}>
        Los dos almacenes enfrentan la misma secuencia diaria de clientes, generada con la semilla {cfg.seed}, y parten del mismo inventario inicial. Solo cambia la regla que decide cuánto pedir.
      </p>
      {episodes.map((ep) => <Warnings key={ep.policy} ep={ep} />)}
      <div className="panel" style={{ display: 'grid', gap: 10 }}>
        <PhaseStrip phase={p.phase} />
        <Controls p={p} speed={speed} setSpeed={setSpeed} disabled={false} />
      </div>
      <div className="grid-2">
        {(['PPO', 'sS'] as const).map((k) => {
          const ep = pair[k]
          const d = ep.days[p.day]
          return (
            <div key={k} className="panel instrument" style={{ display: 'grid', gap: 12 }}>
              <div className="panel-head">
                <h3 style={{ color: k === 'PPO' ? COLORS.ppo : COLORS.ss }}>{k === 'PPO' ? 'Agente PPO' : 'Política (s, S)'}</h3>
                <PolicyCaption ep={ep} />
              </div>
              <Warehouse day={d} phase={p.phase} capacity={ep.params.capacity} accent={k === 'PPO' ? COLORS.ppo : COLORS.ss} />
              <Indicators ep={ep} day={p.day} phase={p.phase} />
            </div>
          )
        })}
      </div>
      <EpisodeCharts episodes={episodes} />
      <EpisodeTotals episodes={episodes} />
    </div>
  )
}

const EpisodeCharts = memo(function EpisodeCharts({ episodes }: { episodes: InventoryEpisode[] }) {
  const color = (e: InventoryEpisode) => (e.policy === 'PPO' ? COLORS.ppo : COLORS.ss)
  const name = (e: InventoryEpisode) => (e.policy === 'PPO' ? 'PPO' : '(s, S)')
  const days = episodes[0].days.map((d) => d.day + 1)
  return (
    <div className="grid-2">
      <div className="panel">
        <div className="panel-head">
          <h3>Beneficio acumulado</h3>
          <span className="eyebrow">misma demanda</span>
        </div>
        <Plot
          ariaLabel="Beneficio acumulado por día"
          height={290}
          data={episodes.map((e) => {
            let acc = 0
            return { x: days, y: e.days.map((d) => (acc += d.profit)), name: name(e), line: { color: color(e), width: 2 }, type: 'scatter', hovertemplate: `${name(e)}: %{y:,.0f}<extra></extra>` }
          })}
          layout={{ xaxis: { title: { text: 'Día' } }, yaxis: { title: { text: 'u.m.' } } }}
        />
      </div>
      <div className="panel">
        <div className="panel-head">
          <h3>Inventario al cierre y demanda</h3>
          <span className="eyebrow">unidades</span>
        </div>
        <Plot
          ariaLabel="Inventario al cierre de cada día y demanda diaria"
          height={290}
          data={[
            { x: days, y: episodes[0].days.map((d) => d.demand), name: 'Demanda', type: 'bar', marker: { color: '#d6cdbb' }, hovertemplate: 'Demanda: %{y}<extra></extra>' },
            ...episodes.map((e) => ({ x: days, y: e.days.map((d) => d.inventory_end), name: `Inventario ${name(e)}`, line: { color: color(e), width: 2, shape: 'hv' }, type: 'scatter', hovertemplate: `${name(e)}: %{y}<extra></extra>` })),
          ]}
          layout={{ bargap: 0.35, xaxis: { title: { text: 'Día' } }, yaxis: { title: { text: 'Unidades' } } }}
        />
      </div>
    </div>
  )
})

function EpisodeTotals({ episodes }: { episodes: InventoryEpisode[] }) {
  const rows: [string, (e: InventoryEpisode) => string][] = [
    ['Beneficio total', (e) => money(e.profit)],
    ['Ingresos por ventas', (e) => money(e.revenue)],
    ['Costos de adquisición', (e) => money(e.purchase_cost)],
    ['Costos de pedidos', (e) => money(e.order_cost)],
    ['Costos de almacenamiento', (e) => money(e.holding_cost)],
    ['Penalizaciones', (e) => money(e.penalty)],
    ['Valor residual', (e) => money(e.salvage)],
    ['Nivel de servicio', (e) => pct(e.service_level)],
    ['Inventario promedio', (e) => `${fmt(e.avg_inventory, 1)} u`],
    ['Demanda insatisfecha', (e) => `${e.unmet} u`],
    ['Número de pedidos', (e) => `${e.orders}`],
  ]
  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Totales del episodio simulado</h3>
        <span className="eyebrow">un solo episodio, no es la evaluación estadística</span>
      </div>
      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th>Métrica</th>
              {episodes.map((e) => (
                <th key={e.policy}>{e.policy === 'PPO' ? 'PPO' : '(s, S)'}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([k, f]) => (
              <tr key={k}>
                <td>{k}</td>
                {episodes.map((e) => (
                  <td key={e.policy} className="num">
                    {f(e)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

interface InvResults {
  pooled: Record<string, number | string>[] | null
  summary: Record<string, number | string>[] | null
  tests: Record<string, Record<string, { mean_diff: number; ci95_low: number; ci95_high: number; wins: number; losses: number; n: number; wilcoxon_p: number | null }>> | null
  ss_tuned: { best: Record<string, { s: number; S: number }> } | null
  curves: { bucket: number; profit: number; scenario: string; seed: number }[] | null
}

export function InventoryAnalysis({ cfg }: { cfg?: Config }) {
  const { data, error, loading, reload } = useApi<InvResults>('/api/inventory/results')
  const [pair, setPair] = useState<InventoryEpisode[] | null>(null)
  const [simulationError, setSimulationError] = useState<string | null>(null)
  useEffect(() => {
    if (!cfg) return
    let active = true
    setPair(null)
    setSimulationError(null)
    api.post<{ PPO: InventoryEpisode; sS: InventoryEpisode }>('/api/inventory/compare', requestBody(cfg, 'PPO'))
      .then((r) => { if (active) setPair([r.PPO, r.sS]) })
      .catch((e: Error) => { if (active) setSimulationError(e.message) })
    return () => { active = false }
  }, [cfg])
  if (error) return <ServerError message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  if (!data.pooled) return <Pending>La evaluación de inventarios aún no se ha ejecutado.</Pending>
  const inDist = data.pooled.filter((r) => r.train_scenario === r.eval_scenario && r.policy !== 'aleatoria')
  const scen = ['estable', 'estacional', 'alta']
  const costKeys: [string, string][] = [
    ['purchase_cost', 'Adquisición'],
    ['order_cost', 'Pedidos'],
    ['holding_cost', 'Almacenamiento'],
    ['penalty', 'Penalización'],
  ]
  return (
    <div style={{ display: 'grid', gap: 20 }}>
      {simulationError && <ServerError message={simulationError} />}
      {pair && cfg && (
        <>
          <h3 style={{ margin: 0 }}>Episodio actual, semilla {cfg.seed}</h3>
          <EpisodeCharts episodes={pair} />
        </>
      )}
      <h3 style={{ margin: '8px 0 0' }}>Evaluación estadística, 200 semillas de demanda por escenario</h3>
      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <h3>Beneficio medio por escenario</h3>
            <span className="eyebrow">PPO: media de 3 semillas</span>
          </div>
          <Plot
            ariaLabel="Beneficio medio por escenario para PPO y la política (s, S)"
            height={300}
            data={(['PPO', 'sS'] as const).map((pol) => ({
              x: scen,
              y: scen.map((s) => inDist.find((r) => r.train_scenario === s && r.policy === pol)?.profit as number),
              name: pol === 'PPO' ? 'PPO' : '(s, S)',
              type: 'bar',
              marker: { color: pol === 'PPO' ? COLORS.ppo : COLORS.ss, line: { color: COLORS.paper, width: 2 } },
              hovertemplate: `${pol === 'PPO' ? 'PPO' : '(s, S)'}: %{y:,.0f}<extra></extra>`,
            }))}
            layout={{ barmode: 'group', bargap: 0.35, hovermode: 'closest', yaxis: { title: { text: 'u.m. por episodio de 60 días' } } }}
          />
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Composición de costos</h3>
            <span className="eyebrow">media por episodio</span>
          </div>
          <Plot
            ariaLabel="Composición de costos por escenario y política"
            height={300}
            data={costKeys.map(([k, label], i) => ({
              x: scen.flatMap((s) => [`${s} · PPO`, `${s} · (s, S)`]),
              y: scen.flatMap((s) => (['PPO', 'sS'] as const).map((pol) => inDist.find((r) => r.train_scenario === s && r.policy === pol)?.[k] as number)),
              name: label,
              type: 'bar',
              marker: { color: ['#b5552f', '#a87a00', '#00839e', '#55534a'][i], line: { color: COLORS.paper, width: 1.5 } },
              hovertemplate: `${label}: %{y:,.0f}<extra></extra>`,
            }))}
            layout={{ barmode: 'stack', bargap: 0.3, hovermode: 'closest', xaxis: { tickangle: -30 }, yaxis: { title: { text: 'u.m.' } }, margin: { b: 90 } }}
          />
        </div>
      </div>
      {data.tests && (
        <div className="panel">
          <div className="panel-head">
            <h3>Diferencia pareada PPO menos (s, S)</h3>
            <span className="eyebrow">mismas secuencias de demanda</span>
          </div>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Entrenado en → evaluado en</th>
                  <th>Modelo</th>
                  <th>Diferencia media</th>
                  <th>IC 95 % bootstrap</th>
                  <th>PPO gana</th>
                  <th>Wilcoxon p</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.tests).flatMap(([key, v]) =>
                  Object.entries(v).map(([m, t]) => (
                    <tr key={key + m}>
                      <td>{key.replace('->', ' → ')}</td>
                      <td>{m.replace('PPO_media_semillas_vs_sS', 'PPO, media de semillas').replace('_vs_sS', '').replace('PPO_s', 'PPO semilla ')}</td>
                      <td className="num" style={{ color: t.mean_diff < 0 ? 'var(--terracota-ink)' : 'var(--oliva-ink)' }}>{fmt(t.mean_diff, 1)}</td>
                      <td className="num">
                        [{fmt(t.ci95_low, 1)}; {fmt(t.ci95_high, 1)}]
                      </td>
                      <td className="num">
                        {t.wins} / {t.n}
                      </td>
                      <td className="num">{t.wilcoxon_p === null ? '—' : t.wilcoxon_p < 0.001 ? '< 0.001' : fmt(t.wilcoxon_p, 3)}</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

function ConfigMode({ cfg, setCfg, info }: { cfg: Config; setCfg: (c: Config) => void; info: ScenarioInfo }) {
  const [draft, setDraft] = useState(cfg)
  useEffect(() => setDraft(cfg), [cfg])
  const d = info.defaults
  const sc = info.scenarios.find((s) => s.id === draft.scenario)!
  const changed = ECON.filter((e) => Number(draft[e.key]) !== Number(d[e.key])).map((e) => e.label)
  const lamChanged = draft.lambdas.some((l, i) => l !== sc.lambdas[i])
  const capacity = Number(d.capacity)
  const invalid = !Number.isSafeInteger(draft.seed) || draft.seed < 0
    || draft.lambdas.some((value) => !(value >= 0 && value <= 200))
    || ECON.some(({ key }) => !Number.isFinite(draft[key] as number) || Number(draft[key]) < 0)
    || (draft.customSS && (!Number.isInteger(draft.s) || !Number.isInteger(draft.S)
      || !(0 <= draft.s && draft.s < draft.S && draft.S <= capacity)))
  return (
    <div style={{ display: 'grid', gap: 18 }}>
      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <h3>Escenario de demanda</h3>
            <span className="eyebrow">Poisson por día de la semana</span>
          </div>
          <div style={{ display: 'grid', gap: 8 }}>
            {info.scenarios.map((s) => (
              <label key={s.id} style={{ display: 'flex', gap: 10, alignItems: 'flex-start', cursor: 'pointer' }}>
                <input type="radio" name="sc" checked={draft.scenario === s.id} onChange={() => setDraft({ ...draft, scenario: s.id, lambdas: [...s.lambdas] })} />
                <span>
                  <strong>{s.id}</strong> · {s.label}
                  <span className="mono muted" style={{ display: 'block', fontSize: '0.75rem' }}>
                    λ = [{s.lambdas.join(', ')}]
                  </span>
                </span>
              </label>
            ))}
          </div>
          <div className="eyebrow" style={{ margin: '14px 0 6px' }}>Tasa media λ por día</div>
          <div className="demand-inputs">
            {draft.lambdas.map((l, i) => (
              <label key={i} className="field">
                {DAY_NAMES[i].slice(0, 3)}
                <input type="number" min={0} max={200} step="any" value={l} onChange={(e) => setDraft({ ...draft, lambdas: draft.lambdas.map((v, j) => (j === i ? Number(e.target.value) : v)) })} />
              </label>
            ))}
          </div>
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Parámetros económicos</h3>
            <span className="eyebrow">u.m. por unidad o por día</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 10 }}>
            {ECON.map((e) => (
              <label key={e.key} className="field">
                {e.label} <span className="mono" style={{ fontSize: '0.7rem' }}>entrenamiento: {String(d[e.key])}</span>
                <input type="number" step={e.step} min={0} value={draft[e.key] as number} onChange={(ev) => setDraft({ ...draft, [e.key]: Number(ev.target.value) })} />
              </label>
            ))}
            <label className="field">
              Semilla de demanda
              <input type="number" min={0} value={draft.seed} onChange={(e) => setDraft({ ...draft, seed: Number(e.target.value) })} />
            </label>
            <label className="field">
              Modelo PPO, semilla
              <select value={draft.ppo_seed} onChange={(e) => setDraft({ ...draft, ppo_seed: Number(e.target.value) })}>
                {[0, 1, 2].map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="eyebrow" style={{ margin: '14px 0 6px' }}>Política (s, S)</div>
          <label style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: '0.9rem' }}>
            <input type="checkbox" checked={draft.customSS} onChange={(e) => setDraft({ ...draft, customSS: e.target.checked })} />
            Usar valores propios en lugar de los ajustados
            {info.ss_tuned && <span className="mono muted" style={{ fontSize: '0.75rem' }}>ajustados: s = {info.ss_tuned[draft.scenario]?.s}, S = {info.ss_tuned[draft.scenario]?.S}</span>}
          </label>
          {draft.customSS && (
            <div style={{ display: 'flex', gap: 10, marginTop: 8 }}>
              <label className="field">
                s, punto de reorden
                <input type="number" min={0} max={capacity - 1} value={draft.s} onChange={(e) => setDraft({ ...draft, s: Number(e.target.value) })} />
              </label>
              <label className="field">
                S, nivel objetivo
                <input type="number" min={1} max={capacity} value={draft.S} onChange={(e) => setDraft({ ...draft, S: Number(e.target.value) })} />
              </label>
            </div>
          )}
        </div>
      </div>
      {(changed.length > 0 || lamChanged) && (
        <div className="notice warn" role="alert" style={{ display: 'flex', gap: 8 }}>
          <Icon name="warning" />
          <span>
            Estos valores difieren de las condiciones con que se entrenó el modelo PPO del escenario <strong>{draft.scenario}</strong>: {[...changed, ...(lamChanged ? ['tasas de demanda'] : [])].join(', ')}. El agente no fue entrenado para ellas y su desempeño no es comparable con la evaluación oficial.
          </span>
        </div>
      )}
      {invalid && <div className="notice warn" role="alert">Revisa los costos, la semilla, las tasas entre 0 y 200 y los umbrales enteros 0 ≤ s &lt; S ≤ {capacity}.</div>}
      <div className="controls">
        <button className="btn accent" disabled={invalid} onClick={() => setCfg(draft)}>
          <Icon name="check" size={15} /> Aplicar configuración
        </button>
        <button
          className="btn ghost"
          onClick={() => {
            const base = initialConfig(info, draft.scenario)
            setDraft(base)
            setCfg(base)
          }}
        >
          <Icon name="reset" size={15} /> Restaurar condiciones de entrenamiento
        </button>
      </div>
    </div>
  )
}

function initialConfig(info: ScenarioInfo, scenario = 'estable'): Config {
  const d = info.defaults
  const sc = info.scenarios.find((s) => s.id === scenario)!
  const tuned = info.ss_tuned?.[scenario]
  return {
    scenario,
    seed: 900000,
    ppo_seed: 0,
    price: Number(d.price),
    unit_cost: Number(d.unit_cost),
    holding_cost: Number(d.holding_cost),
    order_cost: Number(d.order_cost),
    stockout_penalty: Number(d.stockout_penalty),
    lambdas: [...sc.lambdas],
    customSS: false,
    s: tuned?.s ?? 20,
    S: tuned?.S ?? 100,
  }
}

export default function InventoryLab() {
  const [mode, setMode] = useState<Mode>('individual')
  const { data: info, error, reload } = useApi<ScenarioInfo>('/api/inventory/scenarios')
  const [cfg, setCfgState] = useState<Config | null>(null)
  useEffect(() => {
    if (info && !cfg) setCfgState(initialConfig(info))
  }, [info, cfg])
  const setCfg = useCallback((c: Config) => setCfgState({ ...c }), [])
  const summary = useMemo(() => (cfg ? `${cfg.scenario} · semilla ${cfg.seed} · PPO semilla ${cfg.ppo_seed}` : ''), [cfg])
  return (
    <div className="page">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', gap: 20, flexWrap: 'wrap', marginBottom: 12 }}>
        <div>
          <div className="eyebrow">Reto 5 · Gestión dinámica de inventarios</div>
          <h1 style={{ marginBottom: 4 }}>Laboratorio de inventarios</h1>
          <p className="muted prose" style={{ margin: 0 }}>
            Cada mañana el almacén decide cuántas unidades pedir. Luego llegan los clientes con una demanda aleatoria. Un agente PPO aprendió a decidir el pedido; se compara con la política clásica (s, S).
          </p>
        </div>
        {cfg && (
          <span className="badge live">
            <Icon name="brain" size={12} /> simulación ejecutada en el backend · {summary}
          </span>
        )}
      </div>
      <HistoricNotice detail="Los modelos PPO de esta vista son los 3 del ensayo original, entrenados con el entorno anterior sin horizonte restante, y se comparan con la regla (s,S) fija." />
      <div className="tabs" role="tablist">
        {MODES.map((m) => (
          <button key={m.id} role="tab" aria-selected={mode === m.id} className={mode === m.id ? 'on' : ''} onClick={() => setMode(m.id)}>
            <Icon name={m.icon} size={16} /> {m.label}
          </button>
        ))}
      </div>
      {error && <ServerError message={error} onRetry={reload} />}
      {!info && !error && <Loading />}
      {info && cfg && (
        <>
          {mode === 'individual' && <SingleMode cfg={cfg} />}
          {mode === 'comparacion' && <CompareMode cfg={cfg} />}
          {mode === 'analisis' && <InventoryAnalysis cfg={cfg} />}
          {mode === 'config' && <ConfigMode cfg={cfg} setCfg={setCfg} info={info} />}
        </>
      )}
    </div>
  )
}
