import { useEffect, useMemo, useState } from 'react'
import { ALGO_LABEL, OUTCOME_LABEL, api, fmt, money, pct, type LunarEpisode } from '../api'
import { Icon } from '../components/Icon'
import { COLORS, Plot } from '../components/Plot'
import { Loading, Pending, SectionTitle, ServerError } from '../components/Status'
import { useApi } from '../hooks/useApi'
import { LunarCanvas } from '../lunar/LunarCanvas'
import { PlaybackBar } from '../lunar/PlaybackBar'
import { useEpisodePlayer } from '../lunar/useEpisodePlayer'

type Row = Record<string, string | number | boolean | null>

interface Estado {
  lunar_runs: { origen: string; algo: string; train_seed: number; checkpoints: number[]; seleccionado: number | null }[]
  condiciones: Record<string, { viento: number; turbulencia: number; masa: number }>
  lunar_semillas_prueba: [number, number]
  ppo_modelos: { run: string; variant: string; seed: number; checkpoint_step: number }[]
  variantes_inventario: string[]
  inventario_semillas_prueba: [number, number]
  resultados_disponibles: boolean
}

type V2Episode = LunarEpisode & {
  origen: string
  condition: string
  fuel_proxy: number
  main_engine_steps: number
  side_engine_steps: number
  physics: Record<string, number>
}

const COND_LABEL: Record<string, string> = {
  estandar: 'Estándar',
  viento_moderado: 'Viento moderado',
  viento_intenso: 'Viento intenso',
  turbulencia: 'Turbulencia',
  masa_menos20: 'Masa −20 %',
  masa_mas20: 'Masa +20 %',
}

const VARIANT_LABEL: Record<string, string> = {
  estable: 'Demanda estable',
  estacional: 'Demanda estacional',
  alta: 'Demanda alta',
  estacional_inicio_aleatorio: 'Estacional, día inicial aleatorio',
  estacional_entrega1: 'Estacional, entrega en 1 día',
  estacional_entrega3: 'Estacional, entrega en 3 días',
}

export const POLICY_STYLE: Record<string, { label: string; color: string; dash?: string }> = {
  PPO: { label: 'PPO corregido', color: COLORS.ppo },
  sS_fija: { label: 'Regla (s, S) fija', color: COLORS.ss },
  sS_semanal: { label: 'Regla (s, S) semanal', color: COLORS.ddqn },
  sS_horizonte: { label: 'Regla semanal con horizonte', color: '#6a4ce2' },
  PD_optima: { label: 'Óptimo, programación dinámica', color: COLORS.ink, dash: 'dash' },
  aleatoria: { label: 'Política aleatoria', color: COLORS.random, dash: 'dot' },
}

function Badge({ kind }: { kind: 'v2' | 'historico' }) {
  return <span className="badge">{kind === 'v2' ? 'Corregido v2' : 'Histórico'}</span>
}

function LunarV2({ estado }: { estado: Estado }) {
  const [origen, setOrigen] = useState<'v2' | 'historico'>(estado.lunar_runs.some((r) => r.origen === 'v2') ? 'v2' : 'historico')
  const seeds = [...new Set(estado.lunar_runs.filter((r) => r.origen === origen).map((r) => r.train_seed))].sort((a, b) => a - b)
  const [seed, setSeed] = useState(0)
  const [ckpt, setCkpt] = useState<string>(origen === 'v2' ? 'seleccionado' : '600')
  const [cond, setCond] = useState('estandar')
  const [envSeed, setEnvSeed] = useState(estado.lunar_semillas_prueba[0])
  const [pair, setPair] = useState<{ dqn: V2Episode; ddqn: V2Episode } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [speed, setSpeed] = useState(1)
  useEffect(() => {
    if (origen === 'historico' && ckpt === 'seleccionado') setCkpt('600')
    if (!seeds.includes(seed) && seeds.length) setSeed(seeds[0])
  }, [origen, ckpt, seed, seeds])
  useEffect(() => {
    let alive = true
    setPair(null)
    setError(null)
    api
      .post<{ dqn: V2Episode; ddqn: V2Episode }>('/api/v2/lunar/compare', { train_seed: seed, checkpoint: ckpt, condition: cond, env_seed: envSeed, origen })
      .then((d) => alive && setPair(d))
      .catch((e: Error) => alive && setError(e.message))
    return () => {
      alive = false
    }
  }, [seed, ckpt, cond, envSeed, origen])
  const length = pair ? Math.max(pair.dqn.frames.length, pair.ddqn.frames.length) : 0
  const p = useEpisodePlayer(length, speed, pair)
  const sel = estado.lunar_runs.filter((r) => r.origen === origen && r.train_seed === seed)
  const ckpts = sel[0]?.checkpoints ?? [0, 50, 100, 200, 300, 400, 500, 600]
  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <div className="controls">
        <label className="field">
          Modelos
          <select value={origen} onChange={(e) => setOrigen(e.target.value as 'v2' | 'historico')}>
            <option value="v2">Corregidos v2 (semillas 0–9)</option>
            <option value="historico">Históricos del ensayo (0–4)</option>
          </select>
        </label>
        <label className="field">
          Semilla de entrenamiento
          <select value={seed} onChange={(e) => setSeed(Number(e.target.value))}>
            {seeds.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </label>
        <label className="field">
          Checkpoint
          <select value={ckpt} onChange={(e) => setCkpt(e.target.value)}>
            {origen === 'v2' && <option value="seleccionado">Seleccionado por validación</option>}
            {ckpts.map((c) => (
              <option key={c} value={String(c)}>Episodio {c}</option>
            ))}
          </select>
        </label>
        <label className="field">
          Condición física
          <select value={cond} onChange={(e) => setCond(e.target.value)}>
            {Object.keys(estado.condiciones).map((c) => (
              <option key={c} value={c}>{COND_LABEL[c] ?? c}</option>
            ))}
          </select>
        </label>
        <label className="field">
          Semilla del episodio
          <input type="number" value={envSeed} onChange={(e) => setEnvSeed(Number(e.target.value))} style={{ width: 120 }} />
        </label>
      </div>
      <p className="muted" style={{ margin: 0 }}>
        Ambas naves parten del mismo estado inicial y del mismo terreno. Cada fotograma proviene de la simulación Box2D con la acción
        elegida por la red cargada; no hay trayectorias precalculadas. <Badge kind={origen} />
      </p>
      {error && <ServerError message={error} />}
      {!pair && !error && <Loading label="Simulando ambos agentes" />}
      {pair && (
        <>
          <PlaybackBar playing={p.playing} onPlay={p.play} onPause={p.pause} onReset={p.reset} speed={speed} onSpeed={setSpeed} index={p.index} length={length} onSeek={p.seek} />
          <div className="grid-2">
            {(['dqn', 'ddqn'] as const).map((a) => (
              <div key={a} className="panel instrument" style={{ display: 'grid', gap: 8 }}>
                <div className="panel-head">
                  <h3>{ALGO_LABEL[a]}</h3>
                  <span className="eyebrow">checkpoint {pair[a].checkpoint}</span>
                </div>
                <LunarCanvas episode={pair[a]} index={Math.min(p.index, pair[a].frames.length - 1)} accent={a === 'dqn' ? COLORS.dqn : COLORS.ddqn} />
              </div>
            ))}
          </div>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Indicador</th>
                  <th>DQN</th>
                  <th>Double DQN</th>
                </tr>
              </thead>
              <tbody>
                {(
                  [
                    ['Retorno del episodio', (e: V2Episode) => fmt(e.return, 1)],
                    ['Resultado', (e: V2Episode) => OUTCOME_LABEL[e.outcome]],
                    ['Retorno ≥ 200', (e: V2Episode) => (e.success ? 'Sí' : 'No')],
                    ['Aterrizaje en plataforma', (e: V2Episode) => (e.on_pad ? 'Sí' : 'No')],
                    ['Duración, pasos', (e: V2Episode) => fmt(e.length, 0)],
                    ['Pasos del motor principal / laterales', (e: V2Episode) => `${e.main_engine_steps} / ${e.side_engine_steps}`],
                    ['Combustible aproximado', (e: V2Episode) => fmt(e.fuel_proxy, 2)],
                    ['Viento / turbulencia efectivos', (e: V2Episode) => `${fmt(e.physics.viento, 1)} / ${fmt(e.physics.turbulencia, 1)}`],
                    ['Factor de masa efectivo', (e: V2Episode) => fmt(e.physics.factor_efectivo ?? 1, 2)],
                  ] as [string, (e: V2Episode) => string][]
                ).map(([l, f]) => (
                  <tr key={l}>
                    <td>{l}</td>
                    <td className="num">{f(pair.dqn)}</td>
                    <td className="num">{f(pair.ddqn)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted" style={{ margin: 0 }}>Un episodio ilustra la política; las conclusiones se basan en las tablas agregadas del panel estadístico.</p>
        </>
      )}
    </div>
  )
}

interface SimPolicy {
  totals: Record<string, number>
  days: Record<string, number | string>[]
  checkpoint_step: number | null
}
interface SimResult {
  variant: string
  seed: number
  lead_time: number
  start_weekday: number
  policies: Record<string, SimPolicy>
}

function InventoryV2({ estado }: { estado: Estado }) {
  const [variant, setVariant] = useState('estacional')
  const [pols, setPols] = useState<string[]>(['sS_fija', 'sS_semanal', 'PD_optima', 'PPO'])
  const [seed, setSeed] = useState(estado.inventario_semillas_prueba[0])
  const [ppoSeed, setPpoSeed] = useState(0)
  const [res, setRes] = useState<SimResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const lead = variant.includes('entrega')
  const available = ['aleatoria', 'sS_fija', 'sS_semanal', 'sS_horizonte', ...(lead ? [] : ['PD_optima']), 'PPO']
  const hasPPO = estado.ppo_modelos.some((m) => m.variant === variant)
  useEffect(() => {
    let alive = true
    const ps = pols.filter((x) => available.includes(x) && (x !== 'PPO' || hasPPO))
    setError(null)
    api
      .post<SimResult>('/api/v2/inventory/simulate', { variant, policies: ps, seed, ppo_seed: ppoSeed })
      .then((d) => alive && setRes(d))
      .catch((e: Error) => alive && setError(e.message))
    return () => {
      alive = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [variant, pols.join(','), seed, ppoSeed, hasPPO])
  const names = res ? Object.keys(res.policies) : []
  const days = res ? res.policies[names[0]]?.days.map((d) => (d.day as number) + 1) ?? [] : []
  const toggle = (k: string) => setPols((cur) => (cur.includes(k) ? cur.filter((x) => x !== k) : [...cur, k]))
  const costKeys: [string, string][] = [
    ['revenue', 'Ingresos'],
    ['purchase_cost', 'Adquisición'],
    ['order_cost', 'Costo fijo de pedido'],
    ['holding_cost', 'Almacenamiento'],
    ['penalty', 'Faltantes'],
    ['salvage', 'Valor residual'],
  ]
  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <div className="controls">
        <label className="field">
          Entorno
          <select value={variant} onChange={(e) => setVariant(e.target.value)}>
            {estado.variantes_inventario.map((v) => (
              <option key={v} value={v}>{VARIANT_LABEL[v] ?? v}</option>
            ))}
          </select>
        </label>
        <label className="field">
          Secuencia de demanda de prueba
          <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} style={{ width: 120 }} />
        </label>
        <label className="field">
          Semilla PPO
          <select value={ppoSeed} onChange={(e) => setPpoSeed(Number(e.target.value))}>
            {[...new Set(estado.ppo_modelos.filter((m) => m.variant === variant).map((m) => m.seed))].sort((a, b) => a - b).map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="controls" role="group" aria-label="Políticas">
        {available.map((k) => (
          <label key={k} className="field" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
            <input type="checkbox" checked={pols.includes(k)} onChange={() => toggle(k)} disabled={k === 'PPO' && !hasPPO} />
            <span style={{ width: 12, height: 3, background: POLICY_STYLE[k].color, display: 'inline-block' }} />
            {POLICY_STYLE[k].label}
          </label>
        ))}
      </div>
      {!hasPPO && <Pending>Los modelos PPO v2 de este entorno todavía no tienen selección por validación.</Pending>}
      {error && <ServerError message={error} />}
      {!res && !error && <Loading label="Simulando políticas con la misma demanda" />}
      {res && (
        <>
          <div className="grid-2">
            <div className="panel instrument">
              <div className="panel-head">
                <h3>Inventario al cierre de cada día</h3>
                <span className="eyebrow">unidades</span>
              </div>
              <Plot
                ariaLabel="Inventario diario por política"
                data={names.map((n) => ({ x: days, y: res.policies[n].days.map((d) => d.inventory_end), name: POLICY_STYLE[n]?.label ?? n, type: 'scatter', mode: 'lines', line: { color: POLICY_STYLE[n]?.color, width: 2, dash: POLICY_STYLE[n]?.dash } }))}
                layout={{ xaxis: { title: { text: 'Día' } }, yaxis: { title: { text: 'Unidades' } } }}
              />
            </div>
            <div className="panel instrument">
              <div className="panel-head">
                <h3>{lead ? 'Pedidos realizados y pedidos pendientes' : 'Pedidos realizados'}</h3>
                <span className="eyebrow">unidades</span>
              </div>
              <Plot
                ariaLabel="Pedidos diarios por política"
                data={names.flatMap((n) => [
                  { x: days, y: res.policies[n].days.map((d) => d.received), name: `${POLICY_STYLE[n]?.label ?? n}, pedido`, type: 'scatter', mode: 'markers', marker: { color: POLICY_STYLE[n]?.color, size: 8 } },
                  ...(lead ? [{ x: days, y: res.policies[n].days.map((d) => d.pipeline_after), name: `${POLICY_STYLE[n]?.label ?? n}, pendiente`, type: 'scatter', mode: 'lines', line: { color: POLICY_STYLE[n]?.color, width: 1.5, dash: 'dot' } }] : []),
                ])}
                layout={{ xaxis: { title: { text: 'Día' } }, yaxis: { title: { text: 'Unidades' } } }}
              />
            </div>
          </div>
          <div className="panel instrument">
            <div className="panel-head">
              <h3>Desglose económico del episodio</h3>
              <span className="eyebrow">unidades monetarias, 60 días</span>
            </div>
            <Plot
              ariaLabel="Desglose de costos por política"
              data={names.map((n) => ({ x: costKeys.map(([, l]) => l), y: costKeys.map(([k]) => res.policies[n].totals[k]), name: POLICY_STYLE[n]?.label ?? n, type: 'bar', marker: { color: POLICY_STYLE[n]?.color } }))}
              layout={{ barmode: 'group', hovermode: 'closest', yaxis: { title: { text: 'u.m.' } } }}
            />
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>Política</th>
                    <th>Beneficio</th>
                    <th>Servicio</th>
                    <th>Inventario medio</th>
                    <th>Demanda insatisfecha</th>
                    <th>Pedidos</th>
                    <th>Checkpoint PPO</th>
                  </tr>
                </thead>
                <tbody>
                  {names.map((n) => (
                    <tr key={n}>
                      <td>{POLICY_STYLE[n]?.label ?? n}</td>
                      <td className="num">{money(res.policies[n].totals.profit)}</td>
                      <td className="num">{pct(res.policies[n].totals.service_level, 2)}</td>
                      <td className="num">{fmt(res.policies[n].totals.avg_inventory, 1)}</td>
                      <td className="num">{fmt(res.policies[n].totals.unmet, 0)}</td>
                      <td className="num">{fmt(res.policies[n].totals.orders, 0)}</td>
                      <td className="num">{res.policies[n].checkpoint_step ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

function OptimalPolicy() {
  const [scenario, setScenario] = useState('estacional')
  const { data, error, loading } = useApi<{ order_qty: number[][]; expected_optimal: number; inventory_max_shown: number }>(`/api/v2/inventory/dp/${scenario}`)
  const cell = 22
  const rh = 4
  const ramp = (v: number) => {
    const t = Math.min(1, v / 100)
    const a = [251, 248, 241]
    const b = [138, 58, 29]
    return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(',')})`
  }
  return (
    <div style={{ display: 'grid', gap: 12 }}>
      <div className="segmented">
        {['estable', 'estacional', 'alta'].map((s) => (
          <button key={s} className={s === scenario ? 'on' : ''} onClick={() => setScenario(s)}>{VARIANT_LABEL[s]}</button>
        ))}
      </div>
      {error && <ServerError message={error} />}
      {(loading || !data) && !error && <Loading />}
      {data && (
        <>
          <p className="muted" style={{ margin: 0 }}>
            Beneficio esperado óptimo, promedio sobre el inventario inicial uniforme de 20 a 60: <strong>{money(data.expected_optimal)}</strong>.
            Cada celda indica cuánto pedir según el día y el inventario disponible, sin conocer la demanda futura.
          </p>
          <div style={{ overflowX: 'auto' }}>
            <svg width={60 * cell + 60} height={(data.inventory_max_shown + 1) * rh + 40} role="img" aria-label="Mapa de la política óptima">
              {data.order_qty.map((row, t) =>
                row.map((q, i) => (
                  <rect key={`${t}-${i}`} x={50 + t * cell} y={10 + (data.inventory_max_shown - i) * rh} width={cell - 1} height={rh} fill={ramp(q)}>
                    <title>{`Día ${t + 1}, inventario ${i}: pedir ${q}`}</title>
                  </rect>
                )),
              )}
              {[0, 30, 60, 90, 120].map((i) => (
                <text key={i} x={44} y={13 + (data.inventory_max_shown - i) * rh} textAnchor="end" fontSize={11} fill={COLORS.ink2}>{i}</text>
              ))}
              {[1, 15, 30, 45, 60].map((d) => (
                <text key={d} x={50 + (d - 1) * cell} y={(data.inventory_max_shown + 1) * rh + 28} fontSize={11} fill={COLORS.ink2}>{d}</text>
              ))}
            </svg>
          </div>
          <div className="legend muted">Color: cantidad pedida de 0 (claro) a 100 unidades (oscuro). Eje vertical: inventario disponible; eje horizontal: día.</div>
        </>
      )}
    </div>
  )
}

function Table({ rows, cols }: { rows: Row[]; cols: [string, string, (v: unknown, r: Row) => string][] }) {
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr>{cols.map(([, l]) => <th key={l}>{l}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>{cols.map(([k, l, f]) => <td key={l} className={typeof r[k] === 'number' ? 'num' : ''}>{f(r[k], r)}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const n1 = (v: unknown) => fmt(v as number, 1)
const n2 = (v: unknown) => fmt(v as number, 2)
const n3 = (v: unknown) => (typeof v === 'number' ? (v < 0.001 ? '< 0,001' : fmt(v, 3)) : '—')
const tx = (v: unknown) => (v === null || v === undefined ? '—' : String(v))
const pc = (v: unknown) => fmt(v as number, 1) + ' %'
const ic = (k: string) => (_: unknown, r: Row) => `${fmt(r[k + '_inf'] as number, 1)} a ${fmt(r[k + '_sup'] as number, 1)}`

function StatsPanel() {
  const { data, error, loading, reload } = useApi<Record<string, Row[] | boolean | string[]>>('/api/v2/resultados')
  if (error) return <ServerError message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  if (!data.disponible) return <Pending>Las tablas estadísticas v2 se generan al terminar las evaluaciones de prueba.</Pending>
  const lunar = (data.lunar_prueba_resumen as Row[] | undefined) ?? []
  const lcomp = ((data.lunar_comparaciones as Row[] | undefined) ?? []).filter((r) => r.metrica === 'return')
  const inv = ((data.inventario_prueba_resumen as Row[] | undefined) ?? []).filter((r) => r.politica !== 'PPO_final')
  const icomp = ((data.inventario_comparaciones as Row[] | undefined) ?? []).filter((r) => r.nivel === 'semillas_de_entrenamiento')
  const files = (data.archivos as string[]) ?? []
  return (
    <div style={{ display: 'grid', gap: 20 }}>
      <div className="panel instrument">
        <div className="panel-head"><h3>LunarLander, prueba final</h3><span className="eyebrow">200 episodios por modelo</span></div>
        <Table rows={lunar} cols={[['origen', 'Origen', tx], ['algo', 'Algoritmo', (v) => ALGO_LABEL[v as string] ?? tx(v)], ['modelo', 'Modelo', tx], ['semillas', 'Semillas', tx],
          ['retorno_medio', 'Retorno medio', n1], ['retorno_mediana', 'Mediana', n1], ['de_entre_semillas', 'DE entre semillas', n1], ['pct_retorno_ge_200', 'Retorno ≥ 200', pc],
          ['pct_en_plataforma', 'En plataforma', pc], ['pct_choque', 'Choques', pc], ['pct_tiempo_agotado', 'Tiempo agotado', pc], ['combustible_medio', 'Combustible', n2]]} />
      </div>
      <div className="panel instrument">
        <div className="panel-head"><h3>Double DQN − DQN, emparejado por semilla</h3><span className="eyebrow">unidad: semilla de entrenamiento</span></div>
        <Table rows={lcomp} cols={[['modelo', 'Modelo', tx], ['n', 'n', tx], ['dif_media', 'Diferencia media', n1], ['ic95_bootstrap_inf', 'IC 95 % bootstrap', ic('ic95_bootstrap')], ['t_pareada_p', 'p (t pareada)', n3], ['p_holm_t', 'p Holm', n3], ['dz_cohen', 'dz', n2]]} />
      </div>
      <div className="panel instrument">
        <div className="panel-head"><h3>Inventarios, prueba final con 1000 secuencias comunes</h3><span className="eyebrow">beneficio en u.m.</span></div>
        <Table rows={inv} cols={[['variante', 'Escenario', tx], ['politica', 'Política', tx], ['grupo', 'Grupo', tx], ['modelos', 'Modelos', tx], ['profit', 'Beneficio medio', n1],
          ['service_level', 'Servicio', (v) => pct(v as number, 2)], ['avg_inventory', 'Inventario medio', n1], ['unmet', 'Faltantes', n1], ['pct_del_optimo_simulado', '% del óptimo', n2]]} />
      </div>
      <div className="panel instrument">
        <div className="panel-head"><h3>PPO frente a cada política</h3><span className="eyebrow">unidad: semilla de entrenamiento</span></div>
        <Table rows={icomp} cols={[['variante', 'Escenario', tx], ['comparacion', 'Comparación', tx], ['n', 'n', tx], ['dif_media', 'Diferencia media', n1], ['ic95_t_inf', 'IC 95 %', ic('ic95_t')], ['t_p', 'p', n3], ['p_holm_t', 'p Holm', n3], ['semillas_ppo_ganan', 'Semillas PPO ganan', tx]]} />
      </div>
      <div className="panel">
        <div className="panel-head"><h3>Exportar resultados</h3><span className="eyebrow">CSV</span></div>
        <div className="controls">
          {files.map((f) => (
            <a key={f} className="btn ghost" href={`/api/v2/export/${f.replace('.csv', '')}.csv`}><Icon name="download" size={14} /> {f}</a>
          ))}
        </div>
      </div>
    </div>
  )
}

export default function Experimentos() {
  const { data, error, loading, reload } = useApi<Estado>('/api/v2/estado')
  const [tab, setTab] = useState<'lunar' | 'inventario' | 'optimo' | 'estadistica'>('lunar')
  const tabs = useMemo(() => [['lunar', 'LunarLander'], ['inventario', 'Inventarios'], ['optimo', 'Política óptima'], ['estadistica', 'Panel estadístico']] as const, [])
  return (
    <div className="page">
      <SectionTitle num="v2" title="Experimentos corregidos y reproducibles">
        Modelos reentrenados desde cero con particiones independientes de entrenamiento, calibración, validación y prueba. Los resultados históricos del ensayo se
        conservan y se identifican por separado.
      </SectionTitle>
      <div className="tabs" role="tablist">
        {tabs.map(([k, l]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{l}</button>
        ))}
      </div>
      {error && <ServerError message={error} onRetry={reload} />}
      {(loading || !data) && !error && <Loading />}
      {data && tab === 'lunar' && <LunarV2 estado={data} />}
      {data && tab === 'inventario' && <InventoryV2 estado={data} />}
      {data && tab === 'optimo' && <OptimalPolicy />}
      {data && tab === 'estadistica' && <StatsPanel />}
    </div>
  )
}
