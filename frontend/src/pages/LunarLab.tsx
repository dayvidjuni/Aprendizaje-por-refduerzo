import { useCallback, useEffect, useRef, useState } from 'react'
import { ALGO_LABEL, api, fmt, type LunarEpisode } from '../api'
import { Icon, type IconName } from '../components/Icon'
import { Loading, Pending, ServerError } from '../components/Status'
import { COLORS } from '../components/Plot'
import { useApi } from '../hooks/useApi'
import { LunarCanvas } from '../lunar/LunarCanvas'
import { PlaybackBar } from '../lunar/PlaybackBar'
import { QBars, Telemetry, frameAt } from '../lunar/Telemetry'
import { useEpisodePlayer } from '../lunar/useEpisodePlayer'
import { CheckpointChart, EpsilonCurve, LearningCurve, MetricCurve, QBiasChart, type LunarResults } from '../lunar/LunarCharts'
import HistoricNotice from '../components/HistoricNotice'

type Mode = 'evolucion' | 'comparacion' | 'aleatorio' | 'experimento' | 'analisis'

const MODES: { id: Mode; label: string; icon: IconName }[] = [
  { id: 'evolucion', label: 'Evolución', icon: 'layers' },
  { id: 'comparacion', label: 'Comparación', icon: 'compare' },
  { id: 'aleatorio', label: 'Agente aleatorio', icon: 'dice' },
  { id: 'experimento', label: 'Experimentación', icon: 'flask' },
  { id: 'analisis', label: 'Análisis', icon: 'chart' },
]

const CHECKPOINTS = [0, 50, 100, 200, 300, 400, 500, 600]
const REPLAY_SEEDS = [10000, 10001, 10002]

function KindBadge({ kind }: { kind: 'registrado' | 'inferencia' }) {
  return kind === 'registrado' ? (
    <span className="badge rec" title="Trayectoria guardada en disco tras la evaluación">
      <Icon name="layers" size={12} /> Episodio registrado
    </span>
  ) : (
    <span className="badge live" title="El backend acaba de ejecutar el modelo real sobre el entorno">
      <Icon name="brain" size={12} /> Inferencia nueva
    </span>
  )
}

function useEpisode() {
  const [ep, setEp] = useState<LunarEpisode | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const requestId = useRef(0)
  const run = useCallback(async (fn: () => Promise<LunarEpisode>) => {
    const id = ++requestId.current
    setLoading(true)
    setEp(null)
    setError(null)
    try {
      const next = await fn()
      if (id === requestId.current) setEp(next)
    } catch (e) {
      if (id === requestId.current) setError((e as Error).message)
    } finally {
      if (id === requestId.current) setLoading(false)
    }
  }, [])
  return { ep, loading, error, run }
}

function Viewer({ ep, title, accent, tall = true }: { ep: LunarEpisode | null; title?: string; accent?: string; tall?: boolean }) {
  const [speed, setSpeed] = useState(1)
  const p = useEpisodePlayer(ep?.frames.length ?? 0, speed, ep)
  const f = ep ? frameAt(ep, p.index) : null
  return (
    <div style={{ display: 'grid', gridTemplateColumns: tall ? 'minmax(0, 1fr) 330px' : '1fr', gap: 20 }} className="viewer">
      <div style={{ display: 'grid', gap: 12 }}>
        {title && <div className="eyebrow">{title}</div>}
        <PlaybackBar playing={p.playing} onPlay={p.play} onPause={p.pause} onReset={p.reset} speed={speed} onSpeed={setSpeed} index={p.index} length={ep?.frames.length ?? 0} onSeek={p.seek} />
        <LunarCanvas episode={ep} index={p.index} accent={accent} />
      </div>
      {ep && f && (
        <div style={{ display: 'grid', gap: 14, alignContent: 'start' }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <KindBadge kind={ep.kind} />
            <span className="badge" style={{ color: 'var(--ink-2)' }}>semilla del entorno {ep.seed}</span>
          </div>
          <div>
            <h3 style={{ marginBottom: 2 }}>{ALGO_LABEL[ep.algo]}</h3>
            <div className="muted" style={{ fontSize: '0.85rem' }}>
              {ep.algo === 'aleatorio' ? 'Acciones uniformes al azar, sin aprendizaje' : `Checkpoint del episodio ${ep.checkpoint} · semilla de entrenamiento ${ep.train_seed}`}
            </div>
          </div>
          <Telemetry ep={ep} index={p.index} />
          <div>
            <div className="eyebrow" style={{ marginBottom: 6 }}>Valores Q estimados por la red</div>
            {p.done && ep.algo !== 'aleatorio'
              ? <p className="muted">Episodio finalizado.</p>
              : <QBars q={f.q} action={f.action} />}
          </div>
        </div>
      )}
    </div>
  )
}

function EvolutionMode() {
  const [algo, setAlgo] = useState<'dqn' | 'ddqn'>('dqn')
  const [ck, setCk] = useState(600)
  const [seed, setSeed] = useState(10000)
  const { ep, loading, error, run } = useEpisode()
  useEffect(() => {
    run(() => api.get<LunarEpisode>(`/api/lunar/replays/${algo}_ep${String(ck).padStart(3, '0')}_seed${seed}`))
  }, [algo, ck, seed, run])
  return (
    <div style={{ display: 'grid', gap: 18 }}>
      <p className="muted prose" style={{ margin: 0 }}>
        Cada checkpoint es una copia de la red guardada durante el entrenamiento. Al recorrerlos se observa cómo cambia la conducta de la misma nave, con el mismo terreno inicial, a medida que el agente acumula experiencia. Estos episodios se registraron con la política greedy, sin exploración.
      </p>
      <div className="controls">
        <div className="field">
          Algoritmo
          <div className="segmented">
            {(['dqn', 'ddqn'] as const).map((a) => (
              <button key={a} className={algo === a ? 'on' : ''} onClick={() => setAlgo(a)}>
                {ALGO_LABEL[a]}
              </button>
            ))}
          </div>
        </div>
        <div className="field">
          Checkpoint, episodio de entrenamiento
          <div className="segmented">
            {CHECKPOINTS.map((c) => (
              <button key={c} className={ck === c ? 'on' : ''} onClick={() => setCk(c)}>
                {c}
              </button>
            ))}
          </div>
        </div>
        <label className="field">
          Semilla del entorno
          <select value={seed} onChange={(e) => setSeed(Number(e.target.value))}>
            {REPLAY_SEEDS.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
      </div>
      {error && <ServerError message={error} />}
      {loading && !ep && <Loading />}
      <Viewer ep={ep} accent={algo === 'dqn' ? COLORS.dqn : COLORS.ddqn} />
    </div>
  )
}

function CompareMode() {
  const [ck, setCk] = useState(600)
  const [trainSeed, setTrainSeed] = useState(0)
  const [seed, setSeed] = useState(10000)
  const [pair, setPair] = useState<Record<string, LunarEpisode> | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const launch = useCallback(async () => {
    setLoading(true)
    setPair(null)
    setError(null)
    try {
      setPair(await api.post<Record<string, LunarEpisode>>('/api/lunar/compare', { train_seed: trainSeed, checkpoint: ck, env_seed: seed }))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }, [ck, trainSeed, seed])
  useEffect(() => {
    launch()
  }, [])
  return (
    <div style={{ display: 'grid', gap: 18 }}>
      <p className="muted prose" style={{ margin: 0 }}>
        Ambos agentes reciben exactamente el mismo estado inicial y el mismo terreno, porque el entorno se reinicia con la misma semilla. Las diferencias que se observan se deben solo a la política aprendida.
      </p>
      <div className="controls">
        <label className="field">
          Semilla de entrenamiento
          <select value={trainSeed} onChange={(e) => { setTrainSeed(Number(e.target.value)); if (Number(e.target.value) !== 0) setCk(600) }}>
            {[0, 1, 2, 3, 4].map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Checkpoint
          <select value={ck} onChange={(e) => setCk(Number(e.target.value))}>
            {(trainSeed === 0 ? CHECKPOINTS : [600]).map((c) => (
              <option key={c} value={c}>
                episodio {c}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Semilla del entorno
          <input type="number" value={seed} min={0} onChange={(e) => setSeed(Number(e.target.value))} style={{ width: 120 }} />
        </label>
        <button className="btn accent" onClick={launch} disabled={loading}>
          {loading ? <span className="spinner" /> : <Icon name="compare" size={15} />} Ejecutar comparación
        </button>
      </div>
      {error && <ServerError message={error} />}
      {loading && <Loading />}
      {pair && <ComparePlayback episodes={pair} order={['dqn', 'ddqn']} />}
    </div>
  )
}

function ComparePlayback({ episodes, order }: { episodes: Record<string, LunarEpisode>; order: string[] }) {
  const [speed, setSpeed] = useState(1)
  const length = Math.max(...order.map((algo) => episodes[algo].frames.length))
  const p = useEpisodePlayer(length, speed, episodes)
  return (
    <>
      <PlaybackBar playing={p.playing} onPlay={p.play} onPause={p.pause} onReset={p.reset} speed={speed} onSpeed={setSpeed} index={p.index} length={length} onSeek={p.seek} />
      <div className="grid-2">
        {order.map((algo) => <div className="panel instrument" key={algo}><CompareCell ep={episodes[algo]} index={p.index} /></div>)}
      </div>
    </>
  )
}

function CompareCell({ ep, index }: { ep: LunarEpisode; index: number }) {
  const accent = ep.algo === 'dqn' ? COLORS.dqn : ep.algo === 'ddqn' ? COLORS.ddqn : COLORS.random
  return (
    <div style={{ display: 'grid', gap: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <h3 style={{ margin: 0, color: accent }}>{ALGO_LABEL[ep.algo]}</h3>
        <KindBadge kind={ep.kind} />
      </div>
      <LunarCanvas episode={ep} index={index} accent={accent} />
      <Telemetry ep={ep} index={index} />
    </div>
  )
}

function RandomMode() {
  const [seed, setSeed] = useState(10000)
  const [pair, setPair] = useState<Record<string, LunarEpisode> | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let active = true
    setPair(null)
    setError(null)
    Promise.all([api.get<LunarEpisode>(`/api/lunar/replays/aleatorio_seed${seed}`), api.get<LunarEpisode>(`/api/lunar/replays/dqn_ep600_seed${seed}`)])
      .then(([aleatorio, dqn]) => { if (active) setPair({ aleatorio, dqn }) })
      .catch((e: Error) => { if (active) setError(e.message) })
    return () => { active = false }
  }, [seed])
  return (
    <div style={{ display: 'grid', gap: 18 }}>
      <p className="muted prose" style={{ margin: 0 }}>
        El agente aleatorio elige cualquiera de las cuatro acciones con igual probabilidad en cada paso. No tiene memoria ni valores Q. Sirve como línea base para medir cuánto aporta el aprendizaje.
      </p>
      <div className="controls">
        <label className="field">
          Semilla del entorno
          <select value={seed} onChange={(e) => setSeed(Number(e.target.value))}>
            {REPLAY_SEEDS.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
      </div>
      {error && <ServerError message={error} />}
      {!pair && !error && <Loading />}
      {pair && <ComparePlayback episodes={pair} order={['aleatorio', 'dqn']} />}
    </div>
  )
}

function ExperimentMode() {
  const [algo, setAlgo] = useState<'dqn' | 'ddqn' | 'aleatorio'>('ddqn')
  const [trainSeed, setTrainSeed] = useState(0)
  const [ck, setCk] = useState(600)
  const [seed, setSeed] = useState(424242)
  const { ep, loading, error, run } = useEpisode()
  const [history, setHistory] = useState<{ algo: string; seed: number; ck: number; ts: number; ret: number; outcome: string }[]>([])
  const go = async (s = seed) => {
    await run(async () => {
      const r = await api.post<LunarEpisode>('/api/lunar/run', { algo, train_seed: trainSeed, checkpoint: ck, env_seed: s })
      setHistory((h) => [{ algo, seed: s, ck, ts: trainSeed, ret: r.return, outcome: r.outcome }, ...h].slice(0, 12))
      return r
    })
  }
  return (
    <div style={{ display: 'grid', gap: 18 }}>
      <div className="notice info">
        Cada ejecución carga los pesos reales de la red desde disco y los aplica sobre un entorno LunarLander-v3 nuevo en el backend. La aplicación no entrena modelos; el entrenamiento se realizó previamente con los scripts del proyecto.
      </div>
      <div className="controls">
        <div className="field">
          Modelo
          <div className="segmented">
            {(['dqn', 'ddqn', 'aleatorio'] as const).map((a) => (
              <button key={a} className={algo === a ? 'on' : ''} onClick={() => setAlgo(a)}>
                {ALGO_LABEL[a]}
              </button>
            ))}
          </div>
        </div>
        <label className="field">
          Semilla de entrenamiento
          <select value={trainSeed} disabled={algo === 'aleatorio'} onChange={(e) => { setTrainSeed(Number(e.target.value)); if (Number(e.target.value) !== 0) setCk(600) }}>
            {[0, 1, 2, 3, 4].map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Checkpoint
          <select value={ck} disabled={algo === 'aleatorio'} onChange={(e) => setCk(Number(e.target.value))}>
            {(trainSeed === 0 ? CHECKPOINTS : [600]).map((c) => (
              <option key={c} value={c}>
                episodio {c}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Semilla del entorno
          <input type="number" value={seed} min={0} onChange={(e) => setSeed(Number(e.target.value))} style={{ width: 120 }} />
        </label>
        <button className="btn accent" onClick={() => go()} disabled={loading}>
          {loading ? <span className="spinner" /> : <Icon name="play" size={15} />} Ejecutar inferencia
        </button>
        <button
          className="btn ghost"
          disabled={loading}
          onClick={() => {
            const s = Math.floor(Math.random() * 1_000_000)
            setSeed(s)
            go(s)
          }}
        >
          <Icon name="dice" size={15} /> Semilla al azar
        </button>
      </div>
      {error && <ServerError message={error} />}
      <Viewer ep={ep} accent={algo === 'ddqn' ? COLORS.ddqn : COLORS.dqn} />
      {history.length > 0 && (
        <div className="panel">
          <div className="panel-head">
            <h3>Historial de esta sesión</h3>
            <span className="eyebrow">inferencias ejecutadas</span>
          </div>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Modelo</th>
                  <th>Sem. entrenamiento</th>
                  <th>Checkpoint</th>
                  <th>Semilla entorno</th>
                  <th>Retorno</th>
                  <th>Resultado</th>
                </tr>
              </thead>
              <tbody>
                {history.map((h, i) => (
                  <tr key={i}>
                    <td>{ALGO_LABEL[h.algo]}</td>
                    <td className="num">{h.algo === 'aleatorio' ? '—' : h.ts}</td>
                    <td className="num">{h.algo === 'aleatorio' ? '—' : h.ck}</td>
                    <td className="num">{h.seed}</td>
                    <td className="num">{fmt(h.ret, 1)}</td>
                    <td>{h.outcome.replace(/_/g, ' ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

export function LunarAnalysis() {
  const { data, error, loading, reload } = useApi<LunarResults>('/api/lunar/results')
  if (error) return <ServerError message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  if (!data.curves) return <Pending>Los entrenamientos de LunarLander todavía no han generado registros.</Pending>
  return (
    <div style={{ display: 'grid', gap: 20 }}>
      <div className="panel instrument">
        <div className="panel-head">
          <h3>Curva de aprendizaje</h3>
          <span className="eyebrow">media y rango de 5 semillas</span>
        </div>
        <LearningCurve curves={data.curves} />
        <p className="muted" style={{ fontSize: '0.86rem', margin: 0 }}>
          La franja muestra el mínimo y el máximo entre semillas de la media móvil de 100 episodios. La línea punteada marca 200 puntos, el umbral con que Gymnasium considera resuelto el problema.
        </p>
      </div>
      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <h3>Valor Q máximo medio</h3>
            <span className="eyebrow">por episodio, suavizado</span>
          </div>
          <MetricCurve curves={data.curves} field="q_mean" title="Valor Q máximo promedio por episodio" ytitle="max Q(s, a)" />
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Pérdida de entrenamiento</h3>
            <span className="eyebrow">Huber, suavizada</span>
          </div>
          <MetricCurve curves={data.curves} field="loss_mean" title="Pérdida de Huber promedio por episodio" ytitle="Pérdida" />
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Q estimado frente al retorno observado</h3>
            <span className="eyebrow">10 episodios de sondeo por checkpoint</span>
          </div>
          {data.probes ? <QBiasChart probes={data.probes} /> : <Pending>Sin sondeos disponibles.</Pending>}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Éxito greedy por checkpoint</h3>
            <span className="eyebrow">20 semillas de evaluación</span>
          </div>
          {data.checkpoints ? <CheckpointChart rows={data.checkpoints} /> : <Pending>La evaluación de checkpoints aún no está disponible.</Pending>}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Duración de los episodios</h3>
            <span className="eyebrow">pasos, suavizado</span>
          </div>
          <MetricCurve curves={data.curves} field="len_mean" title="Duración media de episodios" ytitle="Pasos" />
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Exploración ε</h3>
            <span className="eyebrow">decaimiento por episodio</span>
          </div>
          <EpsilonCurve curves={data.curves} />
        </div>
      </div>
    </div>
  )
}

export default function LunarLab() {
  const [mode, setMode] = useState<Mode>('evolucion')
  return (
    <div className="page">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', gap: 20, flexWrap: 'wrap', marginBottom: 12 }}>
        <div>
          <div className="eyebrow">Reto 3 · Control autónomo</div>
          <h1 style={{ marginBottom: 4 }}>Laboratorio LunarLander</h1>
          <p className="muted prose" style={{ margin: 0 }}>
            Un módulo de descenso debe posarse sobre la plataforma entre las dos banderas usando un motor principal y dos propulsores laterales. Aquí se observan los agentes DQN y Double DQN entrenados durante 600 episodios.
          </p>
        </div>
        <div className="legend" aria-label="Tipos de ejecución">
          <span><span className="badge rec">registrado</span> trayectoria guardada</span>
          <span><span className="badge live">inferencia</span> ejecución nueva del modelo</span>
          <span><span className="badge train">entrenamiento</span> solo por scripts</span>
        </div>
      </div>
      <HistoricNotice detail="Esta vista usa los 10 modelos del ensayo original, 5 semillas por algoritmo, evaluados en sus checkpoints guardados." />
      <div className="tabs" role="tablist">
        {MODES.map((m) => (
          <button key={m.id} role="tab" aria-selected={mode === m.id} className={mode === m.id ? 'on' : ''} onClick={() => setMode(m.id)}>
            <Icon name={m.icon} size={16} /> {m.label}
          </button>
        ))}
      </div>
      {mode === 'evolucion' && <EvolutionMode />}
      {mode === 'comparacion' && <CompareMode />}
      {mode === 'aleatorio' && <RandomMode />}
      {mode === 'experimento' && <ExperimentMode />}
      {mode === 'analisis' && <LunarAnalysis />}
    </div>
  )
}
