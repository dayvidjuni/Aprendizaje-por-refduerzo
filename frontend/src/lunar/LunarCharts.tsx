import { COLORS, Plot, band } from '../components/Plot'

export interface CurvePoint {
  algo: string
  episode: number
  ret_mean: number
  ma_mean: number
  ma_std: number
  ma_min: number
  ma_max: number
  q_mean: number
  loss_mean: number
  eps: number
  len_mean: number
  success_ma: number
  target_mean: number
  runs: number
}

export interface ProbePoint {
  algo: string
  episode: number
  q_bias: number
  q_bias_std: number
  mean_q: number
  mean_g: number
  ret: number
}

export interface CheckpointRow {
  algo: string
  checkpoint: number
  mean_return: number
  std_return: number
  success_rate: number
  landing_rate: number
  crash_rate: number
  timeout_rate: number
  q_bias: number
  mean_length: number
}

export interface LunarResults {
  runs: { algo: string; train_seed: number; checkpoints: number[]; complete: boolean; episodes_logged: number }[]
  curves: CurvePoint[] | null
  probes: ProbePoint[] | null
  final_by_algo: Record<string, number | string>[] | null
  final_by_run: Record<string, number | string>[] | null
  checkpoints: CheckpointRow[] | null
  training: Record<string, number | string | null>[] | null
  tests: Record<string, unknown> | null
  config: Record<string, unknown>
}

const ALGOS: { id: string; name: string; color: string }[] = [
  { id: 'dqn', name: 'DQN', color: COLORS.dqn },
  { id: 'ddqn', name: 'Double DQN', color: COLORS.ddqn },
]

function series(curves: CurvePoint[], algo: string) {
  return curves.filter((c) => c.algo === algo).sort((a, b) => a.episode - b.episode)
}

export function LearningCurve({ curves, height = 360 }: { curves: CurvePoint[]; height?: number }) {
  const data: object[] = []
  ALGOS.forEach((a) => {
    const s = series(curves, a.id)
    const x = s.map((p) => p.episode)
    data.push({
      x: [...x, ...x.slice().reverse()],
      y: [...s.map((p) => p.ma_max), ...s.map((p) => p.ma_min).reverse()],
      fill: 'toself',
      fillcolor: band(a.color, 0.13),
      line: { width: 0 },
      hoverinfo: 'skip',
      showlegend: false,
      type: 'scatter',
    })
    data.push({
      x,
      y: s.map((p) => p.ma_mean),
      name: `${a.name}, media de ${s[0]?.runs ?? 0} semillas`,
      line: { color: a.color, width: 2 },
      type: 'scatter',
      hovertemplate: `${a.name}: %{y:.1f}<extra></extra>`,
    })
  })
  return (
    <Plot
      ariaLabel="Curva de aprendizaje: recompensa promedio móvil de 100 episodios para DQN y Double DQN"
      height={height}
      data={data}
      layout={{
        xaxis: { title: { text: 'Episodio de entrenamiento' }, range: [0, 600] },
        yaxis: { title: { text: 'Recompensa, media móvil 100 ep.' } },
        shapes: [{ type: 'line', x0: 0, x1: 600, y0: 200, y1: 200, line: { color: COLORS.ink2, width: 1, dash: 'dot' } }],
        annotations: [{ x: 20, y: 200, text: 'umbral 200', showarrow: false, yanchor: 'bottom', xanchor: 'left', font: { size: 11, color: COLORS.ink2 } }],
      }}
    />
  )
}

export function MetricCurve({
  curves,
  field,
  title,
  ytitle,
  height = 280,
}: {
  curves: CurvePoint[]
  field: keyof CurvePoint
  title: string
  ytitle: string
  height?: number
}) {
  const data = ALGOS.map((a) => {
    const s = series(curves, a.id)
    const y = s.map((p) => p[field] as number)
    const win = 20
    const smooth = y.map((_, i) => {
      const seg = y.slice(Math.max(0, i - win + 1), i + 1).filter((v) => v !== null && !Number.isNaN(v))
      return seg.length ? seg.reduce((u, v) => u + v, 0) / seg.length : null
    })
    return { x: s.map((p) => p.episode), y: smooth, name: a.name, line: { color: a.color, width: 2 }, type: 'scatter', hovertemplate: `${a.name}: %{y:.3f}<extra></extra>` }
  })
  return <Plot ariaLabel={title} height={height} data={data} layout={{ xaxis: { title: { text: 'Episodio' } }, yaxis: { title: { text: ytitle } } }} />
}

export function EpsilonCurve({ curves, height = 240 }: { curves: CurvePoint[]; height?: number }) {
  const s = series(curves, 'dqn')
  return (
    <Plot
      ariaLabel="Evolución de epsilon por episodio, idéntica para ambos algoritmos"
      height={height}
      data={[{ x: s.map((p) => p.episode), y: s.map((p) => p.eps), name: 'ε, ambos algoritmos', line: { color: COLORS.ink, width: 2 }, type: 'scatter', hovertemplate: 'ε = %{y:.3f}<extra></extra>' }]}
      layout={{ showlegend: false, xaxis: { title: { text: 'Episodio' } }, yaxis: { title: { text: 'ε' }, range: [0, 1.05] } }}
    />
  )
}

export function QBiasChart({ probes, height = 320 }: { probes: ProbePoint[]; height?: number }) {
  const data: object[] = []
  ALGOS.forEach((a) => {
    const s = probes.filter((p) => p.algo === a.id).sort((u, v) => u.episode - v.episode)
    data.push({
      x: s.map((p) => p.episode),
      y: s.map((p) => p.q_bias),
      error_y: { type: 'data', array: s.map((p) => p.q_bias_std), color: band(a.color, 0.5), thickness: 1.2, width: 4 },
      name: a.name,
      mode: 'lines+markers',
      marker: { size: 8, color: a.color, line: { color: COLORS.paper, width: 2 } },
      line: { color: a.color, width: 2 },
      type: 'scatter',
      hovertemplate: `${a.name}: sesgo %{y:.1f}<extra></extra>`,
    })
  })
  return (
    <Plot
      ariaLabel="Sesgo de los valores Q: diferencia entre Q predicho y retorno descontado observado en cada checkpoint"
      height={height}
      data={data}
      layout={{
        xaxis: { title: { text: 'Checkpoint, episodio' }, tickvals: [0, 50, 100, 200, 300, 400, 500, 600] },
        yaxis: { title: { text: 'Q predicho − retorno observado' } },
        shapes: [{ type: 'line', x0: 0, x1: 600, y0: 0, y1: 0, line: { color: COLORS.ink2, width: 1 } }],
      }}
    />
  )
}

export function QvsReturnChart({ probes, height = 320 }: { probes: ProbePoint[]; height?: number }) {
  const data: object[] = []
  ALGOS.forEach((a) => {
    const s = probes.filter((p) => p.algo === a.id).sort((u, v) => u.episode - v.episode)
    data.push({ x: s.map((p) => p.episode), y: s.map((p) => p.mean_q), name: `${a.name}, Q predicho`, mode: 'lines+markers', marker: { size: 8, color: a.color }, line: { color: a.color, width: 2 }, type: 'scatter' })
    data.push({ x: s.map((p) => p.episode), y: s.map((p) => p.mean_g), name: `${a.name}, retorno observado`, mode: 'lines+markers', marker: { size: 8, color: a.color, symbol: 'circle-open' }, line: { color: a.color, width: 2, dash: 'dash' }, type: 'scatter' })
  })
  return (
    <Plot
      ariaLabel="Valor Q predicho frente al retorno descontado observado"
      height={height}
      data={data}
      layout={{ xaxis: { title: { text: 'Checkpoint, episodio' }, tickvals: [0, 50, 100, 200, 300, 400, 500, 600] }, yaxis: { title: { text: 'Media por episodio, mismos pasos' } } }}
    />
  )
}

export function CheckpointChart({ rows, field = 'success_rate', height = 300 }: { rows: CheckpointRow[]; field?: keyof CheckpointRow; height?: number }) {
  const isRate = String(field).includes('rate')
  const data = ALGOS.map((a) => {
    const s = rows.filter((r) => r.algo === a.id).sort((u, v) => u.checkpoint - v.checkpoint)
    return {
      x: s.map((r) => r.checkpoint),
      y: s.map((r) => (isRate ? (r[field] as number) * 100 : (r[field] as number))),
      name: a.name,
      mode: 'lines+markers',
      marker: { size: 8, color: a.color, line: { color: COLORS.paper, width: 2 } },
      line: { color: a.color, width: 2 },
      type: 'scatter',
      hovertemplate: `${a.name}: %{y:.1f}${isRate ? ' %' : ''}<extra></extra>`,
    }
  })
  return (
    <Plot
      ariaLabel="Desempeño greedy de cada checkpoint"
      height={height}
      data={data}
      layout={{
        xaxis: { title: { text: 'Checkpoint, episodio' }, tickvals: [0, 50, 100, 200, 300, 400, 500, 600] },
        yaxis: { title: { text: isRate ? 'Porcentaje de episodios' : 'Recompensa media' }, range: isRate ? [0, 105] : undefined },
      }}
    />
  )
}

export function FinalDistribution({ byRun, height = 320 }: { byRun: Record<string, number | string>[]; height?: number }) {
  const data = ALGOS.map((a) => {
    const rows = byRun.filter((r) => r.algo === a.id)
    return {
      x: rows.map((r) => `Semilla ${r.train_seed}`),
      y: rows.map((r) => r.mean_return as number),
      error_y: { type: 'data', array: rows.map((r) => r.std_return as number), color: band(a.color, 0.55), thickness: 1.2, width: 4 },
      name: a.name,
      type: 'bar',
      marker: { color: a.color, line: { color: COLORS.paper, width: 2 } },
      hovertemplate: `${a.name}, %{x}: %{y:.1f}<extra></extra>`,
    }
  })
  return (
    <Plot
      ariaLabel="Recompensa media de evaluación por semilla de entrenamiento"
      height={height}
      data={data}
      layout={{ barmode: 'group', bargap: 0.3, bargroupgap: 0.08, hovermode: 'closest', yaxis: { title: { text: 'Recompensa media, 100 episodios greedy' } } }}
    />
  )
}
