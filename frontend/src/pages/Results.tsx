import { useState } from 'react'
import { ALGO_LABEL, fmt, pct } from '../api'
import { Icon } from '../components/Icon'
import { COLORS, Plot } from '../components/Plot'
import { Loading, Pending, SectionTitle, ServerError } from '../components/Status'
import { useApi } from '../hooks/useApi'
import { CheckpointChart, EpsilonCurve, FinalDistribution, LearningCurve, MetricCurve, QBiasChart, QvsReturnChart, type LunarResults } from '../lunar/LunarCharts'
import { InventoryAnalysis } from './InventoryLab'
import HistoricNotice from '../components/HistoricNotice'

type TestRow = { mean_a: number; mean_b: number; diff: number; welch_p: number; mannwhitney_p: number; cohen_d: number; n_a: number; n_b: number }

const pval = (p: number | null | undefined) => (p === null || p === undefined ? '—' : p < 0.001 ? '< 0.001' : fmt(p, 3))

function LunarResultsView() {
  const { data, error, loading, reload } = useApi<LunarResults>('/api/lunar/results')
  if (error) return <ServerError message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  if (!data.final_by_algo) return <Pending>La evaluación final de LunarLander aún no se ha ejecutado. Las curvas de entrenamiento se muestran apenas existan registros.</Pending>
  const tests = data.tests as Record<string, TestRow & Record<string, unknown>>
  const rows: [string, string, (r: Record<string, number | string>) => string][] = [
    ['Recompensa media', 'mean_return', (r) => fmt(r.mean_return as number, 1)],
    ['Desviación estándar', 'std_return', (r) => fmt(r.std_return as number, 1)],
    ['Mediana', 'median_return', (r) => fmt(r.median_return as number, 1)],
    ['Éxito, retorno ≥ 200', 'success_rate', (r) => pct(r.success_rate as number)],
    ['Aterrizajes, nave en reposo', 'landing_rate', (r) => pct(r.landing_rate as number)],
    ['Aterrizaje en plataforma', 'on_pad_rate', (r) => pct(r.on_pad_rate as number)],
    ['Choques', 'crash_rate', (r) => pct(r.crash_rate as number)],
    ['Tiempo agotado', 'timeout_rate', (r) => pct(r.timeout_rate as number)],
    ['Duración media, pasos', 'mean_length', (r) => fmt(r.mean_length as number, 0)],
    ['Q medio de la acción tomada', 'mean_q_taken', (r) => fmt(r.mean_q_taken as number, 1)],
    ['Retorno descontado observado', 'mean_g', (r) => fmt(r.mean_g as number, 1)],
    ['Sesgo Q − G', 'q_bias', (r) => fmt(r.q_bias as number, 1)],
  ]
  const order = ['dqn', 'ddqn', 'aleatorio']
  const fin = order.map((a) => data.final_by_algo!.find((r) => r.algo === a)).filter(Boolean) as Record<string, number | string>[]
  return (
    <div style={{ display: 'grid', gap: 24 }}>
      <div className="panel instrument">
        <div className="panel-head">
          <h3>Tabla 1. Evaluación final sin exploración</h3>
          <span className="eyebrow">5 semillas × 100 episodios por algoritmo</span>
        </div>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>Métrica</th>
                {fin.map((r) => (
                  <th key={r.algo as string}>{ALGO_LABEL[r.algo as string]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(([label, , f]) => (
                <tr key={label}>
                  <td>{label}</td>
                  {fin.map((r) => (
                    <td key={r.algo as string} className="num">
                      {f(r)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted" style={{ fontSize: '0.84rem', margin: '10px 0 0' }}>
          Semillas de evaluación 10 000 a 10 099, idénticas para ambos algoritmos. El agente aleatorio no estima valores Q.
        </p>
      </div>
      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 1. Curva de aprendizaje</h3>
          </div>
          {data.curves && <LearningCurve curves={data.curves} height={320} />}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 2. Resultado por semilla</h3>
            <span className="eyebrow">media ± desviación</span>
          </div>
          {data.final_by_run && <FinalDistribution byRun={data.final_by_run} height={320} />}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 3. Sesgo de Q por checkpoint</h3>
          </div>
          {data.probes && <QBiasChart probes={data.probes} />}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 4. Q predicho y retorno observado</h3>
          </div>
          {data.probes && <QvsReturnChart probes={data.probes} />}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 5. Éxito greedy por checkpoint</h3>
          </div>
          {data.checkpoints && <CheckpointChart rows={data.checkpoints} />}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 6. Recompensa greedy por checkpoint</h3>
          </div>
          {data.checkpoints && <CheckpointChart rows={data.checkpoints} field="mean_return" />}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 7. Valor Q máximo durante el entrenamiento</h3>
          </div>
          {data.curves && <MetricCurve curves={data.curves} field="q_mean" title="Q máximo medio" ytitle="max Q" />}
        </div>
        <div className="panel">
          <div className="panel-head">
            <h3>Figura 8. Pérdida y exploración</h3>
          </div>
          {data.curves && <MetricCurve curves={data.curves} field="loss_mean" title="Pérdida" ytitle="Pérdida de Huber" height={200} />}
          {data.curves && <EpsilonCurve curves={data.curves} height={180} />}
        </div>
      </div>
      {tests && (
        <div className="panel">
          <div className="panel-head">
            <h3>Tabla 2. Pruebas estadísticas, Double DQN frente a DQN</h3>
            <span className="eyebrow">unidad de análisis: semilla de entrenamiento, n = 5 por grupo</span>
          </div>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Variable</th>
                  <th>Double DQN</th>
                  <th>DQN</th>
                  <th>Diferencia</th>
                  <th>Welch p</th>
                  <th>Mann-Whitney p</th>
                  <th>d de Cohen</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ['Recompensa de evaluación', 'return_ddqn_vs_dqn'],
                  ['Tasa de éxito', 'success_ddqn_vs_dqn'],
                  ['Sesgo Q − G', 'qbias_ddqn_vs_dqn'],
                  ['Recompensa, últimos 100 episodios de entrenamiento', 'train_last100_ddqn_vs_dqn'],
                ].map(([label, k]) => {
                  const t = tests[k] as TestRow
                  return (
                    <tr key={k}>
                      <td>{label}</td>
                      <td className="num">{fmt(t.mean_a, k.includes('success') ? 3 : 1)}</td>
                      <td className="num">{fmt(t.mean_b, k.includes('success') ? 3 : 1)}</td>
                      <td className="num">{fmt(t.diff, k.includes('success') ? 3 : 1)}</td>
                      <td className="num">{pval(t.welch_p)}</td>
                      <td className="num">{pval(t.mannwhitney_p)}</td>
                      <td className="num">{fmt(t.cohen_d, 2)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="muted" style={{ fontSize: '0.86rem', margin: '10px 0 0' }}>
            {['return_ddqn_vs_dqn', 'success_ddqn_vs_dqn', 'qbias_ddqn_vs_dqn', 'train_last100_ddqn_vs_dqn'].some((k) => (tests[k] as TestRow).welch_p < 0.05)
              ? 'Al menos una diferencia es significativa al 5 %; con cinco semillas por grupo la conclusión debe tomarse con cautela.'
              : 'Con cinco semillas por algoritmo ninguna diferencia alcanza significación al 5 %. No es posible afirmar superioridad de uno sobre otro con esta evidencia.'}
          </p>
        </div>
      )}
      {data.training && (
        <div className="panel">
          <div className="panel-head">
            <h3>Tabla 3. Entrenamientos individuales</h3>
            <span className="eyebrow">600 episodios cada uno</span>
          </div>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Algoritmo</th>
                  <th>Semilla</th>
                  <th>Pasos</th>
                  <th>Actualizaciones</th>
                  <th>Tiempo, s</th>
                  <th>Media últimos 100</th>
                  <th>Éxito últimos 100</th>
                  <th>Primer episodio con media móvil ≥ 200</th>
                  <th>Desv. últimos 100</th>
                </tr>
              </thead>
              <tbody>
                {data.training.map((r) => (
                  <tr key={`${r.algo}${r.train_seed}`}>
                    <td style={{ color: r.algo === 'dqn' ? COLORS.dqn : COLORS.ddqn, fontWeight: 600 }}>{ALGO_LABEL[r.algo as string]}</td>
                    <td className="num">{r.train_seed}</td>
                    <td className="num">{(r.total_steps as number).toLocaleString('es-PE')}</td>
                    <td className="num">{(r.updates as number).toLocaleString('es-PE')}</td>
                    <td className="num">{fmt(r.wall_time_s as number, 0)}</td>
                    <td className="num">{fmt(r.mean_return_last100 as number, 1)}</td>
                    <td className="num">{pct(r.success_rate_last100 as number, 0)}</td>
                    <td className="num">{r.first_episode_ma100_ge_200 ?? 'no alcanzó'}</td>
                    <td className="num">{fmt(r.std_return_last100 as number, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted" style={{ fontSize: '0.84rem', margin: '10px 0 0' }}>
            Los diez entrenamientos se ejecutaron en paralelo en el mismo procesador, un hilo por proceso, por lo que sus tiempos son comparables entre sí.
          </p>
        </div>
      )}
    </div>
  )
}

interface InvRes {
  training: { scenario: string; seed: number; train_seconds: number; episodes: number; profit_last200: number }[] | null
  curves: { bucket: number; profit: number; scenario: string; seed: number }[] | null
  ss_tuned: { best: Record<string, { s: number; S: number; mean_profit: number }> } | null
  summary: Record<string, number | string>[] | null
}

function InventoryResultsView() {
  const { data } = useApi<InvRes>('/api/inventory/results')
  const scen = ['estable', 'estacional', 'alta']
  return (
    <div style={{ display: 'grid', gap: 24 }}>
      <InventoryAnalysis />
      {data?.summary && (
        <div className="panel">
          <div className="panel-head">
            <h3>Tabla 4. Métricas económicas por política, 200 episodios</h3>
            <span className="eyebrow">media por episodio de 60 días</span>
          </div>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Entrenado → evaluado</th>
                  <th>Política</th>
                  <th>Beneficio</th>
                  <th>Desv.</th>
                  <th>Ingresos</th>
                  <th>Adquisición</th>
                  <th>Pedidos</th>
                  <th>Almacén</th>
                  <th>Penalización</th>
                  <th>Servicio</th>
                  <th>Inv. medio</th>
                  <th>Faltante</th>
                </tr>
              </thead>
              <tbody>
                {data.summary.map((r, i) => (
                  <tr key={i}>
                    <td>
                      {r.train_scenario} → {r.eval_scenario}
                    </td>
                    <td>{String(r.policy_id).replace('sS', '(s, S)').replace('PPO_s', 'PPO sem. ')}</td>
                    <td className="num">{fmt(r.profit_mean as number, 0)}</td>
                    <td className="num">{fmt(r.profit_std as number, 0)}</td>
                    <td className="num">{fmt(r.revenue_mean as number, 0)}</td>
                    <td className="num">{fmt(r.purchase_cost_mean as number, 0)}</td>
                    <td className="num">{fmt(r.order_cost_mean as number, 0)}</td>
                    <td className="num">{fmt(r.holding_cost_mean as number, 0)}</td>
                    <td className="num">{fmt(r.penalty_mean as number, 0)}</td>
                    <td className="num">{pct(r.service_level_mean as number)}</td>
                    <td className="num">{fmt(r.avg_inventory_mean as number, 1)}</td>
                    <td className="num">{fmt(r.unmet_mean as number, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <div className="grid-2">
        {data?.curves && (
          <div className="panel">
            <div className="panel-head">
              <h3>Figura 9. Aprendizaje de PPO</h3>
              <span className="eyebrow">beneficio por episodio, bloques de 20 000 pasos</span>
            </div>
            <Plot
              ariaLabel="Curvas de entrenamiento PPO por escenario y semilla"
              height={320}
              data={scen.flatMap((s, si) =>
                [0, 1, 2].map((sd) => {
                  const c = data.curves!.filter((r) => r.scenario === s && r.seed === sd).sort((a, b) => a.bucket - b.bucket)
                  return {
                    x: c.map((r) => r.bucket),
                    y: c.map((r) => r.profit),
                    name: `${s}, semilla ${sd}`,
                    legendgroup: s,
                    showlegend: sd === 0,
                    line: { color: [COLORS.dqn, COLORS.ddqn, COLORS.ss][si], width: 1.6, dash: ['solid', 'dash', 'dot'][sd] },
                    type: 'scatter',
                  }
                }),
              )}
              layout={{ xaxis: { title: { text: 'Pasos de entrenamiento' } }, yaxis: { title: { text: 'Beneficio del episodio, u.m.' } } }}
            />
          </div>
        )}
        {data?.ss_tuned && (
          <div className="panel">
            <div className="panel-head">
              <h3>Tabla 5. Ajuste de la política (s, S)</h3>
              <span className="eyebrow">búsqueda en rejilla, 100 escenarios de calibración</span>
            </div>
            <table className="data">
              <thead>
                <tr>
                  <th>Escenario</th>
                  <th>s</th>
                  <th>S</th>
                  <th>Beneficio en calibración</th>
                </tr>
              </thead>
              <tbody>
                {scen.map((s) => (
                  <tr key={s}>
                    <td>{s}</td>
                    <td className="num">{data.ss_tuned!.best[s].s}</td>
                    <td className="num">{data.ss_tuned!.best[s].S}</td>
                    <td className="num">{fmt(data.ss_tuned!.best[s].mean_profit, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted" style={{ fontSize: '0.84rem', marginTop: 10 }}>
              Semillas de calibración 10 000 a 10 099; semillas de evaluación 900 000 a 900 199. Ningún escenario de evaluación se usó para ajustar la política ni para entrenar PPO.
            </p>
            {data.training && (
              <table className="data" style={{ marginTop: 12 }}>
                <thead>
                  <tr>
                    <th>PPO</th>
                    <th>Semilla</th>
                    <th>Tiempo, s</th>
                    <th>Episodios</th>
                    <th>Beneficio últimos 200</th>
                  </tr>
                </thead>
                <tbody>
                  {data.training.map((r) => (
                    <tr key={r.scenario + r.seed}>
                      <td>{r.scenario}</td>
                      <td className="num">{r.seed}</td>
                      <td className="num">{fmt(r.train_seconds, 0)}</td>
                      <td className="num">{r.episodes.toLocaleString('es-PE')}</td>
                      <td className="num">{fmt(r.profit_last200, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

const EXPORT_LABELS: Record<string, string> = {
  lunar_resumen_final: 'LunarLander · resumen final por algoritmo',
  lunar_resumen_por_semilla: 'LunarLander · resumen por semilla',
  lunar_episodios_evaluacion: 'LunarLander · episodios de evaluación',
  lunar_checkpoints: 'LunarLander · desempeño por checkpoint',
  lunar_entrenamiento: 'LunarLander · resumen de entrenamientos',
  lunar_curvas: 'LunarLander · curvas de entrenamiento',
  inventario_resumen: 'Inventarios · resumen por política',
  inventario_episodios: 'Inventarios · episodios de evaluación',
  inventario_resumen_agregado: 'Inventarios · resumen agregado',
  hiperparametros: 'Hiperparámetros de ambos retos',
}

function ExportView() {
  const { data, error } = useApi<{ id: string; available: boolean }[]>('/api/export')
  if (error) return <ServerError message={error} />
  if (!data) return <Loading />
  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Exportación de resultados</h3>
        <span className="eyebrow">CSV, separador coma, punto decimal</span>
      </div>
      <div style={{ display: 'grid', gap: 8 }}>
        {data.map((d) => (
          <div key={d.id} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid var(--line)', padding: '6px 0' }}>
            <span>{EXPORT_LABELS[d.id] ?? d.id}</span>
            {d.available ? (
              <a className="btn ghost" href={`/api/export/${d.id}.csv`} download>
                <Icon name="download" size={15} /> Descargar CSV
              </a>
            ) : (
              <span className="badge train">no disponible todavía</span>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

export default function Results() {
  const [tab, setTab] = useState<'lunar' | 'inv' | 'export'>('lunar')
  return (
    <div className="page">
      <SectionTitle num="Evidencia" title="Resultados experimentales">
        Todas las gráficas y tablas se calculan a partir de los registros guardados por los entrenamientos y evaluaciones. Si un experimento no está disponible, se indica su estado en lugar de mostrar datos simulados.
      </SectionTitle>
      <HistoricNotice detail="Estas tablas corresponden al ensayo original: 5 semillas de LunarLander evaluadas en el último checkpoint y PPO con 3 semillas entrenado con el entorno de inventario anterior." />
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'lunar'} className={tab === 'lunar' ? 'on' : ''} onClick={() => setTab('lunar')}>
          <Icon name="rocket" size={16} /> Reto 3 · LunarLander
        </button>
        <button role="tab" aria-selected={tab === 'inv'} className={tab === 'inv' ? 'on' : ''} onClick={() => setTab('inv')}>
          <Icon name="box" size={16} /> Reto 5 · Inventarios
        </button>
        <button role="tab" aria-selected={tab === 'export'} className={tab === 'export' ? 'on' : ''} onClick={() => setTab('export')}>
          <Icon name="download" size={16} /> Exportar CSV
        </button>
      </div>
      {tab === 'lunar' && <LunarResultsView />}
      {tab === 'inv' && <InventoryResultsView />}
      {tab === 'export' && <ExportView />}
    </div>
  )
}
