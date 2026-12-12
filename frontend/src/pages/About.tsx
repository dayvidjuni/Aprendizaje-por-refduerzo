import { SectionTitle } from '../components/Status'

const STACK: [string, string][] = [
  ['Frontend', 'React, TypeScript, Vite, Canvas 2D, SVG, Plotly y Framer Motion'],
  ['Backend', 'Python, FastAPI, Gymnasium, PyTorch, Stable-Baselines3, NumPy, Pandas y SciPy'],
  ['Pruebas', 'Pytest para entornos, algoritmos y API; Vitest para la interfaz'],
]

export default function About() {
  return (
    <div className="page">
      <SectionTitle num="Proyecto universitario" title="Acerca del proyecto" />
      <div className="grid-2" style={{ alignItems: 'start' }}>
        <div className="panel instrument" style={{ display: 'grid', gridTemplateColumns: '120px 1fr', gap: 20, alignItems: 'center' }}>
          <img src="/logo-una.png" alt="Escudo de la Universidad Nacional del Altiplano" style={{ width: 120 }} />
          <div>
            <div className="eyebrow">Universidad Nacional del Altiplano · Puno</div>
            <h3 style={{ margin: '6px 0' }}>Escuela Profesional de Ingeniería de Sistemas</h3>
            <p style={{ margin: 0 }}>
              Curso: <strong>Inteligencia Artificial</strong>, semestre 2026-II
              <br />
              Docente: <strong>Ing. Sosa Maydana Carlos Boris</strong>
              <br />
              Unidad: aprendizaje por refuerzo
            </p>
          </div>
        </div>
        <div className="prose">
          <p>
            Reinforcement Lab es un instrumento de apoyo para un ensayo académico sobre aprendizaje por refuerzo profundo. Resuelve dos retos: la comparación entre DQN y Double DQN en el control de un módulo lunar, y la gestión dinámica de inventarios con PPO frente a una política clásica.
          </p>
          <p>
            La aplicación no inventa resultados. La física de la nave y la economía del almacén se calculan en el backend con los mismos entornos y modelos que se usaron en los experimentos; la interfaz solo dibuja los estados que recibe.
          </p>
        </div>
      </div>
      <section className="section">
        <h2>Arquitectura</h2>
        <div className="grid-2">
          <svg viewBox="0 0 560 250" width="100%" role="img" aria-label="Arquitectura del sistema">
            <defs>
              <marker id="a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M0 0 10 5 0 10z" fill="#55534a" />
              </marker>
            </defs>
            {[
              [20, 'Interfaz React', 'Canvas · SVG · Plotly'],
              [210, 'API FastAPI', 'inferencia · resultados · CSV'],
              [400, 'Experimentos', 'modelos · registros · métricas'],
            ].map(([x, t, s]) => (
              <g key={t as string}>
                <rect x={x as number} y={80} width={150} height={80} rx={8} fill="#fbf8f1" stroke="#292923" strokeWidth={1.5} />
                <text x={(x as number) + 75} y={115} textAnchor="middle" fontFamily="Fraunces" fontSize={16} fill="#292923">
                  {t}
                </text>
                <text x={(x as number) + 75} y={138} textAnchor="middle" fontFamily="IBM Plex Mono" fontSize={10} fill="#7a776b">
                  {s}
                </text>
              </g>
            ))}
            <line x1={170} y1={110} x2={208} y2={110} stroke="#55534a" strokeWidth={1.5} markerEnd="url(#a2)" />
            <line x1={208} y1={132} x2={172} y2={132} stroke="#55534a" strokeWidth={1.5} markerEnd="url(#a2)" />
            <line x1={400} y1={120} x2={362} y2={120} stroke="#55534a" strokeWidth={1.5} markerEnd="url(#a2)" />
            <text x={190} y={70} textAnchor="middle" fontFamily="IBM Plex Mono" fontSize={10} fill="#55534a">HTTP JSON</text>
            <rect x={210} y={190} width={340} height={44} rx={8} fill="#f4e7c8" stroke="#d6aa57" />
            <text x={380} y={217} textAnchor="middle" fontFamily="IBM Plex Mono" fontSize={11} fill="#8a6410">scripts de entrenamiento, fuera de la aplicación</text>
            <line x1={475} y1={190} x2={475} y2={162} stroke="#8a6410" strokeWidth={1.5} markerEnd="url(#a2)" />
          </svg>
          <table className="data">
            <tbody>
              {STACK.map(([k, v]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td style={{ textAlign: 'left', whiteSpace: 'normal' }}>{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
