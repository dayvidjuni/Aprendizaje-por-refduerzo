import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Icon } from '../components/Icon'
import { useApi } from '../hooks/useApi'
import { fmt, pct } from '../api'

interface Status {
  lunar_runs: { algo: string; train_seed: number; complete: boolean; episodes_logged: number }[]
  lunar_evaluated: boolean
  ppo_models: { scenario: string; seed: number; available: boolean }[]
  inventory_evaluated: boolean
}

function HeroArt() {
  return (
    <svg viewBox="0 0 520 420" width="100%" role="img" aria-label="Ilustración: módulo lunar descendiendo sobre una plataforma y un almacén">
      <defs>
        <clipPath id="porthole">
          <circle cx="260" cy="200" r="180" />
        </clipPath>
      </defs>
      <circle cx="260" cy="200" r="190" fill="none" stroke="#292923" strokeWidth="1.5" />
      <circle cx="260" cy="200" r="180" fill="#1d1b17" />
      <g clipPath="url(#porthole)">
        {Array.from({ length: 60 }).map((_, i) => (
          <circle key={i} cx={(i * 97) % 520} cy={(i * 53) % 260} r={i % 9 === 0 ? 1.6 : 0.8} fill="#f5f1e8" opacity={0.3 + ((i * 37) % 60) / 100} />
        ))}
        <circle cx="380" cy="90" r="26" fill="#d6aa57" />
        <ellipse cx="380" cy="90" rx="46" ry="9" fill="none" stroke="#d6aa57" opacity="0.6" transform="rotate(-18 380 90)" />
        <path d="M60 330 L120 300 L170 318 L215 300 L305 300 L350 322 L400 296 L470 316 L470 420 L60 420 Z" fill="#8b8476" />
        <rect x="215" y="296" width="90" height="6" fill="#d6aa57" />
        <line x1="215" y1="296" x2="215" y2="268" stroke="#f5f1e8" strokeWidth="2" />
        <path d="M215 268 L232 273 L215 278 Z" fill="#c46642" />
        <line x1="305" y1="296" x2="305" y2="268" stroke="#f5f1e8" strokeWidth="2" />
        <path d="M305 268 L322 273 L305 278 Z" fill="#c46642" />
        <path d="M200 70 C 230 110, 250 150, 258 205" fill="none" stroke="#d6aa57" strokeDasharray="4 5" strokeWidth="1.5" opacity="0.8" />
        <motion.g animate={{ y: [0, -6, 0] }} transition={{ duration: 3, repeat: Infinity, ease: 'easeInOut' }}>
          <g transform="translate(260 222) rotate(-6)">
            <path d="M-8 18 Q0 52 8 18 Z" fill="#d6aa57" opacity="0.9" />
            <path d="M-5 18 Q0 38 5 18 Z" fill="#fff1cf" />
            <line x1="-18" y1="8" x2="-30" y2="30" stroke="#a59d8c" strokeWidth="3" />
            <line x1="18" y1="8" x2="30" y2="30" stroke="#a59d8c" strokeWidth="3" />
            <rect x="-38" y="29" width="16" height="4" fill="#6b675d" />
            <rect x="22" y="29" width="16" height="4" fill="#6b675d" />
            <path d="M-20 -26 L-26 0 L-26 14 L26 14 L26 0 L20 -26 Z" fill="#ece5d6" stroke="#292923" strokeWidth="1.5" />
            <rect x="-26" y="2" width="52" height="5" fill="#c46642" />
            <circle cx="0" cy="-12" r="8" fill="#d6aa57" />
            <circle cx="0" cy="-12" r="5.5" fill="#292923" />
            <line x1="0" y1="-26" x2="0" y2="-36" stroke="#292923" strokeWidth="1.5" />
            <circle cx="0" cy="-38" r="2.5" fill="#c46642" />
          </g>
        </motion.g>
      </g>
      {[0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330].map((a) => {
        const r1 = 190
        const r2 = a % 90 === 0 ? 202 : 197
        const rad = (a * Math.PI) / 180
        return <line key={a} x1={260 + r1 * Math.cos(rad)} y1={200 + r1 * Math.sin(rad)} x2={260 + r2 * Math.cos(rad)} y2={200 + r2 * Math.sin(rad)} stroke="#292923" strokeWidth="1.5" />
      })}
      <g transform="translate(400 330)">
        <rect x="0" y="0" width="104" height="72" rx="6" fill="#fbf8f1" stroke="#292923" strokeWidth="1.5" />
        <text x="10" y="18" fontFamily="IBM Plex Mono" fontSize="9" fill="#7a776b">ALMACÉN</text>
        {[0, 1, 2, 3].map((i) => (
          <rect key={i} x={10 + i * 22} y={40 - (i % 2) * 8} width="18" height={22 + (i % 2) * 8} fill={i === 3 ? '#ece5d6' : '#e1bf7a'} stroke="#8a6410" />
        ))}
      </g>
    </svg>
  )
}

export default function Home() {
  const { data } = useApi<Status>('/api/status')
  const lunarDone = data?.lunar_runs.filter((r) => r.complete).length ?? 0
  const ppoDone = data?.ppo_models.filter((m) => m.available).length ?? 0
  const { data: lunar } = useApi<{ final_by_algo: Record<string, number | string>[] | null }>('/api/lunar/results')
  const fin = (a: string) => lunar?.final_by_algo?.find((r) => r.algo === a)
  return (
    <div className="page">
      <section style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.15fr) minmax(0, 1fr)', gap: 40, alignItems: 'center' }} className="hero">
        <div>
          <div className="eyebrow">Laboratorio científico interactivo · Inteligencia Artificial 2026-II</div>
          <h1 style={{ fontSize: 'clamp(2.6rem, 5vw, 4.4rem)', margin: '10px 0 16px' }}>
            Aprender a decidir
            <br />
            <span style={{ color: 'var(--terracota-ink)', fontStyle: 'italic' }}>por ensayo y error</span>
          </h1>
          <p className="prose" style={{ fontSize: '1.12rem', color: 'var(--ink-2)' }}>
            Reinforcement Lab permite experimentar con agentes que aprenden a partir de recompensas. Un módulo lunar aprende a aterrizar con <strong>DQN</strong> y <strong>Double DQN</strong>, y un almacén aprende a reponer su mercadería con <strong>PPO</strong>. Todo lo que se ve proviene de modelos entrenados y simulaciones reales.
          </p>
          <div className="controls" style={{ marginTop: 22 }}>
            <Link to="/lunar" className="btn accent">
              <Icon name="rocket" size={16} /> Entrar al laboratorio lunar
            </Link>
            <Link to="/inventario" className="btn ghost">
              <Icon name="box" size={16} /> Laboratorio de inventarios
            </Link>
            <Link to="/fundamentos" className="btn ghost">
              <Icon name="book" size={16} /> Empezar por los fundamentos
            </Link>
          </div>
        </div>
        <HeroArt />
      </section>

      <section className="section">
        <div className="grid-2">
          <Link to="/lunar" className="panel instrument" style={{ textDecoration: 'none', color: 'inherit', display: 'block' }}>
            <div className="eyebrow">Reto 3</div>
            <h2 style={{ margin: '6px 0' }}>DQN vs. Double DQN en LunarLander-v3</h2>
            <p className="muted">
              ¿Reduce Double DQN la sobreestimación de valores Q y mejora el control de la nave? Las cifras de esta tarjeta son del experimento histórico, con 5 semillas y 100 episodios de evaluación; el experimento corregido con 10 semillas y selección por validación está en Experimentos v2.
            </p>
            {fin('dqn') && fin('ddqn') && (
              <div className="readout" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }}>
                <div>
                  <div className="k">DQN</div>
                  <div className="v">{fmt(fin('dqn')!.mean_return as number, 1)}</div>
                </div>
                <div>
                  <div className="k">Double DQN</div>
                  <div className="v">{fmt(fin('ddqn')!.mean_return as number, 1)}</div>
                </div>
                <div>
                  <div className="k">éxito DQN</div>
                  <div className="v">{pct(fin('dqn')!.success_rate as number, 0)}</div>
                </div>
                <div>
                  <div className="k">éxito Double</div>
                  <div className="v">{pct(fin('ddqn')!.success_rate as number, 0)}</div>
                </div>
              </div>
            )}
          </Link>
          <Link to="/inventario" className="panel instrument" style={{ textDecoration: 'none', color: 'inherit', display: 'block' }}>
            <div className="eyebrow">Reto 5</div>
            <h2 style={{ margin: '6px 0' }}>Gestión dinámica de inventarios con PPO</h2>
            <p className="muted">
              Un almacén con demanda diaria aleatoria debe decidir cuánto pedir. Se compara un agente PPO con la política clásica (s, S), ajustada con escenarios distintos a los de la evaluación y probada con las mismas secuencias de demanda.
            </p>
            <div className="legend">
              <span>
                <Icon name="truck" size={16} /> llegada de pedidos
              </span>
              <span>
                <Icon name="coin" size={16} /> beneficio neto
              </span>
              <span>
                <Icon name="warning" size={16} /> faltantes
              </span>
            </div>
          </Link>
        </div>
      </section>

      <section className="section">
        <div className="panel" style={{ display: 'flex', gap: 24, flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between' }}>
          <div>
            <div className="eyebrow">Estado de los experimentos</div>
            <div style={{ fontSize: '0.95rem', marginTop: 4 }}>
              {data ? (
                <>
                  LunarLander: <strong>{lunarDone} de 10</strong> entrenamientos completos {data.lunar_evaluated ? '· evaluados' : '· evaluación pendiente'} · Inventarios: <strong>{ppoDone} de 9</strong> modelos PPO {data.inventory_evaluated ? '· evaluados' : '· evaluación pendiente'}
                </>
              ) : (
                'Conectando con el backend…'
              )}
            </div>
          </div>
          <Link to="/resultados" className="btn">
            <Icon name="chart" size={16} /> Ver resultados experimentales
          </Link>
        </div>
      </section>
    </div>
  )
}
