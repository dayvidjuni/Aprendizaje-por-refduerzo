import { useMemo, useState, type ReactNode } from 'react'
import { motion } from 'framer-motion'
import { Tex } from '../components/Tex'
import { COLORS, Plot } from '../components/Plot'
import { ACTION_SHORT, fmt } from '../api'

const TOPICS = [
  ['ciclo', 'Agente y entorno'],
  ['mdp', 'Procesos de decisión de Markov'],
  ['exploracion', 'Exploración y explotación'],
  ['valor', 'Funciones de valor y Bellman'],
  ['qlearning', 'Q-Learning'],
  ['dqn', 'DQN, replay y red objetivo'],
  ['ddqn', 'Double DQN'],
  ['ppo', 'Actor-Critic y PPO'],
  ['poisson', 'Distribución de Poisson'],
  ['ss', 'Política (s, S)'],
] as const

function Topic({ id, num, title, children }: { id: string; num: number; title: string; children: ReactNode }) {
  return (
    <section id={id} className="section" style={{ scrollMarginTop: 90 }}>
      <div className="section-title">
        <span className="num">{String(num).padStart(2, '0')}</span>
        <h2 style={{ margin: 0 }}>{title}</h2>
      </div>
      {children}
    </section>
  )
}

const LOOP_PARTS = {
  agente: { t: 'Agente', lunar: 'La red neuronal que decide qué motor encender.', inv: 'El gestor que decide cuántas unidades pedir cada mañana.' },
  entorno: { t: 'Entorno', lunar: 'La física de LunarLander: gravedad, terreno, motores y contacto.', inv: 'El almacén con clientes que llegan según una distribución de Poisson.' },
  estado: { t: 'Estado', lunar: '8 números: posición, velocidad, ángulo, giro y contacto de las patas.', inv: 'Inventario disponible y día de la semana.' },
  accion: { t: 'Acción', lunar: '4 opciones: nada, motor principal o uno de los dos laterales.', inv: '21 opciones: pedir 0, 5, 10, …, 100 unidades.' },
  recompensa: { t: 'Recompensa', lunar: 'Puntos por acercarse y posarse; castigo por chocar y por gastar combustible.', inv: 'Beneficio neto del día: ventas menos costos y penalizaciones.' },
} as const

function AgentLoop() {
  const [sel, setSel] = useState<keyof typeof LOOP_PARTS>('agente')
  const box = (k: keyof typeof LOOP_PARTS, x: number, y: number, w: number, label: string) => (
    <g onClick={() => setSel(k)} style={{ cursor: 'pointer' }} role="button" aria-label={label} tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && setSel(k)}>
      <rect x={x} y={y} width={w} height={64} rx={8} fill={sel === k ? '#292923' : '#fbf8f1'} stroke="#292923" strokeWidth={1.5} />
      <text x={x + w / 2} y={y + 39} textAnchor="middle" fontFamily="Fraunces" fontSize={20} fill={sel === k ? '#f5f1e8' : '#292923'}>
        {label}
      </text>
    </g>
  )
  const tag = (k: keyof typeof LOOP_PARTS, x: number, y: number, label: string) => (
    <g onClick={() => setSel(k)} style={{ cursor: 'pointer' }}>
      <rect x={x - 62} y={y - 15} width={124} height={28} rx={14} fill={sel === k ? '#c46642' : '#f1dcd1'} />
      <text x={x} y={y + 4} textAnchor="middle" fontFamily="IBM Plex Mono" fontSize={13} fill={sel === k ? '#f5f1e8' : '#9e4a2b'}>
        {label}
      </text>
    </g>
  )
  const p = LOOP_PARTS[sel]
  return (
    <div className="grid-2" style={{ alignItems: 'center' }}>
      <svg viewBox="0 0 520 300" width="100%" role="img" aria-label="Ciclo agente entorno">
        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0 0 10 5 0 10z" fill="#55534a" />
          </marker>
        </defs>
        <path d="M150 70 C 260 10, 300 10, 380 60" fill="none" stroke="#55534a" strokeWidth={1.6} markerEnd="url(#arr)" />
        <path d="M380 240 C 300 290, 230 290, 150 240" fill="none" stroke="#55534a" strokeWidth={1.6} markerEnd="url(#arr)" />
        <path d="M380 215 C 330 200, 230 200, 150 215" fill="none" stroke="#55534a" strokeWidth={1.6} strokeDasharray="5 4" markerEnd="url(#arr)" />
        {box('agente', 30, 120, 150, 'Agente')}
        {box('entorno', 340, 120, 160, 'Entorno')}
        {tag('accion', 265, 26, 'acción aₜ')}
        {tag('estado', 265, 280, 'estado sₜ₊₁')}
        {tag('recompensa', 265, 200, 'recompensa rₜ₊₁')}
      </svg>
      <motion.div key={sel} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="panel instrument">
        <div className="eyebrow">Concepto seleccionado</div>
        <h3>{p.t}</h3>
        <p style={{ margin: '0 0 8px' }}>
          <strong>En LunarLander:</strong> {p.lunar}
        </p>
        <p style={{ margin: 0 }}>
          <strong>En el almacén:</strong> {p.inv}
        </p>
        <p className="muted" style={{ fontSize: '0.82rem', margin: '10px 0 0' }}>Haga clic en las partes del diagrama.</p>
      </motion.div>
    </div>
  )
}

function ExplorationDemo() {
  const [ep, setEp] = useState(100)
  const eps = Math.max(0.01, 0.99 ** ep)
  const xs = Array.from({ length: 601 }, (_, i) => i)
  return (
    <div className="grid-2">
      <div className="prose">
        <p>
          Un agente que siempre elige lo que hoy le parece mejor puede quedarse con una estrategia mediocre sin descubrir otra mejor. Por eso, con probabilidad <Tex>{'\\varepsilon'}</Tex> elige una acción al azar, explorar, y en el resto de casos usa su mejor estimación, explotar.
        </p>
        <p>
          En este proyecto <Tex>{'\\varepsilon'}</Tex> comienza en 1, todo es exploración, y se multiplica por 0.99 al terminar cada episodio hasta un mínimo de 0.01.
        </p>
        <label className="field stack" style={{ maxWidth: 360 }}>
          Episodio de entrenamiento: <strong className="mono">{ep}</strong>
          <input type="range" min={0} max={600} value={ep} onChange={(e) => setEp(Number(e.target.value))} />
        </label>
        <div className="readout" style={{ maxWidth: 360, marginTop: 10 }}>
          <div>
            <div className="k">ε</div>
            <div className="v">{fmt(eps, 3)}</div>
          </div>
          <div>
            <div className="k">acciones al azar</div>
            <div className="v">{fmt(eps * 100, 1)} %</div>
          </div>
          <div>
            <div className="k">acciones aprendidas</div>
            <div className="v">{fmt((1 - eps) * 100, 1)} %</div>
          </div>
        </div>
      </div>
      <Plot
        ariaLabel="Decaimiento de epsilon"
        height={280}
        data={[
          { x: xs, y: xs.map((i) => Math.max(0.01, 0.99 ** i)), line: { color: COLORS.ink, width: 2 }, type: 'scatter', name: 'ε', hovertemplate: 'ε = %{y:.3f}<extra></extra>' },
          { x: [ep], y: [eps], mode: 'markers', marker: { size: 12, color: COLORS.dqn, line: { color: COLORS.paper, width: 2 } }, type: 'scatter', name: 'actual', hoverinfo: 'skip' },
        ]}
        layout={{ showlegend: false, xaxis: { title: { text: 'Episodio' } }, yaxis: { title: { text: 'ε' } } }}
      />
    </div>
  )
}

function BellmanDemo() {
  const [r, setR] = useState(-0.3)
  const [g, setG] = useState(0.99)
  const [v, setV] = useState(120)
  const target = r + g * v
  return (
    <div className="grid-2">
      <div className="prose">
        <p>
          La función de valor <Tex>{'V^\\pi(s)'}</Tex> responde a la pregunta de cuánta recompensa futura espera obtener el agente desde un estado. La función <Tex>{'Q^\\pi(s,a)'}</Tex> hace lo mismo pero fijando la primera acción. El factor <Tex>{'\\gamma'}</Tex> hace que las recompensas lejanas pesen menos.
        </p>
        <Tex block>{'G_t = r_{t+1} + \\gamma\\, r_{t+2} + \\gamma^2 r_{t+3} + \\dots'}</Tex>
        <p>La ecuación de Bellman expresa ese valor de forma recursiva: lo que recibo ahora más el valor descontado de donde llego.</p>
        <Tex block>{"Q^*(s,a) = \\mathbb{E}\\left[r + \\gamma \\max_{a'} Q^*(s',a')\\right]"}</Tex>
      </div>
      <div className="panel instrument">
        <div className="eyebrow">Ejemplo con un paso de la nave</div>
        <div style={{ display: 'grid', gap: 10, marginTop: 10 }}>
          <label className="field stack">
            Recompensa inmediata r = <span className="mono">{fmt(r, 2)}</span>, por ejemplo el gasto del motor principal
            <input type="range" min={-3} max={3} step={0.1} value={r} onChange={(e) => setR(Number(e.target.value))} />
          </label>
          <label className="field stack">
            Factor de descuento γ = <span className="mono">{fmt(g, 2)}</span>
            <input type="range" min={0} max={0.999} step={0.01} value={g} onChange={(e) => setG(Number(e.target.value))} />
          </label>
          <label className="field stack">
            Mejor valor estimado del estado siguiente = <span className="mono">{fmt(v, 0)}</span>
            <input type="range" min={-100} max={250} step={1} value={v} onChange={(e) => setV(Number(e.target.value))} />
          </label>
          <Tex block>{`y = ${fmt(r, 2)} + ${fmt(g, 2)} \\times ${fmt(v, 0)} = ${fmt(target, 2)}`}</Tex>
          <p className="muted" style={{ fontSize: '0.85rem', margin: 0 }}>
            Con γ cercano a 1 el agente es paciente y planifica a largo plazo; con γ = 0 solo le importa la recompensa inmediata.
          </p>
        </div>
      </div>
    </div>
  )
}

function ReplayDemo() {
  const [n, setN] = useState(6)
  const [batch, setBatch] = useState<number[]>([])
  const cells = Array.from({ length: 24 }, (_, i) => i)
  return (
    <div className="panel">
      <div className="eyebrow">Experience Replay, memoria de transiciones</div>
      <p className="muted" style={{ fontSize: '0.9rem' }}>
        Cada paso guarda la tupla <Tex>{"(s, a, r, s', \\text{terminado})"}</Tex>. Para entrenar, la red no usa la última experiencia sino un lote elegido al azar, lo que rompe la correlación entre pasos consecutivos. En el proyecto la memoria guarda 100 000 transiciones y los lotes son de 128.
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(12, 1fr)', gap: 4, margin: '10px 0' }}>
        {cells.map((i) => (
          <motion.div
            key={i}
            animate={{ background: batch.includes(i) ? '#c46642' : i < n ? '#d6aa57' : '#ece5d6', scale: batch.includes(i) ? 1.08 : 1 }}
            style={{ height: 30, borderRadius: 4, display: 'grid', placeItems: 'center', fontSize: '0.65rem', fontFamily: 'var(--font-mono)', color: i < n ? '#292923' : '#7a776b' }}
          >
            {i < n ? `t${i}` : ''}
          </motion.div>
        ))}
      </div>
      <div className="controls">
        <button className="btn ghost" onClick={() => setN((v) => Math.min(24, v + 1))}>
          Guardar transición
        </button>
        <button
          className="btn"
          disabled={n < 4}
          onClick={() => {
            const pool = Array.from({ length: n }, (_, i) => i)
            const pick: number[] = []
            while (pick.length < 4) {
              const j = pool[Math.floor(Math.random() * pool.length)]
              if (!pick.includes(j)) pick.push(j)
            }
            setBatch(pick)
          }}
        >
          Muestrear lote de 4
        </button>
      </div>
    </div>
  )
}

function DoubleDemo() {
  const [qp, setQp] = useState([62, 75, 70, 58])
  const [qt, setQt] = useState([60, 66, 73, 55])
  const [r, setR] = useState(1.5)
  const g = 0.99
  const aMaxT = qt.indexOf(Math.max(...qt))
  const aPol = qp.indexOf(Math.max(...qp))
  const yDqn = r + g * qt[aMaxT]
  const yDdqn = r + g * qt[aPol]
  const row = (label: string, arr: number[], set: (v: number[]) => void, mark: number, color: string) => (
    <div style={{ display: 'grid', gridTemplateColumns: '150px repeat(4, 1fr)', gap: 6, alignItems: 'center' }}>
      <span style={{ fontSize: '0.85rem' }}>{label}</span>
      {arr.map((v, i) => (
        <label key={i} className="field" style={{ alignItems: 'center' }}>
          <span className="mono" style={{ fontSize: '0.7rem' }}>{ACTION_SHORT[i]}</span>
          <input
            type="number"
            value={v}
            onChange={(e) => set(arr.map((x, j) => (j === i ? Number(e.target.value) : x)))}
            style={{ width: '100%', textAlign: 'center', borderColor: i === mark ? color : undefined, borderWidth: i === mark ? 2 : 1 }}
          />
        </label>
      ))}
    </div>
  )
  return (
    <div style={{ display: 'grid', gap: 18 }}>
      <div className="grid-2">
        <div className="panel" style={{ borderTop: `3px solid ${COLORS.dqn}` }}>
          <h3 style={{ color: COLORS.dqn }}>DQN</h3>
          <p className="muted" style={{ fontSize: '0.9rem' }}>La red objetivo elige la acción y también la evalúa. Si alguna estimación es alta por error, el máximo la selecciona.</p>
          <Tex block>{"y = r + \\gamma\\,(1-d)\\, \\max_{a'} Q_{\\theta^-}(s', a')"}</Tex>
        </div>
        <div className="panel" style={{ borderTop: `3px solid ${COLORS.ddqn}` }}>
          <h3 style={{ color: COLORS.ddqn }}>Double DQN</h3>
          <p className="muted" style={{ fontSize: '0.9rem' }}>La red de política elige la acción y la red objetivo la evalúa. Un error debe repetirse en ambas redes para inflar el objetivo.</p>
          <Tex block>{"y = r + \\gamma\\,(1-d)\\, Q_{\\theta^-}\\!\\left(s', \\arg\\max_{a'} Q_{\\theta}(s', a')\\right)"}</Tex>
        </div>
      </div>
      <div className="panel instrument" style={{ display: 'grid', gap: 10 }}>
        <div className="eyebrow">Calculadora del objetivo temporal, edite los valores</div>
        {row('Red de política Q_θ(s′, ·)', qp, setQp, aPol, COLORS.ddqn)}
        {row('Red objetivo Q_θ⁻(s′, ·)', qt, setQt, aMaxT, COLORS.dqn)}
        <label className="field stack" style={{ maxWidth: 260 }}>
          Recompensa r = <span className="mono">{fmt(r, 1)}</span>, γ = 0.99, episodio no terminado
          <input type="range" min={-10} max={10} step={0.5} value={r} onChange={(e) => setR(Number(e.target.value))} />
        </label>
        <div className="grid-2">
          <div>
            <div className="mono" style={{ color: COLORS.dqn }}>DQN usa a′ = {ACTION_SHORT[aMaxT]}</div>
            <Tex block>{`y = ${fmt(r, 1)} + 0.99 \\times ${qt[aMaxT]} = ${fmt(yDqn, 2)}`}</Tex>
          </div>
          <div>
            <div className="mono" style={{ color: COLORS.ddqn }}>Double DQN usa a′ = {ACTION_SHORT[aPol]}</div>
            <Tex block>{`y = ${fmt(r, 1)} + 0.99 \\times ${qt[aPol]} = ${fmt(yDdqn, 2)}`}</Tex>
          </div>
        </div>
        <p className="muted" style={{ fontSize: '0.88rem', margin: 0 }}>
          Diferencia entre ambos objetivos: <strong className="mono">{fmt(yDqn - yDdqn, 2)}</strong>. El objetivo de Double DQN nunca supera al de DQN, porque el máximo de la red objetivo es siempre mayor o igual que cualquiera de sus valores.
        </p>
      </div>
      <NoiseDemo />
    </div>
  )
}

function NoiseDemo() {
  const [sigma, setSigma] = useState(10)
  const [n, setN] = useState(4)
  const sim = useMemo(() => {
    let seed = 7
    const rnd = () => {
      seed = (seed * 16807) % 2147483647
      return seed / 2147483647
    }
    const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd())
    let single = 0
    let dbl = 0
    const T = 4000
    for (let t = 0; t < T; t++) {
      const a = Array.from({ length: n }, () => sigma * gauss())
      const b = Array.from({ length: n }, () => sigma * gauss())
      single += Math.max(...b)
      dbl += b[a.indexOf(Math.max(...a))]
    }
    return { single: single / T, dbl: dbl / T }
  }, [sigma, n])
  return (
    <div className="panel">
      <div className="eyebrow">Experimento mental: ¿por qué el máximo sobreestima?</div>
      <p className="muted" style={{ fontSize: '0.9rem' }}>
        Todas las acciones valen 0 en este ejemplo y el ruido tiene media cero. Tomar el máximo de las estimaciones da un valor positivo en promedio. Elegir con una muestra y evaluar con otra independiente da media cero bajo esos supuestos. Las redes de Double DQN en el laboratorio comparten historial de entrenamiento y pueden tener errores correlacionados.
      </p>
      <div className="controls">
        <label className="field stack">
          Ruido σ = {sigma}
          <input type="range" min={0} max={30} value={sigma} onChange={(e) => setSigma(Number(e.target.value))} />
        </label>
        <label className="field stack">
          Número de acciones = {n}
          <input type="range" min={2} max={12} value={n} onChange={(e) => setN(Number(e.target.value))} />
        </label>
        <div className="readout" style={{ minWidth: 320 }}>
          <div>
            <div className="k">valor real</div>
            <div className="v">0.0</div>
          </div>
          <div>
            <div className="k">max, estilo DQN</div>
            <div className="v" style={{ color: COLORS.dqn }}>{fmt(sim.single, 1)}</div>
          </div>
          <div>
            <div className="k">estilo Double</div>
            <div className="v" style={{ color: COLORS.ddqn }}>{fmt(sim.dbl, 1)}</div>
          </div>
        </div>
      </div>
    </div>
  )
}

function PPODemo() {
  const [clip, setClip] = useState(0.2)
  const rs = Array.from({ length: 121 }, (_, i) => i / 60)
  const f = (r: number, A: number) => Math.min(r * A, Math.max(1 - clip, Math.min(1 + clip, r)) * A)
  return (
    <div className="grid-2">
      <div className="prose">
        <p>
          En los métodos <strong>Actor-Critic</strong> conviven dos redes. El actor propone la política, es decir, la probabilidad de cada pedido. El crítico estima cuánto vale cada estado y sirve para juzgar si una acción fue mejor o peor de lo esperado; esa diferencia se llama ventaja <Tex>{'\\hat A_t'}</Tex>.
        </p>
        <p>
          <strong>PPO</strong> mejora la política poco a poco. Compara la probabilidad nueva de una acción con la anterior mediante la razón <Tex>{'r_t(\\theta)'}</Tex> y recorta el cambio para que no se aleje demasiado de lo que ya funcionaba.
        </p>
        <Tex block>{'L^{CLIP}(\\theta) = \\mathbb{E}_t\\left[\\min\\left(r_t(\\theta)\\hat A_t,\\; \\text{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon)\\hat A_t\\right)\\right]'}</Tex>
        <label className="field stack" style={{ maxWidth: 320 }}>
          Rango de recorte ε = <span className="mono">{fmt(clip, 2)}</span>, en el proyecto 0.2
          <input type="range" min={0.05} max={0.5} step={0.01} value={clip} onChange={(e) => setClip(Number(e.target.value))} />
        </label>
      </div>
      <Plot
        ariaLabel="Objetivo recortado de PPO en función de la razón de probabilidades"
        height={300}
        data={[
          { x: rs, y: rs.map((r) => f(r, 1)), name: 'ventaja positiva', line: { color: COLORS.ddqn, width: 2 }, type: 'scatter' },
          { x: rs, y: rs.map((r) => f(r, -1)), name: 'ventaja negativa', line: { color: COLORS.dqn, width: 2 }, type: 'scatter' },
        ]}
        layout={{
          xaxis: { title: { text: 'razón r = π_nueva / π_anterior' } },
          yaxis: { title: { text: 'contribución al objetivo' } },
          shapes: [1 - clip, 1 + clip].map((x) => ({ type: 'line', x0: x, x1: x, y0: -2, y1: 2, line: { color: COLORS.ink2, width: 1, dash: 'dot' } })),
        }}
      />
    </div>
  )
}

function PoissonDemo() {
  const [lam, setLam] = useState(20)
  const ks = Array.from({ length: 61 }, (_, i) => i)
  const pmf = ks.map((k) => {
    let lp = -lam + k * Math.log(lam || 1e-9)
    for (let i = 2; i <= k; i++) lp -= Math.log(i)
    return lam === 0 ? (k === 0 ? 1 : 0) : Math.exp(lp)
  })
  return (
    <div className="grid-2">
      <div className="prose">
        <p>
          La cantidad de clientes que llega en un día es incierta. La distribución de Poisson describe cuántos eventos ocurren en un intervalo cuando suceden de forma independiente a una tasa media <Tex>{'\\lambda'}</Tex>. Su media y su varianza son iguales a <Tex>{'\\lambda'}</Tex>.
        </p>
        <Tex block>{'P(D = k) = \\frac{\\lambda^k e^{-\\lambda}}{k!}'}</Tex>
        <p>En el escenario estable λ = 20; en el estacional cambia según el día y llega a 30 el sábado; en el de demanda alta λ = 32.</p>
        <label className="field stack" style={{ maxWidth: 320 }}>
          Tasa media λ = <span className="mono">{lam}</span>
          <input type="range" min={1} max={40} value={lam} onChange={(e) => setLam(Number(e.target.value))} />
        </label>
      </div>
      <Plot
        ariaLabel="Distribución de Poisson"
        height={300}
        data={[{ x: ks, y: pmf, type: 'bar', marker: { color: COLORS.ss, line: { color: COLORS.paper, width: 1 } }, hovertemplate: 'P(D=%{x}) = %{y:.3f}<extra></extra>' }]}
        layout={{ bargap: 0.1, hovermode: 'closest', xaxis: { title: { text: 'Demanda diaria k' } }, yaxis: { title: { text: 'Probabilidad' } } }}
      />
    </div>
  )
}

function SSDemo() {
  const [s, setS] = useState(20)
  const [S, setSS] = useState(95)
  const days = Array.from({ length: 30 }, (_, i) => i + 1)
  const series = useMemo(() => {
    let inv = 40
    const out: { start: number; end: number; order: number }[] = []
    const dem = [18, 22, 19, 25, 17, 21, 20, 23, 16, 20, 24, 19, 18, 21, 22, 20, 17, 25, 19, 21, 18, 20, 23, 22, 16, 19, 21, 20, 24, 18]
    for (const d of dem) {
      const order = inv <= s ? Math.max(0, S - inv) : 0
      const start = inv + order
      inv = Math.max(0, start - d)
      out.push({ start, end: inv, order })
    }
    return out
  }, [s, S])
  return (
    <div className="grid-2">
      <div className="prose">
        <p>
          La política <strong>(s, S)</strong> es una regla clásica de la investigación de operaciones: cuando el inventario cae a <Tex>{'s'}</Tex> o menos, se pide lo necesario para subir hasta <Tex>{'S'}</Tex>; en otro caso no se pide nada. Con costo fijo por pedido y demanda independiente entre días, esta familia de reglas es óptima en el modelo clásico de Scarf.
        </p>
        <Tex block>{'q_t = \\begin{cases} S - I_t & \\text{si } I_t \\le s \\\\ 0 & \\text{si } I_t > s \\end{cases}'}</Tex>
        <div className="controls">
          <label className="field stack">
            s = {s}
            <input type="range" min={0} max={80} step={5} value={s} onChange={(e) => setS(Number(e.target.value))} />
          </label>
          <label className="field stack">
            S = {S}
            <input type="range" min={s + 5} max={150} step={5} value={Math.max(S, s + 5)} onChange={(e) => setSS(Number(e.target.value))} />
          </label>
        </div>
        <p className="muted" style={{ fontSize: '0.85rem' }}>Ilustración con una demanda fija de ejemplo; los resultados del laboratorio usan el entorno real.</p>
      </div>
      <Plot
        ariaLabel="Diente de sierra del inventario bajo una política s S"
        height={300}
        data={[
          { x: days.flatMap((d) => [d - 0.5, d + 0.5]), y: series.flatMap((v) => [v.start, v.end]), line: { color: COLORS.ss, width: 2 }, type: 'scatter', name: 'inventario', hoverinfo: 'skip' },
          { x: days.filter((_, i) => series[i].order > 0).map((d) => d - 0.5), y: series.filter((v) => v.order > 0).map((v) => v.start), mode: 'markers', marker: { size: 9, color: COLORS.dqn, symbol: 'triangle-up' }, name: 'pedido', type: 'scatter', hovertemplate: 'pedido hasta %{y}<extra></extra>' },
        ]}
        layout={{
          hovermode: 'closest',
          xaxis: { title: { text: 'Día' } },
          yaxis: { title: { text: 'Unidades' } },
          shapes: [
            { type: 'line', x0: 0, x1: 31, y0: s, y1: s, line: { color: COLORS.ink2, width: 1, dash: 'dot' } },
            { type: 'line', x0: 0, x1: 31, y0: S, y1: S, line: { color: COLORS.ink2, width: 1, dash: 'dash' } },
          ],
          annotations: [
            { x: 30.5, y: s, text: 's', showarrow: false, xanchor: 'left' },
            { x: 30.5, y: S, text: 'S', showarrow: false, xanchor: 'left' },
          ],
        }}
      />
    </div>
  )
}

export default function Fundamentos() {
  return (
    <div className="page" style={{ display: 'grid', gridTemplateColumns: '220px minmax(0, 1fr)', gap: 40 }}>
      <aside style={{ position: 'sticky', top: 90, alignSelf: 'start' }} className="toc">
        <div className="eyebrow" style={{ marginBottom: 8 }}>Contenido</div>
        <ol style={{ listStyle: 'none', padding: 0, margin: 0, display: 'grid', gap: 2 }}>
          {TOPICS.map(([id, t], i) => (
            <li key={id}>
              <a href={`#/fundamentos`} onClick={(e) => { e.preventDefault(); document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' }) }} style={{ textDecoration: 'none', color: 'var(--ink-2)', fontSize: '0.88rem', display: 'block', padding: '4px 0' }}>
                <span className="mono" style={{ color: 'var(--terracota-ink)', marginRight: 8 }}>{String(i + 1).padStart(2, '0')}</span>
                {t}
              </a>
            </li>
          ))}
        </ol>
      </aside>
      <div>
        <div className="eyebrow">Modo educativo</div>
        <h1>Fundamentos del aprendizaje por refuerzo</h1>
        <p className="muted prose">
          Aprender por refuerzo es aprender por ensayo y error: un agente actúa, observa las consecuencias y ajusta su conducta para obtener más recompensa a largo plazo. Cada idea se ilustra con las dos simulaciones del laboratorio.
        </p>
        <Topic id="ciclo" num={1} title="Agente, entorno, estado, acción y recompensa">
          <AgentLoop />
        </Topic>
        <Topic id="mdp" num={2} title="Procesos de decisión de Markov">
          <div className="grid-2">
            <div className="prose">
              <p>
                Un proceso de decisión de Markov, MDP, formaliza el problema con cinco elementos. La propiedad de Markov dice que el estado actual resume todo lo necesario para decidir: el pasado no aporta información adicional.
              </p>
              <Tex block>{'\\mathcal{M} = (\\mathcal{S}, \\mathcal{A}, P, R, \\gamma)'}</Tex>
              <Tex block>{'P(s_{t+1} \\mid s_t, a_t, s_{t-1}, \\dots) = P(s_{t+1} \\mid s_t, a_t)'}</Tex>
            </div>
            <div className="table-wrap panel">
              <table className="data">
                <thead>
                  <tr>
                    <th>Elemento</th>
                    <th style={{ textAlign: 'left' }}>LunarLander</th>
                    <th style={{ textAlign: 'left' }}>Almacén</th>
                  </tr>
                </thead>
                <tbody style={{ whiteSpace: 'normal' }}>
                  {[
                    ['Estados S', '8 variables continuas', 'inventario y día de la semana'],
                    ['Acciones A', '4 acciones discretas', '21 cantidades de pedido'],
                    ['Transición P', 'física Box2D', 'demanda Poisson'],
                    ['Recompensa R', 'puntos de aterrizaje', 'beneficio neto diario'],
                    ['Descuento γ', '0.99', '0.99'],
                  ].map((r) => (
                    <tr key={r[0]}>
                      {r.map((c, i) => (
                        <td key={i} style={{ textAlign: 'left', whiteSpace: 'normal' }}>{c}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </Topic>
        <Topic id="exploracion" num={3} title="Exploración y explotación">
          <ExplorationDemo />
        </Topic>
        <Topic id="valor" num={4} title="Funciones de valor y ecuaciones de Bellman">
          <BellmanDemo />
        </Topic>
        <Topic id="qlearning" num={5} title="Q-Learning">
          <div className="prose">
            <p>
              Q-Learning aprende <Tex>{'Q(s,a)'}</Tex> corrigiendo su estimación en la dirección del objetivo de Bellman. La tasa de aprendizaje <Tex>{'\\alpha'}</Tex> controla cuánto se corrige cada vez. Cuando hay pocos estados se guarda una tabla; en LunarLander los estados son continuos e infinitos, por eso se reemplaza la tabla por una red neuronal.
            </p>
            <Tex block>{"Q(s,a) \\leftarrow Q(s,a) + \\alpha\\left[r + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\right]"}</Tex>
          </div>
        </Topic>
        <Topic id="dqn" num={6} title="DQN, Experience Replay y Target Network">
          <div className="grid-2" style={{ alignItems: 'start' }}>
            <div className="prose">
              <p>
                <strong>Deep Q-Network</strong> usa una red neuronal que recibe los 8 números del estado y devuelve un valor Q por cada acción. Se entrena minimizando la diferencia entre su predicción y el objetivo de Bellman.
              </p>
              <Tex block>{'\\mathcal{L}(\\theta) = \\mathbb{E}\\left[\\ell_{\\text{Huber}}\\big(y - Q_\\theta(s,a)\\big)\\right]'}</Tex>
              <p>
                Para que el entrenamiento sea estable se usan dos ideas. La <strong>Experience Replay</strong> reutiliza experiencias pasadas al azar. La <strong>Target Network</strong> es una copia congelada de la red, <Tex>{'\\theta^-'}</Tex>, que calcula el objetivo y se actualiza cada 1 000 pasos, para que el blanco no se mueva en cada actualización.
              </p>
              <p>
                Si el episodio terminó, <Tex>{'d = 1'}</Tex>, no hay futuro que sumar. Si solo se cortó por límite de tiempo, el estado siguiente sí tiene futuro y se conserva el término descontado.
              </p>
            </div>
            <ReplayDemo />
          </div>
        </Topic>
        <Topic id="ddqn" num={7} title="Double DQN: cómo cambia el objetivo">
          <DoubleDemo />
        </Topic>
        <Topic id="ppo" num={8} title="Actor-Critic y PPO">
          <PPODemo />
        </Topic>
        <Topic id="poisson" num={9} title="Distribución de Poisson">
          <PoissonDemo />
        </Topic>
        <Topic id="ss" num={10} title="Política tradicional de reorden (s, S)">
          <SSDemo />
        </Topic>
      </div>
    </div>
  )
}
