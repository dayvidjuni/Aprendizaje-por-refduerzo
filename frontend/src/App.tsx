import { lazy, Suspense } from 'react'
import { NavLink, Route, Routes, Link } from 'react-router-dom'
import { Icon, type IconName } from './components/Icon'
import { Loading } from './components/Status'

const Home = lazy(() => import('./pages/Home'))
const Fundamentos = lazy(() => import('./pages/Fundamentos'))
const LunarLab = lazy(() => import('./pages/LunarLab'))
const InventoryLab = lazy(() => import('./pages/InventoryLab'))
const Results = lazy(() => import('./pages/Results'))
const Methodology = lazy(() => import('./pages/Methodology'))
const About = lazy(() => import('./pages/About'))
const Experimentos = lazy(() => import('./pages/Experimentos'))

const LINKS: { to: string; label: string; icon: IconName }[] = [
  { to: '/', label: 'Inicio', icon: 'home' },
  { to: '/fundamentos', label: 'Fundamentos', icon: 'book' },
  { to: '/lunar', label: 'LunarLander', icon: 'rocket' },
  { to: '/inventario', label: 'Inventarios', icon: 'box' },
  { to: '/resultados', label: 'Resultados', icon: 'chart' },
  { to: '/experimentos', label: 'Experimentos v2', icon: 'chart' },
  { to: '/metodologia', label: 'Metodología', icon: 'flask' },
  { to: '/acerca', label: 'Acerca de', icon: 'info' },
]

export default function App() {
  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-inner">
          <Link to="/" className="brand" aria-label="Reinforcement Lab, inicio">
            <img src="/logo-una.png" alt="Escudo de la Universidad Nacional del Altiplano" />
            <div>
              <div className="brand-name">Reinforcement Lab</div>
              <div className="brand-sub">UNA Puno · Ingeniería de Sistemas</div>
            </div>
          </Link>
          <nav className="nav" aria-label="Secciones">
            {LINKS.map((l) => (
              <NavLink key={l.to} to={l.to} end={l.to === '/'}>
                <Icon name={l.icon} size={16} />
                {l.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main>
        <Suspense fallback={<div className="page"><Loading label="Cargando sección" /></div>}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/fundamentos" element={<Fundamentos />} />
          <Route path="/lunar" element={<LunarLab />} />
          <Route path="/inventario" element={<InventoryLab />} />
          <Route path="/resultados" element={<Results />} />
          <Route path="/experimentos" element={<Experimentos />} />
          <Route path="/metodologia" element={<Methodology />} />
          <Route path="/acerca" element={<About />} />
        </Routes>
        </Suspense>
      </main>
      <footer className="footer">
        <span>Universidad Nacional del Altiplano · Escuela Profesional de Ingeniería de Sistemas · Inteligencia Artificial 2026-II</span>
        <span className="mono">Todos los resultados proceden de entrenamientos y simulaciones reales</span>
      </footer>
    </div>
  )
}
