import { NavLink, Route, Routes, Link } from 'react-router-dom'
import { Icon, type IconName } from './components/Icon'
import Home from './pages/Home'
import Fundamentos from './pages/Fundamentos'
import LunarLab from './pages/LunarLab'
import InventoryLab from './pages/InventoryLab'
import Results from './pages/Results'
import Methodology from './pages/Methodology'
import About from './pages/About'

const LINKS: { to: string; label: string; icon: IconName }[] = [
  { to: '/', label: 'Inicio', icon: 'home' },
  { to: '/fundamentos', label: 'Fundamentos', icon: 'book' },
  { to: '/lunar', label: 'LunarLander', icon: 'rocket' },
  { to: '/inventario', label: 'Inventarios', icon: 'box' },
  { to: '/resultados', label: 'Resultados', icon: 'chart' },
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
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/fundamentos" element={<Fundamentos />} />
          <Route path="/lunar" element={<LunarLab />} />
          <Route path="/inventario" element={<InventoryLab />} />
          <Route path="/resultados" element={<Results />} />
          <Route path="/metodologia" element={<Methodology />} />
          <Route path="/acerca" element={<About />} />
        </Routes>
      </main>
      <footer className="footer">
        <span>Universidad Nacional del Altiplano · Escuela Profesional de Ingeniería de Sistemas · Inteligencia Artificial 2026-II</span>
        <span className="mono">Todos los resultados proceden de entrenamientos y simulaciones reales</span>
      </footer>
    </div>
  )
}
