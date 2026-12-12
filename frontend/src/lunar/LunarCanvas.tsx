import { useEffect, useRef } from 'react'
import type { LunarEpisode, LunarFrame } from '../api'

const SCALE = 30
const LANDER_POLY: [number, number][] = [[-14, 17], [-17, 0], [-17, -10], [17, -10], [17, 0], [14, 17]]

interface Particle {
  x: number
  y: number
  vx: number
  vy: number
  life: number
  max: number
  size: number
  hot: boolean
}

interface Props {
  episode: LunarEpisode | null
  index: number
  showTrail?: boolean
  height?: number
  accent?: string
}

function mulberry(seed: number) {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function rot(x: number, y: number, a: number): [number, number] {
  const c = Math.cos(a)
  const s = Math.sin(a)
  return [x * c - y * s, x * s + y * c]
}

export function LunarCanvas({ episode, index, showTrail = true, height, accent = '#c46642' }: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const particles = useRef<Particle[]>([])
  const state = useRef({ index, episode, showTrail, accent })
  const endTime = useRef<number | null>(null)
  const lastEmission = useRef(-1)
  const sizeRef = useRef({ w: 800, h: 533, dpr: 1 })
  const bg = useRef<HTMLCanvasElement | null>(null)

  state.current = { index, episode, showTrail, accent }

  useEffect(() => {
    particles.current = []
    endTime.current = null
    lastEmission.current = -1
    bg.current = null
  }, [episode])

  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      const w = el.clientWidth
      const h = height ?? Math.round((w * 400) / 600)
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      sizeRef.current = { w, h, dpr }
      const c = canvas.current!
      c.width = Math.round(w * dpr)
      c.height = Math.round(h * dpr)
      c.style.width = `${w}px`
      c.style.height = `${h}px`
      bg.current = null
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [height])

  useEffect(() => {
    let raf = 0
    let lastT = performance.now()
    const draw = (t: number) => {
      const dt = Math.min(0.05, (t - lastT) / 1000)
      lastT = t
      render(t, dt)
      raf = requestAnimationFrame(draw)
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [])

  function buildBackground(ep: LunarEpisode, w: number, h: number, dpr: number) {
    const off = document.createElement('canvas')
    off.width = Math.round(w * dpr)
    off.height = Math.round(h * dpr)
    const g = off.getContext('2d')!
    g.scale(dpr, dpr)
    const T = ep.terrain
    const k = w / T.width
    const Y = (y: number) => h - y * k
    const sky = g.createLinearGradient(0, 0, 0, h)
    sky.addColorStop(0, '#15130f')
    sky.addColorStop(1, '#2b2720')
    g.fillStyle = sky
    g.fillRect(0, 0, w, h)
    const rnd = mulberry(1234)
    for (let i = 0; i < 170; i++) {
      const x = rnd() * w
      const y = rnd() * h * 0.82
      const r = rnd() < 0.08 ? 1.5 : rnd() * 0.9 + 0.3
      g.fillStyle = `rgba(245,241,232,${0.25 + rnd() * 0.6})`
      g.beginPath()
      g.arc(x, y, r, 0, Math.PI * 2)
      g.fill()
    }
    const px = w * 0.84
    const py = h * 0.18
    const pr = w * 0.032
    const planet = g.createRadialGradient(px - pr * 0.4, py - pr * 0.4, pr * 0.1, px, py, pr)
    planet.addColorStop(0, '#d6aa57')
    planet.addColorStop(1, '#8a5a2c')
    g.fillStyle = planet
    g.beginPath()
    g.arc(px, py, pr, 0, Math.PI * 2)
    g.fill()
    g.strokeStyle = 'rgba(214,170,87,0.45)'
    g.lineWidth = 1.2
    g.beginPath()
    g.ellipse(px, py, pr * 1.7, pr * 0.38, -0.3, 0, Math.PI * 2)
    g.stroke()
    g.strokeStyle = 'rgba(245,241,232,0.18)'
    g.fillStyle = 'rgba(245,241,232,0.45)'
    g.font = '10px "IBM Plex Mono", monospace'
    g.lineWidth = 1
    for (let m = 0; m <= Math.floor(T.height); m++) {
      const yy = Y(m)
      g.beginPath()
      g.moveTo(0, yy)
      g.lineTo(m % 5 === 0 ? 14 : 7, yy)
      g.stroke()
      if (m % 5 === 0 && m > 0) g.fillText(`${m}`, 17, yy + 3)
    }
    const pts = T.surface
    const ground = g.createLinearGradient(0, Y(T.helipad_y + 1.5), 0, h)
    ground.addColorStop(0, '#8b8476')
    ground.addColorStop(1, '#4a463e')
    g.fillStyle = ground
    g.beginPath()
    g.moveTo(0, h)
    pts.forEach(([x, y]) => g.lineTo(x * k, Y(y)))
    g.lineTo(w, h)
    g.closePath()
    g.fill()
    const r2 = mulberry(99)
    for (let i = 0; i < 22; i++) {
      const cx = r2() * w
      const cy = Y(T.helipad_y) + 14 + r2() * (h - Y(T.helipad_y) - 18)
      const cr = 4 + r2() * 16
      g.fillStyle = 'rgba(41,41,35,0.22)'
      g.beginPath()
      g.ellipse(cx, cy, cr, cr * 0.32, 0, 0, Math.PI * 2)
      g.fill()
      g.strokeStyle = 'rgba(245,241,232,0.12)'
      g.beginPath()
      g.ellipse(cx, cy - 1, cr, cr * 0.32, 0, Math.PI, Math.PI * 2)
      g.stroke()
    }
    g.strokeStyle = '#b7ae9b'
    g.lineWidth = 1.5
    g.beginPath()
    pts.forEach(([x, y], i) => (i ? g.lineTo(x * k, Y(y)) : g.moveTo(x * k, Y(y))))
    g.stroke()
    const x1 = T.helipad_x1 * k
    const x2 = T.helipad_x2 * k
    const hy = Y(T.helipad_y)
    g.fillStyle = '#3b382f'
    g.fillRect(x1, hy, x2 - x1, 5)
    for (let x = x1; x < x2; x += 12) {
      g.fillStyle = '#d6aa57'
      g.fillRect(x, hy, 6, 3)
    }
    ;[x1, x2].forEach((fx) => {
      g.strokeStyle = '#f5f1e8'
      g.lineWidth = 1.5
      g.beginPath()
      g.moveTo(fx, hy)
      g.lineTo(fx, hy - (50 / SCALE) * k)
      g.stroke()
      g.fillStyle = '#c46642'
      g.beginPath()
      g.moveTo(fx, hy - (50 / SCALE) * k)
      g.lineTo(fx + 14, hy - (45 / SCALE) * k)
      g.lineTo(fx, hy - (40 / SCALE) * k)
      g.fill()
    })
    g.fillStyle = 'rgba(245,241,232,0.55)'
    g.font = '10px "IBM Plex Mono", monospace'
    g.fillText('PLATAFORMA', (x1 + x2) / 2 - 30, hy + 18)
    const ax = w - 60
    const ay = h - 20
    g.strokeStyle = 'rgba(245,241,232,0.4)'
    g.beginPath()
    g.moveTo(ax, ay)
    g.lineTo(ax + k, ay)
    g.moveTo(ax, ay - 3)
    g.lineTo(ax, ay + 3)
    g.moveTo(ax + k, ay - 3)
    g.lineTo(ax + k, ay + 3)
    g.stroke()
    g.fillText('1 u', ax + k / 2 - 8, ay - 6)
    return off
  }

  function spawn(f: LunarFrame, n: number) {
    const tip = [Math.sin(f.angle), Math.cos(f.angle)]
    const side = [-tip[1], tip[0]]
    if (f.action === 2) {
      for (let i = 0; i < n * 3; i++) {
        const spread = (Math.random() - 0.5) * 0.7
        const [ox, oy] = rot(spread * 0.15, -12 / SCALE, f.angle)
        const speed = 3 + Math.random() * 3
        const [dx, dy] = rot(spread, -1, f.angle)
        particles.current.push({ x: f.x + ox, y: f.y + oy, vx: dx * speed + f.vx, vy: dy * speed + f.vy, life: 0, max: 0.35 + Math.random() * 0.35, size: 2 + Math.random() * 2.5, hot: true })
      }
    }
    if (f.action === 1 || f.action === 3) {
      const dir = f.action === 1 ? 1 : -1
      for (let i = 0; i < n * 2; i++) {
        const lx = dir * (17 / SCALE)
        const ly = 10 / SCALE
        const [ox, oy] = rot(lx, ly, f.angle)
        const speed = 2 + Math.random() * 2
        const sx = side[0] * -dir + (Math.random() - 0.5) * 0.3
        const sy = side[1] * -dir + (Math.random() - 0.5) * 0.3
        particles.current.push({ x: f.x + ox, y: f.y + oy, vx: sx * speed + f.vx, vy: sy * speed + f.vy, life: 0, max: 0.25 + Math.random() * 0.2, size: 1.5 + Math.random() * 1.5, hot: true })
      }
    }
  }

  function drawLander(g: CanvasRenderingContext2D, f: LunarFrame, k: number, h: number, t: number, crashed: boolean, landed: boolean) {
    const X = (x: number) => x * k
    const Y = (y: number) => h - y * k
    const u = k / SCALE
    f.legs.forEach(([lx, ly, la], i) => {
      // Box2D records the right leg before the left leg.
      const sideSign = i === 0 ? 1 : -1
      const [tx, ty] = rot(0, 8 / SCALE, la)
      const [bx, by] = rot(sideSign * 12 / SCALE, -6 / SCALE, f.angle)
      g.strokeStyle = '#a59d8c'
      g.lineWidth = 2
      g.beginPath()
      g.moveTo(X(f.x + bx), Y(f.y + by))
      g.lineTo(X(lx + tx), Y(ly + ty))
      g.stroke()
      g.save()
      g.translate(X(lx), Y(ly))
      g.rotate(-la)
      g.fillStyle = '#cfc6b3'
      g.fillRect(-2 * u, -8 * u, 4 * u, 16 * u)
      g.fillStyle = f.contact[i] ? '#9cc28a' : '#6b675d'
      g.fillRect(-5 * u, 7 * u, 10 * u, 2.5 * u)
      g.restore()
    })
    g.save()
    g.translate(X(f.x), Y(f.y))
    g.rotate(-f.angle)
    g.scale(u, -u)
    if (f.action === 2) {
      const fl = 14 + Math.sin(t * 60) * 3 + Math.random() * 4
      const grad = g.createLinearGradient(0, -12, 0, -12 - fl)
      grad.addColorStop(0, 'rgba(255,236,190,0.95)')
      grad.addColorStop(0.4, 'rgba(214,170,87,0.85)')
      grad.addColorStop(1, 'rgba(196,102,66,0)')
      g.fillStyle = grad
      g.beginPath()
      g.moveTo(-5, -12)
      g.quadraticCurveTo(0, -12 - fl * 1.2, 5, -12)
      g.fill()
    }
    if (f.action === 1 || f.action === 3) {
      const dir = f.action === 1 ? 1 : -1
      const fl = 8 + Math.random() * 3
      g.fillStyle = 'rgba(214,170,87,0.9)'
      g.beginPath()
      g.moveTo(dir * 17, 13)
      g.lineTo(dir * (17 + fl), 10)
      g.lineTo(dir * 17, 7)
      g.fill()
    }
    g.fillStyle = '#6b675d'
    g.beginPath()
    g.moveTo(-5, -10)
    g.lineTo(-6.5, -14)
    g.lineTo(6.5, -14)
    g.lineTo(5, -10)
    g.fill()
    g.fillStyle = '#4a463e'
    g.fillRect(-19, 6, 3, 8)
    g.fillRect(16, 6, 3, 8)
    g.fillStyle = crashed ? '#7a5144' : '#ece5d6'
    g.strokeStyle = '#292923'
    g.lineWidth = 1.2
    g.beginPath()
    LANDER_POLY.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)))
    g.closePath()
    g.fill()
    g.stroke()
    g.fillStyle = state.current.accent
    g.fillRect(-17, -4, 34, 4)
    g.fillStyle = '#292923'
    g.fillRect(-10, -9, 4, 2)
    g.fillRect(6, -9, 4, 2)
    g.fillStyle = '#d6aa57'
    g.beginPath()
    g.arc(0, 8, 5.5, 0, Math.PI * 2)
    g.fill()
    g.fillStyle = '#292923'
    g.beginPath()
    g.arc(0, 8, 3.8, 0, Math.PI * 2)
    g.fill()
    g.fillStyle = 'rgba(245,241,232,0.7)'
    g.beginPath()
    g.arc(-1.2, 9.4, 1.3, 0, Math.PI * 2)
    g.fill()
    g.strokeStyle = '#292923'
    g.beginPath()
    g.moveTo(0, 17)
    g.lineTo(0, 22)
    g.stroke()
    g.fillStyle = landed && Math.sin(t * 8) > 0 ? '#9cc28a' : '#c46642'
    g.beginPath()
    g.arc(0, 23, 1.6, 0, Math.PI * 2)
    g.fill()
    g.restore()
  }

  function render(t: number, dt: number) {
    const c = canvas.current
    if (!c) return
    const g = c.getContext('2d')!
    const { w, h, dpr } = sizeRef.current
    const { index: i, episode: ep, showTrail: trail } = state.current
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    if (!ep || !ep.frames.length) {
      g.fillStyle = '#1d1b17'
      g.fillRect(0, 0, w, h)
      g.fillStyle = 'rgba(245,241,232,0.6)'
      g.font = '14px "IBM Plex Sans", sans-serif'
      g.textAlign = 'center'
      g.fillText('Seleccione un modelo y ejecute un episodio', w / 2, h / 2)
      g.textAlign = 'left'
      return
    }
    if (!bg.current) bg.current = buildBackground(ep, w, h, dpr)
    g.setTransform(1, 0, 0, 1, 0, 0)
    g.drawImage(bg.current, 0, 0)
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    const k = w / ep.terrain.width
    const done = i >= ep.frames.length
    const f = done ? ep.final : ep.frames[i]
    const crashed = done && (ep.outcome === 'choque' || ep.outcome === 'fuera_de_limites')
    const landed = done && ep.outcome === 'aterrizaje'
    if (trail && i > 1) {
      g.strokeStyle = 'rgba(214,170,87,0.55)'
      g.lineWidth = 1.4
      g.setLineDash([3, 4])
      g.beginPath()
      const end = Math.min(i, ep.frames.length)
      for (let j = 0; j < end; j += 2) {
        const p = ep.frames[j]
        if (j === 0) g.moveTo(p.x * k, h - p.y * k)
        else g.lineTo(p.x * k, h - p.y * k)
      }
      g.lineTo(f.x * k, h - f.y * k)
      g.stroke()
      g.setLineDash([])
    }
    if (i < lastEmission.current) particles.current = []
    if (!done && i !== lastEmission.current) spawn(f, 2)
    lastEmission.current = i
    particles.current = particles.current.filter((p) => p.life < p.max)
    for (const p of particles.current) {
      p.life += dt
      p.x += p.vx * dt
      p.y += p.vy * dt
      p.vy -= 2 * dt
      const a = 1 - p.life / p.max
      g.fillStyle = p.hot ? `rgba(${214 + 41 * a},${120 + 80 * a},${66 + 60 * a},${a})` : `rgba(165,157,140,${a})`
      g.beginPath()
      g.arc(p.x * k, h - p.y * k, p.size * (0.5 + a * 0.5), 0, Math.PI * 2)
      g.fill()
    }
    if (done && endTime.current === null) {
      endTime.current = t
      if (crashed) {
        for (let n = 0; n < 60; n++) {
          const ang = Math.random() * Math.PI
          const sp = 1 + Math.random() * 5
          particles.current.push({ x: f.x, y: f.y, vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp, life: 0, max: 0.8 + Math.random() * 0.9, size: 1.5 + Math.random() * 3, hot: n % 3 !== 0 })
        }
      }
    }
    if (!done) endTime.current = null
    drawLander(g, f, k, h, t / 1000, crashed, landed)
    if (done && endTime.current !== null) {
      const since = (t - endTime.current) / 1000
      const cx = f.x * k
      const cy = h - f.y * k
      if (crashed && since < 0.6) {
        g.fillStyle = `rgba(255,236,190,${0.5 * (1 - since / 0.6)})`
        g.beginPath()
        g.arc(cx, cy, 20 + since * 160, 0, Math.PI * 2)
        g.fill()
      }
      if (landed) {
        const ring = (since % 1.6) / 1.6
        g.strokeStyle = `rgba(156,194,138,${1 - ring})`
        g.lineWidth = 2
        g.beginPath()
        g.ellipse(cx, cy + 12, 20 + ring * 50, (20 + ring * 50) * 0.3, 0, 0, Math.PI * 2)
        g.stroke()
      }
    }
  }

  return (
    <div ref={wrap} style={{ width: '100%', maxWidth: height ? undefined : 'calc((100vh - 120px) * 1.5)', margin: '0 auto', position: 'relative', borderRadius: 6, overflow: 'hidden', background: '#1d1b17' }}>
      <canvas ref={canvas} role="img" aria-label="Simulación de LunarLander dibujada a partir de los estados reales del entorno" />
    </div>
  )
}
