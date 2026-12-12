import { AnimatePresence, motion } from 'framer-motion'
import type { InventoryDay } from '../api'

export type Phase = 0 | 1 | 2 | 3

const S = 15
const OX = 430
const OY = 120

function iso(x: number, y: number, z = 0): [number, number] {
  return [OX + (x - y) * 0.866 * S, OY + (x + y) * 0.5 * S - z * S]
}

function pts(list: [number, number][]) {
  return list.map((p) => p.join(',')).join(' ')
}

interface CubeProps {
  x: number
  y: number
  z?: number
  w: number
  d: number
  h: number
  top: string
  left: string
  right: string
  stroke?: string
}

function Cube({ x, y, z = 0, w, d, h, top, left, right, stroke = 'rgba(41,41,35,0.35)' }: CubeProps) {
  const a = iso(x, y, z + h)
  const b = iso(x + w, y, z + h)
  const c = iso(x + w, y + d, z + h)
  const e = iso(x, y + d, z + h)
  const b0 = iso(x + w, y, z)
  const c0 = iso(x + w, y + d, z)
  const e0 = iso(x, y + d, z)
  return (
    <g strokeWidth={0.8} stroke={stroke} strokeLinejoin="round">
      <polygon points={pts([e, c, c0, e0])} fill={left} />
      <polygon points={pts([b, c, c0, b0])} fill={right} />
      <polygon points={pts([a, b, c, e])} fill={top} />
    </g>
  )
}

const SLOT_UNITS = 5
const RACKS = [
  { x: 8, y: 2 },
  { x: 8, y: 6 },
  { x: 8, y: 10 },
]
const LEVELS = [0, 2]
const PER_LEVEL = 5

function slotPosition(i: number) {
  const rack = Math.floor(i / (LEVELS.length * PER_LEVEL))
  const rem = i % (LEVELS.length * PER_LEVEL)
  const level = Math.floor(rem / PER_LEVEL)
  const col = rem % PER_LEVEL
  const r = RACKS[rack]
  return { x: r.x + col * 1.6, y: r.y + 0.3, z: LEVELS[level] }
}

function Rack({ x, y }: { x: number; y: number }) {
  return (
    <g>
      <Cube x={x - 0.2} y={y} z={0} w={8.4} d={1.8} h={0.25} top="#9a907c" left="#6f6758" right="#857b69" />
      <Cube x={x - 0.2} y={y} z={2} w={8.4} d={1.8} h={0.25} top="#9a907c" left="#6f6758" right="#857b69" />
      {[x - 0.2, x + 8.0].map((px) => (
        <Cube key={px} x={px} y={y} z={0} w={0.2} d={0.2} h={4.2} top="#5c564a" left="#4a463e" right="#5c564a" />
      ))}
      {[x - 0.2, x + 8.0].map((px) => (
        <Cube key={`b${px}`} x={px} y={y + 1.6} z={0} w={0.2} d={0.2} h={4.2} top="#5c564a" left="#4a463e" right="#5c564a" />
      ))}
    </g>
  )
}

function Box({ i, units, highlight }: { i: number; units: number; highlight: boolean }) {
  const p = slotPosition(i)
  const frac = units / SLOT_UNITS
  const h = 1.5 * frac
  return (
    <motion.g initial={{ opacity: 0, y: -18 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, x: 40, y: 10 }} transition={{ duration: 0.35, delay: (i % 10) * 0.02 }}>
      <Cube
        x={p.x}
        y={p.y}
        z={p.z + 0.25}
        w={1.35}
        d={1.2}
        h={h}
        top={highlight ? '#f0d79c' : '#e1bf7a'}
        left={highlight ? '#c99a45' : '#b88c3e'}
        right={highlight ? '#d9ad58' : '#cfa04e'}
      />
    </motion.g>
  )
}

function Truck({ visible, qty }: { visible: boolean; qty: number }) {
  const [lx, ly] = iso(-1, 16)
  return (
    <AnimatePresence>
      {visible && (
        <motion.g initial={{ x: -260, y: 150, opacity: 0 }} animate={{ x: 0, y: 0, opacity: 1 }} exit={{ x: -260, y: 150, opacity: 0 }} transition={{ duration: 0.7, ease: 'easeOut' }}>
          <Cube x={-2} y={11} z={0.3} w={2.6} d={4.4} h={2.6} top="#f5f1e8" left="#d9d0bf" right="#e9e2d3" />
          <Cube x={-1.6} y={15.6} z={0.3} w={1.9} d={1.8} h={1.9} top="#c46642" left="#9e4a2b" right="#b5552f" />
          <Cube x={-1.4} y={16.6} z={1.2} w={1.5} d={0.6} h={0.8} top="#3b382f" left="#292923" right="#3b382f" />
          {[11.8, 14.2, 16.6].map((yy) => {
            const [cx, cy] = iso(0.7, yy, 0.3)
            return <ellipse key={yy} cx={cx} cy={cy} rx={7} ry={5} fill="#292923" />
          })}
          <g transform={`translate(${lx - 64}, ${ly - 86})`}>
            <rect width={74} height={24} rx={4} fill="#292923" />
            <text x={37} y={16} textAnchor="middle" fill="#f5f1e8" fontFamily="IBM Plex Mono" fontSize={12}>
              +{qty} u
            </text>
          </g>
        </motion.g>
      )}
    </AnimatePresence>
  )
}

function Parcels({ sold, active }: { sold: number; active: boolean }) {
  const groups = Math.min(8, Math.ceil(sold / SLOT_UNITS))
  return (
    <AnimatePresence>
      {active &&
        Array.from({ length: groups }).map((_, k) => {
          const [sx, sy] = iso(15, 6 + (k % 4) * 1.2, 0.4)
          const [ex, ey] = iso(22, 13 + (k % 4) * 0.8, 0.4)
          return (
            <motion.rect
              key={k}
              width={14}
              height={10}
              rx={2}
              fill="#cfa04e"
              stroke="#8a6410"
              initial={{ x: sx, y: sy, opacity: 0 }}
              animate={{ x: ex, y: ey, opacity: [0, 1, 1, 0.9] }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.8, delay: k * 0.07 }}
            />
          )
        })}
    </AnimatePresence>
  )
}

export function Warehouse({ day, phase, capacity, title, accent = '#b5552f' }: { day: InventoryDay | null; phase: Phase; capacity: number; title?: string; accent?: string }) {
  const level = !day ? 0 : phase === 0 ? day.inventory_start : phase === 1 ? day.available : day.inventory_end
  const nSlots = Math.ceil(capacity / SLOT_UNITS)
  const full = Math.floor(level / SLOT_UNITS)
  const rest = level % SLOT_UNITS
  const boxes = Array.from({ length: Math.min(nSlots, full + (rest > 0 ? 1 : 0)) }).map((_, i) => (i < full ? SLOT_UNITS : rest))
  const newStart = day && phase === 1 ? Math.floor(day.inventory_start / SLOT_UNITS) : 9999
  const floor = [iso(-3, -1), iso(26, -1), iso(26, 20), iso(-3, 20)]
  const [dockX, dockY] = iso(1.5, 13, 0)
  const [dispX, dispY] = iso(21, 9, 0)
  const [sgX, sgY] = iso(21.5, 3, 4)
  const fillPct = Math.round((level / capacity) * 100)
  return (
    <svg viewBox="0 0 860 470" width="100%" role="img" aria-label={`Almacén con ${level} unidades de ${capacity}`} style={{ display: 'block' }}>
      <polygon points={pts(floor)} fill="#e7dfcf" stroke="#cfc6b3" />
      {Array.from({ length: 15 }).map((_, k) => {
        const a = iso(-3 + k * 2, -1)
        const b = iso(-3 + k * 2, 20)
        return <line key={`g${k}`} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#dbd2c0" strokeWidth={0.8} />
      })}
      {Array.from({ length: 11 }).map((_, k) => {
        const a = iso(-3, -1 + k * 2)
        const b = iso(26, -1 + k * 2)
        return <line key={`h${k}`} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#dbd2c0" strokeWidth={0.8} />
      })}
      <polygon points={pts([iso(-2.5, 10.5), iso(4, 10.5), iso(4, 19), iso(-2.5, 19)])} fill="#f4e7c8" stroke="#d6aa57" strokeDasharray="5 4" />
      <polygon points={pts([iso(18, 4), iso(25, 4), iso(25, 16), iso(18, 16)])} fill="#dfe5d6" stroke="#76876a" strokeDasharray="5 4" />
      <text x={dockX - 80} y={dockY + 70} fontFamily="IBM Plex Mono" fontSize={11} fill="#8a6410" letterSpacing="0.1em">
        RECEPCIÓN
      </text>
      <text x={dispX + 10} y={dispY + 60} fontFamily="IBM Plex Mono" fontSize={11} fill="#4b5c41" letterSpacing="0.1em">
        DESPACHO
      </text>
      <Cube x={-3} y={-1} z={0} w={29} d={0.3} h={5} top="#d6cdbb" left="#cfc6b3" right="#ece5d6" />
      <Cube x={-3} y={-1} z={0} w={0.3} d={21} h={5} top="#d6cdbb" left="#e2dacb" right="#ece5d6" />
      {RACKS.map((r) => (
        <Rack key={r.y} x={r.x} y={r.y} />
      ))}
      <AnimatePresence>
        {boxes.map((u, i) => (
          <Box key={i} i={i} units={u} highlight={i >= newStart} />
        ))}
      </AnimatePresence>
      <Truck visible={!!day && day.received > 0 && phase <= 1} qty={day?.received ?? 0} />
      <Parcels sold={day?.sold ?? 0} active={!!day && phase === 2 && day.sold > 0} />
      <Cube x={19} y={11} z={0} w={3} d={2} h={1.1} top="#a59d8c" left="#7d776a" right="#8d877a" />
      <AnimatePresence>
        {day && phase >= 2 && day.unmet > 0 && (
          <motion.g initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ opacity: 0 }} style={{ transformOrigin: `${sgX}px ${sgY}px` }}>
            <rect x={sgX - 70} y={sgY - 30} width={140} height={46} rx={5} fill="#a33a2a" />
            <text x={sgX} y={sgY - 10} textAnchor="middle" fill="#f5f1e8" fontFamily="IBM Plex Mono" fontSize={12} fontWeight={600}>
              SIN STOCK
            </text>
            <text x={sgX} y={sgY + 8} textAnchor="middle" fill="#f5f1e8" fontFamily="IBM Plex Mono" fontSize={11}>
              {day.unmet} u no atendidas
            </text>
          </motion.g>
        )}
      </AnimatePresence>
      <g transform="translate(24, 24)">
        {title && (
          <text x={0} y={0} fontFamily="Fraunces" fontSize={20} fontWeight={600} fill={accent}>
            {title}
          </text>
        )}
        <text x={0} y={24} fontFamily="IBM Plex Mono" fontSize={11} fill="#55534a" letterSpacing="0.08em">
          OCUPACIÓN {level} / {capacity} u
        </text>
        <rect x={0} y={32} width={180} height={10} rx={3} fill="#ece5d6" stroke="#b9ae98" />
        <motion.rect x={0} y={32} height={10} rx={3} fill={fillPct < 10 ? '#a33a2a' : '#76876a'} animate={{ width: (180 * level) / capacity }} transition={{ duration: 0.4 }} />
      </g>
      <g transform="translate(700, 410)">
        <text fontFamily="IBM Plex Mono" fontSize={10} fill="#7a776b">
          1 caja = {SLOT_UNITS} unidades
        </text>
      </g>
    </svg>
  )
}
