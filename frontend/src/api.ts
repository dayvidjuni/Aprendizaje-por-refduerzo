export interface LunarFrame {
  x: number
  y: number
  angle: number
  vx: number
  vy: number
  obs: number[]
  legs: [number, number, number][]
  contact: boolean[]
  action: number | null
  q?: number[]
  reward?: number
  return?: number
}

export interface Terrain {
  width: number
  height: number
  helipad_x1: number
  helipad_x2: number
  helipad_y: number
  surface: [number, number][]
}

export interface LunarEpisode {
  seed: number
  return: number
  length: number
  outcome: 'aterrizaje' | 'choque' | 'fuera_de_limites' | 'tiempo_agotado' | 'otro'
  landed: boolean
  on_pad: boolean
  success: boolean
  frames: LunarFrame[]
  final: LunarFrame
  terrain: Terrain
  algo: 'dqn' | 'ddqn' | 'aleatorio'
  checkpoint: number | null
  train_seed: number | null
  kind: 'registrado' | 'inferencia'
  q_bias?: number | null
  mean_q_taken?: number
  mean_g?: number | null
}

export interface InventoryDay {
  day: number
  weekday: number
  inventory_start: number
  ordered: number
  received: number
  available: number
  demand: number
  expected_demand: number
  sold: number
  unmet: number
  inventory_end: number
  revenue: number
  purchase_cost: number
  order_cost: number
  holding_cost: number
  penalty: number
  salvage: number
  profit: number
}

export interface InventoryParams {
  price: number
  unit_cost: number
  holding_cost: number
  order_cost: number
  stockout_penalty: number
  capacity: number
  max_order: number
  order_step: number
  horizon: number
  salvage_value: number
  scenario: string
  lambdas: number[]
}

export interface InventoryEpisode {
  policy: 'PPO' | 'sS'
  profit: number
  revenue: number
  purchase_cost: number
  order_cost: number
  holding_cost: number
  penalty: number
  salvage: number
  demand: number
  sold: number
  unmet: number
  orders: number
  avg_inventory: number
  service_level: number
  seed: number
  days: InventoryDay[]
  detail: Record<string, string | number>
  params: InventoryParams
  warnings: string[]
  changes: { field: string; training: unknown; current: unknown }[]
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `Error ${r.status}`
    try {
      const j = await r.json()
      if (typeof j.detail === 'string') msg = j.detail
      if (Array.isArray(j.detail)) {
        msg = j.detail.map((entry: { loc: string[]; msg: string }) => `${entry.loc.at(-1)}: ${entry.msg}`).join(' · ')
      }
    } catch {
      msg = `${msg}: ${r.statusText}`
    }
    throw new ApiError(r.status, msg)
  }
  return r.json() as Promise<T>
}

export const api = {
  get: <T>(path: string) => fetch(path).then((r) => handle<T>(r)),
  post: <T>(path: string, body: unknown) =>
    fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then((r) =>
      handle<T>(r),
    ),
}

export const ALGO_LABEL: Record<string, string> = {
  dqn: 'DQN',
  ddqn: 'Double DQN',
  aleatorio: 'Agente aleatorio',
}

export const OUTCOME_LABEL: Record<string, string> = {
  aterrizaje: 'Aterrizaje',
  choque: 'Choque',
  fuera_de_limites: 'Fuera de límites',
  tiempo_agotado: 'Tiempo agotado',
  otro: 'Sin clasificar',
}

export const ACTION_LABEL = ['Motores apagados', 'Propulsor lateral: empuja a la izquierda', 'Motor principal', 'Propulsor lateral: empuja a la derecha']
export const ACTION_SHORT = ['Nada', 'Lateral ←', 'Principal', 'Lateral →']

export const fmt = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : v.toLocaleString('es-PE', { minimumFractionDigits: d, maximumFractionDigits: d })

export const money = (v: number | null | undefined) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `${v.toLocaleString('es-PE', { minimumFractionDigits: 0, maximumFractionDigits: 0 })} u.m.`

export const pct = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toLocaleString('es-PE', { minimumFractionDigits: d, maximumFractionDigits: d })} %`
