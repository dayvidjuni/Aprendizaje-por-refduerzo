import { act, render, renderHook, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { fmt, money, pct, type InventoryEpisode, type LunarEpisode } from '../api'
import { ActionIndicator, OutcomeBanner, Telemetry } from '../lunar/Telemetry'
import { RewardBreakdown, cumulative } from '../inventory/DayPanels'
import { useDayPlayer } from '../inventory/useDayPlayer'
import { useEpisodePlayer } from '../lunar/useEpisodePlayer'

const frame = { x: 10, y: 5, angle: 0.1, vx: 0, vy: -1, obs: [0.1, 0.5, 0.2, -0.3, 0.1, 0, 0, 0], legs: [[9, 4, 0], [11, 4, 0]] as [number, number, number][], contact: [true, false], action: 2, q: [1, 2, 3, 4], reward: 1.5, return: 1.5 }

const lunarEp: LunarEpisode = {
  seed: 1, return: 250, length: 2, outcome: 'aterrizaje', landed: true, on_pad: true, success: true,
  frames: [frame, { ...frame, action: 0, return: 250 }], final: { ...frame, action: null },
  terrain: { width: 20, height: 13.3, helipad_x1: 8, helipad_x2: 12, helipad_y: 3.3, surface: [[0, 3], [20, 3]] },
  algo: 'dqn', checkpoint: 600, train_seed: 0, kind: 'registrado',
}

describe('formatos', () => {
  it('formatea valores numéricos en español', () => {
    expect(fmt(1234.5, 1)).toBe('1,234.5')
    expect(pct(0.5, 0)).toBe('50 %')
    expect(money(null)).toBe('—')
  })
})

describe('telemetría lunar', () => {
  it('resalta la acción real del entorno', () => {
    render(<ActionIndicator action={2} />)
    expect((screen.getByText('Principal') as HTMLElement).style.background).toContain('var(--terracota-ink)')
  })
  it('muestra el resultado del episodio al terminar', () => {
    render(<Telemetry ep={lunarEp} index={2} />)
    expect(screen.getByText('Aterrizaje')).toBeInTheDocument()
    expect(screen.getByText('250.0')).toBeInTheDocument()
  })
  it('indica un episodio que no supera el umbral', () => {
    render(<OutcomeBanner ep={{ ...lunarEp, outcome: 'choque', success: false, return: -120 }} />)
    expect(screen.getByText('Choque')).toBeInTheDocument()
  })
})

describe('desglose económico', () => {
  const day = { day: 0, weekday: 0, inventory_start: 10, ordered: 30, received: 30, available: 40, demand: 25, expected_demand: 20, sold: 25, unmet: 0, inventory_end: 15, revenue: 300, purchase_cost: 180, order_cost: 40, holding_cost: 3, penalty: 0, salvage: 0, profit: 77 }
  const params = { price: 12, unit_cost: 6, holding_cost: 0.2, order_cost: 40, stockout_penalty: 4, capacity: 150, max_order: 100, order_step: 5, horizon: 60, salvage_value: 6, scenario: 'estable', lambdas: [20, 20, 20, 20, 20, 20, 20] }
  it('muestra la recompensa calculada por el backend', () => {
    render(<RewardBreakdown d={day} params={params} visible />)
    expect(screen.getByText('77.0')).toBeInTheDocument()
  })
  it('acumula solo los días cerrados', () => {
    const ep = { days: [day, { ...day, day: 1, profit: 10 }] } as unknown as InventoryEpisode
    expect(cumulative(ep, 1, 0).profit).toBe(77)
    expect(cumulative(ep, 1, 3).profit).toBe(87)
  })
})

describe('reproducción de trayectorias', () => {
  it('reinicia una repetición lunar nueva aunque conserve la duración', () => {
    const { result, rerender } = renderHook(({ id }) => useEpisodePlayer(10, 1, id, false), {
      initialProps: { id: 1 },
    })
    act(() => result.current.seek(10))
    expect(result.current.done).toBe(true)
    rerender({ id: 2 })
    expect(result.current.index).toBe(0)
  })

  it('reinicia el día y la fase al sustituir la simulación de inventarios', () => {
    const { result, rerender } = renderHook(({ id }) => useDayPlayer(60, 1, id), {
      initialProps: { id: 1 },
    })
    act(() => result.current.stepDay())
    act(() => result.current.stepDay())
    expect(result.current.day).toBe(1)
    expect(result.current.phase).toBe(3)
    rerender({ id: 2 })
    expect(result.current.day).toBe(0)
    expect(result.current.phase).toBe(0)
  })
})
