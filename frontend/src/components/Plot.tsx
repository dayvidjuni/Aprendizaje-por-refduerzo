import { lazy, Suspense, type ComponentType, type CSSProperties } from 'react'

interface RendererProps {
  data: object[]
  layout: object
  config: object
  style: CSSProperties
  useResizeHandler: boolean
}

const PlotlyComponent = lazy<ComponentType<RendererProps>>(async () => {
  const [{ default: Plotly }, { default: createPlotlyComponent }] = await Promise.all([
    import('plotly.js-basic-dist-min'),
    import('react-plotly.js/factory'),
  ])
  return { default: createPlotlyComponent(Plotly) }
})

export const COLORS = {
  dqn: '#b5552f',
  ddqn: '#00839e',
  ss: '#a87a00',
  ppo: '#b5552f',
  random: '#7a776b',
  ink: '#292923',
  ink2: '#55534a',
  grid: '#e3dccd',
  paper: '#fbf8f1',
}

export function band(hex: string, alpha = 0.16) {
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`
}

interface Props {
  data: object[]
  layout?: Record<string, unknown>
  height?: number
  style?: CSSProperties
  ariaLabel: string
}

export function Plot({ data, layout = {}, height = 340, style, ariaLabel }: Props) {
  const { xaxis, yaxis, legend, margin, ...rest } = layout as Record<string, Record<string, unknown> | undefined>
  const base = {
    height,
    autosize: true,
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'IBM Plex Sans, sans-serif', size: 13, color: COLORS.ink2 },
    margin: { l: 58, r: 18, t: 12, b: 48, ...(margin || {}) },
    hovermode: 'x unified',
    hoverlabel: { bgcolor: '#fbf8f1', bordercolor: '#b9ae98', font: { family: 'IBM Plex Mono, monospace', size: 12, color: COLORS.ink } },
    legend: { orientation: 'h', y: 1.12, x: 0, font: { size: 12.5 }, ...(legend || {}) },
    xaxis: { gridcolor: COLORS.grid, zeroline: false, linecolor: '#b9ae98', ticks: 'outside', tickcolor: '#b9ae98', ...(xaxis || {}) },
    yaxis: { gridcolor: COLORS.grid, zerolinecolor: '#cfc6b3', linecolor: '#b9ae98', ...(yaxis || {}) },
    ...rest,
  }
  return (
    <div role="img" aria-label={ariaLabel} style={{ width: '100%', ...style }}>
      <Suspense fallback={<div className="muted" style={{ minHeight: height }}>Cargando gráfica…</div>}>
        <PlotlyComponent
          data={data}
          layout={base}
          config={{ displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'], toImageButtonOptions: { scale: 3 } }}
          style={{ width: '100%' }}
          useResizeHandler
        />
      </Suspense>
    </div>
  )
}
