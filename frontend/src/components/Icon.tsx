export type IconName =
  | 'home' | 'book' | 'rocket' | 'box' | 'chart' | 'flask' | 'info' | 'play' | 'pause' | 'reset' | 'step'
  | 'download' | 'compare' | 'dice' | 'brain' | 'target' | 'truck' | 'warning' | 'check' | 'cross' | 'clock'
  | 'gauge' | 'layers' | 'coin' | 'settings' | 'arrow'

const PATHS: Record<IconName, string> = {
  home: 'M3 11 12 4l9 7M5 10v10h5v-6h4v6h5V10',
  book: 'M4 5c3-1 6-1 8 1 2-2 5-2 8-1v14c-3-1-6-1-8 1-2-2-5-2-8-1zM12 6v14',
  rocket: 'M12 3c3 2 5 6 4 11l-2 3h-4l-2-3c-1-5 1-9 4-11zM10 17l-2 4M14 17l2 4M12 9a1.5 1.5 0 1 0 0 .01M8 13l-3 2 1 3 3-2M16 13l3 2-1 3-3-2',
  box: 'M12 3 4 7v10l8 4 8-4V7zM4 7l8 4 8-4M12 11v10',
  chart: 'M4 20h16M6 16l4-5 3 3 5-7M6 4v16',
  flask: 'M9 3h6M10 3v6L5 18a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3M7.5 14h9',
  info: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 11v6M12 7.5v.01',
  play: 'M7 4v16l13-8z',
  pause: 'M7 4h4v16H7zM13 4h4v16h-4z',
  reset: 'M4 12a8 8 0 1 0 3-6.2M4 4v4h4',
  step: 'M5 4v16l10-8zM18 4v16',
  download: 'M12 4v11M7 10l5 5 5-5M5 20h14',
  compare: 'M8 4v16M16 4v16M4 8h8M12 16h8',
  dice: 'M5 4h14a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM8.5 8.5v.01M15.5 15.5v.01M12 12v.01M15.5 8.5v.01M8.5 15.5v.01',
  brain: 'M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V5a2 2 0 0 0-3-1zM15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1',
  target: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM12 12v.01',
  truck: 'M3 6h11v10H3zM14 9h4l3 3v4h-7M7 19a2 2 0 1 0 0-.01M17 19a2 2 0 1 0 0-.01',
  warning: 'M12 4 2 20h20zM12 10v5M12 17.5v.01',
  check: 'M5 12l4 4 10-10',
  cross: 'M6 6l12 12M18 6 6 18',
  clock: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 7v5l3 2',
  gauge: 'M4 16a8 8 0 1 1 16 0M12 16l4-5M8 20h8',
  layers: 'M12 4 3 9l9 5 9-5zM3 14l9 5 9-5',
  coin: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM15 9h-4a2 2 0 0 0 0 4h2a2 2 0 0 1 0 4H9M12 6v2M12 17v2',
  settings: 'M4 7h10M18 7h2M4 17h4M12 17h8M16 5v4M10 15v4',
  arrow: 'M5 12h14M13 6l6 6-6 6',
}

export function Icon({ name, size = 18, className }: { name: IconName; size?: number; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      <path d={PATHS[name]} />
    </svg>
  )
}
