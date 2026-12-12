import { Icon } from '../components/Icon'

interface Props {
  playing: boolean
  onPlay: () => void
  onPause: () => void
  onReset: () => void
  speed: number
  onSpeed: (s: number) => void
  index: number
  length: number
  onSeek: (i: number) => void
}

const SPEEDS = [0.25, 0.5, 1, 2, 4]

export function PlaybackBar({ playing, onPlay, onPause, onReset, speed, onSpeed, index, length, onSeek }: Props) {
  return (
    <div className="controls" style={{ alignItems: 'center' }}>
      {playing ? (
        <button className="btn" onClick={onPause} aria-label="Pausar">
          <Icon name="pause" size={15} /> Pausar
        </button>
      ) : (
        <button className="btn" onClick={onPlay} disabled={!length} aria-label="Reproducir">
          <Icon name="play" size={15} /> Reproducir
        </button>
      )}
      <button className="btn ghost" onClick={onReset} disabled={!length} aria-label="Reiniciar">
        <Icon name="reset" size={15} /> Reiniciar
      </button>
      <div className="segmented" role="group" aria-label="Velocidad de reproducción">
        {SPEEDS.map((s) => (
          <button key={s} className={s === speed ? 'on' : ''} onClick={() => onSpeed(s)}>
            {s}×
          </button>
        ))}
      </div>
      <input
        type="range"
        min={0}
        max={length}
        value={Math.min(index, length)}
        onChange={(e) => onSeek(Number(e.target.value))}
        aria-label="Posición en el episodio"
        style={{ flex: 1, minWidth: 140, accentColor: 'var(--terracota)' }}
      />
    </div>
  )
}
