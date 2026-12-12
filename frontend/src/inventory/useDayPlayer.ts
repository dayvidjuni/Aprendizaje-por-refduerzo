import { useCallback, useEffect, useState } from 'react'
import type { Phase } from './Warehouse'

export function useDayPlayer(nDays: number, speed: number, episode: unknown) {
  const [day, setDay] = useState(0)
  const [phase, setPhase] = useState<Phase>(0)
  const [playing, setPlaying] = useState(false)

  useEffect(() => {
    setDay(0)
    setPhase(0)
    setPlaying(false)
  }, [nDays, episode])

  useEffect(() => {
    if (!playing) return
    const ms = 650 / speed
    const id = setTimeout(() => {
      if (phase < 3) setPhase((p) => (p + 1) as Phase)
      else if (day < nDays - 1) {
        setDay((d) => d + 1)
        setPhase(0)
      } else setPlaying(false)
    }, ms)
    return () => clearTimeout(id)
  }, [playing, phase, day, nDays, speed])

  const stepDay = useCallback(() => {
    setPlaying(false)
    if (phase < 3) setPhase(3)
    else if (day < nDays - 1) {
      setDay((d) => d + 1)
      setPhase(3)
    }
  }, [phase, day, nDays])

  const reset = useCallback(() => {
    setPlaying(false)
    setDay(0)
    setPhase(0)
  }, [])

  const play = useCallback(() => {
    if (day >= nDays - 1 && phase === 3) {
      setDay(0)
      setPhase(0)
    }
    setPlaying(true)
  }, [day, phase, nDays])

  return { day, phase, playing, play, pause: () => setPlaying(false), reset, stepDay, finished: day === nDays - 1 && phase === 3 }
}
