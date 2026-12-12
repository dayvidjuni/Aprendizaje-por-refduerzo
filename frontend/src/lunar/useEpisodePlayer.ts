import { useCallback, useEffect, useRef, useState } from 'react'

export const ENV_FPS = 50

export function useEpisodePlayer(length: number, speed: number, episode: unknown, autoplay = true) {
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const raf = useRef<number | null>(null)
  const last = useRef<number | null>(null)
  const acc = useRef(0)
  const idx = useRef(0)

  useEffect(() => {
    idx.current = 0
    setIndex(0)
    acc.current = 0
    setPlaying(autoplay && length > 0)
  }, [length, episode, autoplay])

  useEffect(() => {
    if (!playing) {
      last.current = null
      return
    }
    const loop = (t: number) => {
      if (last.current !== null) {
        acc.current += ((t - last.current) / 1000) * ENV_FPS * speed
        const steps = Math.floor(acc.current)
        if (steps > 0) {
          acc.current -= steps
          idx.current = Math.min(length, idx.current + steps)
          setIndex(idx.current)
          if (idx.current >= length) {
            setPlaying(false)
            return
          }
        }
      }
      last.current = t
      raf.current = requestAnimationFrame(loop)
    }
    raf.current = requestAnimationFrame(loop)
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current)
      last.current = null
    }
  }, [playing, speed, length])

  const play = useCallback(() => {
    if (idx.current >= length) {
      idx.current = 0
      acc.current = 0
      setIndex(0)
    }
    setPlaying(true)
  }, [length])
  const pause = useCallback(() => setPlaying(false), [])
  const reset = useCallback(() => {
    idx.current = 0
    acc.current = 0
    setIndex(0)
    setPlaying(false)
  }, [])
  const seek = useCallback(
    (i: number) => {
      idx.current = Math.max(0, Math.min(length, i))
      acc.current = 0
      setIndex(idx.current)
      if (idx.current === length) setPlaying(false)
    },
    [length],
  )

  return { index, playing, play, pause, reset, seek, done: length > 0 && index >= length }
}
