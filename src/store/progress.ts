import { useCallback, useEffect, useState } from 'react'

const STORAGE_KEY = 'lap_progress_v1'

export interface ProgressState {
  /** Map of levelId (e.g. "ch1-1") -> true */
  completedLevels: Record<string, boolean>
}

function loadProgress(): ProgressState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return { completedLevels: {} }
    const parsed = JSON.parse(raw)
    if (parsed && typeof parsed.completedLevels === 'object') {
      return { completedLevels: parsed.completedLevels }
    }
  } catch {
    // ignore storage errors
  }
  return { completedLevels: {} }
}

const listeners = new Set<() => void>()

function saveProgress(next: ProgressState) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    // ignore storage errors
  }
  listeners.forEach((fn) => fn())
}

export function markLevelCompleted(levelId: string) {
  const cur = loadProgress()
  if (cur.completedLevels[levelId]) return
  saveProgress({
    completedLevels: { ...cur.completedLevels, [levelId]: true },
  })
}

export function resetAllProgress() {
  saveProgress({ completedLevels: {} })
}

export function useProgress() {
  const [state, setState] = useState<ProgressState>(() => loadProgress())

  useEffect(() => {
    const onChange = () => setState(loadProgress())
    listeners.add(onChange)
    window.addEventListener('storage', onChange)
    return () => {
      listeners.delete(onChange)
      window.removeEventListener('storage', onChange)
    }
  }, [])

  const completeLevel = useCallback((levelId: string) => {
    markLevelCompleted(levelId)
  }, [])

  const isCompleted = useCallback(
    (levelId: string) => Boolean(state.completedLevels[levelId]),
    [state.completedLevels],
  )

  const countChapterCompleted = useCallback(
    (chapterId: number) => {
      let c = 0
      for (let i = 1; i <= 3; i++) {
        if (state.completedLevels[`ch${chapterId}-${i}`]) c++
      }
      return c
    },
    [state.completedLevels],
  )

  const totalCompleted = Object.values(state.completedLevels).filter(Boolean).length

  return {
    state,
    completeLevel,
    isCompleted,
    countChapterCompleted,
    totalCompleted,
    resetAllProgress,
  }
}
