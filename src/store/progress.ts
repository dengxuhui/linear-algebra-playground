import { useCallback, useEffect, useState } from 'react'

const STORAGE_KEY_V1 = 'lap_progress_v1'
const STORAGE_KEY = 'lap_progress_v2'

const V1_TO_V2_CHAPTER: Record<string, string> = {
  '1': '1',
  '2': '2',
  '3': '3',
  '4': '5',
  '5': '7',
  '6': '10',
  '7': '12',
}

export interface ProgressState {
  /** Map of levelId (e.g. "ch1-1") -> true */
  completedLevels: Record<string, boolean>
}

function loadProgress(): ProgressState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      if (parsed && typeof parsed.completedLevels === 'object') {
        return { completedLevels: parsed.completedLevels }
      }
    }
    // Seamless one-time migration from 7-chapter v1 to 12-chapter v2
    const legacyRaw = localStorage.getItem(STORAGE_KEY_V1)
    if (legacyRaw) {
      const legacy = JSON.parse(legacyRaw)
      if (legacy && typeof legacy.completedLevels === 'object') {
        const migrated: Record<string, boolean> = {}
        for (const [key, val] of Object.entries(legacy.completedLevels)) {
          if (!val) continue
          const m = key.match(/^ch(\d+)-(\d+)$/)
          if (m && V1_TO_V2_CHAPTER[m[1]]) {
            migrated[`ch${V1_TO_V2_CHAPTER[m[1]]}-${m[2]}`] = true
          }
        }
        const state = { completedLevels: migrated }
        localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
        return state
      }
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
