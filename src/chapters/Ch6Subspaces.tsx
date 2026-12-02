import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, Eye, EyeOff, MapPin, RotateCcw, Sparkles } from 'lucide-react'
import {
  applyMat,
  clamp,
  det,
  dist,
  fmtNum,
  len,
  lerpMat,
  matBasis,
  matFromBasis,
  normalize,
  scale,
  snapVecIfClose,
  sub,
  svd2x2,
  type Mat2,
  type Vec2,
} from '../math/vec2'
import {
  PALETTE,
  clearPaper,
  drawArrow,
  drawCircle,
  drawLineThroughOrigin,
  drawOriginDot,
  drawPillLabel,
  drawPointTarget,
  drawStaticGrid,
  drawTransformedGrid,
  drawUnitSquareArea,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import { CanvasStage, type DragHandle } from '../engine/CanvasStage'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { MatrixBadge, VectorBadge } from '../components/MatrixBadge'
import { WarmSlider } from '../components/WarmSlider'

const ACCENT = '#059669'

interface PresetSpec {
  id: string
  label: string
  mat: Mat2
  accent: string
}

const EXPLORE_PRESETS: PresetSpec[] = [
  {
    id: 'full-rank',
    label: '满秩 (rank = 2)',
    mat: { a: 2, b: 1, c: -1, d: 1 }, // [[2, -1], [1, 1]]
    accent: '#059669',
  },
  {
    id: 'rank-1',
    label: '秩 1 降维 (rank = 1)',
    mat: { a: 2, b: 1, c: 1, d: 0.5 }, // [[2, 1], [1, 0.5]]
    accent: '#D97706',
  },
  {
    id: 'proj-x',
    label: '水平投影 (rank = 1)',
    mat: { a: 1, b: 0, c: 0, d: 0 }, // [[1, 0], [0, 0]]
    accent: '#7C3AED',
  },
  {
    id: 'zero',
    label: '零矩阵 (rank = 0)',
    mat: { a: 0, b: 0, c: 0, d: 0 }, // [[0, 0], [0, 0]]
    accent: '#57534E',
  },
]

// Level constants
const RANK1_MAT: Mat2 = { a: 2, b: 1, c: 1, d: 0.5 } // [[2, 1], [1, 0.5]]: C(A) along (2,1), N(A) along (-1,2)
const L1_START_X: Vec2 = { x: 2, y: 1.5 }
const L1_MIN_NORM = 1.2

const L2_START_MAT: Mat2 = { a: 2, b: 0, c: 0, d: 1.5 } // [[2, 0], [0, 1.5]]
const L2_TARGET_B: Vec2 = { x: 2, y: 1 }

const L3_TARGET_B: Vec2 = { x: 2, y: 1 }
const L3_XP: Vec2 = { x: 1, y: 0 }
const L3_START_X: Vec2 = { x: -1, y: -1 }
const L3_MIN_PIN_DIST = 1.2

interface SubspaceInfo {
  rank: 0 | 1 | 2
  nullity: 0 | 1 | 2
  detVal: number
  colDir: Vec2 | null // unit vector spanning C(A) when rank = 1
  nullDir: Vec2 | null // unit vector spanning N(A) when rank = 1
}

function analyzeSubspaces(m: Mat2): SubspaceInfo {
  const { iHat, jHat } = matBasis(m)
  const { S } = svd2x2(m)
  const d = det(m)

  if (S.s1 < 0.06) {
    return { rank: 0, nullity: 2, detVal: 0, colDir: null, nullDir: null }
  }

  const isRank1 = S.s2 < 0.055 || (Math.abs(d) < 0.08 && S.s2 < 0.12)
  if (isRank1) {
    const colVec = len(iHat) >= len(jHat) ? iHat : jHat
    const colDir = normalize(colVec)

    // Null space is orthogonal to the non-zero row(s): [a, c]·x = 0 and [b, d]·x = 0
    const r1 = { x: m.a, y: m.c }
    const r2 = { x: m.b, y: m.d }
    const domRow = len(r1) >= len(r2) ? r1 : r2
    const nullDir = normalize({ x: -domRow.y, y: domRow.x })

    return { rank: 1, nullity: 1, detVal: d, colDir, nullDir }
  }

  return { rank: 2, nullity: 0, detVal: d, colDir: null, nullDir: null }
}

function distToOriginLine(p: Vec2, unitDir: Vec2): number {
  return Math.abs(p.x * unitDir.y - p.y * unitDir.x)
}

function easeInOut(t: number): number {
  const c = clamp(t, 0, 1)
  return c < 0.5 ? 2 * c * c : 1 - (-2 * c + 2) ** 2 / 2
}

function drawLineThroughPoint(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  p0: Vec2,
  dir: Vec2,
  opts: { color: string; lineWidth?: number; dash?: number[]; alpha?: number },
) {
  const l = len(dir)
  if (l < 1e-6) return
  const ux = dir.x / l
  const uy = dir.y / l
  const span = Math.max(vp.width, vp.height) / vp.scale + 6
  const p1 = worldToScreen(vp, { x: p0.x - ux * span, y: p0.y - uy * span })
  const p2 = worldToScreen(vp, { x: p0.x + ux * span, y: p0.y + uy * span })

  ctx.save()
  if (opts.alpha !== undefined) ctx.globalAlpha = opts.alpha
  ctx.strokeStyle = opts.color
  ctx.lineWidth = opts.lineWidth ?? 2
  if (opts.dash) ctx.setLineDash(opts.dash)
  ctx.beginPath()
  ctx.moveTo(p1.x, p1.y)
  ctx.lineTo(p2.x, p2.y)
  ctx.stroke()
  ctx.restore()
}

function drawGlowingOriginLine(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  dir: Vec2,
  color: string,
  glowColor: string,
  opts?: { dash?: number[]; lineWidth?: number },
) {
  drawLineThroughOrigin(ctx, vp, dir, {
    color: glowColor,
    lineWidth: 13,
  })
  drawLineThroughOrigin(ctx, vp, dir, {
    color,
    lineWidth: opts?.lineWidth ?? 3,
    dash: opts?.dash,
  })
}

function drawPinnedMarker(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  pos: Vec2,
  opts: { color: string; label: string; isPrimary?: boolean },
) {
  const sc = worldToScreen(vp, pos)
  ctx.save()
  ctx.beginPath()
  ctx.arc(sc.x, sc.y, opts.isPrimary ? 11 : 9, 0, Math.PI * 2)
  ctx.fillStyle = `${opts.color}22`
  ctx.fill()

  ctx.beginPath()
  ctx.arc(sc.x, sc.y, opts.isPrimary ? 6 : 5, 0, Math.PI * 2)
  ctx.fillStyle = '#FFFDF9'
  ctx.fill()
  ctx.strokeStyle = opts.color
  ctx.lineWidth = 2.6
  ctx.stroke()

  drawPillLabel(ctx, sc.x + 14, sc.y - 18, opts.label, opts.color, '#FFFDF9')
  ctx.restore()
}

export const Ch6Subspaces: React.FC<{ onNavigate: (route: string) => void }> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  // Explore state
  const [expMat, setExpMat] = useState<Mat2>(RANK1_MAT)
  const [expVecX, setExpVecX] = useState<Vec2>({ x: 1, y: 1 })
  const [showFiberLine, setShowFiberLine] = useState<boolean>(true)
  const animRafRef = useRef<number | null>(null)

  // Level 1 state: drag x into N(A) with ||x|| >= 1.2
  const [l1VecX, setL1VecX] = useState<Vec2>(L1_START_X)

  // Level 2 state: shape A so rank(A)=1 and C(A) hits b=(2,1)
  const [l2Mat, setL2Mat] = useState<Mat2>(L2_START_MAT)

  // Level 3 state: discover 2 additional distinct solutions to Ax = b
  const [l3VecX, setL3VecX] = useState<Vec2>(L3_START_X)
  const [l3FoundPins, setL3FoundPins] = useState<Vec2[]>([])

  const cancelExploreAnim = useCallback(() => {
    if (animRafRef.current !== null) {
      cancelAnimationFrame(animRafRef.current)
      animRafRef.current = null
    }
  }, [])

  useEffect(() => {
    return () => {
      if (animRafRef.current !== null) cancelAnimationFrame(animRafRef.current)
    }
  }, [])

  const animateExploreMat = useCallback(
    (fromMat: Mat2, toMat: Mat2, durationMs = 380) => {
      cancelExploreAnim()
      const startTime = performance.now()
      const step = (now: number) => {
        const rawT = clamp((now - startTime) / durationMs, 0, 1)
        setExpMat(lerpMat(fromMat, toMat, easeInOut(rawT)))
        if (rawT < 1) {
          animRafRef.current = requestAnimationFrame(step)
        } else {
          setExpMat(toMat)
          animRafRef.current = null
        }
      }
      animRafRef.current = requestAnimationFrame(step)
    },
    [cancelExploreAnim],
  )

  const handleModeChange = (nextMode: ChapterMode) => {
    cancelExploreAnim()
    setMode(nextMode)
  }

  // --- Derived Explore quantities ---
  const expInfo = useMemo(() => analyzeSubspaces(expMat), [expMat])
  const expAx = useMemo(() => applyMat(expMat, expVecX), [expMat, expVecX])
  const expAxLen = len(expAx)
  const expInNullSpace = expAxLen < 0.12

  // --- Derived Level 1 quantities ---
  const l1Info = useMemo(() => analyzeSubspaces(RANK1_MAT), [])
  const l1Ax = useMemo(() => applyMat(RANK1_MAT, l1VecX), [l1VecX])
  const l1XNorm = len(l1VecX)
  const l1AxNorm = len(l1Ax)
  const isL1NormOk = l1XNorm >= L1_MIN_NORM
  const isL1ZeroOk = l1AxNorm < 0.15
  const isL1Solved = isL1NormOk && isL1ZeroOk

  // --- Derived Level 2 quantities ---
  const l2Basis = useMemo(() => matBasis(l2Mat), [l2Mat])
  const l2Det = det(l2Mat)
  const l2INorm = len(l2Basis.iHat)
  const l2JNorm = len(l2Basis.jHat)
  const l2Info = useMemo(() => analyzeSubspaces(l2Mat), [l2Mat])
  const l2IsCollinear = Math.abs(l2Det) < 0.1 && l2INorm >= 0.8 && l2JNorm >= 0.5
  const l2LineDir = useMemo(() => {
    if (l2INorm >= 0.1) return normalize(l2Basis.iHat)
    if (l2JNorm >= 0.1) return normalize(l2Basis.jHat)
    return null
  }, [l2Basis, l2INorm, l2JNorm])
  const l2DistToB = l2LineDir ? distToOriginLine(L2_TARGET_B, l2LineDir) : Infinity
  const l2HitsB = l2LineDir !== null && l2DistToB < 0.18 && l2INorm >= 0.8
  const isL2Solved = l2IsCollinear && l2HitsB

  // --- Derived Level 3 quantities ---
  const l3Info = useMemo(() => analyzeSubspaces(RANK1_MAT), [])
  const l3Ax = useMemo(() => applyMat(RANK1_MAT, l3VecX), [l3VecX])
  const l3Err = dist(l3Ax, L3_TARGET_B)
  const l3AllPins = useMemo(() => [L3_XP, ...l3FoundPins], [l3FoundPins])
  const l3MinDistToPins = useMemo(
    () => Math.min(...l3AllPins.map((p) => dist(l3VecX, p))),
    [l3AllPins, l3VecX],
  )
  const l3TooCloseHint = l3Err < 0.16 && l3MinDistToPins < L3_MIN_PIN_DIST && l3FoundPins.length < 2
  const isL3Solved = l3FoundPins.length >= 2

  // Auto-pin newly discovered distinct solutions in Level 3
  useEffect(() => {
    if (mode !== 'level3') return
    if (l3FoundPins.length >= 2) return
    if (l3Err < 0.16 && l3MinDistToPins >= L3_MIN_PIN_DIST) {
      setL3FoundPins((prev) => {
        if (prev.length >= 2) return prev
        const existing = [L3_XP, ...prev]
        if (existing.some((p) => dist(p, l3VecX) < L3_MIN_PIN_DIST)) return prev
        return [...prev, { x: l3VecX.x, y: l3VecX.y }]
      })
    }
  }, [mode, l3VecX, l3Err, l3MinDistToPins, l3FoundPins.length])

  // --- Draggable handles per mode ---
  const handles: DragHandle[] = useMemo(() => {
    if (mode === 'explore') {
      return [{ id: 'vecX', pos: expVecX }]
    }
    if (mode === 'level1') {
      return [{ id: 'vecX', pos: l1VecX }]
    }
    if (mode === 'level2') {
      return [
        { id: 'iHat', pos: l2Basis.iHat },
        { id: 'jHat', pos: l2Basis.jHat },
      ]
    }
    return [{ id: 'vecX', pos: l3VecX }]
  }, [mode, expVecX, l1VecX, l2Basis, l3VecX])

  const handleDragHandle = useCallback(
    (id: string, worldPos: Vec2) => {
      if (mode === 'explore' && id === 'vecX') {
        const clamped = { x: clamp(worldPos.x, -4, 4), y: clamp(worldPos.y, -4, 4) }
        setExpVecX(snapVecIfClose(clamped, 0.5, 0.12))
        return
      }
      if (mode === 'level1' && id === 'vecX') {
        const clamped = { x: clamp(worldPos.x, -4.5, 4.5), y: clamp(worldPos.y, -4.5, 4.5) }
        setL1VecX(snapVecIfClose(clamped, 0.5, 0.14))
        return
      }
      if (mode === 'level2') {
        const clamped = { x: clamp(worldPos.x, -4, 4), y: clamp(worldPos.y, -4, 4) }
        const snapped = snapVecIfClose(clamped, 0.5, 0.14)
        setL2Mat((prev) => {
          const { iHat, jHat } = matBasis(prev)
          return id === 'iHat' ? matFromBasis(snapped, jHat) : matFromBasis(iHat, snapped)
        })
        return
      }
      if (mode === 'level3' && id === 'vecX') {
        const clamped = { x: clamp(worldPos.x, -4, 4), y: clamp(worldPos.y, -4, 4) }
        setL3VecX(snapVecIfClose(clamped, 0.5, 0.14))
      }
    },
    [mode],
  )

  // --- Canvas Renderer ---
  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp)

      // ===== EXPLORE MODE =====
      if (mode === 'explore') {
        // 1. Subspace background tint for 2D spaces
        if (expInfo.rank === 2) {
          ctx.save()
          ctx.fillStyle = 'rgba(217, 119, 6, 0.045)'
          ctx.fillRect(0, 0, vp.width, vp.height)
          ctx.restore()
          drawTransformedGrid(ctx, vp, expMat, {
            color: 'rgba(217, 119, 6, 0.16)',
            axisColor: 'rgba(217, 119, 6, 0.34)',
          })
        } else if (expInfo.rank === 1) {
          drawTransformedGrid(ctx, vp, expMat, {
            color: 'rgba(217, 119, 6, 0.16)',
            axisColor: 'rgba(217, 119, 6, 0.3)',
          })
        } else {
          // rank === 0 => N(A) is full plane
          ctx.save()
          ctx.fillStyle = 'rgba(124, 58, 237, 0.065)'
          ctx.fillRect(0, 0, vp.width, vp.height)
          ctx.restore()
        }

        // 2. Column space C(A) & Null space N(A) lines / points
        if (expInfo.rank === 1 && expInfo.colDir && expInfo.nullDir) {
          // Glowing amber C(A)
          drawGlowingOriginLine(ctx, vp, expInfo.colDir, PALETTE.gold, 'rgba(217, 119, 6, 0.22)', {
            lineWidth: 3.2,
          })
          // Glowing violet N(A)
          drawGlowingOriginLine(
            ctx,
            vp,
            expInfo.nullDir,
            PALETTE.violet,
            'rgba(124, 58, 237, 0.18)',
            { lineWidth: 2.8, dash: [8, 5] },
          )

          // Parallel fiber line x + N(A) showing all inputs with identical output A*x
          if (showFiberLine && distToOriginLine(expVecX, expInfo.nullDir) > 0.16) {
            drawLineThroughPoint(ctx, vp, expVecX, expInfo.nullDir, {
              color: 'rgba(124, 58, 237, 0.45)',
              lineWidth: 2,
              dash: [4, 4],
            })
            const fiberSign = expInfo.nullDir.y < 0 ? 1.5 : -1.5
            const fiberTag = worldToScreen(vp, {
              x: expVecX.x + expInfo.nullDir.x * fiberSign,
              y: expVecX.y + expInfo.nullDir.y * fiberSign,
            })
            drawPillLabel(ctx, fiberTag.x, fiberTag.y, 'x + N(A) 同输出线', '#7C3AED', '#F5F3FF')
          }

          // Labels placed away from top-left MatrixBadge
          const cDir = expInfo.colDir.x >= -0.1 ? expInfo.colDir : scale(expInfo.colDir, -1)
          const cPos = worldToScreen(vp, scale(cDir, 3.2))
          drawPillLabel(ctx, cPos.x, cPos.y - 16, '列空间 C(A)', '#B45309', '#FFFBEB')

          const nDir = expInfo.nullDir.y <= 0 ? expInfo.nullDir : scale(expInfo.nullDir, -1)
          const nPos = worldToScreen(vp, scale(nDir, 3.0))
          drawPillLabel(ctx, nPos.x, nPos.y + 14, '零空间 N(A)', '#7C3AED', '#F5F3FF')
        } else if (expInfo.rank === 2) {
          const o = worldToScreen(vp, { x: 0, y: 0 })
          ctx.save()
          ctx.beginPath()
          ctx.arc(o.x, o.y, 11, 0, Math.PI * 2)
          ctx.fillStyle = 'rgba(124, 58, 237, 0.16)'
          ctx.fill()
          ctx.strokeStyle = PALETTE.violet
          ctx.lineWidth = 2
          ctx.stroke()
          ctx.restore()
          drawPillLabel(ctx, o.x - 52, o.y + 22, 'N(A) = {0}', '#7C3AED', '#F5F3FF')
        } else {
          // rank === 0: glowing amber dot at origin for C(A) = {0}
          const o = worldToScreen(vp, { x: 0, y: 0 })
          ctx.save()
          ctx.beginPath()
          ctx.arc(o.x, o.y, 14, 0, Math.PI * 2)
          ctx.fillStyle = 'rgba(217, 119, 6, 0.25)'
          ctx.fill()
          ctx.beginPath()
          ctx.arc(o.x, o.y, 6.5, 0, Math.PI * 2)
          ctx.fillStyle = PALETTE.gold
          ctx.fill()
          ctx.restore()
          drawPillLabel(ctx, o.x + 54, o.y - 20, 'C(A) = {0}', '#B45309', '#FFFBEB')
        }

        // 3. Subtle reference column vectors of A
        const { iHat, jHat } = matBasis(expMat)
        if (len(iHat) > 0.08) {
          drawArrow(ctx, vp, { x: 0, y: 0 }, iHat, {
            color: 'rgba(232, 93, 74, 0.45)',
            lineWidth: 2,
            headSize: 8,
          })
        }
        if (len(jHat) > 0.08) {
          drawArrow(ctx, vp, { x: 0, y: 0 }, jHat, {
            color: 'rgba(22, 163, 74, 0.45)',
            lineWidth: 2,
            headSize: 8,
          })
        }

        // 4. Output vector A*x
        if (expInNullSpace) {
          const o = worldToScreen(vp, { x: 0, y: 0 })
          ctx.save()
          ctx.beginPath()
          ctx.arc(o.x, o.y, 16, 0, Math.PI * 2)
          ctx.fillStyle = 'rgba(124, 58, 237, 0.22)'
          ctx.fill()
          ctx.beginPath()
          ctx.arc(o.x, o.y, 7, 0, Math.PI * 2)
          ctx.fillStyle = PALETTE.violet
          ctx.fill()
          ctx.restore()
          drawPillLabel(ctx, o.x + 58, o.y + 22, 'A·x = (0, 0)！', '#7C3AED', '#F5F3FF')
        } else {
          drawArrow(ctx, vp, { x: 0, y: 0 }, expAx, {
            color: PALETTE.gold,
            lineWidth: 3.6,
            label: `A·x (${fmtNum(expAx.x, 1)}, ${fmtNum(expAx.y, 1)})`,
            labelOffset: { x: 18, y: 18 },
          })
        }

        // 5. Draggable blue input vector x
        drawArrow(ctx, vp, { x: 0, y: 0 }, expVecX, {
          color: expInNullSpace ? PALETTE.violet : PALETTE.vecBlue,
          lineWidth: 3.4,
          label: `x (${fmtNum(expVecX.x, 1)}, ${fmtNum(expVecX.y, 1)})`,
          labelOffset: { x: -16, y: -18 },
          handle: true,
          active: activeHandleId === 'vecX',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // ===== LEVEL 1: Find null space direction =====
      if (mode === 'level1') {
        drawTransformedGrid(ctx, vp, RANK1_MAT, {
          color: 'rgba(217, 119, 6, 0.13)',
          axisColor: 'rgba(217, 119, 6, 0.28)',
        })

        // Always show column space C(A) in amber so user sees A*x sliding along it
        if (l1Info.colDir) {
          drawGlowingOriginLine(ctx, vp, l1Info.colDir, PALETTE.gold, 'rgba(217, 119, 6, 0.2)', {
            lineWidth: 2.8,
          })
          const cPos = worldToScreen(vp, scale(l1Info.colDir, 3.6))
          drawPillLabel(ctx, cPos.x, cPos.y - 16, '列空间 C(A)', '#B45309', '#FFFBEB')
        }

        // Minimum norm exclusion circle ||x|| >= 1.2
        drawCircle(ctx, vp, { x: 0, y: 0 }, L1_MIN_NORM, {
          fill: isL1NormOk ? 'rgba(140, 133, 123, 0.06)' : 'rgba(232, 93, 74, 0.1)',
          stroke: isL1NormOk ? '#A8A29E' : '#E85D4A',
          lineWidth: 1.8,
          dash: [5, 4],
        })
        const circleTag = worldToScreen(vp, { x: 0, y: -L1_MIN_NORM - 0.35 })
        drawPillLabel(
          ctx,
          circleTag.x,
          circleTag.y,
          isL1NormOk ? '保持在圈外 (||x|| ≥ 1.2)' : '请拖到虚线圈外！',
          isL1NormOk ? '#78716C' : '#C83E2B',
          '#FFFDF9',
        )

        // Reveal full glowing violet null space line when solved!
        if (isL1Solved && l1Info.nullDir) {
          drawGlowingOriginLine(
            ctx,
            vp,
            l1Info.nullDir,
            PALETTE.violet,
            'rgba(124, 58, 237, 0.24)',
            { lineWidth: 3.4 },
          )
          const nPos = worldToScreen(vp, scale(l1Info.nullDir, -3.2))
          drawPillLabel(ctx, nPos.x, nPos.y + 14, '✓ 零空间 N(A)', '#7C3AED', '#F5F3FF')
        }

        // Output A*x
        if (isL1ZeroOk) {
          const o = worldToScreen(vp, { x: 0, y: 0 })
          ctx.save()
          ctx.beginPath()
          ctx.arc(o.x, o.y, 16, 0, Math.PI * 2)
          ctx.fillStyle = 'rgba(22, 163, 74, 0.22)'
          ctx.fill()
          ctx.beginPath()
          ctx.arc(o.x, o.y, 7, 0, Math.PI * 2)
          ctx.fillStyle = '#16A34A'
          ctx.fill()
          ctx.restore()
          drawPillLabel(ctx, o.x + 56, o.y + 18, 'A·x ≈ (0, 0)', '#15803D', '#F0FDF4')
        } else {
          drawArrow(ctx, vp, { x: 0, y: 0 }, l1Ax, {
            color: PALETTE.gold,
            lineWidth: 3.6,
            label: `A·x (${fmtNum(l1Ax.x, 1)}, ${fmtNum(l1Ax.y, 1)})`,
            labelOffset: { x: 16, y: 18 },
          })
        }

        // Draggable blue x
        drawArrow(ctx, vp, { x: 0, y: 0 }, l1VecX, {
          color: isL1Solved ? PALETTE.violet : PALETTE.vecBlue,
          lineWidth: 3.4,
          label: `x (${fmtNum(l1VecX.x, 1)}, ${fmtNum(l1VecX.y, 1)})`,
          labelOffset: { x: -18, y: -18 },
          handle: true,
          active: activeHandleId === 'vecX',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // ===== LEVEL 2: Collapse to rank 1 & aim C(A) through b=(2,1) =====
      if (mode === 'level2') {
        drawTransformedGrid(ctx, vp, l2Mat)
        drawUnitSquareArea(ctx, vp, l2Mat, { showLabel: true })

        // When collinear (rank = 1), highlight amber C(A) and violet N(A)
        if (l2IsCollinear && l2LineDir) {
          drawGlowingOriginLine(
            ctx,
            vp,
            l2LineDir,
            isL2Solved ? '#16A34A' : PALETTE.gold,
            isL2Solved ? 'rgba(22, 163, 74, 0.22)' : 'rgba(217, 119, 6, 0.22)',
            { lineWidth: 3.4 },
          )
          const cPos = worldToScreen(vp, scale(l2LineDir, -2.9))
          drawPillLabel(
            ctx,
            cPos.x,
            cPos.y + 14,
            isL2Solved ? '✓ 列空间 C(A) 命中 b' : '列空间 C(A) (rank=1)',
            isL2Solved ? '#15803D' : '#B45309',
            isL2Solved ? '#F0FDF4' : '#FFFBEB',
          )

          if (l2Info.nullDir) {
            drawLineThroughOrigin(ctx, vp, l2Info.nullDir, {
              color: 'rgba(124, 58, 237, 0.45)',
              lineWidth: 2,
              dash: [6, 5],
            })
          }
        }

        // Target point b = (2, 1)
        drawPointTarget(ctx, vp, L2_TARGET_B, {
          color: PALETTE.gold,
          label: isL2Solved ? '✓ b = (2, 1) ∈ C(A)' : '目标 b = (2, 1)',
          hit: isL2Solved,
        })

        // Draggable column handles î and ĵ
        drawArrow(ctx, vp, { x: 0, y: 0 }, l2Basis.iHat, {
          color: PALETTE.iHat,
          label: `î (${fmtNum(l2Basis.iHat.x, 1)}, ${fmtNum(l2Basis.iHat.y, 1)})`,
          labelOffset: { x: 16, y: 18 },
          handle: true,
          active: activeHandleId === 'iHat',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, l2Basis.jHat, {
          color: PALETTE.jHat,
          label: `ĵ (${fmtNum(l2Basis.jHat.x, 1)}, ${fmtNum(l2Basis.jHat.y, 1)})`,
          labelOffset: { x: -16, y: -18 },
          handle: true,
          active: activeHandleId === 'jHat',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // ===== LEVEL 3: Infinite solutions x = x_p + N(A) =====
      drawTransformedGrid(ctx, vp, RANK1_MAT, {
        color: 'rgba(217, 119, 6, 0.12)',
        axisColor: 'rgba(217, 119, 6, 0.24)',
      })

      // Glowing amber C(A)
      if (l3Info.colDir) {
        drawGlowingOriginLine(ctx, vp, l3Info.colDir, PALETTE.gold, 'rgba(217, 119, 6, 0.18)', {
          lineWidth: 2.6,
        })
        const cPos = worldToScreen(vp, scale(l3Info.colDir, 3.6))
        drawPillLabel(ctx, cPos.x, cPos.y + 18, '列空间 C(A)', '#B45309', '#FFFBEB')
      }

      // Faint violet N(A) through origin for visual parallelism once at least 1 pin is found
      if (l3FoundPins.length >= 1 && l3Info.nullDir) {
        drawLineThroughOrigin(ctx, vp, l3Info.nullDir, {
          color: 'rgba(124, 58, 237, 0.42)',
          lineWidth: 2,
          dash: [5, 5],
        })
        const nTag = worldToScreen(vp, scale(l3Info.nullDir, -2.9))
        drawPillLabel(ctx, nTag.x - 16, nTag.y, '零空间 N(A)', '#7C3AED', '#F5F3FF')

        // Glowing dashed solution line x_p + N(A) connecting all discovered solutions!
        drawLineThroughPoint(ctx, vp, L3_XP, l3Info.nullDir, {
          color: isL3Solved ? 'rgba(124, 58, 237, 0.22)' : 'rgba(124, 58, 237, 0.12)',
          lineWidth: 11,
        })
        drawLineThroughPoint(ctx, vp, L3_XP, l3Info.nullDir, {
          color: PALETTE.violet,
          lineWidth: isL3Solved ? 3 : 2.2,
          dash: [8, 5],
        })
        const solTag = worldToScreen(vp, {
          x: L3_XP.x - l3Info.nullDir.x * 2.5,
          y: L3_XP.y - l3Info.nullDir.y * 2.5,
        })
        drawPillLabel(
          ctx,
          solTag.x + 26,
          solTag.y,
          isL3Solved ? '✓ x = x_p + N(A)' : 'x_p + N(A)',
          '#7C3AED',
          '#F5F3FF',
        )
      }

      // Subtle spacing rings around existing pins while searching
      if (!isL3Solved) {
        for (const pin of l3AllPins) {
          drawCircle(ctx, vp, pin, L3_MIN_PIN_DIST, {
            stroke: 'rgba(124, 58, 237, 0.22)',
            lineWidth: 1.2,
            dash: [3, 4],
          })
        }
      }

      // Shift vector x_n = x - x_p when near solution line
      if (l3Err < 0.25 && dist(l3VecX, L3_XP) > 0.4) {
        const diff = sub(l3VecX, L3_XP)
        drawArrow(ctx, vp, L3_XP, l3VecX, {
          color: PALETTE.violet,
          lineWidth: 2.2,
          dashed: true,
          headSize: 8,
          label: `x_n (${fmtNum(diff.x, 1)}, ${fmtNum(diff.y, 1)})`,
          labelOffset: { x: 26, y: -6 },
        })
      }

      // Target b = (2, 1)
      drawPointTarget(ctx, vp, L3_TARGET_B, {
        color: PALETTE.gold,
        label: l3Err < 0.16 ? '✓ 命中 b = (2, 1)' : '目标 b = (2, 1)',
        hit: l3Err < 0.16 || isL3Solved,
      })

      // Output vector A*x
      drawArrow(ctx, vp, { x: 0, y: 0 }, l3Ax, {
        color: l3Err < 0.16 ? '#16A34A' : PALETTE.gold,
        lineWidth: 3.4,
        label: `A·x (${fmtNum(l3Ax.x, 1)}, ${fmtNum(l3Ax.y, 1)})`,
        labelOffset: { x: 18, y: 18 },
      })

      // Pinned solutions: x_p and discovered pins
      drawPinnedMarker(ctx, vp, L3_XP, {
        color: ACCENT,
        label: '特解 x_p (1, 0)',
        isPrimary: true,
      })
      l3FoundPins.forEach((pin, idx) => {
        drawPinnedMarker(ctx, vp, pin, {
          color: PALETTE.violet,
          label: `解 #${idx + 2} (${fmtNum(pin.x, 1)}, ${fmtNum(pin.y, 1)})`,
        })
      })

      // Draggable blue input x
      drawArrow(ctx, vp, { x: 0, y: 0 }, l3VecX, {
        color: l3Err < 0.16 ? PALETTE.violet : PALETTE.vecBlue,
        lineWidth: 3.4,
        label: `x (${fmtNum(l3VecX.x, 1)}, ${fmtNum(l3VecX.y, 1)})`,
        labelOffset: { x: -18, y: -18 },
        handle: true,
        active: activeHandleId === 'vecX',
      })

      drawOriginDot(ctx, vp)
    },
    [
      mode,
      expMat,
      expInfo,
      expVecX,
      expAx,
      expInNullSpace,
      showFiberLine,
      l1Info,
      l1VecX,
      l1Ax,
      isL1NormOk,
      isL1ZeroOk,
      isL1Solved,
      l2Mat,
      l2Basis,
      l2Info,
      l2IsCollinear,
      l2LineDir,
      isL2Solved,
      l3Info,
      l3VecX,
      l3Ax,
      l3Err,
      l3FoundPins,
      l3AllPins,
      isL3Solved,
    ],
  )

  // --- Canvas Top Overlay ---
  const canvasOverlay = useMemo(() => {
    if (mode === 'explore') {
      return (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <MatrixBadge
              matrix={expMat}
              label="A"
              extra={
                <span
                  className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-extrabold tabular-nums"
                  style={{
                    backgroundColor: '#ECFDF5',
                    color: ACCENT,
                    borderColor: '#A7F3D0',
                  }}
                >
                  rank {expInfo.rank} + nullity {expInfo.nullity} = 2
                </span>
              }
            />
            <VectorBadge vec={expVecX} label="x" color={PALETTE.vecBlue} />
            <VectorBadge
              vec={expAx}
              label="A·x"
              color={expInNullSpace ? PALETTE.violet : PALETTE.gold}
            />
          </div>
          {expInNullSpace && (
            <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full border border-[#DDD6FE] bg-[#F5F3FF]/95 px-3 py-1 text-xs font-extrabold text-[#7C3AED] shadow-xs animate-pop-in">
              <Sparkles className="h-3.5 w-3.5" />
              落在零空间内：A·x = 0！
            </div>
          )}
        </>
      )
    }

    if (mode === 'level1') {
      return (
        <div className="flex flex-wrap items-center gap-2">
          <MatrixBadge
            matrix={RANK1_MAT}
            label="A"
            extra={<span className="font-bold text-[#D97706]">rank = 1</span>}
          />
          <VectorBadge vec={l1VecX} label="x" color={PALETTE.vecBlue} />
          <VectorBadge
            vec={l1Ax}
            label="A·x"
            color={isL1ZeroOk ? '#16A34A' : PALETTE.gold}
          />
        </div>
      )
    }

    if (mode === 'level2') {
      return (
        <MatrixBadge
          matrix={l2Mat}
          label="A"
          extra={
            <span
              className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-extrabold tabular-nums"
              style={{
                backgroundColor: isL2Solved ? '#F0FDF4' : l2Info.rank === 1 ? '#FFFBEB' : '#ECFDF5',
                color: isL2Solved ? '#15803D' : l2Info.rank === 1 ? '#B45309' : ACCENT,
                borderColor: isL2Solved ? '#BBF7D0' : l2Info.rank === 1 ? '#FDE68A' : '#A7F3D0',
              }}
            >
              rank = {l2Info.rank} · det = {fmtNum(l2Det, 2)}
            </span>
          }
        />
      )
    }

    return (
      <div className="flex flex-wrap items-center gap-2">
        <MatrixBadge
          matrix={RANK1_MAT}
          label="A"
          extra={<span className="font-bold text-[#7C3AED]">已收集 {l3AllPins.length} / 3 个解</span>}
        />
        <VectorBadge vec={l3VecX} label="x" color={PALETTE.vecBlue} />
        <VectorBadge vec={l3Ax} label="A·x" color={l3Err < 0.16 ? '#16A34A' : PALETTE.gold} />
      </div>
    )
  }, [
    mode,
    expMat,
    expInfo,
    expVecX,
    expAx,
    expInNullSpace,
    l1VecX,
    l1Ax,
    isL1ZeroOk,
    l2Mat,
    l2Info,
    l2Det,
    isL2Solved,
    l3AllPins.length,
    l3VecX,
    l3Ax,
    l3Err,
  ])

  // --- 3 Progressive Levels ---
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch6-1',
      badge: '热身关',
      title: '找到零空间方向',
      goal: '保持蓝色输入 x 在虚线圈外（||x|| ≥ 1.2），拖动它让输出 A·x 归零（||A·x|| < 0.15）。',
      hint: 'A 的第一行是 [2, 1]，只需满足 2x₁ + x₂ = 0。试试把 x 拖到 (-1, 2) 或 (1, -2)。',
      successText: '点亮了整条紫色零空间 N(A)！线上任意非零输入都会被 A 压成零向量。',
      isSolved: isL1Solved,
      onReset: () => setL1VecX(L1_START_X),
      controls: (
        <div className="space-y-3">
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-[#3F3B36]">输出长度 ||A·x||</span>
              <span
                className={`font-mono text-sm font-extrabold tabular-nums ${
                  isL1ZeroOk ? 'text-[#16A34A]' : 'text-[#D97706]'
                }`}
              >
                {fmtNum(l1AxNorm, 2)} / 目标 &lt; 0.15
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#EAE2D6]">
              <div
                className="h-full rounded-full transition-all duration-100"
                style={{
                  width: `${clamp((1 - l1AxNorm / 6.5) * 100, 4, 100)}%`,
                  backgroundColor: isL1ZeroOk ? '#16A34A' : '#D97706',
                }}
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div
              className={`rounded-xl border px-3 py-2 font-bold ${
                isL1NormOk
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#FECACA] bg-[#FEF2F0] text-[#C83E2B]'
              }`}
            >
              {isL1NormOk
                ? `✓ ||x|| = ${fmtNum(l1XNorm, 2)} ≥ 1.2`
                : `○ ||x|| = ${fmtNum(l1XNorm, 2)} < 1.2`}
            </div>
            <div
              className={`rounded-xl border px-3 py-2 font-bold ${
                isL1ZeroOk
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#E6DFD3] bg-[#FAF8F4] text-[#78716C]'
              }`}
            >
              {isL1ZeroOk ? '✓ A·x ≈ (0, 0)' : '○ 输出尚未归零'}
            </div>
          </div>
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch6-2',
      badge: '实操关',
      title: '对准一维列空间',
      goal: '拖动红绿列向量 î、ĵ，把矩阵压成秩 1（两列非零共线），并让列空间 C(A) 穿过金色目标点 b = (2, 1)。',
      hint: '把红箭头 î 拖到 (2, 1)，再把绿箭头 ĵ 拖到同一条直线上，例如 (1, 0.5) 或 (-2, -1)。',
      successText: '两列共线使 rank(A) 降为 1，整个输出平面塌缩成穿过 b = (2, 1) 的一维列空间！',
      isSolved: isL2Solved,
      onReset: () => setL2Mat(L2_START_MAT),
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between rounded-xl border border-[#A7F3D0] bg-[#ECFDF5] px-3 py-2 text-xs">
            <span className="font-bold text-[#065F46]">秩-零度定理</span>
            <span className="font-mono font-extrabold text-[#059669] tabular-nums">
              rank({l2Info.rank}) + nullity({l2Info.nullity}) = 2
            </span>
          </div>

          <div className="space-y-2 text-xs">
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 font-bold ${
                l2IsCollinear
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#E6DFD3] bg-[#FAF8F4] text-[#57534E]'
              }`}
            >
              <span>{l2IsCollinear ? '✓ rank(A) = 1（两列非零共线）' : '○ 使两列非零共线 (|det| < 0.1)'}</span>
              <span className="font-mono tabular-nums">|det|={fmtNum(Math.abs(l2Det), 2)}</span>
            </div>

            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 font-bold ${
                l2HitsB && l2IsCollinear
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#E6DFD3] bg-[#FAF8F4] text-[#57534E]'
              }`}
            >
              <span>
                {l2HitsB && l2IsCollinear
                  ? '✓ 列空间 C(A) 穿过 b = (2, 1)'
                  : '○ 对准金色目标 b = (2, 1)'}
              </span>
              <span className="font-mono tabular-nums">
                距线 {Number.isFinite(l2DistToB) ? fmtNum(l2DistToB, 2) : '—'}
              </span>
            </div>
          </div>

          {(l2INorm < 0.8 || l2JNorm < 0.5) && (
            <p className="text-[11px] font-bold text-[#C83E2B]">
              提示：请保持两列都非零（||î|| ≥ 0.8 且 ||ĵ|| ≥ 0.5），不要压成零矩阵。
            </p>
          )}
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch6-3',
      badge: '脑洞关',
      title: '无穷多解：特解 + 零空间',
      goal: '已知 x_p = (1, 0) 满足 A·x = b。拖动蓝色 x 再找出 2 个相距至少 1.2 的不同解，看看所有解排成什么形状。',
      hint: '沿着零空间方向 (-1, 2) 平移特解 (1, 0)：试试拖到 (0, 2) 和 (2, -2)！',
      successText: '所有解排成一条平行于零空间的直线 x = x_p + N(A)——只要给特解加上任意零空间向量，输出 b 不变！',
      isSolved: isL3Solved,
      onReset: () => {
        setL3VecX(L3_START_X)
        setL3FoundPins([])
      },
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-xs">
            <span className="font-bold text-[#57534E]">当前输出误差 ||A·x - b||</span>
            <span
              className={`font-mono text-sm font-extrabold tabular-nums ${
                l3Err < 0.16 ? 'text-[#16A34A]' : 'text-[#2563EB]'
              }`}
            >
              {fmtNum(l3Err, 2)}
            </span>
          </div>

          {l3TooCloseHint && (
            <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-xs font-bold text-[#B45309] animate-pop-in">
              已命中 b！请再拖离已有标记点一点（距离 ≥ 1.2）以记录新解。
            </div>
          )}

          {/* Solution Pin Checklist */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-extrabold text-[#78716C]">
              <span>已发现的解（自动落钉）</span>
              <span className="font-mono text-[#7C3AED]">{l3AllPins.length} / 3</span>
            </div>

            <div className="space-y-1.5 text-xs">
              <div className="flex items-center justify-between rounded-xl border border-[#A7F3D0] bg-[#ECFDF5] px-3 py-1.5 font-bold text-[#065F46]">
                <span className="inline-flex items-center gap-1.5">
                  <MapPin className="h-3.5 w-3.5 text-[#059669]" />
                  特解 x_p（已标出）
                </span>
                <span className="font-mono">(1, 0)</span>
              </div>

              {[0, 1].map((idx) => {
                const pin = l3FoundPins[idx]
                return (
                  <div
                    key={idx}
                    className={`flex items-center justify-between rounded-xl border px-3 py-1.5 font-bold ${
                      pin
                        ? 'border-[#DDD6FE] bg-[#F5F3FF] text-[#6D28D9]'
                        : 'border-[#E6DFD3] bg-[#FAF8F4] text-[#8B857C]'
                    }`}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      {pin ? (
                        <CheckCircle2 className="h-3.5 w-3.5 text-[#7C3AED]" />
                      ) : (
                        <span className="inline-block h-3.5 w-3.5 rounded-full border-2 border-[#D6CEC0]" />
                      )}
                      新解 #{idx + 2}
                    </span>
                    <span className="font-mono tabular-nums">
                      {pin ? `(${fmtNum(pin.x, 1)}, ${fmtNum(pin.y, 1)})` : '待探索'}
                    </span>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      ),
    },
  ]

  return (
    <ChapterLayout
      chapterId={6}
      mode={mode}
      onModeChange={handleModeChange}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            矩阵 A 所有可能输出组成的区域叫<strong>列空间 C(A)</strong>，其维度就是<strong>秩 (rank)</strong>；所有被压成零向量的输入组成<strong>零空间 N(A)</strong>。
          </p>
          <p>
            切换矩阵预设并拖动蓝色 <b>x</b>，观察输出落在哪里、哪些输入会归零，以及 <MathFormula tex="\operatorname{rank} + \operatorname{nullity} = 2" /> 如何始终成立。
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-3.5">
          {/* Matrix Presets */}
          <div className="space-y-1.5">
            <div className="text-xs font-extrabold text-[#57534E]">矩阵预设</div>
            <div className="flex flex-wrap gap-1.5">
              {EXPLORE_PRESETS.map((p) => (
                <button
                  key={p.id}
                  onClick={() => animateExploreMat(expMat, p.mat)}
                  className="rounded-xl border border-[#E6DFD3] bg-[#FAF8F4] px-2.5 py-1.5 text-xs font-bold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#FFFDF9] cursor-pointer"
                >
                  <span
                    className="mr-1.5 inline-block h-2 w-2 rounded-full"
                    style={{ backgroundColor: p.accent }}
                  />
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {/* Live Rank-Nullity Theorem Card */}
          <div className="rounded-xl border border-[#A7F3D0] bg-[#ECFDF5] p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-extrabold text-[#065F46]">秩-零度定理</span>
              <span
                className="rounded-full bg-white px-2.5 py-0.5 font-mono text-xs font-extrabold tabular-nums shadow-2xs"
                style={{ color: ACCENT }}
              >
                {expInfo.rank} + {expInfo.nullity} = 2
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-2.5 py-1.5">
                <div className="font-extrabold text-[#B45309]">列空间 C(A)</div>
                <div className="mt-0.5 font-semibold text-[#92400E]">
                  {expInfo.rank === 2
                    ? 'rank = 2 · 整个平面 ℝ²'
                    : expInfo.rank === 1
                      ? 'rank = 1 · 橙色直线'
                      : 'rank = 0 · 仅原点 {0}'}
                </div>
              </div>

              <div className="rounded-lg border border-[#DDD6FE] bg-[#F5F3FF] px-2.5 py-1.5">
                <div className="font-extrabold text-[#6D28D9]">零空间 N(A)</div>
                <div className="mt-0.5 font-semibold text-[#5B21B6]">
                  {expInfo.nullity === 0
                    ? 'nullity = 0 · 仅原点 {0}'
                    : expInfo.nullity === 1
                      ? 'nullity = 1 · 紫色直线'
                      : 'nullity = 2 · 整个平面 ℝ²'}
                </div>
              </div>
            </div>
          </div>

          {/* Equivalent-output fiber line toggle (when rank = 1) */}
          {expInfo.rank === 1 && (
            <button
              onClick={() => setShowFiberLine((v) => !v)}
              className={`flex w-full items-center justify-between rounded-xl border px-3 py-2 text-xs font-bold transition cursor-pointer ${
                showFiberLine
                  ? 'border-[#DDD6FE] bg-[#F5F3FF] text-[#6D28D9]'
                  : 'border-[#E6DFD3] bg-[#FAF8F4] text-[#57534E]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                {showFiberLine ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                显示平行解线 x + N(A)
              </span>
              <span className="text-[11px] opacity-80">{showFiberLine ? '开启' : '隐藏'}</span>
            </button>
          )}

          {/* Matrix Column Sliders */}
          <div className="grid grid-cols-2 gap-2.5">
            <div className="space-y-2 rounded-xl border border-[#FECACA] bg-[#FEF2F0]/50 p-2.5">
              <div className="text-[11px] font-extrabold text-[#E85D4A]">第 1 列 (a, b)</div>
              <WarmSlider
                label="a"
                value={expMat.a}
                min={-2}
                max={2}
                step={0.5}
                color="#E85D4A"
                onChange={(v) => {
                  cancelExploreAnim()
                  setExpMat((m) => ({ ...m, a: v }))
                }}
              />
              <WarmSlider
                label="b"
                value={expMat.b}
                min={-2}
                max={2}
                step={0.5}
                color="#E85D4A"
                onChange={(v) => {
                  cancelExploreAnim()
                  setExpMat((m) => ({ ...m, b: v }))
                }}
              />
            </div>

            <div className="space-y-2 rounded-xl border border-[#BBF7D0] bg-[#F0FDF4]/50 p-2.5">
              <div className="text-[11px] font-extrabold text-[#16A34A]">第 2 列 (c, d)</div>
              <WarmSlider
                label="c"
                value={expMat.c}
                min={-2}
                max={2}
                step={0.5}
                color="#16A34A"
                onChange={(v) => {
                  cancelExploreAnim()
                  setExpMat((m) => ({ ...m, c: v }))
                }}
              />
              <WarmSlider
                label="d"
                value={expMat.d}
                min={-2}
                max={2}
                step={0.5}
                color="#16A34A"
                onChange={(v) => {
                  cancelExploreAnim()
                  setExpMat((m) => ({ ...m, d: v }))
                }}
              />
            </div>
          </div>

          <div className="flex items-center justify-between text-[11px] text-[#78716C]">
            <span>沿着紫色虚线拖动 x，看输出如何归零</span>
            <button
              onClick={() => {
                animateExploreMat(expMat, RANK1_MAT)
                setExpVecX({ x: 1, y: 1 })
              }}
              className="inline-flex items-center gap-1 font-bold text-[#57534E] hover:text-[#1F1D1A] cursor-pointer"
            >
              <RotateCcw className="h-3 w-3" />
              重置
            </button>
          </div>
        </div>
      }
      formulaContent={
        <div className="space-y-2">
          <p>
            <strong>列空间</strong>是所有可达输出的集合，其维度为<strong>秩</strong>；<strong>零空间</strong>是被映为零向量的输入集合：
          </p>
          <MathFormula
            block
            tex="\textcolor{#D97706}{C(A)} = \{A\vec{x}\},\quad \textcolor{#7C3AED}{N(A)} = \{\vec{x} \mid A\vec{x}=\vec{0}\}"
          />
          <p>
            对任意 <MathFormula tex="m \times n" /> 矩阵，<strong>秩-零度定理</strong>刻画了「保留维度 + 损失维度 = 输入总维度」：
          </p>
          <MathFormula
            block
            tex="\textcolor{#059669}{\operatorname{rank}(A)} + \textcolor{#7C3AED}{\operatorname{nullity}(A)} = n \quad (2\times 2\text{ 中 } n=2)"
          />
          <p>
            当 <MathFormula tex="\vec{b} \in C(A)" /> 时，方程 <MathFormula tex="A\vec{x}=\vec{b}" /> 的全部解由一个特解平移整个零空间得到：
          </p>
          <MathFormula
            block
            tex="\vec{x} = \textcolor{#059669}{\vec{x}_p} + \textcolor{#7C3AED}{\vec{x}_n},\quad \textcolor{#7C3AED}{\vec{x}_n \in N(A)}"
          />
        </div>
      }
      applicationNote={
        <p>
          <strong>低秩微调（LoRA）</strong>利用低秩矩阵压缩大模型参数；<strong>特征工程</strong>用矩阵秩识别冗余线性相关列；<strong>机械臂逆运动学</strong>则在零空间内调节冗余关节，在不改变末端位置的前提下避开障碍。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={mode === 'level1' ? 5.6 : 4.8}
          handles={handles}
          onDragHandle={handleDragHandle}
          render={renderCanvas}
          overlay={canvasOverlay}
          hint={
            mode === 'explore'
              ? '拖拽蓝色输入 x，观察它在列空间 C(A) 与零空间 N(A) 上的表现'
              : mode === 'level1'
                ? '在虚线圈外拖动蓝色 x，让橙色输出 A·x 缩回原点 (0, 0)'
                : mode === 'level2'
                  ? '拖动红绿列向量 î、ĵ 使它们共线，并让橙色列空间穿过 b = (2, 1)'
                  : '拖动蓝色 x 寻找 2 个不同于 x_p 的新解，让 A·x 命中 b = (2, 1)'
          }
        />
      }
    />
  )
}
