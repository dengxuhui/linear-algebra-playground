import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CheckCircle2,
  Grid2x2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  TrendingUp,
} from 'lucide-react'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { MatrixBadge, VectorBadge } from '../components/MatrixBadge'
import { WarmSlider } from '../components/WarmSlider'
import { CanvasStage, type DragHandle } from '../engine/CanvasStage'
import {
  PALETTE,
  clearPaper,
  drawArrow,
  drawCircle,
  drawLineThroughOrigin,
  drawOriginDot,
  drawPillLabel,
  drawPolygon,
  drawStaticGrid,
  drawTransformedGrid,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  add,
  clamp,
  cross,
  dist,
  dot,
  fmtNum,
  invMat,
  len,
  lerp,
  lerpVec,
  matFromBasis,
  mulMat,
  normalize,
  projectOnto,
  scale,
  snapVecIfClose,
  sub,
  transpose,
  type Mat2,
  type Vec2,
} from '../math/vec2'

interface Ch8OrthoLeastSqProps {
  onNavigate: (route: string) => void
}

type ExploreTab = 'gs' | 'ls'

const ACCENT_INDIGO = '#4F46E5'

// Explore Tab 1 (Gram-Schmidt) presets
const GS_INIT_U: Vec2 = { x: 2.4, y: 0.8 }
const GS_INIT_V: Vec2 = { x: 1.5, y: 2.6 }

const GS_PRESETS: Array<{ label: string; u: Vec2; v: Vec2 }> = [
  { label: '经典斜交', u: { x: 2.4, y: 0.8 }, v: { x: 1.5, y: 2.6 } },
  { label: '锐角紧贴', u: { x: 2.6, y: 0.6 }, v: { x: 2.2, y: 1.8 } },
  { label: '钝角斜交', u: { x: 2.2, y: 1.0 }, v: { x: -2.0, y: 1.6 } },
  { label: '重置', u: GS_INIT_U, v: GS_INIT_V },
]

// Explore Tab 2 (Least Squares) presets
const LS_PRESETS: Record<string, { label: string; points: Vec2[] }> = {
  linear: {
    label: '线性数据',
    points: [
      { x: -2.5, y: -1.6 },
      { x: -1.2, y: -0.3 },
      { x: 0.2, y: 0.8 },
      { x: 1.5, y: 1.4 },
      { x: 2.6, y: 2.7 },
    ],
  },
  outlier: {
    label: '含离群点',
    points: [
      { x: -2.6, y: -1.5 },
      { x: -1.2, y: -0.4 },
      { x: 0.2, y: 0.7 },
      { x: 1.5, y: 1.6 },
      { x: 2.6, y: -1.8 },
    ],
  },
  negative: {
    label: '负相关数据',
    points: [
      { x: -2.5, y: 2.4 },
      { x: -1.2, y: 1.3 },
      { x: 0.1, y: 0.4 },
      { x: 1.4, y: -0.8 },
      { x: 2.6, y: -2.0 },
    ],
  },
}

const LS_INIT_K = 0.35
const LS_INIT_B = -0.4

// Level 1 constants: u = (2, 1), v = (1, 3), exact t = (u·v)/(u·u) = 5/5 = 1
const LV1_U: Vec2 = { x: 2, y: 1 }
const LV1_V: Vec2 = { x: 1, y: 3 }
const LV1_T_INIT = 0

// Level 2 constants: q1 = (0.6, 0.8), unit length; initial q2 starts UNSOLVED
const LV2_Q1: Vec2 = { x: 0.6, y: 0.8 }
const LV2_Q2_INIT: Vec2 = { x: 1.6, y: 1.2 }

// Level 3 constants: exact OLS line is y = 0.8x + 0.5 (SSE* = 2.24)
// Check: sum(x)=0, sum(x^2)=10, sum(y)=2.5 => b*=0.5, sum(xy)=8.0 => k*=0.8
const LV3_POINTS: Vec2[] = [
  { x: -2, y: -0.7 },
  { x: -1, y: -1.1 },
  { x: 0, y: 1.3 },
  { x: 1, y: 0.5 },
  { x: 2, y: 2.5 },
]
const LV3_K_INIT = -0.2
const LV3_B_INIT = -0.8

function clampWorld(v: Vec2, limit = 3.8): Vec2 {
  return { x: clamp(v.x, -limit, limit), y: clamp(v.y, -limit, limit) }
}

/** Exact analytic 2D ordinary least squares via normal equations A^T A x = A^T b */
function solveLeastSquares(points: Vec2[]): { k: number; b: number; sse: number } {
  const n = points.length
  if (n === 0) return { k: 0, b: 0, sse: 0 }
  let sumX = 0
  let sumY = 0
  let sumXX = 0
  let sumXY = 0
  for (const p of points) {
    sumX += p.x
    sumY += p.y
    sumXX += p.x * p.x
    sumXY += p.x * p.y
  }
  const denom = n * sumXX - sumX * sumX
  const k = Math.abs(denom) > 1e-8 ? (n * sumXY - sumX * sumY) / denom : 0
  const b = (sumY - k * sumX) / n
  const sse = computeSSE(points, k, b)
  return { k, b, sse }
}

function computeSSE(points: Vec2[], k: number, b: number): number {
  let total = 0
  for (const p of points) {
    const e = p.y - (k * p.x + b)
    total += e * e
  }
  return total
}

function getGsStageMeta(step: number): { index: 0 | 1 | 2 | 3; badge: string; desc: string; color: string } {
  if (step < 0.1) {
    return {
      index: 0,
      badge: '0 · 原始斜交基 u, v',
      desc: '两根基向量既不垂直也不是单位长度，点积 u·v ≠ 0。',
      color: '#57534E',
    }
  }
  if (step <= 1.05) {
    return {
      index: 1,
      badge: '1 · 减去投影 v⊥ = v − projᵤ(v)',
      desc: '剥离 v 中沿着 u 方向的金色投影分量，把 v 掰直为与 u 垂直的 v⊥。',
      color: '#D97706',
    }
  }
  if (step <= 2.05) {
    return {
      index: 2,
      badge: '2 · 单位归一化 q₁, q₂',
      desc: '把 u 和 v⊥ 各自除以自身长度，落在单位圆上，得到标准正交基。',
      color: '#16A34A',
    }
  }
  return {
    index: 3,
    badge: '3 · 验证正交矩阵 Q = [q₁, q₂]',
    desc: '标准正交列组成正交矩阵 Q：保持长度与直角，且 QᵀQ = I、Q⁻¹ = Qᵀ。',
    color: ACCENT_INDIGO,
  }
}

/** Draw right-angle square at a corner vertex given two edge directions */
function drawRightAngleCorner(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  vertex: Vec2,
  dirA: Vec2,
  dirB: Vec2,
  sizeWorld = 0.24,
  color: string = ACCENT_INDIGO,
  filled = true,
) {
  const a = normalize(dirA)
  const b = normalize(dirB)
  if (len(a) < 0.5 || len(b) < 0.5) return

  const p1 = worldToScreen(vp, add(vertex, scale(a, sizeWorld)))
  const p2 = worldToScreen(vp, add(add(vertex, scale(a, sizeWorld)), scale(b, sizeWorld)))
  const p3 = worldToScreen(vp, add(vertex, scale(b, sizeWorld)))
  const vSc = worldToScreen(vp, vertex)

  ctx.save()
  if (filled) {
    ctx.beginPath()
    ctx.moveTo(vSc.x, vSc.y)
    ctx.lineTo(p1.x, p1.y)
    ctx.lineTo(p2.x, p2.y)
    ctx.lineTo(p3.x, p3.y)
    ctx.closePath()
    ctx.fillStyle = `${color}26`
    ctx.fill()
  }
  ctx.beginPath()
  ctx.moveTo(p1.x, p1.y)
  ctx.lineTo(p2.x, p2.y)
  ctx.lineTo(p3.x, p3.y)
  ctx.strokeStyle = color
  ctx.lineWidth = 2
  ctx.stroke()
  ctx.restore()
}

/** Draw an affine line y = k*x + b across the visible canvas */
function drawRegressionLine(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  k: number,
  b: number,
  opts: { color: string; lineWidth?: number; dash?: number[]; label?: string },
) {
  const xSpan = Math.ceil(vp.width / vp.scale / 2) + 2
  const p1 = worldToScreen(vp, { x: -xSpan, y: k * -xSpan + b })
  const p2 = worldToScreen(vp, { x: xSpan, y: k * xSpan + b })

  ctx.save()
  ctx.beginPath()
  ctx.moveTo(p1.x, p1.y)
  ctx.lineTo(p2.x, p2.y)
  ctx.strokeStyle = opts.color
  ctx.lineWidth = opts.lineWidth ?? 3
  if (opts.dash) ctx.setLineDash(opts.dash)
  ctx.stroke()
  ctx.restore()

  if (opts.label) {
    const lxWorld = 2.65
    const lyWorld = k * lxWorld + b
    const sc = worldToScreen(vp, { x: lxWorld, y: lyWorld })
    const clampedX = clamp(sc.x, 86, vp.width - 86)
    const clampedY = clamp(sc.y - 20, 56, vp.height - 46)
    drawPillLabel(ctx, clampedX, clampedY, opts.label, opts.color, '#FFFDF9')
  }
}

/** Draw scatter plot, vertical residual lines, and optional squared-error blocks */
function drawLeastSquaresScene(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  points: Vec2[],
  k: number,
  b: number,
  opts: {
    showSquares: boolean
    draggable: boolean
    activeHandleId: string | null
    lineColor?: string
  },
) {
  const lineColor = opts.lineColor ?? ACCENT_INDIGO

  // 1. Residual squared-error blocks (behind line & dots for clarity)
  if (opts.showSquares) {
    for (const p of points) {
      const yHat = k * p.x + b
      const e = p.y - yHat
      const side = Math.abs(e)
      if (side < 0.03) continue
      const dir = p.x > 1.8 ? -1 : 1
      const corners: Vec2[] = [
        { x: p.x, y: yHat },
        { x: p.x, y: p.y },
        { x: p.x + dir * side, y: p.y },
        { x: p.x + dir * side, y: yHat },
      ]
      drawPolygon(ctx, vp, corners, {
        fill: 'rgba(232, 93, 74, 0.17)',
        stroke: 'rgba(232, 93, 74, 0.58)',
        lineWidth: 1.4,
      })
    }
  }

  // 2. Candidate regression line
  const sign = b >= 0 ? '+' : '−'
  const lineLabel = `y = ${fmtNum(k, 2)}x ${sign} ${fmtNum(Math.abs(b), 2)}`
  drawRegressionLine(ctx, vp, k, b, {
    color: lineColor,
    lineWidth: 3.2,
    label: lineLabel,
  })

  // 3. Vertical residual segments + foot dots
  ctx.save()
  for (const p of points) {
    const yHat = k * p.x + b
    const pSc = worldToScreen(vp, p)
    const qSc = worldToScreen(vp, { x: p.x, y: yHat })

    if (Math.abs(p.y - yHat) > 0.02) {
      ctx.beginPath()
      ctx.moveTo(qSc.x, qSc.y)
      ctx.lineTo(pSc.x, pSc.y)
      ctx.strokeStyle = PALETTE.iHat
      ctx.lineWidth = 2.2
      ctx.setLineDash([4, 3])
      ctx.stroke()
      ctx.setLineDash([])

      // Foot dot on regression line
      ctx.beginPath()
      ctx.arc(qSc.x, qSc.y, 3.2, 0, Math.PI * 2)
      ctx.fillStyle = lineColor
      ctx.fill()
    }
  }
  ctx.restore()

  // 4. Data points
  points.forEach((p, idx) => {
    const sc = worldToScreen(vp, p)
    const isActive = opts.activeHandleId === `pt-${idx}`
    ctx.save()
    if (opts.draggable && isActive) {
      ctx.beginPath()
      ctx.arc(sc.x, sc.y, 16, 0, Math.PI * 2)
      ctx.fillStyle = 'rgba(79, 70, 229, 0.18)'
      ctx.fill()
    }
    ctx.beginPath()
    ctx.arc(sc.x, sc.y, opts.draggable ? (isActive ? 8.5 : 7) : 6.2, 0, Math.PI * 2)
    ctx.fillStyle = opts.draggable ? '#FFFDF9' : '#1F1D1A'
    ctx.fill()
    ctx.lineWidth = opts.draggable ? 3 : 2.2
    ctx.strokeStyle = opts.draggable ? (isActive ? ACCENT_INDIGO : '#1F1D1A') : '#FFFDF9'
    ctx.stroke()

    if (opts.draggable) {
      ctx.beginPath()
      ctx.arc(sc.x, sc.y, 2.8, 0, Math.PI * 2)
      ctx.fillStyle = isActive ? ACCENT_INDIGO : '#1F1D1A'
      ctx.fill()
    }
    ctx.restore()
  })
}

export const Ch8OrthoLeastSq: React.FC<Ch8OrthoLeastSqProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')
  const [exploreTab, setExploreTab] = useState<ExploreTab>('gs')

  // Explore Tab 1: Gram-Schmidt state
  const [gsU, setGsU] = useState<Vec2>(GS_INIT_U)
  const [gsV, setGsV] = useState<Vec2>(GS_INIT_V)
  const [gsStep, setGsStep] = useState<number>(0)
  const [gsPlaying, setGsPlaying] = useState<boolean>(false)

  // Explore Tab 2: Least Squares state
  const [lsPoints, setLsPoints] = useState<Vec2[]>(() =>
    LS_PRESETS.linear.points.map((p) => ({ ...p })),
  )
  const [lsK, setLsK] = useState<number>(LS_INIT_K)
  const [lsB, setLsB] = useState<number>(LS_INIT_B)
  const [lsShowSquares, setLsShowSquares] = useState<boolean>(true)

  // Level states (all start UNSOLVED)
  const [lv1T, setLv1T] = useState<number>(LV1_T_INIT)
  const [lv2Q2, setLv2Q2] = useState<Vec2>(LV2_Q2_INIT)
  const [lv3K, setLv3K] = useState<number>(LV3_K_INIT)
  const [lv3B, setLv3B] = useState<number>(LV3_B_INIT)
  const [lv3ShowSquares, setLv3ShowSquares] = useState<boolean>(true)

  // Smooth transition animation ref (for presets & optimal-fit alignment)
  const animRef = useRef<number | null>(null)
  const cancelAnim = useCallback(() => {
    if (animRef.current !== null) {
      cancelAnimationFrame(animRef.current)
      animRef.current = null
    }
  }, [])

  useEffect(() => cancelAnim, [cancelAnim])

  // Play/Pause timeline loop for Gram-Schmidt step scrubber
  useEffect(() => {
    if (!gsPlaying || mode !== 'explore' || exploreTab !== 'gs') return
    let rafId = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      setGsStep((prev) => {
        const next = prev + dt * 0.65
        if (next >= 3) {
          setGsPlaying(false)
          return 3
        }
        return next
      })
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [gsPlaying, mode, exploreTab])

  const animateGsPreset = useCallback(
    (targetU: Vec2, targetV: Vec2) => {
      cancelAnim()
      const startU = { ...gsU }
      const startV = { ...gsV }
      const t0 = performance.now()
      const duration = 260
      const step = (now: number) => {
        const p = Math.min(1, (now - t0) / duration)
        const ease = 1 - (1 - p) ** 3
        setGsU(lerpVec(startU, targetU, ease))
        setGsV(lerpVec(startV, targetV, ease))
        if (p < 1) {
          animRef.current = requestAnimationFrame(step)
        } else {
          animRef.current = null
        }
      }
      animRef.current = requestAnimationFrame(step)
    },
    [cancelAnim, gsU, gsV],
  )

  // Gram-Schmidt derived math
  const gsMath = useMemo(() => {
    const { proj } = projectOnto(gsV, gsU)
    const vPerp = sub(gsV, proj)
    const isCollinear = Math.abs(cross(gsU, gsV)) < 0.08 || len(vPerp) < 0.08
    const q1 = normalize(gsU)
    const q2 = isCollinear ? { x: -q1.y, y: q1.x } : normalize(vPerp)

    let curU: Vec2
    let curV: Vec2
    if (gsStep <= 1) {
      curU = gsU
      curV = lerpVec(gsV, vPerp, gsStep)
    } else if (gsStep <= 2) {
      const t = gsStep - 1
      curU = lerpVec(gsU, q1, t)
      curV = lerpVec(vPerp, q2, t)
    } else {
      curU = q1
      curV = q2
    }

    const curMat: Mat2 = matFromBasis(curU, curV)
    const curGram: Mat2 = mulMat(transpose(curMat), curMat)
    const Q: Mat2 = matFromBasis(q1, q2)
    const QT: Mat2 = transpose(Q)
    const QInv: Mat2 = invMat(Q) ?? QT
    const QTQ: Mat2 = mulMat(QT, Q)

    return { proj, vPerp, isCollinear, q1, q2, curU, curV, curMat, curGram, Q, QT, QInv, QTQ }
  }, [gsU, gsV, gsStep])

  // Explore Least Squares derived math
  const lsOpt = useMemo(() => solveLeastSquares(lsPoints), [lsPoints])
  const lsSSE = useMemo(() => computeSSE(lsPoints, lsK, lsB), [lsPoints, lsK, lsB])

  const animateToLeastSquaresOpt = useCallback(() => {
    cancelAnim()
    const startK = lsK
    const startB = lsB
    const targetK = lsOpt.k
    const targetB = lsOpt.b
    const t0 = performance.now()
    const duration = 420
    const step = (now: number) => {
      const p = Math.min(1, (now - t0) / duration)
      const ease = 1 - (1 - p) ** 3
      setLsK(lerp(startK, targetK, ease))
      setLsB(lerp(startB, targetB, ease))
      if (p < 1) {
        animRef.current = requestAnimationFrame(step)
      } else {
        animRef.current = null
      }
    }
    animRef.current = requestAnimationFrame(step)
  }, [cancelAnim, lsK, lsB, lsOpt])

  // Level 1 math
  const lv1VPrime = useMemo(() => sub(LV1_V, scale(LV1_U, lv1T)), [lv1T])
  const lv1Dot = dot(LV1_U, lv1VPrime)
  const lv1Solved = Math.abs(lv1Dot) < 0.12

  // Level 2 math
  const lv2Dot = dot(LV2_Q1, lv2Q2)
  const lv2Norm = len(lv2Q2)
  const lv2Q: Mat2 = useMemo(() => matFromBasis(LV2_Q1, lv2Q2), [lv2Q2])
  const lv2QTQ: Mat2 = useMemo(() => mulMat(transpose(lv2Q), lv2Q), [lv2Q])
  const lv2OrthoOk = Math.abs(lv2Dot) < 0.08
  const lv2UnitOk = Math.abs(lv2Norm - 1) < 0.08
  const lv2Solved = lv2OrthoOk && lv2UnitOk

  // Level 3 math
  const lv3Opt = useMemo(() => solveLeastSquares(LV3_POINTS), [])
  const lv3SSE = useMemo(() => computeSSE(LV3_POINTS, lv3K, lv3B), [lv3K, lv3B])
  const lv3TargetSSE = lv3Opt.sse * 1.05
  const lv3Solved =
    lv3SSE <= lv3TargetSSE &&
    Math.abs(lv3K - lv3Opt.k) < 0.12 &&
    Math.abs(lv3B - lv3Opt.b) < 0.15

  // Canvas drag handles per active mode
  const handles: DragHandle[] = useMemo(() => {
    if (mode === 'explore') {
      if (exploreTab === 'gs') {
        return [
          { id: 'gs-u', pos: gsU, hitRadiusPx: 26 },
          { id: 'gs-v', pos: gsV, hitRadiusPx: 26 },
        ]
      }
      return lsPoints.map((p, idx) => ({
        id: `pt-${idx}`,
        pos: p,
        hitRadiusPx: 24,
      }))
    }
    if (mode === 'level1') {
      return [{ id: 'lv1-vp', pos: lv1VPrime, hitRadiusPx: 28 }]
    }
    if (mode === 'level2') {
      return [{ id: 'lv2-q2', pos: lv2Q2, hitRadiusPx: 28 }]
    }
    return []
  }, [mode, exploreTab, gsU, gsV, lsPoints, lv1VPrime, lv2Q2])

  const handleDrag = useCallback(
    (id: string, worldPos: Vec2) => {
      cancelAnim()
      const clamped = clampWorld(worldPos, 3.8)
      if (mode === 'explore' && exploreTab === 'gs') {
        const snapped = snapVecIfClose(clamped, 0.2, 0.06)
        if (id === 'gs-u') {
          if (len(snapped) >= 0.45) setGsU(snapped)
        } else if (id === 'gs-v') {
          if (len(snapped) >= 0.45) setGsV(snapped)
        }
        return
      }
      if (mode === 'explore' && exploreTab === 'ls' && id.startsWith('pt-')) {
        const idx = Number(id.slice(3))
        if (!Number.isNaN(idx)) {
          const snapped = snapVecIfClose(clamped, 0.1, 0.03)
          setLsPoints((prev) => prev.map((pt, i) => (i === idx ? snapped : pt)))
        }
        return
      }
      if (mode === 'level1' && id === 'lv1-vp') {
        // Project dragged pointer onto the slide track v - t*u
        const tRaw = dot(sub(LV1_V, worldPos), LV1_U) / dot(LV1_U, LV1_U)
        const tClamped = clamp(Math.round(tRaw * 100) / 100, -1, 2.5)
        setLv1T(tClamped)
        return
      }
      if (mode === 'level2' && id === 'lv2-q2') {
        const snapped = snapVecIfClose(clamped, 0.1, 0.035)
        setLv2Q2(snapped)
      }
    },
    [cancelAnim, mode, exploreTab],
  )

  // Canvas Renderer
  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp, { showNumbers: true })

      // --- Explore Tab 1: Gram-Schmidt ---
      if (mode === 'explore' && exploreTab === 'gs') {
        const { proj, vPerp, isCollinear, curU, curV, Q } = gsMath

        // Stage 3: subtle orthonormal grid & rigid unit square
        if (!isCollinear && gsStep > 2) {
          const alpha3 = clamp(gsStep - 2, 0, 1)
          drawTransformedGrid(ctx, vp, Q, {
            color: `rgba(79, 70, 229, ${(0.16 * alpha3).toFixed(3)})`,
            axisColor: `rgba(79, 70, 229, ${(0.34 * alpha3).toFixed(3)})`,
          })
          drawPolygon(
            ctx,
            vp,
            [
              { x: 0, y: 0 },
              gsMath.q1,
              add(gsMath.q1, gsMath.q2),
              gsMath.q2,
            ],
            {
              fill: `rgba(79, 70, 229, ${(0.14 * alpha3).toFixed(3)})`,
              stroke: `rgba(79, 70, 229, ${(0.55 * alpha3).toFixed(3)})`,
              lineWidth: 1.8,
            },
          )
        }

        // Dashed infinite axis along u
        drawLineThroughOrigin(ctx, vp, gsU, {
          color: 'rgba(232, 93, 74, 0.28)',
          lineWidth: 1.6,
          dash: [6, 5],
        })

        // Stage 2..3: reference unit circle
        if (gsStep > 1) {
          const circleAlpha = clamp(gsStep - 1, 0, 1)
          drawCircle(ctx, vp, { x: 0, y: 0 }, 1, {
            fill: `rgba(79, 70, 229, ${(0.04 * circleAlpha).toFixed(3)})`,
            stroke: `rgba(79, 70, 229, ${(0.58 * circleAlpha).toFixed(3)})`,
            lineWidth: 1.8,
            dash: [5, 4],
          })
          if (circleAlpha > 0.45) {
            const cLabel = worldToScreen(vp, { x: 0, y: -1.25 })
            drawPillLabel(ctx, cLabel.x, cLabel.y, '单位圆 r = 1', ACCENT_INDIGO, '#EEF2FF')
          }
        }

        // Projection visuals (shown across stage 0..1.6)
        if (gsStep < 1.8 && len(proj) > 0.06) {
          const pAlpha = gsStep <= 1 ? 1 : clamp(1 - (gsStep - 1) / 0.8, 0, 1)
          ctx.save()
          ctx.globalAlpha = pAlpha

          const vSc = worldToScreen(vp, gsV)
          const pSc = worldToScreen(vp, proj)
          const vpSc = worldToScreen(vp, vPerp)

          // Perpendicular drop-line from v to proj_u(v)
          if (dist(gsV, proj) > 0.1) {
            ctx.beginPath()
            ctx.moveTo(vSc.x, vSc.y)
            ctx.lineTo(pSc.x, pSc.y)
            ctx.strokeStyle = 'rgba(217, 119, 6, 0.7)'
            ctx.lineWidth = 1.8
            ctx.setLineDash([5, 4])
            ctx.stroke()
            ctx.setLineDash([])

            const alongAxis = scale(normalize(gsU), dot(gsV, gsU) >= 0 ? -1 : 1)
            drawRightAngleCorner(ctx, vp, proj, alongAxis, sub(gsV, proj), 0.2, PALETTE.gold, false)
          }

          // Slide path from v to v_perp
          if (gsStep > 0.04) {
            ctx.beginPath()
            ctx.moveTo(vSc.x, vSc.y)
            ctx.lineTo(vpSc.x, vpSc.y)
            ctx.strokeStyle = 'rgba(79, 70, 229, 0.45)'
            ctx.lineWidth = 1.6
            ctx.setLineDash([4, 4])
            ctx.stroke()
            ctx.setLineDash([])
          }

          // Golden projection vector proj_u(v)
          drawArrow(ctx, vp, { x: 0, y: 0 }, proj, {
            color: PALETTE.gold,
            lineWidth: 4,
            headSize: 10,
            label: 'projᵤ(v)',
            labelOffset: { x: 0, y: 20 },
          })

          ctx.restore()
        }

        // Ghost original u & v when transformed (so user can always drag them!)
        if (gsStep > 0.08) {
          ctx.save()
          ctx.globalAlpha = 0.35
          drawArrow(ctx, vp, { x: 0, y: 0 }, gsV, {
            color: PALETTE.jHat,
            lineWidth: 2,
            dashed: true,
            headSize: 8,
            label: '原 v',
            labelOffset: { x: 18, y: -12 },
          })
          if (gsStep > 1.08) {
            drawArrow(ctx, vp, { x: 0, y: 0 }, gsU, {
              color: PALETTE.iHat,
              lineWidth: 2,
              dashed: true,
              headSize: 8,
              label: '原 u',
              labelOffset: { x: 18, y: 14 },
            })
            if (!isCollinear) {
              drawArrow(ctx, vp, { x: 0, y: 0 }, vPerp, {
                color: PALETTE.jHat,
                lineWidth: 1.6,
                dashed: true,
                headSize: 7,
              })
            }
          }
          ctx.restore()
        }

        // Right-angle square at origin once orthogonalized
        if (!isCollinear && gsStep >= 0.92) {
          drawRightAngleCorner(
            ctx,
            vp,
            { x: 0, y: 0 },
            curU,
            curV,
            gsStep > 1.5 ? 0.24 : 0.32,
            ACCENT_INDIGO,
            true,
          )
        }

        // Active basis arrows
        const uLabel = gsStep >= 1.5 ? 'q₁' : 'u'
        const vLabel = gsStep >= 1.5 ? 'q₂' : gsStep >= 0.5 ? 'v⊥' : 'v'

        drawArrow(ctx, vp, { x: 0, y: 0 }, curU, {
          color: PALETTE.iHat,
          lineWidth: 3.6,
          label: uLabel,
          labelOffset: { x: 16, y: 16 },
          handle: gsStep < 0.15,
          active: activeHandleId === 'gs-u',
        })
        if (!isCollinear || gsStep < 0.95) {
          drawArrow(ctx, vp, { x: 0, y: 0 }, curV, {
            color: PALETTE.jHat,
            lineWidth: 3.6,
            label: vLabel,
            labelOffset: { x: -16, y: -16 },
            handle: gsStep < 0.15,
            active: activeHandleId === 'gs-v',
          })
        }

        // Always draw crisp draggable handles at original u and v when step >= 0.15
        if (gsStep >= 0.15) {
          const drawGhostHandle = (pos: Vec2, color: string, isActive: boolean) => {
            const sc = worldToScreen(vp, pos)
            ctx.save()
            if (isActive) {
              ctx.beginPath()
              ctx.arc(sc.x, sc.y, 16, 0, Math.PI * 2)
              ctx.fillStyle = `${color}22`
              ctx.fill()
            }
            ctx.beginPath()
            ctx.arc(sc.x, sc.y, isActive ? 8.5 : 7, 0, Math.PI * 2)
            ctx.fillStyle = '#FFFDF9'
            ctx.fill()
            ctx.lineWidth = 2.5
            ctx.strokeStyle = color
            ctx.stroke()
            ctx.restore()
          }
          drawGhostHandle(gsU, PALETTE.iHat, activeHandleId === 'gs-u')
          drawGhostHandle(gsV, PALETTE.jHat, activeHandleId === 'gs-v')
        }

        if (isCollinear) {
          drawPillLabel(ctx, vp.width / 2, 74, 'u 与 v 共线，请拖开一定夹角', '#DC2626', '#FEF2F2')
        }

        drawOriginDot(ctx, vp)
        return
      }

      // --- Explore Tab 2: Least Squares ---
      if (mode === 'explore' && exploreTab === 'ls') {
        drawLeastSquaresScene(ctx, vp, lsPoints, lsK, lsB, {
          showSquares: lsShowSquares,
          draggable: true,
          activeHandleId,
          lineColor: ACCENT_INDIGO,
        })
        drawOriginDot(ctx, vp)
        return
      }

      // --- Level 1: Manual Orthogonalization ---
      if (mode === 'level1') {
        // Axis along u and perpendicular target line
        drawLineThroughOrigin(ctx, vp, LV1_U, {
          color: 'rgba(232, 93, 74, 0.3)',
          lineWidth: 1.6,
          dash: [6, 5],
        })
        drawLineThroughOrigin(ctx, vp, { x: -LV1_U.y, y: LV1_U.x }, {
          color: lv1Solved ? 'rgba(22, 163, 74, 0.55)' : 'rgba(79, 70, 229, 0.22)',
          lineWidth: lv1Solved ? 2.4 : 1.5,
          dash: [5, 5],
        })

        // Slide track v - t*u
        const trStart = worldToScreen(vp, sub(LV1_V, scale(LV1_U, -1.2)))
        const trEnd = worldToScreen(vp, sub(LV1_V, scale(LV1_U, 2.6)))
        ctx.save()
        ctx.beginPath()
        ctx.moveTo(trStart.x, trStart.y)
        ctx.lineTo(trEnd.x, trEnd.y)
        ctx.strokeStyle = 'rgba(79, 70, 229, 0.32)'
        ctx.lineWidth = 1.6
        ctx.setLineDash([4, 4])
        ctx.stroke()
        ctx.restore()

        // Faint original v guide
        ctx.save()
        ctx.globalAlpha = 0.36
        drawArrow(ctx, vp, { x: 0, y: 0 }, LV1_V, {
          color: PALETTE.jHat,
          lineWidth: 2.2,
          dashed: true,
          headSize: 9,
          label: '原 v (1, 3)',
          labelOffset: { x: 24, y: -14 },
        })
        ctx.restore()

        // Golden subtracted component t*u (along u and from v to v')
        if (Math.abs(lv1T) > 0.04) {
          const tu = scale(LV1_U, lv1T)
          drawArrow(ctx, vp, { x: 0, y: 0 }, tu, {
            color: PALETTE.gold,
            lineWidth: 4,
            headSize: 10,
            label: `${fmtNum(lv1T, 2)}u`,
            labelOffset: { x: 10, y: 20 },
          })
          drawArrow(ctx, vp, LV1_V, lv1VPrime, {
            color: PALETTE.gold,
            lineWidth: 2,
            dashed: true,
            headSize: 8,
          })
        }

        // Right-angle square when solved
        if (lv1Solved) {
          drawRightAngleCorner(ctx, vp, { x: 0, y: 0 }, LV1_U, lv1VPrime, 0.34, '#16A34A', true)
        }

        // Fixed red u
        drawArrow(ctx, vp, { x: 0, y: 0 }, LV1_U, {
          color: PALETTE.iHat,
          lineWidth: 3.4,
          label: 'u (2, 1)',
          labelOffset: { x: 24, y: 16 },
        })

        // Live green v' = v - t*u
        drawArrow(ctx, vp, { x: 0, y: 0 }, lv1VPrime, {
          color: lv1Solved ? '#16A34A' : ACCENT_INDIGO,
          lineWidth: 3.6,
          label: "v' = v − t·u",
          labelOffset: { x: -24, y: -18 },
          handle: true,
          active: activeHandleId === 'lv1-vp',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // --- Level 2: Construct Orthogonal Matrix Q ---
      if (mode === 'level2') {
        // Unit circle guide
        drawCircle(ctx, vp, { x: 0, y: 0 }, 1, {
          fill: lv2Solved ? 'rgba(22, 163, 74, 0.06)' : 'rgba(79, 70, 229, 0.05)',
          stroke: lv2UnitOk ? '#16A34A' : ACCENT_INDIGO,
          lineWidth: 2,
          dash: [6, 4],
        })
        const cLabel = worldToScreen(vp, { x: 0, y: -1.3 })
        drawPillLabel(
          ctx,
          cLabel.x,
          cLabel.y,
          '单位圆 ||q|| = 1',
          lv2UnitOk ? '#16A34A' : ACCENT_INDIGO,
          lv2UnitOk ? '#F0FDF4' : '#EEF2FF',
        )

        // Subtle perpendicular guide line to q1
        drawLineThroughOrigin(ctx, vp, { x: -LV2_Q1.y, y: LV2_Q1.x }, {
          color: lv2OrthoOk ? 'rgba(22, 163, 74, 0.5)' : 'rgba(79, 70, 229, 0.22)',
          lineWidth: lv2OrthoOk ? 2.2 : 1.5,
          dash: [5, 5],
        })

        // Unit square shading when solved
        if (lv2Solved) {
          drawPolygon(
            ctx,
            vp,
            [{ x: 0, y: 0 }, LV2_Q1, add(LV2_Q1, lv2Q2), lv2Q2],
            {
              fill: 'rgba(22, 163, 74, 0.14)',
              stroke: 'rgba(22, 163, 74, 0.65)',
              lineWidth: 1.8,
            },
          )
        }

        if (lv2OrthoOk && lv2Norm > 0.2) {
          drawRightAngleCorner(ctx, vp, { x: 0, y: 0 }, LV2_Q1, lv2Q2, 0.24, '#16A34A', true)
        }

        // Fixed unit vector q1
        drawArrow(ctx, vp, { x: 0, y: 0 }, LV2_Q1, {
          color: PALETTE.iHat,
          lineWidth: 3.6,
          label: 'q₁ (0.6, 0.8)',
          labelOffset: { x: 38, y: -16 },
        })

        // Draggable green q2
        drawArrow(ctx, vp, { x: 0, y: 0 }, lv2Q2, {
          color: PALETTE.jHat,
          lineWidth: 3.6,
          label: 'q₂',
          labelOffset: { x: -16, y: -16 },
          handle: true,
          active: activeHandleId === 'lv2-q2',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // --- Level 3: Least Squares Fitting ---
      drawLeastSquaresScene(ctx, vp, LV3_POINTS, lv3K, lv3B, {
        showSquares: lv3ShowSquares,
        draggable: false,
        activeHandleId: null,
        lineColor: lv3Solved ? '#16A34A' : ACCENT_INDIGO,
      })
      drawOriginDot(ctx, vp)
    },
    [
      mode,
      exploreTab,
      gsU,
      gsV,
      gsStep,
      gsMath,
      lsPoints,
      lsK,
      lsB,
      lsShowSquares,
      lv1T,
      lv1VPrime,
      lv1Solved,
      lv2Q2,
      lv2Norm,
      lv2OrthoOk,
      lv2UnitOk,
      lv2Solved,
      lv3K,
      lv3B,
      lv3ShowSquares,
      lv3Solved,
    ],
  )

  // 3 Progressive Levels
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch8-1',
      badge: '热身关',
      title: '手动完成正交化',
      goal: "固定 u = (2, 1) 与原向量 v = (1, 3)。调节标量 t，从 v 中减去 t·u，让 v' = v − t·u 与 u 垂直（|u · v'| < 0.12）。",
      hint: '把 v 投影到 u 上：t = (u · v) / (u · u) = (2×1 + 1×3) / (2² + 1²) = 5 / 5 = 1。',
      successText: "你亲手完成了 Gram-Schmidt 最核心的一步：减去投影后，v' = (−1, 2) 与 u 严格垂直！",
      isSolved: lv1Solved,
      onReset: () => setLv1T(LV1_T_INIT),
      controls: (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
              <div className="text-[11px] text-[#8B857C]">当前点积 |u · v'|</div>
              <div
                className="mt-0.5 font-mono text-base font-extrabold tabular-nums"
                style={{ color: lv1Solved ? '#16A34A' : ACCENT_INDIGO }}
              >
                {fmtNum(Math.abs(lv1Dot), 2)}
                <span className="ml-1 text-[11px] font-normal text-[#8B857C]">(需 &lt; 0.12)</span>
              </div>
            </div>
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
              <div className="text-[11px] text-[#8B857C]">当前向量 v'</div>
              <div className="mt-0.5 font-mono text-sm font-extrabold text-[#1F1D1A] tabular-nums">
                ({fmtNum(lv1VPrime.x, 2)}, {fmtNum(lv1VPrime.y, 2)})
              </div>
            </div>
          </div>
          <WarmSlider
            label="减去投影系数 t（v' = v − t·u）"
            value={lv1T}
            min={-1}
            max={2.5}
            step={0.01}
            color={ACCENT_INDIGO}
            onChange={setLv1T}
          />
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch8-2',
      badge: '实操关',
      title: '构造标准正交矩阵 Q',
      goal: '单位向量 q₁ = (0.6, 0.8) 已固定。拖动绿色箭头 q₂ 到单位圆上且与 q₁ 垂直，使 Q = [q₁, q₂] 满足 QᵀQ = I。',
      hint: '与 (0.6, 0.8) 垂直且长度为 1 的向量有两个：(−0.8, 0.6) 或 (0.8, −0.6)。',
      successText: '两列互相垂直且均为单位向量时，QᵀQ 严格等于单位矩阵 I，逆矩阵就是转置本身！',
      isSolved: lv2Solved,
      onReset: () => setLv2Q2(LV2_Q2_INIT),
      controls: (
        <div className="space-y-3">
          <div className="space-y-1.5">
            {[
              {
                ok: lv2OrthoOk,
                label: '两列正交 |q₁ · q₂| < 0.08',
                val: fmtNum(Math.abs(lv2Dot), 2),
              },
              {
                ok: lv2UnitOk,
                label: '单位长度 ||q₂|| ≈ 1（误差 < 0.08）',
                val: fmtNum(lv2Norm, 2),
              },
            ].map((cond) => (
              <div
                key={cond.label}
                className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                  cond.ok
                    ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                    : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
                }`}
              >
                <span className="inline-flex items-center gap-1.5">
                  <CheckCircle2
                    className={`h-3.5 w-3.5 shrink-0 ${cond.ok ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
                  />
                  {cond.label}
                </span>
                <span className="font-mono font-extrabold tabular-nums">{cond.val}</span>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
            <MatrixBadge
              matrix={lv2QTQ}
              label="QᵀQ"
              iColor={lv2Solved ? '#16A34A' : '#1F1D1A'}
              jColor={lv2Solved ? '#16A34A' : '#1F1D1A'}
              extra={
                <span className={`font-bold ${lv2Solved ? 'text-[#16A34A]' : 'text-[#8B857C]'}`}>
                  {lv2Solved ? '= I ✓' : '目标 I'}
                </span>
              }
            />
          </div>

          <WarmSlider
            label="绿色向量 q₂x"
            value={lv2Q2.x}
            min={-2.5}
            max={2.5}
            step={0.05}
            color={PALETTE.jHat}
            onChange={(x) => setLv2Q2((p) => ({ ...p, x }))}
          />
          <WarmSlider
            label="绿色向量 q₂y"
            value={lv2Q2.y}
            min={-2.5}
            max={2.5}
            step={0.05}
            color={PALETTE.jHat}
            onChange={(y) => setLv2Q2((p) => ({ ...p, y }))}
          />
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch8-3',
      badge: '脑洞关',
      title: '最小二乘拟合直线',
      goal: '调节斜率 k 与截距 b，压缩所有红色残差平方块的总面积，让残差平方和 SSE 逼近理论最小值（5% 误差内）。',
      hint: '先微调斜率 k 靠近 0.8 让直线顺着点云走向，再把截距 b 调到 0.5 左右，观察 SSE 进度条贴近绿线。',
      successText: '你手动找到了正规方程 AᵀA x̂ = Aᵀb 的最优解（k* = 0.8, b* = 0.5），这就是线性回归的核心！',
      isSolved: lv3Solved,
      onReset: () => {
        setLv3K(LV3_K_INIT)
        setLv3B(LV3_B_INIT)
      },
      controls: (
        <div className="space-y-3">
          {/* Live SSE vs Optimal Bar */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-[#3F3B36]">残差平方和 SSE = Σ eᵢ²</span>
              <span
                className="font-mono text-sm font-extrabold tabular-nums"
                style={{ color: lv3Solved ? '#16A34A' : PALETTE.iHat }}
              >
                {fmtNum(lv3SSE, 2)}
                <span className="ml-1 text-[11px] font-normal text-[#8B857C]">
                  / 目标 ≤ {fmtNum(lv3TargetSSE, 2)}
                </span>
              </span>
            </div>
            <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-[#E6DFD3]">
              <div
                className="h-full rounded-full transition-all duration-150"
                style={{
                  width: `${clamp((lv3SSE / 16) * 100, 4, 100)}%`,
                  backgroundColor: lv3Solved ? '#16A34A' : PALETTE.iHat,
                }}
              />
              {/* Optimal SSE* marker */}
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-[#16A34A]"
                style={{ left: `${clamp((lv3TargetSSE / 16) * 100, 4, 100)}%` }}
                title={`达标线 ${fmtNum(lv3TargetSSE, 2)}`}
              />
            </div>
            <div className="flex items-center justify-between text-[11px] text-[#8B857C]">
              <span>理论最优 SSE* = {fmtNum(lv3Opt.sse, 2)}</span>
              <span>{lv3Solved ? '已命中最小二乘谷底 ✓' : '越短越精准'}</span>
            </div>
          </div>

          <WarmSlider
            label="直线斜率 k"
            value={lv3K}
            min={-1.5}
            max={2.2}
            step={0.02}
            color={ACCENT_INDIGO}
            onChange={setLv3K}
          />
          <WarmSlider
            label="直线截距 b"
            value={lv3B}
            min={-2.0}
            max={2.0}
            step={0.02}
            color={ACCENT_INDIGO}
            onChange={setLv3B}
          />

          <label className="flex items-center justify-between rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-xs font-semibold text-[#3F3B36] cursor-pointer">
            <span>显示残差平方块（面积 = eᵢ²）</span>
            <input
              type="checkbox"
              checked={lv3ShowSquares}
              onChange={(e) => setLv3ShowSquares(e.target.checked)}
              className="h-4 w-4 accent-[#4F46E5] cursor-pointer"
            />
          </label>
        </div>
      ),
    },
  ]

  // Canvas Overlay
  const canvasOverlay = useMemo(() => {
    if (mode === 'explore' && exploreTab === 'gs') {
      const stage = getGsStageMeta(gsStep)
      return (
        <>
          <div className="pointer-events-auto inline-flex items-center gap-2 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3 py-1.5 text-xs font-bold shadow-sm backdrop-blur-xs">
            <span
              className="inline-block h-2.5 w-2.5 rounded-full"
              style={{ backgroundColor: stage.color }}
            />
            <span className="text-[#1F1D1A]">{stage.badge}</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <MatrixBadge
              matrix={gsMath.curMat}
              label={gsStep >= 1.8 ? 'Q' : 'M'}
              iColor={PALETTE.iHat}
              jColor={PALETTE.jHat}
            />
            <MatrixBadge
              matrix={gsMath.curGram}
              label={gsStep >= 1.8 ? 'QᵀQ' : 'MᵀM'}
              iColor={gsStep >= 2 && !gsMath.isCollinear ? '#16A34A' : '#3F3B36'}
              jColor={gsStep >= 2 && !gsMath.isCollinear ? '#16A34A' : '#3F3B36'}
            />
          </div>
        </>
      )
    }

    if (mode === 'explore' && exploreTab === 'ls') {
      const isOptimal = Math.abs(lsSSE - lsOpt.sse) < 0.04
      return (
        <>
          <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3.5 py-2 text-xs shadow-sm backdrop-blur-xs">
            <span className="font-bold text-[#57534E]">残差平方和</span>
            <span
              className="font-mono text-sm font-extrabold tabular-nums"
              style={{ color: isOptimal ? '#16A34A' : PALETTE.iHat }}
            >
              SSE = {fmtNum(lsSSE, 2)}
            </span>
            <span className="text-[#D6CEC0]">|</span>
            <span className="font-mono font-bold text-[#16A34A] tabular-nums">
              最优 SSE* = {fmtNum(lsOpt.sse, 2)}
            </span>
          </div>
        </>
      )
    }

    if (mode === 'level1') {
      return (
        <>
          <div className="pointer-events-auto flex items-center gap-2 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3.5 py-2 text-xs font-mono font-bold shadow-sm backdrop-blur-xs tabular-nums">
            <span className="text-[#E85D4A]">u</span> ·{' '}
            <span style={{ color: lv1Solved ? '#16A34A' : ACCENT_INDIGO }}>v'</span> ={' '}
            <span style={{ color: lv1Solved ? '#16A34A' : '#D97706' }}>{fmtNum(lv1Dot, 2)}</span>
          </div>
          <VectorBadge
            vec={lv1VPrime}
            label="v'"
            color={lv1Solved ? '#16A34A' : ACCENT_INDIGO}
          />
        </>
      )
    }

    if (mode === 'level2') {
      return (
        <>
          <MatrixBadge
            matrix={lv2Q}
            label="Q"
            iColor={PALETTE.iHat}
            jColor={PALETTE.jHat}
          />
          <MatrixBadge
            matrix={lv2QTQ}
            label="QᵀQ"
            iColor={lv2Solved ? '#16A34A' : '#3F3B36'}
            jColor={lv2Solved ? '#16A34A' : '#3F3B36'}
          />
        </>
      )
    }

    // Level 3 overlay
    return (
      <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3.5 py-2 text-xs shadow-sm backdrop-blur-xs">
        <span className="font-bold text-[#57534E]">当前误差</span>
        <span
          className="font-mono text-sm font-extrabold tabular-nums"
          style={{ color: lv3Solved ? '#16A34A' : PALETTE.iHat }}
        >
          SSE = {fmtNum(lv3SSE, 2)}
        </span>
        <span className="text-[#D6CEC0]">|</span>
        <span className="font-mono font-bold text-[#57534E] tabular-nums">
          达标 ≤ {fmtNum(lv3TargetSSE, 2)}
        </span>
      </div>
    )
  }, [
    mode,
    exploreTab,
    gsStep,
    gsMath,
    lsSSE,
    lsOpt.sse,
    lv1Solved,
    lv1Dot,
    lv1VPrime,
    lv2Q,
    lv2QTQ,
    lv2Solved,
    lv3Solved,
    lv3SSE,
    lv3TargetSSE,
  ])

  const gsStageMeta = getGsStageMeta(gsStep)

  return (
    <ChapterLayout
      chapterId={8}
      mode={mode}
      onModeChange={(next) => {
        setGsPlaying(false)
        setMode(next)
      }}
      onNavigate={onNavigate}
      metaphorIntro={
        exploreTab === 'gs' ? (
          <>
            <p>
              把斜交基向量 <strong className="text-[#E85D4A]">u</strong>、<strong className="text-[#16A34A]">v</strong> 先减去投影掰成直角，再归一化到单位圆，即得标准正交基 <strong className="text-[#4F46E5]">q₁, q₂</strong>。
            </p>
            <p>
              拖动向量或播放三步流程，看正交矩阵为何满足 <strong>QᵀQ = I</strong> 与 <strong>Q⁻¹ = Qᵀ</strong>。
            </p>
          </>
        ) : (
          <>
            <p>
              数据点无法共线时，<strong>最小二乘法</strong>寻找令全部竖直残差平方和 <strong>SSE</strong> 最小的最佳直线。
            </p>
            <p>
              拖动任意散点或调节直线参数，观察红色误差平方块如何收缩至正规方程最优解。
            </p>
          </>
        )
      }
      exploreControls={
        <div className="space-y-4">
          {/* 2-tab switch */}
          <div className="grid grid-cols-2 gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#F3EFE7] p-1">
            <button
              onClick={() => setExploreTab('gs')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
                exploreTab === 'gs'
                  ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                  : 'text-[#57534E] hover:text-[#1F1D1A]'
              }`}
            >
              <Grid2x2 className="h-3.5 w-3.5 text-[#4F46E5]" />
              <span>Gram-Schmidt 正交化</span>
            </button>
            <button
              onClick={() => {
                setGsPlaying(false)
                setExploreTab('ls')
              }}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
                exploreTab === 'ls'
                  ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                  : 'text-[#57534E] hover:text-[#1F1D1A]'
              }`}
            >
              <TrendingUp className="h-3.5 w-3.5 text-[#E85D4A]" />
              <span>最小二乘回归</span>
            </button>
          </div>

          {exploreTab === 'gs' ? (
            <div className="space-y-3.5">
              {/* 3-Stage Step Scrubber */}
              <div className="space-y-2.5 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-extrabold text-[#1F1D1A]">
                    三步正交化演示
                  </span>
                  <button
                    onClick={() => {
                      if (gsPlaying) {
                        setGsPlaying(false)
                      } else {
                        if (gsStep >= 2.98) setGsStep(0)
                        setGsPlaying(true)
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#4F46E5] px-2.5 py-1 text-[11px] font-bold text-white shadow-xs transition hover:brightness-110 cursor-pointer"
                  >
                    {gsPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                    <span>{gsPlaying ? '暂停' : gsStep >= 2.98 ? '重播' : '播放'}</span>
                  </button>
                </div>

                <WarmSlider
                  label="阶段进度"
                  value={gsStep}
                  min={0}
                  max={3}
                  step={0.01}
                  color={ACCENT_INDIGO}
                  onChange={(v) => {
                    setGsPlaying(false)
                    setGsStep(v)
                  }}
                />

                <div className="grid grid-cols-4 gap-1">
                  {[
                    { val: 0, label: '0 原斜基' },
                    { val: 1, label: '1 去投影' },
                    { val: 2, label: '2 归一化' },
                    { val: 3, label: '3 验 QᵀQ' },
                  ].map((st) => (
                    <button
                      key={st.val}
                      onClick={() => {
                        setGsPlaying(false)
                        setGsStep(st.val)
                      }}
                      className={`rounded-lg py-1 text-[11px] font-bold transition cursor-pointer ${
                        Math.abs(gsStep - st.val) < 0.08
                          ? 'bg-[#1F1D1A] text-[#FFFDF9]'
                          : 'border border-[#E6DFD3] bg-[#FFFDF9] text-[#57534E] hover:bg-[#EFEAE0]'
                      }`}
                    >
                      {st.label}
                    </button>
                  ))}
                </div>

                <p className="text-xs leading-relaxed text-[#57534E]">{gsStageMeta.desc}</p>
              </div>

              {/* Stage 3 Orthogonal Verification Card */}
              {gsStep >= 2 && !gsMath.isCollinear ? (
                <div className="space-y-2 rounded-xl border border-[#C7D2FE] bg-[#EEF2FF]/75 p-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-extrabold text-[#3730A3]">正交矩阵验证：Q⁻¹ = Qᵀ</span>
                    <span className="rounded-full bg-[#DCFCE7] px-2 py-0.5 font-mono text-[10px] font-bold text-[#15803D]">
                      QᵀQ = I ✓
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center justify-center gap-2">
                    <MatrixBadge matrix={gsMath.QT} label="Qᵀ" iColor="#4F46E5" jColor="#4F46E5" />
                    <span className="font-mono text-xs font-extrabold text-[#4F46E5]">=</span>
                    <MatrixBadge matrix={gsMath.QInv} label="Q⁻¹" iColor="#16A34A" jColor="#16A34A" />
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
                    <div className="text-[11px] text-[#8B857C]">当前点积</div>
                    <div className="mt-0.5 font-mono text-sm font-extrabold text-[#4F46E5] tabular-nums">
                      {fmtNum(dot(gsMath.curU, gsMath.curV), 2)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
                    <div className="text-[11px] text-[#8B857C]">当前两向量模长</div>
                    <div className="mt-0.5 font-mono text-sm font-extrabold text-[#1F1D1A] tabular-nums">
                      {fmtNum(len(gsMath.curU), 2)} / {fmtNum(len(gsMath.curV), 2)}
                    </div>
                  </div>
                </div>
              )}

              {/* Quick Presets */}
              <div className="flex flex-wrap gap-1.5">
                {GS_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    onClick={() => animateGsPreset(preset.u, preset.v)}
                    className="rounded-lg border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1 text-xs font-semibold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#F3EFE7] cursor-pointer"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-3.5">
              {/* Dataset Presets */}
              <div className="flex flex-wrap items-center gap-1.5">
                {Object.entries(LS_PRESETS).map(([key, preset]) => (
                  <button
                    key={key}
                    onClick={() => {
                      cancelAnim()
                      setLsPoints(preset.points.map((p) => ({ ...p })))
                    }}
                    className="rounded-lg border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1 text-xs font-semibold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#F3EFE7] cursor-pointer"
                  >
                    {preset.label}
                  </button>
                ))}
                <button
                  onClick={() => {
                    cancelAnim()
                    setLsPoints(LS_PRESETS.linear.points.map((p) => ({ ...p })))
                    setLsK(LS_INIT_K)
                    setLsB(LS_INIT_B)
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E6DFD3] bg-[#FFFDF9] px-2.5 py-1 text-xs font-semibold text-[#57534E] transition hover:bg-[#F3EFE7] cursor-pointer"
                >
                  <RotateCcw className="h-3 w-3" />
                  重置
                </button>
              </div>

              {/* Live SSE Readout */}
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
                  <div className="text-[11px] text-[#8B857C]">残差平方和 SSE = Σ eᵢ²</div>
                  <div
                    className="mt-0.5 font-mono text-base font-extrabold tabular-nums"
                    style={{ color: Math.abs(lsSSE - lsOpt.sse) < 0.04 ? '#16A34A' : PALETTE.iHat }}
                  >
                    {fmtNum(lsSSE, 2)}
                  </div>
                </div>
                <div className="rounded-xl border border-[#BBF7D0] bg-[#F0FDF4] p-2.5">
                  <div className="text-[11px] text-[#15803D]">理论最优 SSE*</div>
                  <div className="mt-0.5 font-mono text-base font-extrabold text-[#16A34A] tabular-nums">
                    {fmtNum(lsOpt.sse, 2)}
                  </div>
                </div>
              </div>

              {/* One-Click Align to Normal Equations Optimum */}
              <button
                onClick={animateToLeastSquaresOpt}
                className="flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#4F46E5] px-3 py-2.5 text-xs font-bold text-white shadow-xs transition hover:brightness-110 active:scale-[0.99] cursor-pointer"
              >
                <Sparkles className="h-3.5 w-3.5" />
                <span>一键对齐正规方程最优解 (AᵀA x̂ = Aᵀb)</span>
              </button>

              {/* Sliders for k & b */}
              <div className="space-y-2.5">
                <WarmSlider
                  label="直线斜率 k"
                  value={lsK}
                  min={-2.5}
                  max={2.5}
                  step={0.05}
                  color={ACCENT_INDIGO}
                  onChange={(v) => {
                    cancelAnim()
                    setLsK(v)
                  }}
                />
                <WarmSlider
                  label="直线截距 b"
                  value={lsB}
                  min={-3}
                  max={3}
                  step={0.05}
                  color={ACCENT_INDIGO}
                  onChange={(v) => {
                    cancelAnim()
                    setLsB(v)
                  }}
                />
              </div>

              {/* Residual squares toggle */}
              <label className="flex items-center justify-between rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-xs font-semibold text-[#3F3B36] cursor-pointer">
                <span>显示残差平方块（边长 = |yᵢ − ŷᵢ|）</span>
                <input
                  type="checkbox"
                  checked={lsShowSquares}
                  onChange={(e) => setLsShowSquares(e.target.checked)}
                  className="h-4 w-4 accent-[#4F46E5] cursor-pointer"
                />
              </label>

              <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-[11px] text-[#57534E] font-mono tabular-nums">
                当前最优解：k* = {fmtNum(lsOpt.k, 2)}，b* = {fmtNum(lsOpt.b, 2)}
              </div>
            </div>
          )}
        </div>
      }
      formulaContent={
        <div className="space-y-2.5">
          <p className="text-[#57534E]">
            <strong>Gram-Schmidt 正交化</strong>：减去投影并单位化，得到标准正交矩阵：
          </p>
          <MathFormula
            block
            tex="\vec{v}_{\perp} = \vec{v} - \frac{\vec{u}\cdot\vec{v}}{\vec{u}\cdot\vec{u}}\,\vec{u}, \qquad \vec{q}_1 = \frac{\vec{u}}{\|\vec{u}\|},\ \vec{q}_2 = \frac{\vec{v}_{\perp}}{\|\vec{v}_{\perp}\|}"
          />
          <MathFormula
            block
            tex="Q = \begin{bmatrix}\vec{q}_1 & \vec{q}_2\end{bmatrix} \implies Q^{\mathsf{T}}Q = I,\quad Q^{-1} = Q^{\mathsf{T}}"
          />
          <p className="text-[#57534E]">
            <strong>最小二乘正规方程</strong>：将观测向量投影到列空间，使误差与列空间正交：
          </p>
          <MathFormula
            block
            tex="\min_{\hat{x}} \|A\hat{x} - \vec{b}\|^2 \iff A^{\mathsf{T}}A\,\hat{x} = A^{\mathsf{T}}\vec{b}"
          />
        </div>
      }
      applicationNote={
        <p>
          <strong>QR 分解与数值计算</strong>用正交基避免浮点误差放大；<strong>3D 引擎旋转矩阵</strong>利用 Q⁻¹ = Qᵀ 零开销求逆；<strong>线性回归与机器学习</strong>通过最小二乘在含噪数据中提取最优趋势。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={4.2}
          handles={handles}
          onDragHandle={handleDrag}
          render={renderCanvas}
          overlay={canvasOverlay}
          hint={
            mode === 'explore'
              ? exploreTab === 'gs'
                ? '拖拽红绿基向量 u、v，或滑动步骤条观察正交化'
                : '直接拖动任意数据点，实时观察残差平方块变化'
              : mode === 'level1'
                ? "拖动 v' 或调节滑块 t，让 v' 与红箭头 u 垂直"
                : mode === 'level2'
                  ? '拖动绿色 q₂ 到单位圆上并与 q₁ 成 90° 直角'
                  : '调节斜率 k 与截距 b，让红色误差平方块面积最小'
          }
        />
      }
    />
  )
}
