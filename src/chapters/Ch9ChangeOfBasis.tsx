import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CheckCircle2,
  Circle,
  Compass,
  Grid2x2,
  Pause,
  Play,
  RotateCw,
  Sparkles,
  Wand2,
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
  drawFox,
  drawFoxTargetOutline,
  drawLineThroughOrigin,
  drawOriginDot,
  drawPillLabel,
  drawPointTarget,
  drawPolygon,
  drawStaticGrid,
  drawTransformedGrid,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  IDENTITY_MAT,
  add,
  applyMat,
  clamp,
  det,
  dist,
  fmtNum,
  invMat,
  lerpMat,
  matBasis,
  matDist,
  matFromBasis,
  mulMat,
  rotMat,
  scale,
  snapVecIfClose,
  type Mat2,
  type Vec2,
} from '../math/vec2'

interface Ch9ChangeOfBasisProps {
  onNavigate: (route: string) => void
}

type ExploreTab = 'coords' | 'similar'
type SimilarActionId = 'stretch' | 'mirror' | 'rot90'

const ACCENT_ORANGE = '#EA580C'

const COORDS_BASIS_PRESETS: Array<{ label: string; mat: Mat2 }> = [
  { label: '斜交网格', mat: { a: 2, b: 1, c: -1, d: 1 } },
  { label: '旋转 45° 网格', mat: rotMat(Math.PI / 4) },
  { label: '镜像网格', mat: { a: -1, b: 0, c: 0, d: 1 } },
  { label: '标准网格', mat: IDENTITY_MAT },
]

const SIMILAR_ACTIONS: Array<{
  id: SimilarActionId
  label: string
  sub: string
  mat: Mat2
}> = [
  { id: 'stretch', label: '沿 b₁ 拉伸 2x', sub: 'diag(2, 1)', mat: { a: 2, b: 0, c: 0, d: 1 } },
  { id: 'mirror', label: '沿 b₁ 镜像', sub: 'diag(1, -1)', mat: { a: 1, b: 0, c: 0, d: -1 } },
  { id: 'rot90', label: '旋转 90°', sub: 'rot(90°)', mat: { a: 0, b: 1, c: -1, d: 0 } },
]

const SIMILAR_BASIS_PRESETS: Array<{ id: string; label: string; mat: Mat2 }> = [
  { id: 'rot45', label: '旋转 45° 基', mat: rotMat(Math.PI / 4) },
  { id: 'rot30', label: '旋转 30° 基', mat: rotMat(Math.PI / 6) },
  { id: 'oblique', label: '斜交基', mat: { a: 1.4, b: 0.6, c: -0.4, d: 1.2 } },
]

// Level 1 constants: b1 = (2, 1), b2 = (-1, 1), x = (3, 3) => [x]_B = (2, 1)
const L1_B1: Vec2 = { x: 2, y: 1 }
const L1_B2: Vec2 = { x: -1, y: 1 }
const L1_P: Mat2 = matFromBasis(L1_B1, L1_B2)
const L1_X: Vec2 = { x: 3, y: 3 }
const L1_ANSWER: Vec2 = { x: 2, y: 1 }

// Level 2 constants: x = (2, 2), b2 = (-1, 1) fixed, drag b1 to (2, 2) => [x]_B = (1, 0)
const L2_X: Vec2 = { x: 2, y: 2 }
const L2_B2: Vec2 = { x: -1, y: 1 }
const L2_INIT_B1: Vec2 = { x: 1, y: 0 }

// Level 3 constants: mirror across y = x, D = diag(1, -1), P = rotMat(theta)
const L3_D: Mat2 = { a: 1, b: 0, c: 0, d: -1 }
const L3_TARGET: Mat2 = { a: 0, b: 1, c: 1, d: 0 }

function easeOutCubic(t: number): number {
  return 1 - (1 - t) ** 3
}

function isPureRotation(m: Mat2): number | null {
  if (Math.abs(det(m) - 1) > 1e-3) return null
  if (Math.abs(m.a - m.d) > 1e-3 || Math.abs(m.b + m.c) > 1e-3) return null
  return Math.atan2(m.b, m.a)
}

function computeSimilarStepMatrix(
  P: Mat2,
  invP: Mat2,
  D: Mat2,
  actionId: SimilarActionId,
  step: number,
): Mat2 {
  const s = clamp(step, 0, 3)
  const rotAngle = isPureRotation(P)

  if (s <= 1) {
    if (rotAngle !== null) return rotMat(-rotAngle * s)
    return lerpMat(IDENTITY_MAT, invP, s)
  }

  if (s <= 2) {
    const t = s - 1
    const dStep = actionId === 'rot90' ? rotMat((Math.PI / 2) * t) : lerpMat(IDENTITY_MAT, D, t)
    return mulMat(dStep, invP)
  }

  const t = s - 2
  const pStep = rotAngle !== null ? rotMat(rotAngle * t) : lerpMat(IDENTITY_MAT, P, t)
  return mulMat(pStep, mulMat(D, invP))
}

function getSimilarStageMeta(step: number): {
  badge: string
  short: string
  color: string
} {
  if (step < 0.05) {
    return { badge: '0 · 初始标准视角 I', short: '原态', color: '#57534E' }
  }
  if (step <= 1.0) {
    return { badge: '1 · P⁻¹ 翻译到新基视角', short: 'P⁻¹', color: '#2563EB' }
  }
  if (step <= 2.0) {
    return { badge: '2 · D 在新基下做简变换', short: 'D', color: ACCENT_ORANGE }
  }
  return { badge: '3 · P 翻译回标准视角 (= A)', short: 'P', color: '#7C3AED' }
}

function formatMatTex(m: Mat2, color1?: string, color2?: string): string {
  const aS = fmtNum(m.a, 2)
  const bS = fmtNum(m.b, 2)
  const cS = fmtNum(m.c, 2)
  const dS = fmtNum(m.d, 2)
  if (color1 && color2) {
    return `\\begin{bmatrix} \\textcolor{${color1}}{${aS}} & \\textcolor{${color2}}{${cS}} \\\\ \\textcolor{${color1}}{${bS}} & \\textcolor{${color2}}{${dS}} \\end{bmatrix}`
  }
  return `\\begin{bmatrix} ${aS} & ${cS} \\\\ ${bS} & ${dS} \\end{bmatrix}`
}

function drawDashedSegment(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  from: Vec2,
  to: Vec2,
  color: string,
  lineWidth = 1.6,
  dash: number[] = [5, 4],
) {
  const a = worldToScreen(vp, from)
  const b = worldToScreen(vp, to)
  ctx.save()
  ctx.strokeStyle = color
  ctx.lineWidth = lineWidth
  ctx.setLineDash(dash)
  ctx.beginPath()
  ctx.moveTo(a.x, a.y)
  ctx.lineTo(b.x, b.y)
  ctx.stroke()
  ctx.restore()
}

function drawBasisTicks(ctx: CanvasRenderingContext2D, vp: Viewport, b1: Vec2, b2: Vec2) {
  ctx.save()
  ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'

  for (let k = -2; k <= 3; k++) {
    if (k === 0) continue
    const p1 = worldToScreen(vp, scale(b1, k))
    if (p1.x > 24 && p1.x < vp.width - 24 && p1.y > 24 && p1.y < vp.height - 24) {
      ctx.beginPath()
      ctx.arc(p1.x, p1.y, 3, 0, Math.PI * 2)
      ctx.fillStyle = PALETTE.iHat
      ctx.fill()
      ctx.fillStyle = '#B93827'
      ctx.fillText(`${k}b₁`, p1.x + 12, p1.y + 12)
    }

    const p2 = worldToScreen(vp, scale(b2, k))
    if (p2.x > 24 && p2.x < vp.width - 24 && p2.y > 24 && p2.y < vp.height - 24) {
      ctx.beginPath()
      ctx.arc(p2.x, p2.y, 3, 0, Math.PI * 2)
      ctx.fillStyle = PALETTE.jHat
      ctx.fill()
      ctx.fillStyle = '#15803D'
      ctx.fillText(`${k}b₂`, p2.x - 14, p2.y - 11)
    }
  }
  ctx.restore()
}

export const Ch9ChangeOfBasis: React.FC<Ch9ChangeOfBasisProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')
  const [exploreTab, setExploreTab] = useState<ExploreTab>('coords')

  // --- Explore Tab 1: Coords state ---
  const [coordsP, setCoordsP] = useState<Mat2>(COORDS_BASIS_PRESETS[0].mat)
  const [coordsX, setCoordsX] = useState<Vec2>({ x: 2, y: 2.5 })

  // --- Explore Tab 2: Similar transform A = P D P^-1 state ---
  const [simActionId, setSimActionId] = useState<SimilarActionId>('stretch')
  const [simBasisId, setSimBasisId] = useState<string>('rot45')
  const [simP, setSimP] = useState<Mat2>(SIMILAR_BASIS_PRESETS[0].mat)
  const [simVec, setSimVec] = useState<Vec2>({ x: 1.5, y: 0.8 })
  const [simStep, setSimStep] = useState<number>(3)
  const [simPlaying, setSimPlaying] = useState<boolean>(false)

  // --- Level 1 state (unsolved initially: true answer is (2, 1)) ---
  const [l1C1, setL1C1] = useState<number>(0.5)
  const [l1C2, setL1C2] = useState<number>(-0.5)

  // --- Level 2 state (unsolved initially: b1 = (1, 0), target (2, 2)) ---
  const [l2B1, setL2B1] = useState<Vec2>(L2_INIT_B1)

  // --- Level 3 state (unsolved initially: theta = 0 deg, target 45 or 225 deg) ---
  const [l3Deg, setL3Deg] = useState<number>(0)

  // Smooth basis preset animation ref
  const presetAnimRef = useRef<number | null>(null)
  const cancelPresetAnim = useCallback(() => {
    if (presetAnimRef.current !== null) {
      cancelAnimationFrame(presetAnimRef.current)
      presetAnimRef.current = null
    }
  }, [])

  useEffect(() => () => cancelPresetAnim(), [cancelPresetAnim])

  const animateCoordsP = useCallback(
    (toMat: Mat2) => {
      cancelPresetAnim()
      const fromMat = coordsP
      const start = performance.now()
      const duration = 340
      const tick = (now: number) => {
        const raw = Math.min(1, (now - start) / duration)
        setCoordsP(lerpMat(fromMat, toMat, easeOutCubic(raw)))
        if (raw < 1) {
          presetAnimRef.current = requestAnimationFrame(tick)
        } else {
          presetAnimRef.current = null
        }
      }
      presetAnimRef.current = requestAnimationFrame(tick)
    },
    [cancelPresetAnim, coordsP],
  )

  // Play/Pause loop for Tab 2 scrubber
  useEffect(() => {
    if (!simPlaying || mode !== 'explore' || exploreTab !== 'similar') return
    let rafId = 0
    let last = performance.now()
    const loop = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      setSimStep((prev) => {
        const next = prev + dt * 0.62
        if (next >= 3) {
          setSimPlaying(false)
          return 3
        }
        return next
      })
      rafId = requestAnimationFrame(loop)
    }
    rafId = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(rafId)
  }, [simPlaying, mode, exploreTab])

  // --- Derived math for Explore Tab 1 ---
  const { iHat: coordsB1, jHat: coordsB2 } = useMemo(() => matBasis(coordsP), [coordsP])
  const coordsDet = det(coordsP)
  const coordsInvP = useMemo(() => (Math.abs(coordsDet) > 0.05 ? invMat(coordsP) : null), [coordsP, coordsDet])
  const coordsInB = useMemo(
    () => (coordsInvP ? applyMat(coordsInvP, coordsX) : null),
    [coordsInvP, coordsX],
  )

  // --- Derived math for Explore Tab 2 ---
  const simAction = useMemo(
    () => SIMILAR_ACTIONS.find((a) => a.id === simActionId) ?? SIMILAR_ACTIONS[0],
    [simActionId],
  )
  const simInvP = useMemo(() => invMat(simP) ?? IDENTITY_MAT, [simP])
  const simA = useMemo(() => mulMat(simP, mulMat(simAction.mat, simInvP)), [simP, simAction.mat, simInvP])
  const simCurrentMat = useMemo(
    () => computeSimilarStepMatrix(simP, simInvP, simAction.mat, simActionId, simStep),
    [simP, simInvP, simAction.mat, simActionId, simStep],
  )
  const { iHat: simB1, jHat: simB2 } = useMemo(() => matBasis(simP), [simP])

  // --- Derived math for Levels ---
  const l1Preview = useMemo(
    () => add(scale(L1_B1, l1C1), scale(L1_B2, l1C2)),
    [l1C1, l1C2],
  )
  const l1Err = Math.hypot(l1C1 - L1_ANSWER.x, l1C2 - L1_ANSWER.y)
  const l1Solved = l1Err <= 0.15

  const l2P = useMemo(() => matFromBasis(l2B1, L2_B2), [l2B1])
  const l2Det = det(l2P)
  const l2InvP = useMemo(() => (Math.abs(l2Det) > 0.08 ? invMat(l2P) : null), [l2P, l2Det])
  const l2CoordsB = useMemo(() => (l2InvP ? applyMat(l2InvP, L2_X) : null), [l2InvP])
  const l2Dist = dist(l2B1, L2_X)
  const l2Solved = l2Dist < 0.2 && Math.abs(l2Det) > 0.4

  const l3Rad = (l3Deg * Math.PI) / 180
  const l3P = useMemo(() => rotMat(l3Rad), [l3Rad])
  const l3InvP = useMemo(() => rotMat(-l3Rad), [l3Rad])
  const l3A = useMemo(() => mulMat(l3P, mulMat(L3_D, l3InvP)), [l3P, l3InvP])
  const l3MatErr = matDist(l3A, L3_TARGET)
  const l3Solved = l3MatErr < 0.15
  const { iHat: l3B1, jHat: l3B2 } = useMemo(() => matBasis(l3P), [l3P])

  // --- Handles for CanvasStage ---
  const handles: DragHandle[] = useMemo(() => {
    if (mode === 'explore' && exploreTab === 'coords') {
      return [
        { id: 'x', pos: coordsX },
        { id: 'b1', pos: coordsB1 },
        { id: 'b2', pos: coordsB2 },
      ]
    }
    if (mode === 'explore' && exploreTab === 'similar') {
      return [
        { id: 'simV', pos: simVec },
        { id: 'simB1', pos: simB1 },
        { id: 'simB2', pos: simB2 },
      ]
    }
    if (mode === 'level2') {
      return [{ id: 'l2B1', pos: l2B1 }]
    }
    if (mode === 'level3') {
      return [{ id: 'l3B1', pos: scale(l3B1, 1.5), hitRadiusPx: 28 }]
    }
    return []
  }, [mode, exploreTab, coordsX, coordsB1, coordsB2, simVec, simB1, simB2, l2B1, l3B1])

  const handleDragHandle = useCallback(
    (id: string, worldPos: Vec2) => {
      if (mode === 'explore' && exploreTab === 'coords') {
        cancelPresetAnim()
        const clamped: Vec2 = {
          x: clamp(worldPos.x, -3.8, 3.8),
          y: clamp(worldPos.y, -3.8, 3.8),
        }
        const snapped = snapVecIfClose(clamped, 0.5, 0.12)
        if (id === 'x') setCoordsX(snapped)
        else if (id === 'b1') setCoordsP((prev) => ({ ...prev, a: snapped.x, b: snapped.y }))
        else if (id === 'b2') setCoordsP((prev) => ({ ...prev, c: snapped.x, d: snapped.y }))
        return
      }

      if (mode === 'explore' && exploreTab === 'similar') {
        const clamped: Vec2 = {
          x: clamp(worldPos.x, -3.2, 3.2),
          y: clamp(worldPos.y, -3.2, 3.2),
        }
        const snapped = snapVecIfClose(clamped, 0.25, 0.08)
        if (id === 'simV') {
          setSimVec(snapped)
        } else if (id === 'simB1') {
          const nextP = { ...simP, a: snapped.x, b: snapped.y }
          if (Math.abs(det(nextP)) > 0.25) {
            setSimBasisId('custom')
            setSimP(nextP)
          }
        } else if (id === 'simB2') {
          const nextP = { ...simP, c: snapped.x, d: snapped.y }
          if (Math.abs(det(nextP)) > 0.25) {
            setSimBasisId('custom')
            setSimP(nextP)
          }
        }
        return
      }

      if (mode === 'level2' && id === 'l2B1') {
        const clamped: Vec2 = {
          x: clamp(worldPos.x, -3.4, 3.4),
          y: clamp(worldPos.y, -3.4, 3.4),
        }
        setL2B1(snapVecIfClose(clamped, 0.5, 0.14))
        return
      }

      if (mode === 'level3' && id === 'l3B1') {
        const degRaw = (Math.atan2(worldPos.y, worldPos.x) * 180) / Math.PI
        const norm = ((Math.round(degRaw) % 360) + 360) % 360
        setL3Deg(norm)
      }
    },
    [mode, exploreTab, cancelPresetAnim, simP],
  )

  // --- Main Canvas Renderer ---
  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp, { showNumbers: true })

      // 1) Explore Tab 1: Coords translation
      if (mode === 'explore' && exploreTab === 'coords') {
        // Custom basis grid in burnt orange
        drawTransformedGrid(ctx, vp, coordsP, {
          range: 8,
          color: 'rgba(234, 88, 12, 0.22)',
          axisColor: 'rgba(234, 88, 12, 0.50)',
        })

        // Faint standard coordinate projections for x
        drawDashedSegment(ctx, vp, { x: coordsX.x, y: 0 }, coordsX, 'rgba(37, 99, 235, 0.26)', 1.3, [4, 4])
        drawDashedSegment(ctx, vp, { x: 0, y: coordsX.y }, coordsX, 'rgba(37, 99, 235, 0.26)', 1.3, [4, 4])

        // Parallelogram along custom basis b1, b2
        if (coordsInB) {
          const comp1 = scale(coordsB1, coordsInB.x)
          const comp2 = scale(coordsB2, coordsInB.y)

          drawPolygon(ctx, vp, [{ x: 0, y: 0 }, comp1, coordsX, comp2], {
            fill: 'rgba(234, 88, 12, 0.08)',
          })

          drawDashedSegment(ctx, vp, comp1, coordsX, 'rgba(22, 163, 74, 0.72)', 1.9, [6, 4])
          drawDashedSegment(ctx, vp, comp2, coordsX, 'rgba(232, 93, 74, 0.72)', 1.9, [6, 4])

          if (Math.hypot(comp1.x, comp1.y) > 0.08) {
            drawArrow(ctx, vp, { x: 0, y: 0 }, comp1, {
              color: 'rgba(232, 93, 74, 0.65)',
              lineWidth: 2.2,
              dashed: true,
              headSize: 8,
            })
          }
          if (Math.hypot(comp2.x, comp2.y) > 0.08) {
            drawArrow(ctx, vp, { x: 0, y: 0 }, comp2, {
              color: 'rgba(22, 163, 74, 0.65)',
              lineWidth: 2.2,
              dashed: true,
              headSize: 8,
            })
          }
        }

        // Draggable basis vectors b1, b2
        drawArrow(ctx, vp, { x: 0, y: 0 }, coordsB1, {
          color: PALETTE.iHat,
          lineWidth: 3.4,
          label: 'b₁',
          labelOffset: { x: 15, y: 15 },
          handle: true,
          active: activeHandleId === 'b1',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, coordsB2, {
          color: PALETTE.jHat,
          lineWidth: 3.4,
          label: 'b₂',
          labelOffset: { x: -16, y: -15 },
          handle: true,
          active: activeHandleId === 'b2',
        })

        // Draggable vector x
        drawArrow(ctx, vp, { x: 0, y: 0 }, coordsX, {
          color: PALETTE.vecBlue,
          lineWidth: 3.8,
          label: 'x',
          labelOffset: { x: 14, y: -16 },
          handle: true,
          active: activeHandleId === 'x',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // 2) Explore Tab 2: Similar transform A = P D P^-1
      if (mode === 'explore' && exploreTab === 'similar') {
        // Animated grid: custom basis P carried through M(step)
        const movingGridMat = mulMat(simCurrentMat, simP)
        drawTransformedGrid(ctx, vp, movingGridMat, {
          range: 7,
          color: 'rgba(234, 88, 12, 0.20)',
          axisColor: 'rgba(234, 88, 12, 0.45)',
        })

        // Reference axis along b1 so user sees stretch/mirror axis in standard view
        drawLineThroughOrigin(ctx, vp, simB1, {
          color: 'rgba(232, 93, 74, 0.32)',
          lineWidth: 1.6,
          dash: [6, 5],
        })

        // Ghost original fox at I and dashed final fox at A = P D P^-1
        drawFox(ctx, vp, IDENTITY_MAT, { alpha: 0.18 })
        drawFoxTargetOutline(ctx, vp, simA, {
          color: 'rgba(124, 58, 237, 0.55)',
          label: simStep > 2.92 ? 'A = P D P⁻¹' : '终点 A',
        })

        // Live animated fox under M(step)
        drawFox(ctx, vp, simCurrentMat)

        // Trajectory waypoints of vector v: v -> P^-1 v -> D P^-1 v -> A v
        const v1 = applyMat(simInvP, simVec)
        const v2 = applyMat(simAction.mat, v1)
        const v3 = applyMat(simP, v2)
        const vNow = applyMat(simCurrentMat, simVec)

        const drawStepDot = (pt: Vec2, color: string, label: string, reached: boolean) => {
          const sc = worldToScreen(vp, pt)
          ctx.save()
          ctx.beginPath()
          ctx.arc(sc.x, sc.y, reached ? 5 : 4, 0, Math.PI * 2)
          ctx.fillStyle = reached ? color : '#FFFDF9'
          ctx.strokeStyle = color
          ctx.lineWidth = 2
          ctx.fill()
          ctx.stroke()
          ctx.restore()
          if (reached) {
            drawPillLabel(ctx, sc.x, sc.y - 16, label, color, '#FFFDF9')
          }
        }

        drawDashedSegment(ctx, vp, simVec, v1, 'rgba(37, 99, 235, 0.35)', 1.5, [4, 4])
        drawDashedSegment(ctx, vp, v1, v2, 'rgba(234, 88, 12, 0.40)', 1.5, [4, 4])
        drawDashedSegment(ctx, vp, v2, v3, 'rgba(124, 58, 237, 0.40)', 1.5, [4, 4])

        // Draggable basis P handles (shown cleanly as reference basis)
        drawArrow(ctx, vp, { x: 0, y: 0 }, simB1, {
          color: PALETTE.iHat,
          lineWidth: 2.8,
          label: 'b₁',
          labelOffset: { x: 14, y: 14 },
          handle: true,
          active: activeHandleId === 'simB1',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, simB2, {
          color: PALETTE.jHat,
          lineWidth: 2.8,
          label: 'b₂',
          labelOffset: { x: -14, y: -14 },
          handle: true,
          active: activeHandleId === 'simB2',
        })

        // Original vector v (draggable)
        drawArrow(ctx, vp, { x: 0, y: 0 }, simVec, {
          color: 'rgba(37, 99, 235, 0.45)',
          lineWidth: 2.4,
          dashed: true,
          label: 'v',
          labelOffset: { x: 14, y: 14 },
          handle: true,
          active: activeHandleId === 'simV',
        })

        // Animated vector M(step) v
        const stageColor = getSimilarStageMeta(simStep).color
        drawArrow(ctx, vp, { x: 0, y: 0 }, vNow, {
          color: simStep < 0.05 ? PALETTE.vecBlue : stageColor,
          lineWidth: 3.6,
        })

        drawStepDot(v1, '#2563EB', 'P⁻¹v', simStep >= 0.98 && simStep < 1.98)
        drawStepDot(v2, ACCENT_ORANGE, 'DP⁻¹v', simStep >= 1.98 && simStep < 2.95)
        drawStepDot(v3, '#7C3AED', 'Av', simStep >= 2.95)

        drawOriginDot(ctx, vp)
        return
      }

      // 3) Level 1: Read coordinates in custom basis
      if (mode === 'level1') {
        drawTransformedGrid(ctx, vp, L1_P, {
          range: 7,
          color: 'rgba(234, 88, 12, 0.28)',
          axisColor: 'rgba(234, 88, 12, 0.56)',
        })
        drawBasisTicks(ctx, vp, L1_B1, L1_B2)

        const comp1 = scale(L1_B1, l1C1)
        const comp2 = scale(L1_B2, l1C2)

        // Parallelogram of user's c1 b1 + c2 b2
        drawPolygon(ctx, vp, [{ x: 0, y: 0 }, comp1, l1Preview, comp2], {
          fill: l1Solved ? 'rgba(22, 163, 74, 0.12)' : 'rgba(234, 88, 12, 0.10)',
        })

        if (Math.hypot(comp1.x, comp1.y) > 0.05) {
          drawArrow(ctx, vp, { x: 0, y: 0 }, comp1, {
            color: 'rgba(232, 93, 74, 0.72)',
            lineWidth: 2.4,
            dashed: true,
            headSize: 9,
          })
        }
        if (Math.hypot(comp2.x, comp2.y) > 0.05) {
          drawArrow(ctx, vp, comp1, l1Preview, {
            color: 'rgba(22, 163, 74, 0.78)',
            lineWidth: 2.4,
            dashed: true,
            headSize: 9,
          })
        }

        // Fixed target vector x = (3, 3)
        drawPointTarget(ctx, vp, L1_X, {
          color: PALETTE.vecBlue,
          hit: l1Solved,
          label: l1Solved ? '命中 x = (3, 3) ✓' : '目标 x = (3, 3)',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, L1_X, {
          color: PALETTE.vecBlue,
          lineWidth: 3.4,
        })

        // Live dashed preview vector c1 b1 + c2 b2
        drawArrow(ctx, vp, { x: 0, y: 0 }, l1Preview, {
          color: l1Solved ? '#16A34A' : ACCENT_ORANGE,
          lineWidth: 3.2,
          dashed: !l1Solved,
          label: l1Solved ? '完全重合' : 'c₁b₁ + c₂b₂',
          labelOffset: { x: 16, y: 18 },
        })

        // Fixed basis vectors b1, b2
        drawArrow(ctx, vp, { x: 0, y: 0 }, L1_B1, {
          color: PALETTE.iHat,
          lineWidth: 3.4,
          label: 'b₁ (2,1)',
          labelOffset: { x: 26, y: 15 },
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, L1_B2, {
          color: PALETTE.jHat,
          lineWidth: 3.4,
          label: 'b₂ (-1,1)',
          labelOffset: { x: -30, y: -15 },
        })

        drawOriginDot(ctx, vp)
        return
      }

      // 4) Level 2: Choose basis to simplify x = (2, 2) to [x]_B = (1, 0)
      if (mode === 'level2') {
        drawTransformedGrid(ctx, vp, l2P, {
          range: 7,
          color: 'rgba(234, 88, 12, 0.22)',
          axisColor: 'rgba(234, 88, 12, 0.48)',
        })

        if (l2CoordsB) {
          const comp1 = scale(l2B1, l2CoordsB.x)
          const comp2 = scale(L2_B2, l2CoordsB.y)
          drawPolygon(ctx, vp, [{ x: 0, y: 0 }, comp1, L2_X, comp2], {
            fill: 'rgba(234, 88, 12, 0.08)',
          })
          drawDashedSegment(ctx, vp, comp1, L2_X, 'rgba(22, 163, 74, 0.72)', 1.9, [6, 4])
          drawDashedSegment(ctx, vp, comp2, L2_X, 'rgba(232, 93, 74, 0.72)', 1.9, [6, 4])
        }

        // Fixed blue vector x = (2, 2)
        drawPointTarget(ctx, vp, L2_X, {
          color: PALETTE.vecBlue,
          hit: l2Solved,
          label: l2Solved ? '[x]_B = (1, 0) ✓' : '固定 x = (2, 2)',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, L2_X, {
          color: PALETTE.vecBlue,
          lineWidth: 3.6,
        })

        // Fixed b2 = (-1, 1)
        drawArrow(ctx, vp, { x: 0, y: 0 }, L2_B2, {
          color: PALETTE.jHat,
          lineWidth: 3.2,
          label: 'b₂ 固定',
          labelOffset: { x: -24, y: -15 },
        })

        // Draggable b1
        drawArrow(ctx, vp, { x: 0, y: 0 }, l2B1, {
          color: PALETTE.iHat,
          lineWidth: 3.6,
          label: 'b₁',
          labelOffset: { x: 16, y: 16 },
          handle: true,
          active: activeHandleId === 'l2B1',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // 5) Level 3: Build oblique reflection across y = x using A = P D P^-1
      drawTransformedGrid(ctx, vp, l3P, {
        range: 6,
        color: 'rgba(234, 88, 12, 0.16)',
        axisColor: 'rgba(234, 88, 12, 0.42)',
      })

      // Subtle guide circle for rotating basis dial
      drawCircle(ctx, vp, { x: 0, y: 0 }, 1.5, {
        stroke: 'rgba(234, 88, 12, 0.22)',
        lineWidth: 1.4,
        dash: [5, 5],
      })

      // Ghost standard fox (before reflection)
      drawFox(ctx, vp, IDENTITY_MAT, { alpha: 0.22 })

      // Active reflection axis along b1
      drawLineThroughOrigin(ctx, vp, l3B1, {
        color: l3Solved ? '#16A34A' : ACCENT_ORANGE,
        lineWidth: 2.4,
        dash: [8, 5],
      })

      // Live reflected fox under A = P D P^-1
      drawFox(ctx, vp, l3A)

      // Target purple dashed fox (reflected across y = x)
      drawFoxTargetOutline(ctx, vp, L3_TARGET, {
        color: l3Solved ? '#16A34A' : PALETTE.violet,
        label: l3Solved ? '斜向镜像完成 ✓' : '目标斜向镜像',
      })

      // Rotated orthonormal basis b1 (with dial handle at r = 1.5) & b2
      drawArrow(ctx, vp, { x: 0, y: 0 }, scale(l3B1, 1.5), {
        color: PALETTE.iHat,
        lineWidth: 3.2,
        label: `镜像轴 b₁ (${l3Deg}°)`,
        labelOffset: { x: 34, y: 18 },
        handle: true,
        active: activeHandleId === 'l3B1',
      })
      drawArrow(ctx, vp, { x: 0, y: 0 }, scale(l3B2, 1.0), {
        color: PALETTE.jHat,
        lineWidth: 2.6,
        label: 'b₂',
        labelOffset: { x: -14, y: -14 },
      })

      drawOriginDot(ctx, vp)
    },
    [
      mode,
      exploreTab,
      coordsP,
      coordsX,
      coordsInB,
      coordsB1,
      coordsB2,
      simCurrentMat,
      simP,
      simB1,
      simB2,
      simA,
      simStep,
      simInvP,
      simVec,
      simAction.mat,
      l1C1,
      l1C2,
      l1Preview,
      l1Solved,
      l2P,
      l2CoordsB,
      l2B1,
      l2Solved,
      l3P,
      l3B1,
      l3B2,
      l3A,
      l3Solved,
      l3Deg,
    ],
  )

  // --- Dynamic Metaphor Intro (<= 2 crisp sentences per tab) ---
  const metaphorIntro =
    exploreTab === 'coords' ? (
      <>
        <p>
          同一个向量在空间里位置不变，换一套基向量网格{' '}
          <strong className="text-[#EA580C]">P = [b₁, b₂]</strong>，它的坐标读数就会随之改变。
        </p>
        <p>
          <strong>P</strong> 把新基坐标译回标准坐标，<strong>P⁻¹</strong> 则把标准坐标译成新基坐标。
        </p>
      </>
    ) : (
      <>
        <p>
          面对斜向拉伸或斜向镜像的矩阵 <strong>A</strong>，先用 <strong>P⁻¹</strong> 切到新基视角，做简单操作{' '}
          <strong className="text-[#EA580C]">D</strong>，再用 <strong>P</strong> 切回标准视角。
        </p>
        <p>
          三步合一就是相似矩阵 <strong>A = P D P⁻¹</strong>——不同坐标系里的同一个变换。
        </p>
      </>
    )

  // --- Live KaTeX strings ---
  const liveSimilarEqTex = useMemo(() => {
    const pTex = formatMatTex(simP, '#E85D4A', '#16A34A')
    const dTex = formatMatTex(simAction.mat)
    const invTex = formatMatTex(simInvP)
    const aTex = formatMatTex(simA)
    return `A = ${aTex} = ${pTex} ${dTex} ${invTex}`
  }, [simP, simAction.mat, simInvP, simA])

  const liveCoordsEqTex = useMemo(() => {
    const pTex = formatMatTex(coordsP, '#E85D4A', '#16A34A')
    const xTex = `\\begin{bmatrix} ${fmtNum(coordsX.x, 2)} \\\\ ${fmtNum(coordsX.y, 2)} \\end{bmatrix}`
    if (!coordsInB) {
      return `\\det(P) = 0 \\quad (\\text{共线，无法构成基})`
    }
    const cTex = `\\begin{bmatrix} ${fmtNum(coordsInB.x, 2)} \\\\ ${fmtNum(coordsInB.y, 2)} \\end{bmatrix}`
    return `${xTex}_E = ${pTex}\\,${cTex}_B`
  }, [coordsP, coordsX, coordsInB])

  // --- 3 Progressive Levels ---
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch9-1',
      badge: '热身关',
      title: '读出新基坐标',
      goal: '橙色网格由 b₁=(2,1)、b₂=(-1,1) 铺成。调动滑块 c₁、c₂，让合成向量 c₁b₁ + c₂b₂ 精准命中蓝色向量 x=(3,3)。',
      hint: '顺着橙色网格数格点：沿红色 b₁ 走 2 步到 (4,2)，再沿绿色 b₂ 走 1 步正好到达 (3,3)。',
      successText: '同一个点，标准坐标是 (3, 3)，在新基 B 下记作 (2, 1)——满足 2·(2,1) + 1·(-1,1) = (3,3)。',
      isSolved: l1Solved,
      onReset: () => {
        setL1C1(0.5)
        setL1C2(-0.5)
      },
      controls: (
        <div className="space-y-3.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">合成向量位置</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l1Solved ? '#DCFCE7' : '#FFF7ED',
                color: l1Solved ? '#15803D' : ACCENT_ORANGE,
              }}
            >
              {l1Solved
                ? '命中目标 ✓'
                : `(${fmtNum(l1Preview.x, 2)}, ${fmtNum(l1Preview.y, 2)}) → 目标 (3, 3)`}
            </span>
          </div>

          <div className="space-y-3">
            <WarmSlider
              label="新基第 1 坐标 c₁（沿 b₁ 步数）"
              value={l1C1}
              min={-3}
              max={3}
              step={0.1}
              color={PALETTE.iHat}
              onChange={setL1C1}
            />
            <WarmSlider
              label="新基第 2 坐标 c₂（沿 b₂ 步数）"
              value={l1C2}
              min={-3}
              max={3}
              step={0.1}
              color={PALETTE.jHat}
              onChange={setL1C2}
            />
          </div>

          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-center font-mono text-xs text-[#3F3B36] tabular-nums">
            <span className="font-bold text-[#E85D4A]">{fmtNum(l1C1, 1)}</span>·(2,1) +{' '}
            <span className="font-bold text-[#16A34A]">{fmtNum(l1C2, 1)}</span>·(-1,1) ={' '}
            <span className="font-extrabold text-[#EA580C]">
              ({fmtNum(l1Preview.x, 2)}, {fmtNum(l1Preview.y, 2)})
            </span>
          </div>
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch9-2',
      badge: '实操关',
      title: '换基让向量变简单',
      goal: '蓝色向量 x=(2,2) 与 b₂=(-1,1) 固定。拖动红色基向量 b₁，让 x 在新基下的坐标 [x]_B 变成极简的 (1, 0)。',
      hint: '要让 1·b₁ + 0·b₂ = x，直接把红色基向量 b₁ 拉到与 x=(2,2) 重合即可！',
      successText: '选对基向量，原本复杂的向量在新坐标系里只需写成一个 (1, 0)——这就是换基化简的威力。',
      isSolved: l2Solved,
      onReset: () => setL2B1(L2_INIT_B1),
      controls: (
        <div className="space-y-3.5">
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
              <div className="text-[11px] font-bold text-[#8B857C]">标准坐标 [x]_E</div>
              <div className="mt-0.5 font-mono text-sm font-extrabold text-[#2563EB] tabular-nums">
                (2, 2)
              </div>
            </div>
            <div
              className={`rounded-xl border p-2.5 ${
                l2Solved
                  ? 'border-[#BBF7D0] bg-[#F0FDF4]'
                  : 'border-[#FED7AA] bg-[#FFF7ED]'
              }`}
            >
              <div className="text-[11px] font-bold text-[#8B857C]">当前新基坐标 [x]_B</div>
              <div
                className="mt-0.5 font-mono text-sm font-extrabold tabular-nums"
                style={{ color: l2Solved ? '#15803D' : ACCENT_ORANGE }}
              >
                {l2CoordsB
                  ? `(${fmtNum(l2CoordsB.x, 2)}, ${fmtNum(l2CoordsB.y, 2)})`
                  : '基共线不可逆'}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <WarmSlider
              label="b₁ 横坐标"
              value={l2B1.x}
              min={-3}
              max={3}
              step={0.1}
              color={PALETTE.iHat}
              onChange={(val) => setL2B1((prev) => ({ ...prev, x: val }))}
            />
            <WarmSlider
              label="b₁ 纵坐标"
              value={l2B1.y}
              min={-3}
              max={3}
              step={0.1}
              color={PALETTE.iHat}
              onChange={(val) => setL2B1((prev) => ({ ...prev, y: val }))}
            />
          </div>

          <div className="space-y-1.5 text-xs">
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-1.5 font-bold ${
                Math.abs(l2Det) > 0.4
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#FDE68A] bg-[#FFFBEB] text-[#B45309]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                {Math.abs(l2Det) > 0.4 ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-[#16A34A]" />
                ) : (
                  <Circle className="h-3.5 w-3.5 text-[#D97706]" />
                )}
                基线性无关 (|det P| &gt; 0.4)
              </span>
              <span className="font-mono">|det| = {fmtNum(Math.abs(l2Det), 2)}</span>
            </div>
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-1.5 font-bold ${
                l2Dist < 0.2
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                {l2Dist < 0.2 ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-[#16A34A]" />
                ) : (
                  <Circle className="h-3.5 w-3.5 text-[#A8A29E]" />
                )}
                对齐目标 [x]_B = (1, 0)
              </span>
              <span className="font-mono">误差 {fmtNum(l2Dist, 2)}</span>
            </div>
          </div>
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch9-3',
      badge: '脑洞关',
      title: '用相似变换造斜向镜像',
      goal: '固定简单镜像 D = diag(1, -1)。旋转新基角度 θ（构造 P = R(θ)），让相似矩阵 A = P D P⁻¹ 把狐狸套进 45° 斜向镜像目标框！',
      hint: 'D 是沿第一根基轴 b₁ 做镜像。把橙色镜像轴 b₁ 转到 45°（或 225°）的对角线 y = x 上，小狐狸就刚好套进目标框。',
      successText: 'R(45°)·diag(1,-1)·R(-45°) = [[0,1],[1,0]]！无需硬背斜向镜像公式，换到对齐的基里翻个面再换回来就行。',
      isSolved: l3Solved,
      onReset: () => setL3Deg(0),
      controls: (
        <div className="space-y-3.5">
          <WarmSlider
            label="旋转正交基角度 θ（或拖动右侧镜像轴）"
            value={l3Deg}
            min={0}
            max={360}
            step={1}
            unit="°"
            color={ACCENT_ORANGE}
            onChange={(val) => setL3Deg(Math.round(val))}
          />

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5 text-center">
              <div className="mb-1 text-[11px] font-bold text-[#8B857C]">当前 A = P D P⁻¹</div>
              <MathFormula tex={formatMatTex(l3A)} />
            </div>
            <div className="rounded-xl border border-[#DDD6FE] bg-[#F5F3FF] p-2.5 text-center">
              <div className="mb-1 text-[11px] font-bold text-[#6D28D9]">目标斜向镜像</div>
              <MathFormula tex="\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}" />
            </div>
          </div>

          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">矩阵贴合进度</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l3Solved ? '#DCFCE7' : '#FFF7ED',
                color: l3Solved ? '#15803D' : ACCENT_ORANGE,
              }}
            >
              {l3Solved
                ? `已命中 θ = ${l3Deg}° ✓`
                : `贴合度 ${Math.round(clamp(1 - l3MatErr / 2, 0, 1) * 100)}%`}
            </span>
          </div>
        </div>
      ),
    },
  ]

  // --- Explore Left Controls ---
  const exploreControls = (
    <div className="space-y-4">
      {/* 2-Tab Sub-switcher */}
      <div className="grid grid-cols-2 gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#F3EFE7] p-1">
        <button
          onClick={() => {
            setSimPlaying(false)
            setExploreTab('coords')
          }}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
            exploreTab === 'coords'
              ? 'bg-[#FFFDF9] text-[#EA580C] shadow-xs'
              : 'text-[#57534E] hover:text-[#1F1D1A]'
          }`}
        >
          <Grid2x2 className="h-3.5 w-3.5" />
          <span>同一向量两套坐标</span>
        </button>
        <button
          onClick={() => setExploreTab('similar')}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
            exploreTab === 'similar'
              ? 'bg-[#FFFDF9] text-[#EA580C] shadow-xs'
              : 'text-[#57534E] hover:text-[#1F1D1A]'
          }`}
        >
          <RotateCw className="h-3.5 w-3.5" />
          <span>相似变换 P D P⁻¹</span>
        </button>
      </div>

      {exploreTab === 'coords' ? (
        <div className="space-y-3.5">
          {/* Live Dual Coordinate Readout */}
          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-xl border border-[#DBEAFE] bg-[#EFF6FF]/70 p-2.5">
              <div className="text-[11px] font-bold text-[#1D4ED8]">标准坐标 [x]_E</div>
              <div className="mt-0.5 font-mono text-sm font-extrabold text-[#2563EB] tabular-nums">
                ({fmtNum(coordsX.x, 2)}, {fmtNum(coordsX.y, 2)})
              </div>
            </div>
            <div className="rounded-xl border border-[#FED7AA] bg-[#FFF7ED]/85 p-2.5">
              <div className="text-[11px] font-bold text-[#C2410C]">新基坐标 [x]_B = P⁻¹x</div>
              <div className="mt-0.5 font-mono text-sm font-extrabold text-[#EA580C] tabular-nums">
                {coordsInB
                  ? `(${fmtNum(coordsInB.x, 2)}, ${fmtNum(coordsInB.y, 2)})`
                  : '基共线 (det≈0)'}
              </div>
            </div>
          </div>

          {/* Decomposition line */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-center font-mono text-xs text-[#3F3B36] tabular-nums">
            {coordsInB ? (
              <>
                <span className="font-bold text-[#2563EB]">x</span> ={' '}
                <span className="font-bold text-[#E85D4A]">{fmtNum(coordsInB.x, 2)}</span>·b₁ +{' '}
                <span className="font-bold text-[#16A34A]">{fmtNum(coordsInB.y, 2)}</span>·b₂
              </>
            ) : (
              <span className="font-bold text-[#D97706]">b₁ 与 b₂ 共线，无法唯一表示平面向量</span>
            )}
          </div>

          {/* Basis Presets */}
          <div className="space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-bold text-[#8B857C]">
              <Wand2 className="h-3.5 w-3.5" />
              <span>切换新基网格 P = [b₁, b₂]</span>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {COORDS_BASIS_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  onClick={() => animateCoordsP(preset.mat)}
                  className="rounded-xl border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-2 text-xs font-semibold text-[#3F3B36] transition hover:border-[#FED7AA] hover:bg-[#FFF7ED] active:scale-[0.98] cursor-pointer"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          {/* Compact Fine-tune Sliders */}
          <div className="space-y-2 border-t border-[#EFEAE0] pt-3">
            <div className="flex items-center justify-between text-[11px] font-bold text-[#8B857C]">
              <span>微调新基与向量</span>
              <span>b₁ · b₂ · x</span>
            </div>
            <div className="grid grid-cols-2 gap-x-3.5 gap-y-2">
              <WarmSlider
                label="b₁.x"
                value={coordsB1.x}
                min={-3}
                max={3}
                step={0.1}
                color={PALETTE.iHat}
                onChange={(v) => {
                  cancelPresetAnim()
                  setCoordsP((p) => ({ ...p, a: v }))
                }}
              />
              <WarmSlider
                label="b₂.x"
                value={coordsB2.x}
                min={-3}
                max={3}
                step={0.1}
                color={PALETTE.jHat}
                onChange={(v) => {
                  cancelPresetAnim()
                  setCoordsP((p) => ({ ...p, c: v }))
                }}
              />
              <WarmSlider
                label="b₁.y"
                value={coordsB1.y}
                min={-3}
                max={3}
                step={0.1}
                color={PALETTE.iHat}
                onChange={(v) => {
                  cancelPresetAnim()
                  setCoordsP((p) => ({ ...p, b: v }))
                }}
              />
              <WarmSlider
                label="b₂.y"
                value={coordsB2.y}
                min={-3}
                max={3}
                step={0.1}
                color={PALETTE.jHat}
                onChange={(v) => {
                  cancelPresetAnim()
                  setCoordsP((p) => ({ ...p, d: v }))
                }}
              />
              <WarmSlider
                label="x 横坐标"
                value={coordsX.x}
                min={-3.5}
                max={3.5}
                step={0.1}
                color={PALETTE.vecBlue}
                onChange={(v) => setCoordsX((p) => ({ ...p, x: v }))}
              />
              <WarmSlider
                label="x 纵坐标"
                value={coordsX.y}
                min={-3.5}
                max={3.5}
                step={0.1}
                color={PALETTE.vecBlue}
                onChange={(v) => setCoordsX((p) => ({ ...p, y: v }))}
              />
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-3.5">
          {/* Choose simple action D */}
          <div className="space-y-1.5">
            <div className="text-[11px] font-bold text-[#8B857C]">1. 新基下的简单操作 D</div>
            <div className="grid grid-cols-3 gap-1.5">
              {SIMILAR_ACTIONS.map((act) => {
                const active = simActionId === act.id
                return (
                  <button
                    key={act.id}
                    onClick={() => {
                      setSimActionId(act.id)
                      setSimPlaying(false)
                      setSimStep(0)
                      window.setTimeout(() => setSimPlaying(true), 30)
                    }}
                    className={`rounded-xl border px-2 py-2 text-left transition cursor-pointer ${
                      active
                        ? 'border-[#EA580C] bg-[#FFF7ED] text-[#9A3412]'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4]'
                    }`}
                  >
                    <div className="text-[11px] font-extrabold leading-tight">{act.label}</div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#57534E]">{act.sub}</div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Choose basis P */}
          <div className="space-y-1.5">
            <div className="text-[11px] font-bold text-[#8B857C]">2. 选择新基 P（也可在画布拖拽 b₁、b₂）</div>
            <div className="grid grid-cols-3 gap-1.5">
              {SIMILAR_BASIS_PRESETS.map((bp) => {
                const active = simBasisId === bp.id
                return (
                  <button
                    key={bp.id}
                    onClick={() => {
                      setSimBasisId(bp.id)
                      setSimP(bp.mat)
                    }}
                    className={`rounded-xl border px-2 py-1.5 text-center text-xs font-bold transition cursor-pointer ${
                      active
                        ? 'border-[#EA580C] bg-[#FFF7ED] text-[#9A3412]'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4]'
                    }`}
                  >
                    {bp.label}
                  </button>
                )
              })}
            </div>
          </div>

          {/* 3-Step Scrubber + Play/Pause */}
          <div className="space-y-2.5 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
            <div className="flex items-center justify-between gap-2">
              <span
                className="rounded-full px-2.5 py-0.5 text-[11px] font-extrabold text-white"
                style={{ backgroundColor: getSimilarStageMeta(simStep).color }}
              >
                {getSimilarStageMeta(simStep).badge}
              </span>
              <button
                onClick={() => {
                  if (simPlaying) {
                    setSimPlaying(false)
                  } else {
                    if (simStep >= 2.98) setSimStep(0)
                    setSimPlaying(true)
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#EA580C] px-3 py-1 text-xs font-bold text-white shadow-xs hover:brightness-105 cursor-pointer"
              >
                {simPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{simPlaying ? '暂停' : simStep >= 2.98 ? '重播三步' : '播放三步'}</span>
              </button>
            </div>

            <WarmSlider
              label="三步拆解进度 (P⁻¹ → D → P)"
              value={simStep}
              min={0}
              max={3}
              step={0.02}
              color={getSimilarStageMeta(simStep).color}
              onChange={(v) => {
                setSimPlaying(false)
                setSimStep(v)
              }}
            />

            <div className="grid grid-cols-4 gap-1">
              {[
                { val: 0, label: '0 原态' },
                { val: 1, label: '1 P⁻¹换基' },
                { val: 2, label: '2 D简操作' },
                { val: 3, label: '3 P还原' },
              ].map((st) => (
                <button
                  key={st.val}
                  onClick={() => {
                    setSimPlaying(false)
                    setSimStep(st.val)
                  }}
                  className={`rounded-lg py-1 text-[11px] font-bold transition cursor-pointer ${
                    Math.abs(simStep - st.val) < 0.08
                      ? 'bg-[#1F1D1A] text-[#FFFDF9]'
                      : 'border border-[#E6DFD3] bg-[#FFFDF9] text-[#57534E] hover:bg-[#EFEAE0]'
                  }`}
                >
                  {st.label}
                </button>
              ))}
            </div>
          </div>

          {/* Live P, D, P^-1 and A readout */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2 overflow-x-auto text-center">
            <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-[#8B857C]">
              A = P · D · P⁻¹ 实时矩阵
            </div>
            <div className="text-[11px]">
              <MathFormula tex={liveSimilarEqTex} />
            </div>
          </div>
        </div>
      )}
    </div>
  )

  // --- Canvas Viewport Radius & Hint ---
  const unitsRadius =
    mode === 'level1'
      ? 4.4
      : mode === 'level2'
        ? 3.8
        : mode === 'level3'
          ? 2.5
          : exploreTab === 'coords'
            ? 4.2
            : 3.8

  const canvasHint =
    mode === 'explore'
      ? exploreTab === 'coords'
        ? '拖拽蓝色 x、红色 b₁ 或绿色 b₂，观察两套坐标实时翻译'
        : '拖动滑块播放 P⁻¹ → D → P 三步动画，或拖拽 v、b₁、b₂'
      : mode === 'level1'
        ? '观察橙色网格，调节左侧 c₁、c₂ 滑块让合成向量命中 (3, 3)'
        : mode === 'level2'
          ? '拖动红色基向量 b₁（自动吸附 0.5），使 [x]_B = (1, 0)'
          : '拖动橙色镜像轴 b₁ 或调节左侧角度 θ，套进紫色目标镜像'

  // --- Canvas Top Overlay ---
  const canvasOverlay = useMemo(() => {
    if (mode === 'explore' && exploreTab === 'coords') {
      return (
        <>
          <MatrixBadge
            matrix={coordsP}
            label="P"
            iColor={PALETTE.iHat}
            jColor={PALETTE.jHat}
            extra={
              <span
                className="font-bold whitespace-nowrap"
                style={{ color: Math.abs(coordsDet) <= 0.05 ? '#D97706' : '#57534E' }}
              >
                det = {fmtNum(coordsDet, 2)}
              </span>
            }
          />
          <div className="flex flex-wrap gap-1.5">
            <VectorBadge vec={coordsX} label="[x]_E" color={PALETTE.vecBlue} />
            {coordsInB ? (
              <VectorBadge vec={coordsInB} label="[x]_B" color={ACCENT_ORANGE} />
            ) : (
              <div className="pointer-events-auto inline-flex items-center rounded-xl border border-[#FDE68A] bg-[#FFFBEB]/95 px-3 py-1.5 text-xs font-bold text-[#B45309] shadow-sm">
                基共线不可逆
              </div>
            )}
          </div>
        </>
      )
    }

    if (mode === 'explore' && exploreTab === 'similar') {
      const stage = getSimilarStageMeta(simStep)
      return (
        <>
          <MatrixBadge
            matrix={simA}
            label="A"
            iColor="#7C3AED"
            jColor="#7C3AED"
            extra={
              <span className="font-mono font-bold text-[#57534E] whitespace-nowrap">
                P·D·P⁻¹
              </span>
            }
          />
          <div
            className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-extrabold shadow-sm backdrop-blur-xs"
            style={{
              borderColor: `${stage.color}40`,
              backgroundColor: 'rgba(255, 253, 249, 0.94)',
              color: stage.color,
            }}
          >
            <Compass className="h-3.5 w-3.5" />
            <span>{stage.badge}</span>
          </div>
        </>
      )
    }

    if (mode === 'level1') {
      return (
        <>
          <MatrixBadge matrix={L1_P} label="P" iColor={PALETTE.iHat} jColor={PALETTE.jHat} />
          <div className="flex flex-wrap gap-1.5">
            <VectorBadge vec={L1_X} label="[x]_E" color={PALETTE.vecBlue} />
            <VectorBadge vec={{ x: l1C1, y: l1C2 }} label="[x]_B 猜测" color={l1Solved ? '#16A34A' : ACCENT_ORANGE} />
          </div>
        </>
      )
    }

    if (mode === 'level2') {
      return (
        <>
          <MatrixBadge matrix={l2P} label="P" iColor={PALETTE.iHat} jColor={PALETTE.jHat} />
          {l2CoordsB ? (
            <VectorBadge
              vec={l2CoordsB}
              label="[x]_B"
              color={l2Solved ? '#16A34A' : ACCENT_ORANGE}
            />
          ) : (
            <div className="pointer-events-auto rounded-xl border border-[#FDE68A] bg-[#FFFBEB]/95 px-3 py-1.5 text-xs font-bold text-[#B45309]">
              基共线不可逆
            </div>
          )}
        </>
      )
    }

    return (
      <>
        <MatrixBadge
          matrix={l3A}
          label="A"
          iColor={l3Solved ? '#16A34A' : ACCENT_ORANGE}
          jColor={l3Solved ? '#16A34A' : ACCENT_ORANGE}
          extra={
            <span className="font-mono font-bold text-[#57534E]">θ = {l3Deg}°</span>
          }
        />
        <div
          className="pointer-events-auto inline-flex items-center rounded-xl border px-3 py-1.5 text-xs font-extrabold shadow-sm backdrop-blur-xs"
          style={{
            borderColor: l3Solved ? '#BBF7D0' : '#DDD6FE',
            backgroundColor: l3Solved ? 'rgba(240, 253, 244, 0.95)' : 'rgba(245, 243, 255, 0.94)',
            color: l3Solved ? '#15803D' : '#6D28D9',
          }}
        >
          {l3Solved ? '斜向镜像完美匹配 ✓' : 'D = diag(1, -1) · 旋转镜像轴'}
        </div>
      </>
    )
  }, [
    mode,
    exploreTab,
    coordsP,
    coordsDet,
    coordsX,
    coordsInB,
    simA,
    simStep,
    l1C1,
    l1C2,
    l1Solved,
    l2P,
    l2CoordsB,
    l2Solved,
    l3A,
    l3Solved,
    l3Deg,
  ])

  return (
    <ChapterLayout
      chapterId={9}
      mode={mode}
      onModeChange={(nextMode) => {
        cancelPresetAnim()
        setSimPlaying(false)
        setMode(nextMode)
      }}
      onNavigate={onNavigate}
      metaphorIntro={metaphorIntro}
      exploreControls={exploreControls}
      formulaContent={
        <div className="space-y-2.5">
          <p className="text-[#57534E]">
            基向量按列排成过渡矩阵 <MathFormula tex="P = [\mathbf{b}_1\ \mathbf{b}_2]" />，坐标翻译公式为：
          </p>
          <MathFormula
            block
            tex="[\mathbf{x}]_E = P\,[\mathbf{x}]_B \quad \Longleftrightarrow \quad [\mathbf{x}]_B = P^{-1}[\mathbf{x}]_E"
          />
          {exploreTab === 'coords' ? (
            <MathFormula block tex={liveCoordsEqTex} />
          ) : (
            <>
              <p className="text-[#57534E]">
                同一变换在新基下是 <MathFormula tex="D" />，在标准基下的相似矩阵即为：
              </p>
              <MathFormula block tex="A = P\,D\,P^{-1}" />
              <MathFormula block tex={liveSimilarEqTex} />
            </>
          )}
          <p className="rounded-xl bg-[#FAF7F0] p-2.5 text-xs leading-relaxed text-[#57534E]">
            <Sparkles className="mr-1 inline h-3.5 w-3.5 text-[#D97706]" />
            相似矩阵 <MathFormula tex="A" /> 与 <MathFormula tex="D" /> 共享相同的特征值与行列式，只是观察坐标系不同。
          </p>
        </div>
      }
      applicationNote={
        <p>
          <strong>3D 游戏引擎</strong>里的局部/世界/相机坐标系切换、<strong>机器人关节运动学</strong>以及{' '}
          <strong>特征对角化（A = PΛP⁻¹）</strong>快速算矩阵高次幂，核心全都是基变换与相似矩阵。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={unitsRadius}
          handles={handles}
          onDragHandle={handleDragHandle}
          render={renderCanvas}
          hint={canvasHint}
          overlay={canvasOverlay}
        />
      }
    />
  )
}
