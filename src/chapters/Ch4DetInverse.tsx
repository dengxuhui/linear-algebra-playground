import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, History, RotateCcw, Sparkles, Zap } from 'lucide-react'
import {
  IDENTITY_MAT,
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
  snapVecIfClose,
  type Mat2,
  type Vec2,
} from '../math/vec2'
import {
  PALETTE,
  clearPaper,
  drawArrow,
  drawFox,
  drawFoxTargetOutline,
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

interface PresetSpec {
  id: string
  label: string
  mat: Mat2
  accent: string
}

const EXPLORE_PRESETS: PresetSpec[] = [
  { id: 'scale2', label: '放大 2x', mat: { a: 2, b: 0, c: 0, d: 2 }, accent: '#16A34A' },
  { id: 'shear', label: '剪切（面积不变!）', mat: { a: 1, b: 0, c: 1.5, d: 1 }, accent: '#2563EB' },
  { id: 'mirror', label: '镜像翻面 (det=-1)', mat: { a: -1, b: 0, c: 0, d: 1 }, accent: '#E85D4A' },
  { id: 'squash', label: '降维压扁 (det=0)', mat: { a: 2, b: 1, c: 1, d: 0.5 }, accent: '#D97706' },
  { id: 'reset', label: '还原', mat: IDENTITY_MAT, accent: '#57534E' },
]

const L2_WARP_A: Mat2 = { a: 2, b: 0, c: 1, d: 1 }
const L3_MAT_A: Mat2 = { a: 2, b: 1, c: -1, d: 1 }
const L3_SINGULAR_A: Mat2 = { a: 2, b: 1, c: 2, d: 1 }
const L3_TARGET_B: Vec2 = { x: 1, y: 2 }
const L3_START_X: Vec2 = { x: -1, y: 1.5 }

function easeInOut(t: number): number {
  const c = clamp(t, 0, 1)
  return c < 0.5 ? 2 * c * c : 1 - (-2 * c + 2) ** 2 / 2
}

function getDetTone(d: number): {
  label: string
  bg: string
  text: string
  border: string
  dot: string
} {
  if (Math.abs(d) < 0.08) {
    return {
      label: 'det ≈ 0 · 降维奇异',
      bg: '#FFFBEB',
      text: '#B45309',
      border: '#FDE68A',
      dot: '#D97706',
    }
  }
  if (d < 0) {
    return {
      label: `det = ${fmtNum(d, 2)} · 翻面`,
      bg: '#FEF2F0',
      text: '#C83E2B',
      border: '#FECACA',
      dot: '#E85D4A',
    }
  }
  return {
    label: `det = ${fmtNum(d, 2)} · 正面`,
    bg: '#F0FDF4',
    text: '#15803D',
    border: '#BBF7D0',
    dot: '#16A34A',
  }
}

interface Ch4DetInverseProps {
  onNavigate: (route: string) => void
}

export const Ch4DetInverse: React.FC<Ch4DetInverseProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  // Explore state
  const [expMat, setExpMat] = useState<Mat2>({ a: 1.5, b: 0, c: 0.5, d: 1.5 })
  const [jamWarning, setJamWarning] = useState<boolean>(false)
  const [isRewinding, setIsRewinding] = useState<boolean>(false)
  const animRafRef = useRef<number | null>(null)

  // Level 1 state: start at identity (det = 1), goal det = -2
  const [l1Mat, setL1Mat] = useState<Mat2>(IDENTITY_MAT)

  // Level 2 state: fixed warp A, user adjusts B starting from Identity
  const [l2MatB, setL2MatB] = useState<Mat2>(IDENTITY_MAT)

  // Level 3 state: drag input x to make A*x hit b=(1,2), plus singular toggle
  const [l3VecX, setL3VecX] = useState<Vec2>(L3_START_X)
  const [singularDemo, setSingularDemo] = useState<boolean>(false)

  const cancelExploreAnim = useCallback(() => {
    if (animRafRef.current !== null) {
      cancelAnimationFrame(animRafRef.current)
      animRafRef.current = null
    }
    setIsRewinding(false)
  }, [])

  useEffect(() => {
    return () => {
      if (animRafRef.current !== null) cancelAnimationFrame(animRafRef.current)
    }
  }, [])

  const animateExploreTo = useCallback(
    (fromMat: Mat2, toMat: Mat2, durationMs = 460, rewindMode = false) => {
      cancelExploreAnim()
      const startTime = performance.now()
      const invForRewind = rewindMode ? invMat(fromMat) : null
      if (rewindMode) setIsRewinding(true)

      const step = (now: number) => {
        const rawT = clamp((now - startTime) / durationMs, 0, 1)
        const e = easeInOut(rawT)
        if (rewindMode && invForRewind) {
          // Physically animate applying A^-1 incrementally onto the deformed space
          const partialInv = lerpMat(IDENTITY_MAT, invForRewind, e)
          setExpMat(mulMat(partialInv, fromMat))
        } else {
          setExpMat(lerpMat(fromMat, toMat, e))
        }
        if (rawT < 1) {
          animRafRef.current = requestAnimationFrame(step)
        } else {
          setExpMat(toMat)
          animRafRef.current = null
          setIsRewinding(false)
        }
      }

      animRafRef.current = requestAnimationFrame(step)
    },
    [cancelExploreAnim],
  )

  const handleApplyPreset = (mat: Mat2) => {
    setJamWarning(false)
    animateExploreTo(expMat, mat, 420, false)
  }

  const handleTimeRewind = () => {
    const d = det(expMat)
    if (Math.abs(d) < 0.08) {
      cancelExploreAnim()
      setJamWarning(true)
      return
    }
    setJamWarning(false)
    if (matDist(expMat, IDENTITY_MAT) < 0.02) return
    animateExploreTo(expMat, IDENTITY_MAT, 780, true)
  }

  const handleModeChange = (nextMode: ChapterMode) => {
    cancelExploreAnim()
    setJamWarning(false)
    if (nextMode !== 'level3') setSingularDemo(false)
    setMode(nextMode)
  }

  // Derived quantities
  const expDet = det(expMat)
  const expInv = useMemo(() => invMat(expMat), [expMat])
  const expDetTone = getDetTone(expDet)

  const l1Det = det(l1Mat)
  const isL1Solved = Math.abs(l1Det - -2) < 0.15

  const l2Combined = useMemo(() => mulMat(l2MatB, L2_WARP_A), [l2MatB])
  const l2Err = matDist(l2Combined, IDENTITY_MAT)
  const isL2Solved = l2Err < 0.16

  const activeL3MatA = singularDemo ? L3_SINGULAR_A : L3_MAT_A
  const l3OutputAx = useMemo(() => applyMat(activeL3MatA, l3VecX), [activeL3MatA, l3VecX])
  const l3DistToB = dist(l3OutputAx, L3_TARGET_B)
  const isL3Solved = !singularDemo && l3DistToB < 0.2

  // Draggable handles per mode
  const handles: DragHandle[] = useMemo(() => {
    if (mode === 'explore') {
      const { iHat, jHat } = matBasis(expMat)
      return [
        { id: 'iHat', pos: iHat },
        { id: 'jHat', pos: jHat },
      ]
    }
    if (mode === 'level1') {
      const { iHat, jHat } = matBasis(l1Mat)
      return [
        { id: 'iHat', pos: iHat },
        { id: 'jHat', pos: jHat },
      ]
    }
    if (mode === 'level2') {
      const { iHat, jHat } = matBasis(l2MatB)
      return [
        { id: 'bI', pos: iHat },
        { id: 'bJ', pos: jHat },
      ]
    }
    return [{ id: 'vecX', pos: l3VecX }]
  }, [mode, expMat, l1Mat, l2MatB, l3VecX])

  const handleDragHandle = useCallback(
    (id: string, worldPos: Vec2) => {
      if (mode === 'explore') {
        cancelExploreAnim()
        const clamped = { x: clamp(worldPos.x, -4, 4), y: clamp(worldPos.y, -4, 4) }
        const snapped = snapVecIfClose(clamped, 0.5, 0.12)
        setExpMat((prev) => {
          const { iHat, jHat } = matBasis(prev)
          const next = id === 'iHat' ? matFromBasis(snapped, jHat) : matFromBasis(iHat, snapped)
          if (Math.abs(det(next)) >= 0.08) setJamWarning(false)
          return next
        })
        return
      }
      if (mode === 'level1') {
        const clamped = { x: clamp(worldPos.x, -4, 4), y: clamp(worldPos.y, -4, 4) }
        const snapped = snapVecIfClose(clamped, 0.5, 0.12)
        setL1Mat((prev) => {
          const { iHat, jHat } = matBasis(prev)
          return id === 'iHat' ? matFromBasis(snapped, jHat) : matFromBasis(iHat, snapped)
        })
        return
      }
      if (mode === 'level2') {
        const clamped = { x: clamp(worldPos.x, -2.5, 2.5), y: clamp(worldPos.y, -2.5, 2.5) }
        const snapped = snapVecIfClose(clamped, 0.25, 0.09)
        setL2MatB((prev) => {
          const { iHat, jHat } = matBasis(prev)
          return id === 'bI' ? matFromBasis(snapped, jHat) : matFromBasis(iHat, snapped)
        })
        return
      }
      if (mode === 'level3' && id === 'vecX') {
        const clamped = { x: clamp(worldPos.x, -3.5, 3.5), y: clamp(worldPos.y, -3.5, 3.5) }
        const snapped = snapVecIfClose(clamped, 0.5, 0.12)
        setL3VecX(snapped)
      }
    },
    [mode, cancelExploreAnim],
  )

  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp)

      if (mode === 'explore' || mode === 'level1') {
        const mat = mode === 'explore' ? expMat : l1Mat
        const d = det(mat)
        const { iHat, jHat } = matBasis(mat)

        drawTransformedGrid(ctx, vp, mat)

        // Highlight collapsed 1D subspace line when singular
        if (Math.abs(d) < 0.08) {
          const lineDir = Math.hypot(iHat.x, iHat.y) > 0.05 ? iHat : jHat
          drawLineThroughOrigin(ctx, vp, lineDir, {
            color: PALETTE.gold,
            lineWidth: 3.2,
            dash: [8, 5],
            alpha: 0.9,
          })
        }

        drawUnitSquareArea(ctx, vp, mat, { showLabel: true })
        drawFox(ctx, vp, mat, { alpha: 0.72 })

        drawArrow(ctx, vp, { x: 0, y: 0 }, iHat, {
          color: PALETTE.iHat,
          label: `î (${fmtNum(iHat.x, 1)}, ${fmtNum(iHat.y, 1)})`,
          labelOffset: { x: 16, y: 16 },
          handle: true,
          active: activeHandleId === 'iHat',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, jHat, {
          color: PALETTE.jHat,
          label: `ĵ (${fmtNum(jHat.x, 1)}, ${fmtNum(jHat.y, 1)})`,
          labelOffset: { x: -16, y: -18 },
          handle: true,
          active: activeHandleId === 'jHat',
        })

        drawOriginDot(ctx, vp)
        return
      }

      if (mode === 'level2') {
        drawTransformedGrid(ctx, vp, l2Combined)

        // Faint ghost of original warped fox A
        drawFox(ctx, vp, L2_WARP_A, { alpha: 0.18 })
        const ghostTop = worldToScreen(vp, applyMat(L2_WARP_A, { x: 0.65, y: 1.08 }))
        drawPillLabel(ctx, ghostTop.x, ghostTop.y, '被扭曲的 A', '#9A9287', 'rgba(255,253,249,0.88)')

        // Target outline at Identity
        drawFoxTargetOutline(ctx, vp, IDENTITY_MAT, {
          color: isL2Solved ? '#16A34A' : PALETTE.violet,
          label: isL2Solved ? '✓ 时光倒流成功' : '还原目标 I',
        })

        // Live combined result B * A
        drawUnitSquareArea(ctx, vp, l2Combined, { showLabel: false })
        drawFox(ctx, vp, l2Combined, { alpha: 0.92 })

        // Draggable basis handles of candidate inverse B
        const { iHat: bI, jHat: bJ } = matBasis(l2MatB)
        drawArrow(ctx, vp, { x: 0, y: 0 }, bI, {
          color: PALETTE.iHat,
          dashed: true,
          lineWidth: 2.8,
          label: `B 第1列 (${fmtNum(bI.x, 2)}, ${fmtNum(bI.y, 2)})`,
          labelOffset: { x: 20, y: 20 },
          handle: true,
          active: activeHandleId === 'bI',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, bJ, {
          color: PALETTE.jHat,
          dashed: true,
          lineWidth: 2.8,
          label: `B 第2列 (${fmtNum(bJ.x, 2)}, ${fmtNum(bJ.y, 2)})`,
          labelOffset: { x: -16, y: -22 },
          handle: true,
          active: activeHandleId === 'bJ',
        })

        drawOriginDot(ctx, vp)
        return
      }

      // Level 3: Ax = b & singular trap demo
      drawTransformedGrid(ctx, vp, activeL3MatA, {
        color: singularDemo ? 'rgba(217, 119, 6, 0.25)' : 'rgba(37, 99, 235, 0.15)',
        axisColor: singularDemo ? 'rgba(217, 119, 6, 0.55)' : 'rgba(37, 99, 235, 0.34)',
      })

      if (singularDemo) {
        drawLineThroughOrigin(ctx, vp, { x: 2, y: 1 }, {
          color: PALETTE.gold,
          lineWidth: 3.5,
          dash: [9, 5],
          alpha: 0.92,
        })
        const lineTag = worldToScreen(vp, { x: -2.4, y: -1.55 })
        drawPillLabel(ctx, lineTag.x, lineTag.y, 'det=0 陷阱：所有 A·x 被锁在这条线上', '#B45309', '#FFFBEB')
      }

      // Subtle dashed line connecting A*x to target b
      const scAx = worldToScreen(vp, l3OutputAx)
      const scB = worldToScreen(vp, L3_TARGET_B)
      ctx.save()
      ctx.strokeStyle = isL3Solved ? '#16A34A' : 'rgba(217, 119, 6, 0.45)'
      ctx.lineWidth = 1.6
      ctx.setLineDash([4, 4])
      ctx.beginPath()
      ctx.moveTo(scAx.x, scAx.y)
      ctx.lineTo(scB.x, scB.y)
      ctx.stroke()
      ctx.restore()

      // Golden target point b = (1, 2)
      drawPointTarget(ctx, vp, L3_TARGET_B, {
        color: PALETTE.gold,
        label: isL3Solved ? '✓ 精准命中 b = (1, 2)' : '目标 b = (1, 2)',
        hit: isL3Solved,
      })

      // Output vector A*x (amber, turns green on hit)
      drawArrow(ctx, vp, { x: 0, y: 0 }, l3OutputAx, {
        color: isL3Solved ? '#16A34A' : PALETTE.gold,
        lineWidth: 3.6,
        label: `输出 A·x (${fmtNum(l3OutputAx.x, 1)}, ${fmtNum(l3OutputAx.y, 1)})`,
        labelOffset: { x: 16, y: 18 },
      })

      // Draggable blue input vector x
      drawArrow(ctx, vp, { x: 0, y: 0 }, l3VecX, {
        color: PALETTE.vecBlue,
        lineWidth: 3.4,
        label: `输入 x (${fmtNum(l3VecX.x, 1)}, ${fmtNum(l3VecX.y, 1)})`,
        labelOffset: { x: -18, y: -18 },
        handle: true,
        active: activeHandleId === 'vecX',
      })

      drawOriginDot(ctx, vp)
    },
    [
      mode,
      expMat,
      l1Mat,
      l2MatB,
      l2Combined,
      isL2Solved,
      activeL3MatA,
      singularDemo,
      l3OutputAx,
      l3VecX,
      isL3Solved,
    ],
  )

  const canvasOverlay = useMemo(() => {
    if (mode === 'explore') {
      return (
        <>
          <MatrixBadge
            matrix={expMat}
            label="A"
            extra={
              <span
                className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-extrabold tabular-nums"
                style={{
                  backgroundColor: expDetTone.bg,
                  color: expDetTone.text,
                  borderColor: expDetTone.border,
                }}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: expDetTone.dot }}
                />
                {expDetTone.label}
              </span>
            }
          />
          {isRewinding && (
            <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full border border-[#BBF7D0] bg-[#F0FDF4]/95 px-3 py-1 text-xs font-extrabold text-[#15803D] shadow-xs">
              <History className="h-3.5 w-3.5 animate-spin" />
              正在乘以 A⁻¹ 时光倒流...
            </div>
          )}
        </>
      )
    }

    if (mode === 'level1') {
      const tone = getDetTone(l1Det)
      return (
        <MatrixBadge
          matrix={l1Mat}
          label="A"
          extra={
            <span
              className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-extrabold tabular-nums"
              style={{
                backgroundColor: isL1Solved ? '#F0FDF4' : tone.bg,
                color: isL1Solved ? '#15803D' : tone.text,
                borderColor: isL1Solved ? '#BBF7D0' : tone.border,
              }}
            >
              {isL1Solved ? '✓ det = -2 达成！' : `当前 det = ${fmtNum(l1Det, 2)}（目标 -2）`}
            </span>
          }
        />
      )
    }

    if (mode === 'level2') {
      return (
        <div className="flex flex-wrap items-center gap-2">
          <MatrixBadge matrix={l2MatB} label="B" />
          <MatrixBadge
            matrix={l2Combined}
            label="B·A"
            extra={
              <span className={`font-bold ${isL2Solved ? 'text-[#16A34A]' : 'text-[#8B857C]'}`}>
                {isL2Solved ? '✓ 已还原为单位矩阵 I' : `距 I 偏差 ${fmtNum(l2Err, 2)}`}
              </span>
            }
          />
        </div>
      )
    }

    return (
      <div className="flex flex-wrap items-center gap-2">
        <MatrixBadge
          matrix={activeL3MatA}
          label={singularDemo ? 'A(奇异)' : 'A'}
          extra={
            <span
              className={`font-extrabold ${
                singularDemo ? 'text-[#D97706]' : 'text-[#16A34A]'
              }`}
            >
              det = {fmtNum(det(activeL3MatA), 1)}
            </span>
          }
        />
        <VectorBadge vec={l3VecX} label="x" color={PALETTE.vecBlue} />
        <VectorBadge
          vec={l3OutputAx}
          label="A·x"
          color={isL3Solved ? '#16A34A' : PALETTE.gold}
        />
      </div>
    )
  }, [
    mode,
    expMat,
    expDetTone,
    isRewinding,
    l1Mat,
    l1Det,
    isL1Solved,
    l2MatB,
    l2Combined,
    isL2Solved,
    l2Err,
    activeL3MatA,
    singularDemo,
    l3VecX,
    l3OutputAx,
    isL3Solved,
  ])

  // Level 1 visual det gauge position (-4 to +4 mapped to 0..100%)
  const l1GaugePct = clamp(((l1Det + 4) / 8) * 100, 0, 100)
  const l1TargetPct = ((-2 + 4) / 8) * 100 // 25%

  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch4-1',
      badge: '热身关',
      title: '掌控橡皮泥面积倍率',
      goal: '拖动右侧画布上的红绿基向量 î 和 ĵ，把单位正方形橡皮泥既“翻个面”（负行列式），又拉成 2 倍面积，让行列式 det(A) = -2！',
      hint: '把 î 和 ĵ 的左右相对顺序调反就能翻面（det 变负）！比如把红箭头 î 拖到 (-2, 0)，绿箭头 ĵ 保持在 (0, 1)，面积就是 2×1=2 且朝向翻面，det = -2！（答案不止一种哦）',
      successText: '漂亮！只要翻了面且平行四边形面积等于 2，不管形状怎么斜，行列式都恰好是 -2！',
      isSolved: isL1Solved,
      onReset: () => setL1Mat(IDENTITY_MAT),
      controls: (
        <div className="space-y-3">
          {/* Det Gauge */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3.5 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-[#3F3B36]">有向面积仪表盘 det(A)</span>
              <span
                className={`font-mono text-sm font-extrabold tabular-nums ${
                  isL1Solved
                    ? 'text-[#16A34A]'
                    : l1Det < 0
                      ? 'text-[#E85D4A]'
                      : 'text-[#2563EB]'
                }`}
              >
                {fmtNum(l1Det, 2)} / 目标 -2
              </span>
            </div>

            <div className="relative h-4 rounded-full bg-gradient-to-r from-[#FEE2E2] via-[#FEF3C7] to-[#DCFCE7] border border-[#E6DFD3]">
              {/* Zero line */}
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-[#A8A29E]"
                style={{ left: '50%' }}
              />
              {/* Target marker at -2 */}
              <div
                className="absolute -top-1 -bottom-1 w-2 -translate-x-1/2 rounded-full border-2 border-[#7C3AED] bg-[#FFFDF9]"
                style={{ left: `${l1TargetPct}%` }}
                title="目标 det = -2"
              />
              {/* Live needle */}
              <div
                className="absolute top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow-md transition-[left] duration-75"
                style={{
                  left: `${l1GaugePct}%`,
                  backgroundColor: isL1Solved ? '#16A34A' : l1Det < 0 ? '#E85D4A' : '#2563EB',
                }}
              />
            </div>

            <div className="flex justify-between font-mono text-[10px] font-bold text-[#8B857C]">
              <span>-4</span>
              <span className="text-[#7C3AED]">目标 -2</span>
              <span>0 (压扁)</span>
              <span>+2</span>
              <span>+4</span>
            </div>
          </div>

          {/* Two condition checklist */}
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div
              className={`rounded-xl border px-3 py-2 font-bold ${
                l1Det < -0.05
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#E6DFD3] bg-[#FAF8F4] text-[#78716C]'
              }`}
            >
              {l1Det < -0.05 ? '✓ 已翻面 (det < 0)' : '○ 需要翻面 (det < 0)'}
            </div>
            <div
              className={`rounded-xl border px-3 py-2 font-bold ${
                Math.abs(Math.abs(l1Det) - 2) < 0.15
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#E6DFD3] bg-[#FAF8F4] text-[#78716C]'
              }`}
            >
              {Math.abs(Math.abs(l1Det) - 2) < 0.15
                ? '✓ 面积倍率 ≈ 2x'
                : `○ 面积倍率 ${fmtNum(Math.abs(l1Det), 2)}x`}
            </div>
          </div>
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch4-2',
      badge: '实操关',
      title: '启动时光倒流还原',
      goal: '小狐狸被矩阵 A = [[2, 1], [0, 1]] 拉宽又推斜了！请亲手构造逆矩阵 B（直接拖拽画布上 B 的虚线红绿列，或微调下方滑块），让合成结果 B·A 把小狐狸严丝合缝送回紫色目标框 I！',
      hint: 'A 先把横坐标拉长 2 倍并加了 1 倍的 y。想倒回去：B 的第 1 列应把横方向缩回一半 (0.5, 0)；第 2 列既要保持 y 不变，还要抵消掉向右推的偏移，试试 (-0.5, 1)！',
      successText: '时光倒流机启动成功！你亲手配出了 A⁻¹ = [[0.5, -0.5], [0, 1]]，满足 A⁻¹·A = I！',
      isSolved: isL2Solved,
      onReset: () => setL2MatB(IDENTITY_MAT),
      controls: (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-xs">
            <span className="font-bold text-[#57534E]">
              固定变形矩阵 A = [[2, 1], [0, 1]]
            </span>
            <span className="font-mono font-bold text-[#16A34A]">det(A) = 2</span>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-2 rounded-xl border border-[#FECACA] bg-[#FEF2F0]/55 p-2.5">
              <div className="text-[11px] font-extrabold text-[#E85D4A]">B 的第 1 列 (a, b)</div>
              <WarmSlider
                label="a (x 分量)"
                value={l2MatB.a}
                min={-2}
                max={2}
                step={0.25}
                color="#E85D4A"
                onChange={(v) => setL2MatB((m) => ({ ...m, a: v }))}
              />
              <WarmSlider
                label="b (y 分量)"
                value={l2MatB.b}
                min={-2}
                max={2}
                step={0.25}
                color="#E85D4A"
                onChange={(v) => setL2MatB((m) => ({ ...m, b: v }))}
              />
            </div>

            <div className="space-y-2 rounded-xl border border-[#BBF7D0] bg-[#F0FDF4]/55 p-2.5">
              <div className="text-[11px] font-extrabold text-[#16A34A]">B 的第 2 列 (c, d)</div>
              <WarmSlider
                label="c (x 分量)"
                value={l2MatB.c}
                min={-2}
                max={2}
                step={0.25}
                color="#16A34A"
                onChange={(v) => setL2MatB((m) => ({ ...m, c: v }))}
              />
              <WarmSlider
                label="d (y 分量)"
                value={l2MatB.d}
                min={-2}
                max={2}
                step={0.25}
                color="#16A34A"
                onChange={(v) => setL2MatB((m) => ({ ...m, d: v }))}
              />
            </div>
          </div>

          <p className="text-[11px] text-[#78716C]">
            小技巧：也可以直接拖拽画布上虚线标注的 <b>B 第1列 / 第2列</b>（已开启 0.25 吸附）。
          </p>
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch4-3',
      badge: '脑洞关',
      title: '逆推 Ax=b 与降维打击',
      goal: '解方程 A·x = b 的几何本质是什么？就是寻找一个输入向量 x，让它经过矩阵 A 变换后正好落到金色目标点 b = (1, 2)！拖动蓝色箭头 x，把橙色输出 A·x 精准送进靶心。',
      hint: '观察 A = [[2, -1], [1, 1]]，我们想让 2x₁ - x₂ = 1 且 x₁ + x₂ = 2。把两式相加得 3x₁ = 3，所以 x₁ = 1, x₂ = 1！把蓝色箭头拖到 (1, 1) 试试！',
      successText: '解方程瞬间通透！只要 det(A) ≠ 0，每个目标点 b 都对应唯一解 x = A⁻¹b；一旦 det(A) = 0，空间被压成线，线外的目标将永远无解！',
      isSolved: isL3Solved,
      onReset: () => {
        setSingularDemo(false)
        setL3VecX(L3_START_X)
      },
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-xs">
            <span className="font-bold text-[#57534E]">当前距离目标 b = (1, 2)</span>
            <span
              className={`font-mono text-sm font-extrabold tabular-nums ${
                isL3Solved
                  ? 'text-[#16A34A]'
                  : singularDemo
                    ? 'text-[#D97706]'
                    : 'text-[#2563EB]'
              }`}
            >
              {fmtNum(l3DistToB, 2)}
            </span>
          </div>

          {/* Fun singular matrix experiment toggle */}
          <button
            onClick={() => setSingularDemo((v) => !v)}
            className={`flex w-full items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-xs font-extrabold transition cursor-pointer ${
              singularDemo
                ? 'border-[#16A34A] bg-[#16A34A] text-white shadow-xs hover:brightness-105'
                : 'border-[#FDE68A] bg-[#FFFBEB] text-[#B45309] hover:bg-[#FEF3C7]'
            }`}
          >
            <Zap className="h-4 w-4" />
            <span>
              {singularDemo
                ? '切回正常矩阵 A（det = 3）继续通关'
                : '试一下如果把 A 压扁成 det=0 会怎样？'}
            </span>
          </button>

          {singularDemo && (
            <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] p-3 text-xs leading-relaxed text-[#92400E] animate-pop-in">
              <div className="flex items-start gap-2">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#D97706]" />
                <div>
                  <p className="font-extrabold">降维打击演示中（det = 0）！</p>
                  <p className="mt-1">
                    试着随便拖动蓝色 <b>x</b>：无论你怎么拖，橙色输出 <b>A·x</b>{' '}
                    都被死死困在斜线上，永远够不到线外的金色目标 <b>b = (1, 2)</b>——这就是线性方程组<strong>无解</strong>的几何真相！
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      ),
    },
  ]

  return (
    <ChapterLayout
      chapterId={4}
      mode={mode}
      onModeChange={handleModeChange}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            把坐标系里原本 1×1 的单位小方块，想象成一块贴在画布上的<strong>橡皮泥</strong>。
            当你拽动红绿基向量揉捏空间时，这块橡皮泥的面积变化倍率就是<strong>行列式 det(A)</strong>！
          </p>
          <p>
            如果面积变成<strong>负数</strong>，说明橡皮泥被整张<strong>翻到了背面</strong>；
            如果面积变成<strong> 0</strong>，整片二维空间就遭受了<strong>“降维打击”</strong>
            ——压成了一条细线，此时<strong>时光倒流机 A⁻¹</strong> 也会彻底卡死，再也复原不回去！
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-3.5">
          {/* Quick Presets */}
          <div className="space-y-1.5">
            <div className="text-xs font-extrabold text-[#57534E]">一键揉捏预设</div>
            <div className="flex flex-wrap gap-1.5">
              {EXPLORE_PRESETS.map((p) => (
                <button
                  key={p.id}
                  onClick={() => handleApplyPreset(p.mat)}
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

          {/* Time Rewind Machine Button */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-extrabold text-[#1F1D1A]">时光倒流机 · 逆矩阵 A⁻¹</span>
              <span className="font-mono text-[11px] font-bold text-[#78716C]">
                {expInv ? `det(A⁻¹) = ${fmtNum(1 / expDet, 2)}` : '不存在（奇异）'}
              </span>
            </div>

            {expInv && (
              <div className="flex items-center justify-between rounded-lg border border-[#EAE2D6] bg-[#FFFDF9] px-3 py-1.5 font-mono text-xs text-[#3F3B36] tabular-nums">
                <span className="font-bold text-[#57534E]">A⁻¹ =</span>
                <span>
                  [ {fmtNum(expInv.a, 2)}, {fmtNum(expInv.c, 2)} ; {fmtNum(expInv.b, 2)},{' '}
                  {fmtNum(expInv.d, 2)} ]
                </span>
              </div>
            )}

            <button
              onClick={handleTimeRewind}
              disabled={isRewinding}
              className={`flex w-full items-center justify-center gap-2 rounded-xl px-3.5 py-2.5 text-xs font-extrabold text-white shadow-xs transition cursor-pointer disabled:opacity-60 ${
                Math.abs(expDet) < 0.08
                  ? 'bg-[#D97706] hover:brightness-105'
                  : 'bg-[#16A34A] hover:brightness-105'
              }`}
            >
              <History className={`h-4 w-4 ${isRewinding ? 'animate-spin' : ''}`} />
              <span>启动时光倒流 (乘以 A⁻¹)</span>
            </button>

            {jamWarning && (
              <div className="rounded-xl border border-[#F59E0B] bg-[#FFFBEB] p-3 text-xs leading-relaxed text-[#92400E] animate-pop-in">
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#D97706]" />
                  <div>
                    <p className="font-extrabold">时光倒流机卡住了！</p>
                    <p className="mt-0.5">
                      空间已被压扁成一条线（det ≈ 0），原有信息彻底丢失，时光倒流机无法复原！
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="flex items-center justify-between text-[11px] text-[#78716C]">
            <span className="inline-flex items-center gap-1">
              <Sparkles className="h-3.5 w-3.5 text-[#16A34A]" />
              试着把红绿箭头拖到共线，亲手触发降维打击
            </span>
            <button
              onClick={() => handleApplyPreset(IDENTITY_MAT)}
              className="inline-flex items-center gap-1 font-bold text-[#57534E] hover:text-[#1F1D1A] cursor-pointer"
            >
              <RotateCcw className="h-3 w-3" />
              还原
            </button>
          </div>
        </div>
      }
      formulaContent={
        <div className="space-y-2.5">
          <p>
            对于二维矩阵，<strong>行列式</strong>就是红绿两列围成的平行四边形的有向面积：
          </p>
          <MathFormula
            block
            tex="\det\begin{bmatrix}\textcolor{#E85D4A}{a} & \textcolor{#16A34A}{c}\\ \textcolor{#E85D4A}{b} & \textcolor{#16A34A}{d}\end{bmatrix} = \textcolor{#E85D4A}{a}\textcolor{#16A34A}{d} - \textcolor{#E85D4A}{b}\textcolor{#16A34A}{c}"
          />
          <p>
            只要 <MathFormula tex="\det(A) \neq 0" />，空间就没有被压扁，一定存在唯一的<strong>逆矩阵</strong>把变形完美倒带回原状：
          </p>
          <MathFormula block tex="A^{-1}A = I = \begin{bmatrix}1 & 0\\ 0 & 1\end{bmatrix}" />
          <p>
            于是解线性方程组就相当于给目标向量 <MathFormula tex="\textcolor{#D97706}{\vec{b}}" />{' '}
            按一次时光倒流键：
          </p>
          <MathFormula
            block
            tex="A\textcolor{#2563EB}{\vec{x}} = \textcolor{#D97706}{\vec{b}} \implies \textcolor{#2563EB}{\vec{x}} = A^{-1}\textcolor{#D97706}{\vec{b}}"
          />
        </div>
      }
      applicationNote={
        <p>
          <strong>线性方程组求解</strong>是物理仿真与金融建模的核心；在{' '}
          <strong>3D 游戏引擎</strong> 中，显卡用行列式的正负号做{' '}
          <strong>正反面剔除（Backface Culling）</strong>，瞬间丢弃背对镜头、看不见的三角形面片；
          在科学计算中，检测 <MathFormula tex="\det \approx 0" /> 则能提前预警<strong>奇异矩阵</strong>，防止程序除零崩溃！
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={4.6}
          handles={handles}
          onDragHandle={handleDragHandle}
          render={renderCanvas}
          overlay={canvasOverlay}
          hint={
            mode === 'explore'
              ? '拖拽红绿箭头改变橡皮泥面积与朝向，或点击左侧「启动时光倒流」'
              : mode === 'level1'
                ? '拖拽红绿箭头，让橡皮泥翻面且面积倍率正好等于 2（det = -2）'
                : mode === 'level2'
                  ? '拖拽虚线标注的 B 第1列 / 第2列（或调左侧滑块），让狐狸回到紫色目标框 I'
                  : '拖拽蓝色输入箭头 x，让橙色输出 A·x 精准命中金色目标点 b = (1, 2)'
          }
        />
      }
    />
  )
}
