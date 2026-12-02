import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, Compass, Layers, Lock, Radar, Sparkles } from 'lucide-react'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { MatrixBadge } from '../components/MatrixBadge'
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
  drawStaticGrid,
  drawTransformedGrid,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  IDENTITY_MAT,
  applyMat,
  clamp,
  cosineSim,
  fmtNum,
  len,
  lerpMat,
  mulMat,
  normalize,
  realEigen2x2,
  rotMat,
  scale,
  type Mat2,
  type RealEigenPair,
  type Vec2,
} from '../math/vec2'

interface Ch6EigenProps {
  onNavigate: (route: string) => void
}

interface EigenPreset {
  id: string
  name: string
  desc: string
  mat: Mat2
}

const EIGEN_PRESETS: EigenPreset[] = [
  {
    id: 'sym',
    name: '对称拉伸',
    desc: '两条正交特征轴（λ = 3, 1）',
    mat: { a: 2, b: 1, c: 1, d: 2 },
  },
  {
    id: 'neg',
    name: '含负特征值',
    desc: '一条拉长 3 倍，一条反向翻折（λ = -1）',
    mat: { a: 1, b: 2, c: 2, d: 1 },
  },
  {
    id: 'shear',
    name: '水平错切',
    desc: '仅剩唯一一条水平特征轴（λ = 1）',
    mat: { a: 1, b: 0, c: 1.5, d: 1 },
  },
  {
    id: 'rot45',
    name: '纯旋转 45°',
    desc: '所有方向都被旋转，无实数特征轴',
    mat: rotMat(Math.PI / 4),
  },
  {
    id: 'markov',
    name: '马尔可夫收敛',
    desc: '稳态 λ = 1，配合 Aⁿ 观察收敛方向',
    mat: { a: 0.8, b: 0.2, c: 0.4, d: 0.6 },
  },
]

const RADAR_R = 1.6
const ALIGN_TOL_DEG = 6

const LV1_MAT: Mat2 = { a: 2, b: 1, c: 1, d: 2 }
const LV1_INIT_ANGLE = (10 * Math.PI) / 180

const LV2_MAT: Mat2 = { a: 1, b: 2, c: 2, d: 1 }
const LV2_INIT_ANGLE = (30 * Math.PI) / 180
const LV2_CHOICES = [3, 1, -1, -2] as const

const LV3_MAT: Mat2 = rotMat(Math.PI / 4)
const LV3_INIT_ANGLE = 0
const LV3_MIN_SECTORS = 8

const LV3_CONCLUSIONS: Array<{ id: string; text: string; correct: boolean; feedback: string }> = [
  {
    id: 'missed',
    text: '它藏在某个极小的角度里，只是我转太快错过了',
    correct: false,
    feedback: '不对哦！你已经扫描了超过 240°，每个方向都被均匀旋转了 45°，没有漏网之鱼。',
  },
  {
    id: 'none',
    text: '没有任何实数特征方向（所有向量都被转弯了）',
    correct: true,
    feedback: '完全正确！纯旋转（非 0°/180°）会把平面上每一根非零向量都偏转，因此不存在实数特征向量。',
  },
  {
    id: 'all',
    text: '任意方向都是它的特征向量，因为长度没变',
    correct: false,
    feedback: '长度没变但方向全歪了！特征向量要求“方向留在原直线上”，不能偏转角度。',
  },
]

function matPow(m: Mat2, n: number): Mat2 {
  let acc: Mat2 = IDENTITY_MAT
  for (let i = 0; i < n; i++) {
    acc = mulMat(m, acc)
  }
  return acc
}

function unitFromAngle(rad: number): Vec2 {
  return { x: Math.cos(rad), y: Math.sin(rad) }
}

/** Angle in degrees [0, 90] between two undirected lines through the origin */
function lineAngleDeg(u: Vec2, v: Vec2): number {
  const c = Math.abs(cosineSim(u, v))
  return (Math.acos(clamp(c, 0, 1)) * 180) / Math.PI
}

/** Angle in degrees [0, 180] between two directed vectors */
function vecAngleDeg(u: Vec2, v: Vec2): number {
  if (len(u) < 1e-6 || len(v) < 1e-6) return 0
  return (Math.acos(clamp(cosineSim(u, v), -1, 1)) * 180) / Math.PI
}

function normAngleRad(rad: number): number {
  const twoPi = Math.PI * 2
  return ((rad % twoPi) + twoPi) % twoPi
}

function angleToSector(rad: number): number {
  const norm = normAngleRad(rad)
  return Math.floor((norm / (Math.PI * 2)) * 12) % 12
}

/** Collect all sectors crossed when rotating along shortest arc from a1 to a2 */
function sectorsBetween(a1: number, a2: number): number[] {
  let diff = a2 - a1
  while (diff > Math.PI) diff -= Math.PI * 2
  while (diff < -Math.PI) diff += Math.PI * 2
  const steps = Math.max(1, Math.ceil(Math.abs(diff) / ((10 * Math.PI) / 180)))
  const out = new Set<number>()
  for (let i = 0; i <= steps; i++) {
    out.add(angleToSector(a1 + (diff * i) / steps))
  }
  return Array.from(out)
}

/** Draw glowing golden eigen-axis line through origin */
function drawEigenGlowLine(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  dir: Vec2,
  label?: string,
  color: string = PALETTE.gold,
) {
  const u = normalize(dir)
  if (len(u) < 0.5) return
  drawLineThroughOrigin(ctx, vp, u, {
    color,
    lineWidth: 9,
    alpha: 0.2,
  })
  drawLineThroughOrigin(ctx, vp, u, {
    color,
    lineWidth: 2.6,
    dash: [8, 5],
    alpha: 0.95,
  })
  if (label) {
    // Place pill along positive direction at radius 3.35
    const pt = worldToScreen(vp, scale(u, 3.35))
    const cx = clamp(pt.x, 78, vp.width - 78)
    const cy = clamp(pt.y, 44, vp.height - 44)
    drawPillLabel(ctx, cx, cy, label, color, '#FFFBEB')
  }
}

/** Draw angle arc between v and Av */
function drawProbeAngleArc(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  v: Vec2,
  av: Vec2,
  color: string = PALETTE.teal,
) {
  if (len(v) < 0.2 || len(av) < 0.2) return
  const o = worldToScreen(vp, { x: 0, y: 0 })
  const r = 0.62 * vp.scale
  const a1 = Math.atan2(-v.y, v.x)
  const a2 = Math.atan2(-av.y, av.x)
  let diff = a2 - a1
  while (diff > Math.PI) diff -= Math.PI * 2
  while (diff < -Math.PI) diff += Math.PI * 2
  const deg = (Math.abs(diff) * 180) / Math.PI
  if (deg < 3) return

  ctx.save()
  ctx.beginPath()
  ctx.moveTo(o.x, o.y)
  ctx.arc(o.x, o.y, r, a1, a1 + diff, diff < 0)
  ctx.closePath()
  ctx.fillStyle = `${color}1A`
  ctx.fill()

  ctx.beginPath()
  ctx.arc(o.x, o.y, r, a1, a1 + diff, diff < 0)
  ctx.strokeStyle = color
  ctx.lineWidth = 2
  ctx.stroke()

  if (deg >= 12) {
    const mid = a1 + diff / 2
    const lx = o.x + Math.cos(mid) * (r + 18)
    const ly = o.y + Math.sin(mid) * (r + 18)
    ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillStyle = color
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(`${Math.round(deg)}°`, lx, ly)
  }
  ctx.restore()
}

export const Ch6Eigen: React.FC<Ch6EigenProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  // Explore state
  const [presetId, setPresetId] = useState<string>('sym')
  const [exploreMat, setExploreMat] = useState<Mat2>(EIGEN_PRESETS[0].mat)
  const [exploreAngle, setExploreAngle] = useState<number>((18 * Math.PI) / 180)
  const [powerMode, setPowerMode] = useState<boolean>(false)
  const [powerN, setPowerN] = useState<number>(4)

  // Level 1 state (unsolved initially)
  const [lv1Angle, setLv1Angle] = useState<number>(LV1_INIT_ANGLE)
  const [lv1Found, setLv1Found] = useState<[boolean, boolean]>([false, false])

  // Level 2 state (unsolved initially)
  const [lv2Angle, setLv2Angle] = useState<number>(LV2_INIT_ANGLE)
  const [lv2AxisLocked, setLv2AxisLocked] = useState<boolean>(false)
  const [lv2Choice, setLv2Choice] = useState<number | null>(null)

  // Level 3 state (unsolved initially)
  const [lv3Angle, setLv3Angle] = useState<number>(LV3_INIT_ANGLE)
  const [lv3Sectors, setLv3Sectors] = useState<number[]>([])
  const [lv3Choice, setLv3Choice] = useState<string | null>(null)
  const lv3PrevAngleRef = useRef<number>(LV3_INIT_ANGLE)

  // Smooth matrix preset morph
  const animRef = useRef<number | null>(null)
  const cancelAnim = useCallback(() => {
    if (animRef.current !== null) {
      cancelAnimationFrame(animRef.current)
      animRef.current = null
    }
  }, [])

  useEffect(() => cancelAnim, [cancelAnim])

  const selectPreset = useCallback(
    (preset: EigenPreset) => {
      setPresetId(preset.id)
      cancelAnim()
      const startMat = { ...exploreMat }
      const targetMat = preset.mat
      const t0 = performance.now()
      const duration = 280
      const step = (now: number) => {
        const p = Math.min(1, (now - t0) / duration)
        const ease = 1 - (1 - p) ** 3
        setExploreMat(lerpMat(startMat, targetMat, ease))
        if (p < 1) {
          animRef.current = requestAnimationFrame(step)
        } else {
          animRef.current = null
        }
      }
      animRef.current = requestAnimationFrame(step)
    },
    [cancelAnim, exploreMat],
  )

  // Active matrix & probe angle by mode
  const activeMat: Mat2 =
    mode === 'level1' ? LV1_MAT : mode === 'level2' ? LV2_MAT : mode === 'level3' ? LV3_MAT : exploreMat
  const activeAngle: number =
    mode === 'level1' ? lv1Angle : mode === 'level2' ? lv2Angle : mode === 'level3' ? lv3Angle : exploreAngle

  const probeVec: Vec2 = useMemo(() => scale(unitFromAngle(activeAngle), RADAR_R), [activeAngle])
  const transformedVec: Vec2 = useMemo(() => applyMat(activeMat, probeVec), [activeMat, probeVec])
  const eigenPairs: RealEigenPair[] = useMemo(() => realEigen2x2(activeMat), [activeMat])

  // Check if probe currently aligns with any real eigenvector (within 6°)
  const alignedEigen: RealEigenPair | null = useMemo(() => {
    for (const ep of eigenPairs) {
      if (lineAngleDeg(probeVec, ep.vector) <= ALIGN_TOL_DEG) {
        return ep
      }
    }
    return null
  }, [eigenPairs, probeVec])

  const angleDiffDeg = useMemo(() => vecAngleDeg(probeVec, transformedVec), [probeVec, transformedVec])

  // Update angle handler with level-specific discovery tracking
  const updateActiveAngle = useCallback(
    (newRad: number) => {
      if (mode === 'explore') {
        setExploreAngle(newRad)
        return
      }
      if (mode === 'level1') {
        setLv1Angle(newRad)
        const v = unitFromAngle(newRad)
        const pairs = realEigen2x2(LV1_MAT)
        const hit0 = pairs[0] ? lineAngleDeg(v, pairs[0].vector) <= ALIGN_TOL_DEG : false
        const hit1 = pairs[1] ? lineAngleDeg(v, pairs[1].vector) <= ALIGN_TOL_DEG : false
        if (hit0 || hit1) {
          setLv1Found(([f0, f1]) => [f0 || hit0, f1 || hit1])
        }
        return
      }
      if (mode === 'level2') {
        setLv2Angle(newRad)
        const v = unitFromAngle(newRad)
        // Negative eigenvalue λ = -1 lies along (-1, 1)
        if (lineAngleDeg(v, { x: -1, y: 1 }) <= ALIGN_TOL_DEG) {
          setLv2AxisLocked(true)
        }
        return
      }
      if (mode === 'level3') {
        const crossed = sectorsBetween(lv3PrevAngleRef.current, newRad)
        lv3PrevAngleRef.current = newRad
        setLv3Angle(newRad)
        setLv3Sectors((prev) => {
          const next = new Set(prev)
          for (const s of crossed) next.add(s)
          return next.size === prev.length ? prev : Array.from(next)
        })
      }
    },
    [mode],
  )

  const handleDrag = useCallback(
    (_id: string, worldPos: Vec2) => {
      if (len(worldPos) < 0.12) return
      updateActiveAngle(Math.atan2(worldPos.y, worldPos.x))
    },
    [updateActiveAngle],
  )

  const handlePointerWorld = useCallback(
    (worldPos: Vec2) => {
      if (len(worldPos) < 0.12) return
      updateActiveAngle(Math.atan2(worldPos.y, worldPos.x))
    },
    [updateActiveAngle],
  )

  const handles: DragHandle[] = useMemo(
    () => [{ id: 'probe', pos: probeVec, hitRadiusPx: 30 }],
    [probeVec],
  )

  // Level solved states
  const lv1Pairs = useMemo(() => realEigen2x2(LV1_MAT), [])
  const lv1FoundCount = (lv1Found[0] ? 1 : 0) + (lv1Found[1] ? 1 : 0)
  const lv1Solved = lv1Found[0] && lv1Found[1]

  const lv2Solved = lv2AxisLocked && lv2Choice === -1
  const lv2OnPositiveAxis =
    mode === 'level2' && !lv2AxisLocked && lineAngleDeg(unitFromAngle(lv2Angle), { x: 1, y: 1 }) <= ALIGN_TOL_DEG

  const lv3Unlocked = lv3Sectors.length >= LV3_MIN_SECTORS
  const lv3Solved = lv3Unlocked && lv3Choice === 'none'

  // Precompute A^n for Explore Power Iteration
  const powerMat = useMemo(() => matPow(exploreMat, powerN), [exploreMat, powerN])

  // Canvas Render
  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp, { showNumbers: true })

      // Subtle transformed grid
      drawTransformedGrid(ctx, vp, activeMat, {
        range: 7,
        color: 'rgba(13, 148, 136, 0.15)',
        axisColor: 'rgba(13, 148, 136, 0.34)',
      })

      // Level 3: draw 12 radar sweep sectors
      if (mode === 'level3') {
        const o = worldToScreen(vp, { x: 0, y: 0 })
        const rPx = RADAR_R * vp.scale
        const sweptSet = new Set(lv3Sectors)
        ctx.save()
        for (let s = 0; s < 12; s++) {
          const startMath = (s * Math.PI * 2) / 12
          const endMath = ((s + 1) * Math.PI * 2) / 12
          // Canvas angles are negated (y down), anticlockwise = true sweeps upward
          ctx.beginPath()
          ctx.moveTo(o.x, o.y)
          ctx.arc(o.x, o.y, rPx, -startMath, -endMath, true)
          ctx.closePath()
          if (sweptSet.has(s)) {
            ctx.fillStyle = 'rgba(13, 148, 136, 0.16)'
            ctx.fill()
          }
          ctx.strokeStyle = 'rgba(140, 133, 123, 0.2)'
          ctx.lineWidth = 1
          ctx.stroke()
        }
        ctx.restore()
      }

      // Dashed radar circle of radius 1.6
      drawCircle(ctx, vp, { x: 0, y: 0 }, RADAR_R, {
        stroke: 'rgba(37, 99, 235, 0.42)',
        lineWidth: 2,
        dash: [6, 5],
      })

      // Explore: Power Iteration A^n rays (12 evenly spaced unit vectors normalized after A^n)
      if (mode === 'explore' && powerMode) {
        const oSc = worldToScreen(vp, { x: 0, y: 0 })
        for (let k = 0; k < 12; k++) {
          const theta = (k * Math.PI * 2) / 12
          const u = unitFromAngle(theta)
          const rawW = applyMat(powerMat, u)
          const wLen = len(rawW)
          if (wLen < 1e-7) continue
          const normW = scale(normalize(rawW), 2.35)

          // Original faint dot on radar ring
          const origSc = worldToScreen(vp, scale(u, RADAR_R))
          const destSc = worldToScreen(vp, normW)

          ctx.save()
          ctx.beginPath()
          ctx.moveTo(origSc.x, origSc.y)
          ctx.lineTo(destSc.x, destSc.y)
          ctx.strokeStyle = 'rgba(217, 119, 6, 0.22)'
          ctx.lineWidth = 1.2
          ctx.setLineDash([3, 3])
          ctx.stroke()
          ctx.setLineDash([])

          ctx.beginPath()
          ctx.arc(origSc.x, origSc.y, 3, 0, Math.PI * 2)
          ctx.fillStyle = 'rgba(140, 133, 123, 0.45)'
          ctx.fill()
          ctx.restore()

          // Normalized A^n arrow
          drawArrow(ctx, vp, { x: 0, y: 0 }, normW, {
            color: 'rgba(217, 119, 6, 0.78)',
            lineWidth: 2.2,
            headSize: 8.5,
          })

          // Subtle glow at origin
          ctx.save()
          ctx.beginPath()
          ctx.arc(oSc.x, oSc.y, 2, 0, Math.PI * 2)
          ctx.fillStyle = '#D97706'
          ctx.fill()
          ctx.restore()
        }
      }

      // Permanently discovered axes in Level 1
      if (mode === 'level1') {
        if (lv1Found[0] && lv1Pairs[0]) {
          drawEigenGlowLine(
            ctx,
            vp,
            lv1Pairs[0].vector,
            `特征轴 #1 · λ = ${fmtNum(lv1Pairs[0].value, 1)}`,
            PALETTE.gold,
          )
        }
        if (lv1Found[1] && lv1Pairs[1]) {
          drawEigenGlowLine(
            ctx,
            vp,
            lv1Pairs[1].vector,
            `特征轴 #2 · λ = ${fmtNum(lv1Pairs[1].value, 1)}`,
            '#16A34A',
          )
        }
      }

      // Locked negative eigen-axis in Level 2
      if (mode === 'level2' && lv2AxisLocked) {
        drawEigenGlowLine(ctx, vp, { x: -1, y: 1 }, '反向特征轴 · λ = -1', '#0D9488')
      }

      // Explore mode: snap-glow golden line whenever probe is within 6° of a real eigenpair
      if (mode === 'explore' && alignedEigen) {
        drawEigenGlowLine(
          ctx,
          vp,
          alignedEigen.vector,
          `特征轴 · λ = ${fmtNum(alignedEigen.value, 2)}`,
          PALETTE.gold,
        )
      }

      // Angle arc between v and A·v (when not collinear, or always in Level 3)
      const isCollinear = alignedEigen !== null && mode !== 'level3'
      if (!isCollinear) {
        drawProbeAngleArc(ctx, vp, probeVec, transformedVec, mode === 'level3' ? PALETTE.teal : PALETTE.violet)
      }

      // Coral-red transformed arrow A·v (drawn first if longer, or layered cleanly)
      drawArrow(ctx, vp, { x: 0, y: 0 }, transformedVec, {
        color: isCollinear ? PALETTE.gold : PALETTE.iHat,
        lineWidth: isCollinear ? 4.4 : 3.6,
        headSize: 12,
        label: 'A·v',
        labelOffset: { x: 16, y: -16 },
      })

      // Draggable blue radar probe v
      drawArrow(ctx, vp, { x: 0, y: 0 }, probeVec, {
        color: PALETTE.vecBlue,
        lineWidth: 3.4,
        headSize: 11,
        label: 'v',
        labelOffset: { x: -18, y: 16 },
        handle: true,
        active: activeHandleId === 'probe',
      })

      drawOriginDot(ctx, vp)
    },
    [
      activeMat,
      mode,
      lv3Sectors,
      powerMode,
      powerMat,
      lv1Found,
      lv1Pairs,
      lv2AxisLocked,
      alignedEigen,
      probeVec,
      transformedVec,
    ],
  )

  // Live canvas overlay
  const canvasOverlay = (
    <>
      <MatrixBadge
        matrix={activeMat}
        label="A"
        iColor={PALETTE.iHat}
        jColor={PALETTE.jHat}
        extra={
          <div className="flex flex-col gap-0.5 font-mono font-bold tabular-nums">
            <span className="text-[#57534E]">
              v 与 A·v 夹角：
              <span
                style={{
                  color: alignedEigen ? '#D97706' : mode === 'level3' ? '#0D9488' : '#7C3AED',
                }}
              >
                {Math.round(angleDiffDeg)}°
              </span>
            </span>
            {alignedEigen && (
              <span className="text-[11px] text-[#B45309]">
                {alignedEigen.value < 0 ? '反向共线 (180°)' : '同向共线 (0°)'}
              </span>
            )}
          </div>
        }
      />

      {/* Right resonance / progress pill */}
      {mode === 'explore' && alignedEigen && (
        <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full border border-[#FCD34D] bg-[#FFFBEB] px-3.5 py-1.5 text-xs font-extrabold text-[#B45309] shadow-sm animate-pop-in">
          <Sparkles className="h-3.5 w-3.5 text-[#D97706]" />
          <span>命中特征轴！λ = {fmtNum(alignedEigen.value, 2)}</span>
        </div>
      )}

      {mode === 'level1' && (
        <div
          className={`pointer-events-auto inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-extrabold shadow-sm ${
            lv1Solved
              ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
              : 'border-[#FDE68A] bg-[#FFFBEB] text-[#B45309]'
          }`}
        >
          <Lock className="h-3.5 w-3.5" />
          <span>
            {lv1Solved ? '2/2 全部找到！' : `已找到 ${lv1FoundCount}/2 条特征轴`}
          </span>
        </div>
      )}

      {mode === 'level2' && (
        <div
          className={`pointer-events-auto inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-extrabold shadow-sm ${
            lv2AxisLocked
              ? 'border-[#99F6E4] bg-[#F0FDFA] text-[#0F766E]'
              : 'border-[#E6DFD3] bg-[#FFFDF9]/94 text-[#57534E]'
          }`}
        >
          <Radar className="h-3.5 w-3.5" />
          <span>{lv2AxisLocked ? '已找到反向特征轴，请选 λ' : '寻找 180° 反向共线方向'}</span>
        </div>
      )}

      {mode === 'level3' && (
        <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full border border-[#99F6E4] bg-[#F0FDFA] px-3.5 py-1.5 text-xs font-extrabold text-[#0F766E] shadow-sm">
          <Compass className="h-3.5 w-3.5" />
          <span>
            已扫描 {lv3Sectors.length}/12 扇区（夹角恒为 45°）
          </span>
        </div>
      )}
    </>
  )

  // 3 Progressive Levels
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch10-1',
      badge: '热身关',
      title: '找出两条特征轴',
      goal: '旋转蓝色箭头 v，找出仅有的 2 条变换后方向不偏转的特征轴。',
      hint: '把探针转到 45° 和 135° 附近，观察红蓝箭头重合的瞬间。',
      successText: '沿 (1, 1) 拉长 3 倍（λ=3），沿 (-1, 1) 保持不变（λ=1），其余方向都会偏转。',
      isSolved: lv1Solved,
      onReset: () => {
        setLv1Angle(LV1_INIT_ANGLE)
        setLv1Found([false, false])
      },
      controls: (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2">
            {[
              { found: lv1Found[0], title: '特征轴 #1', desc: '沿 (1, 1) · λ = 3' },
              { found: lv1Found[1], title: '特征轴 #2', desc: '沿 (-1, 1) · λ = 1' },
            ].map((axis) => (
              <div
                key={axis.title}
                className={`rounded-xl border p-2.5 text-xs transition ${
                  axis.found
                    ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                    : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#8B857C]'
                }`}
              >
                <div className="flex items-center gap-1.5 font-extrabold">
                  <CheckCircle2
                    className={`h-3.5 w-3.5 ${axis.found ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
                  />
                  <span>{axis.title}</span>
                </div>
                <div className="mt-0.5 font-mono text-[11px]">
                  {axis.found ? axis.desc : '尚未发现，继续旋转…'}
                </div>
              </div>
            ))}
          </div>
          <WarmSlider
            label="探针角度"
            value={Math.round((normAngleRad(lv1Angle) * 180) / Math.PI)}
            min={0}
            max={360}
            step={1}
            unit="°"
            color={PALETTE.vecBlue}
            onChange={(deg) => updateActiveAngle((deg * Math.PI) / 180)}
          />
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch10-2',
      badge: '实操关',
      title: '识别负特征值',
      goal: '① 旋转探针找出 A·v 与 v 严格反向（180°）的特征轴；② 选出对应的特征值 λ。',
      hint: '转到 135° 或 315° 附近，红蓝箭头等长且方向正好相反，对应 λ = -1。',
      successText: '当特征值 λ < 0 时，向量留在原直线上，但方向会翻折 180°。',
      isSolved: lv2Solved,
      onReset: () => {
        setLv2Angle(LV2_INIT_ANGLE)
        setLv2AxisLocked(false)
        setLv2Choice(null)
      },
      controls: (
        <div className="space-y-3.5">
          {/* Step 1 status */}
          <div
            className={`rounded-xl border px-3 py-2.5 text-xs font-semibold transition ${
              lv2AxisLocked
                ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
            }`}
          >
            <div className="flex items-center gap-1.5">
              <CheckCircle2
                className={`h-4 w-4 shrink-0 ${lv2AxisLocked ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
              />
              <span>步骤 1：{lv2AxisLocked ? '已找到 180° 反向特征轴' : '旋转探针，找到 A·v 与 v 反向的方向'}</span>
            </div>
            {lv2OnPositiveAxis && (
              <p className="mt-1.5 rounded-lg bg-[#FFFBEB] px-2 py-1 text-[11px] font-bold text-[#B45309]">
                这里是同向拉伸（λ = +3），继续转寻找 180° 反向的那一条。
              </p>
            )}
          </div>

          <WarmSlider
            label="探针角度"
            value={Math.round((normAngleRad(lv2Angle) * 180) / Math.PI)}
            min={0}
            max={360}
            step={1}
            unit="°"
            color={PALETTE.vecBlue}
            onChange={(deg) => updateActiveAngle((deg * Math.PI) / 180)}
          />

          {/* Step 2 eigenvalue choice */}
          <div className="space-y-2">
            <div className="text-xs font-bold text-[#3F3B36]">
              步骤 2：这次等长反向对应的特征值 λ 是多少？
            </div>
            <div className="grid grid-cols-4 gap-2">
              {LV2_CHOICES.map((val) => {
                const selected = lv2Choice === val
                const isRight = val === -1
                return (
                  <button
                    key={val}
                    onClick={() => setLv2Choice(val)}
                    className={`rounded-xl border py-2 font-mono text-sm font-extrabold transition cursor-pointer ${
                      selected
                        ? isRight
                          ? 'border-[#16A34A] bg-[#F0FDF4] text-[#15803D]'
                          : 'border-[#E85D4A] bg-[#FEF2F0] text-[#B93827]'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4]'
                    }`}
                  >
                    {val > 0 ? `+${val}` : String(val)}
                  </button>
                )
              })}
            </div>
            {lv2Choice !== null && lv2Choice !== -1 && (
              <p className="text-xs font-medium text-[#B93827]">
                {lv2Choice > 0
                  ? '正数只会同向伸缩，不会让箭头反向。'
                  : 'λ = -2 会把红箭头拉长 2 倍，仔细对比一下红蓝长度。'}
              </p>
            )}
          </div>
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch10-3',
      badge: '脑洞关',
      title: '纯旋转的真相',
      goal: '当前矩阵是纯旋转 45°。绕圈扫描至少 8 个扇区，观察红蓝夹角并选出结论。',
      hint: '绕圆拖动蓝色探针扫满 8 个绿色扇区，再从下方选出正确结论。',
      successText: '二维纯旋转（非 0°/180°）没有实数特征向量——求解方程会引出复数特征值。',
      isSolved: lv3Solved,
      onReset: () => {
        lv3PrevAngleRef.current = LV3_INIT_ANGLE
        setLv3Angle(LV3_INIT_ANGLE)
        setLv3Sectors([])
        setLv3Choice(null)
      },
      controls: (
        <div className="space-y-3.5">
          {/* Sweep coverage progress bar */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs font-bold">
              <span className="text-[#3F3B36]">雷达 360° 扫描进度</span>
              <span
                className="font-mono tabular-nums"
                style={{ color: lv3Unlocked ? '#16A34A' : '#0D9488' }}
              >
                {lv3Sectors.length} / 12 扇区（需 ≥ {LV3_MIN_SECTORS}）
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#E6DFD3]">
              <div
                className="h-full rounded-full transition-all duration-150"
                style={{
                  width: `${Math.min(100, (lv3Sectors.length / LV3_MIN_SECTORS) * 100)}%`,
                  backgroundColor: lv3Unlocked ? '#16A34A' : '#0D9488',
                }}
              />
            </div>
          </div>

          <WarmSlider
            label="雷达扫描角度"
            value={Math.round((normAngleRad(lv3Angle) * 180) / Math.PI)}
            min={0}
            max={360}
            step={1}
            unit="°"
            color={PALETTE.teal}
            onChange={(deg) => updateActiveAngle((deg * Math.PI) / 180)}
          />

          {/* Conclusion cards unlock after >= 8 sectors */}
          {lv3Unlocked ? (
            <div className="space-y-2 animate-pop-in">
              <div className="text-xs font-extrabold text-[#0F766E]">
                扫描完成！你发现了什么真相？
              </div>
              {LV3_CONCLUSIONS.map((opt) => {
                const picked = lv3Choice === opt.id
                return (
                  <button
                    key={opt.id}
                    onClick={() => setLv3Choice(opt.id)}
                    className={`w-full rounded-xl border px-3 py-2.5 text-left text-xs font-bold transition cursor-pointer ${
                      picked
                        ? opt.correct
                          ? 'border-[#16A34A] bg-[#F0FDF4] text-[#166534]'
                          : 'border-[#E85D4A] bg-[#FEF2F0] text-[#B93827]'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#0D9488]'
                    }`}
                  >
                    <div>{opt.text}</div>
                    {picked && !opt.correct && (
                      <div className="mt-1 font-normal text-[#B93827]">{opt.feedback}</div>
                    )}
                  </button>
                )
              })}
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-[#CFC5B4] bg-[#FAF7F0] p-3 text-center text-xs text-[#8B857C]">
              继续拖动右侧蓝色探针绕圈扫描，覆盖 8 个扇区后解锁真相选项
            </div>
          )}
        </div>
      ),
    },
  ]

  return (
    <ChapterLayout
      chapterId={10}
      mode={mode}
      onModeChange={setMode}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            空间变形时，绝大多数向量都会偏转方向；唯独少数特殊方向<strong>只伸缩、不偏转</strong>。
          </p>
          <p>
            这根不变的轴就是<strong>特征向量</strong>，伸缩倍率就是<strong>特征值 λ</strong>——旋转蓝箭头找找看。
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-4">
          {/* 5 Preset Matrix Buttons */}
          <div className="space-y-1.5">
            <div className="text-xs font-bold text-[#57534E]">选择变换矩阵</div>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {EIGEN_PRESETS.map((preset) => {
                const active = presetId === preset.id
                return (
                  <button
                    key={preset.id}
                    onClick={() => selectPreset(preset)}
                    className={`rounded-xl border px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
                      active
                        ? 'border-[#0D9488] bg-[#F0FDFA] text-[#0F766E] shadow-xs'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4]'
                    }`}
                  >
                    {preset.name}
                  </button>
                )
              })}
            </div>
            <p className="text-[11px] text-[#8B857C]">
              {EIGEN_PRESETS.find((p) => p.id === presetId)?.desc}
            </p>
          </div>

          {/* Radar angle slider */}
          <WarmSlider
            label="360° 探针角度"
            value={Math.round((normAngleRad(exploreAngle) * 180) / Math.PI)}
            min={0}
            max={360}
            step={1}
            unit="°"
            color={PALETTE.vecBlue}
            onChange={(deg) => setExploreAngle((deg * Math.PI) / 180)}
          />

          {/* Live Eigenpairs Summary */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 text-xs">
            <div className="mb-1.5 flex items-center justify-between font-bold text-[#3F3B36]">
              <span>当前矩阵的实数特征轴</span>
              <span className="font-mono text-[#0D9488]">{eigenPairs.length} 条</span>
            </div>
            {eigenPairs.length === 0 ? (
              <p className="text-[#8B857C]">无实数特征方向（所有向量都会偏转）。</p>
            ) : (
              <div className="space-y-1">
                {eigenPairs.map((ep, idx) => {
                  const deg = Math.round((normAngleRad(Math.atan2(ep.vector.y, ep.vector.x)) * 180) / Math.PI)
                  return (
                    <div
                      key={idx}
                      className="flex items-center justify-between rounded-lg bg-[#FFFDF9] px-2.5 py-1.5 font-mono text-[11px]"
                    >
                      <span className="font-bold text-[#D97706]">λ{idx + 1} = {fmtNum(ep.value, 2)}</span>
                      <span className="text-[#57534E]">
                        方向 ({fmtNum(ep.vector.x, 2)}, {fmtNum(ep.vector.y, 2)}) · {deg}°
                      </span>
                    </div>
                  )
                })}
              </div>
            )}
          </div>

          {/* Power Iteration A^n Toggle & Slider */}
          <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB]/70 p-3 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-extrabold text-[#92400E]">
                <Layers className="h-3.5 w-3.5 text-[#D97706]" />
                <span>连续作用 Aⁿ（幂迭代）</span>
              </div>
              <button
                onClick={() => setPowerMode((v) => !v)}
                className={`rounded-full px-3 py-1 text-[11px] font-extrabold transition cursor-pointer ${
                  powerMode
                    ? 'bg-[#D97706] text-white shadow-xs'
                    : 'border border-[#E6DFD3] bg-[#FFFDF9] text-[#57534E] hover:bg-[#FAF7F0]'
                }`}
              >
                {powerMode ? '已开启' : '开启'}
              </button>
            </div>
            {powerMode ? (
              <div className="space-y-2 animate-pop-in">
                <WarmSlider
                  label="作用次数 n"
                  value={powerN}
                  min={1}
                  max={8}
                  step={1}
                  unit=" 次"
                  color={PALETTE.gold}
                  onChange={setPowerN}
                />
                <p className="text-[11px] leading-relaxed text-[#78350F]">
                  12 个方向经 <strong>A^{powerN}</strong> 连续作用后，都会倒向最大特征值对应的主轴。
                  {eigenPairs.length === 2 && (
                    <>
                      {' '}
                      若换到特征基，计算只需对角乘方：
                      <span className="font-mono font-bold">
                        {' '}
                        λ₁^{powerN} = {fmtNum(eigenPairs[0].value ** powerN, 1)}, λ₂^{powerN} ={' '}
                        {fmtNum(eigenPairs[1].value ** powerN, 1)}
                      </span>
                    </>
                  )}
                </p>
              </div>
            ) : (
              <p className="text-[11px] text-[#92400E]/80">
                开启后看 12 条向量如何逐步收敛到主特征方向。
              </p>
            )}
          </div>
        </div>
      }
      formulaContent={
        <div className="space-y-2">
          <p className="text-[#57534E]">
            矩阵 <MathFormula tex="A" /> 作用在特征向量 <MathFormula tex="\textcolor{#2563EB}{\vec{v}}" /> 上，等价于乘以标量 <MathFormula tex="\textcolor{#D97706}{\lambda}" />：
          </p>
          <MathFormula
            block
            tex="A\textcolor{#2563EB}{\vec{v}} = \textcolor{#D97706}{\lambda}\textcolor{#2563EB}{\vec{v}} \iff \det(A - \textcolor{#D97706}{\lambda} I) = 0"
          />
          <p className="text-[#57534E]">
            若有两根线性无关特征向量拼成基 <MathFormula tex="P" />，就能把 <MathFormula tex="A" /> <strong>相似对角化</strong>，高次幂瞬间化简：
          </p>
          <MathFormula block tex="A = P\Lambda P^{-1} \implies A^n = P\Lambda^n P^{-1}" />
        </div>
      }
      applicationNote={
        <p>
          <strong>PageRank</strong> 把网页跳转写成转移矩阵，排名正是 λ = 1 的主特征向量；<strong>PCA 降维</strong>用协方差矩阵的特征向量提取主方向；工程中也用特征值分析桥梁共振频率。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={4.6}
          handles={handles}
          onDragHandle={handleDrag}
          onPointerWorld={handlePointerWorld}
          render={renderCanvas}
          overlay={canvasOverlay}
          hint={
            mode === 'explore'
              ? '绕圆拖动蓝箭头 v，看何时与红箭头 A·v 共线'
              : mode === 'level3'
                ? '绕圆拖动蓝箭头扫满 8 个扇区，观察夹角变化'
                : '绕圆拖动蓝箭头 v，找出目标特征轴'
          }
        />
      }
    />
  )
}
