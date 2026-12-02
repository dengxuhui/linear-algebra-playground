import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowUpDown,
  CheckCircle2,
  Columns2,
  Compass,
  Crosshair,
  Divide,
  GitBranch,
  Infinity as InfinityIcon,
  Layers,
  RotateCcw,
  Sparkles,
  Wand2,
} from 'lucide-react'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { WarmSlider } from '../components/WarmSlider'
import { CanvasStage, type DragHandle } from '../engine/CanvasStage'
import {
  PALETTE,
  clearPaper,
  drawArrow,
  drawLineThroughOrigin,
  drawOriginDot,
  drawPillLabel,
  drawPointTarget,
  drawPolygon,
  drawStaticGrid,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  add,
  clamp,
  dist,
  fmtNum,
  len,
  lerp,
  scale,
  snapVecIfClose,
  type Vec2,
} from '../math/vec2'

interface Ch4EliminationProps {
  onNavigate: (route: string) => void
}

type ExploreTab = 'row' | 'col'

interface AugSystem {
  a11: number
  a12: number
  b1: number
  a21: number
  a22: number
  b2: number
}

type SolutionInfo =
  | { kind: 'unique'; det: number; x: number; y: number }
  | { kind: 'none'; det: number }
  | { kind: 'infinite'; det: number }

const ACCENT = '#0284C7'

const PRESETS: Array<{ id: string; label: string; sys: AugSystem }> = [
  {
    id: 'unique',
    label: '唯一解',
    sys: { a11: 2, a12: 1, b1: 5, a21: 1, a22: -1, b2: 1 },
  },
  {
    id: 'parallel',
    label: '无解（平行）',
    sys: { a11: 1, a12: -1, b1: 1, a21: 2, a22: -2, b2: -2 },
  },
  {
    id: 'coincident',
    label: '无穷多解（重合）',
    sys: { a11: 1, a12: -1, b1: 1, a21: 2, a22: -2, b2: 2 },
  },
]

const LV1_SYS: AugSystem = { a11: 1, a12: 1, b1: 3, a21: 2, a22: -1, b2: 0 }
const LV1_SOLUTION: Vec2 = { x: 1, y: 2 }
const LV1_PROBE_INIT: Vec2 = { x: -1.5, y: -0.5 }

const LV2_BASE_SYS: AugSystem = { a11: 1, a12: 1, b1: 3, a21: 2, a22: -1, b2: 0 }
const LV2_SOLUTION: Vec2 = { x: 1, y: 2 }

const LV3_INIT = { a21: -1, b2: -2 }

function easeOutCubic(t: number): number {
  return 1 - (1 - t) ** 3
}

function cleanZero(v: number, eps = 1e-6): number {
  return Math.abs(v) < eps ? 0 : v
}

function lerpAug(s1: AugSystem, s2: AugSystem, t: number): AugSystem {
  return {
    a11: lerp(s1.a11, s2.a11, t),
    a12: lerp(s1.a12, s2.a12, t),
    b1: lerp(s1.b1, s2.b1, t),
    a21: lerp(s1.a21, s2.a21, t),
    a22: lerp(s1.a22, s2.a22, t),
    b2: lerp(s1.b2, s2.b2, t),
  }
}

function solveSystem(sys: AugSystem): SolutionInfo {
  const d = sys.a11 * sys.a22 - sys.a12 * sys.a21
  if (Math.abs(d) > 1e-4) {
    const x = (sys.b1 * sys.a22 - sys.a12 * sys.b2) / d
    const y = (sys.a11 * sys.b2 - sys.b1 * sys.a21) / d
    return { kind: 'unique', det: d, x: cleanZero(x), y: cleanZero(y) }
  }

  const n1 = Math.hypot(sys.a11, sys.a12)
  const n2 = Math.hypot(sys.a21, sys.a22)

  if (n1 < 1e-4 && Math.abs(sys.b1) > 1e-3) return { kind: 'none', det: d }
  if (n2 < 1e-4 && Math.abs(sys.b2) > 1e-3) return { kind: 'none', det: d }
  if (n1 < 1e-4 || n2 < 1e-4) return { kind: 'infinite', det: d }

  const dotN = (sys.a11 * sys.a21 + sys.a12 * sys.a22) / (n1 * n2)
  const sign = dotN >= 0 ? 1 : -1
  const distBetweenLines = Math.abs(sys.b1 / n1 - sign * (sys.b2 / n2))
  if (distBetweenLines < 0.05) {
    return { kind: 'infinite', det: d }
  }
  return { kind: 'none', det: d }
}

function formatEquationText(a: number, b: number, c: number): string {
  const ca = cleanZero(a, 1e-3)
  const cb = cleanZero(b, 1e-3)
  const cc = cleanZero(c, 1e-3)

  const parts: string[] = []
  if (ca !== 0) {
    const absA = Math.abs(ca)
    const coef = Math.abs(absA - 1) < 1e-3 ? '' : fmtNum(absA, 2)
    parts.push(`${ca < 0 ? '−' : ''}${coef}x`)
  }
  if (cb !== 0) {
    const absB = Math.abs(cb)
    const coef = Math.abs(absB - 1) < 1e-3 ? '' : fmtNum(absB, 2)
    if (parts.length === 0) {
      parts.push(`${cb < 0 ? '−' : ''}${coef}y`)
    } else {
      parts.push(`${cb < 0 ? ' − ' : ' + '}${coef}y`)
    }
  }
  const lhs = parts.length > 0 ? parts.join('') : '0'
  const rhs = cc < 0 ? `−${fmtNum(Math.abs(cc), 2)}` : fmtNum(cc, 2)
  return `${lhs} = ${rhs}`
}

/** Clip segment (p1->p2) to a rectangle using Liang-Barsky, returning clipped [t0, t1] or null */
function clipSegmentToRect(
  p1: Vec2,
  p2: Vec2,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
): [Vec2, Vec2] | null {
  const dx = p2.x - p1.x
  const dy = p2.y - p1.y
  let t0 = 0
  let t1 = 1
  const checks: Array<[number, number]> = [
    [-dx, p1.x - minX],
    [dx, maxX - p1.x],
    [-dy, p1.y - minY],
    [dy, maxY - p1.y],
  ]
  for (const [p, q] of checks) {
    if (Math.abs(p) < 1e-9) {
      if (q < 0) return null
    } else {
      const r = q / p
      if (p < 0) {
        if (r > t1) return null
        if (r > t0) t0 = r
      } else {
        if (r < t0) return null
        if (r < t1) t1 = r
      }
    }
  }
  if (t0 > t1) return null
  return [
    { x: p1.x + t0 * dx, y: p1.y + t0 * dy },
    { x: p1.x + t1 * dx, y: p1.y + t1 * dy },
  ]
}

/** Draw the line a*x + b*y = c across the entire viewport with optional safe-placed pill label */
function drawEquationLine(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  a: number,
  b: number,
  c: number,
  opts: {
    color: string
    lineWidth?: number
    dash?: number[]
    alpha?: number
    label?: string
    labelPos?: number // 0..1 along clipped visible segment
  },
) {
  const norm = Math.hypot(a, b)
  if (norm < 1e-4) return

  const p0: Vec2 = { x: (a * c) / (norm * norm), y: (b * c) / (norm * norm) }
  const dir: Vec2 = { x: -b / norm, y: a / norm }
  const span = Math.max(vp.width, vp.height) / vp.scale + Math.hypot(p0.x, p0.y) + 8
  const s1 = worldToScreen(vp, { x: p0.x - dir.x * span, y: p0.y - dir.y * span })
  const s2 = worldToScreen(vp, { x: p0.x + dir.x * span, y: p0.y + dir.y * span })

  ctx.save()
  if (opts.alpha !== undefined) ctx.globalAlpha = opts.alpha
  ctx.strokeStyle = opts.color
  ctx.lineWidth = opts.lineWidth ?? 3
  ctx.lineCap = 'round'
  if (opts.dash) ctx.setLineDash(opts.dash)
  ctx.beginPath()
  ctx.moveTo(s1.x, s1.y)
  ctx.lineTo(s2.x, s2.y)
  ctx.stroke()
  ctx.restore()

  if (opts.label) {
    const clipped = clipSegmentToRect(s1, s2, 86, vp.width - 86, 98, vp.height - 62)
    if (clipped) {
      const [c1, c2] = clipped
      // Ensure left-to-right consistent ordering
      const start = c1.x <= c2.x ? c1 : c2
      const end = c1.x <= c2.x ? c2 : c1
      const t = opts.labelPos ?? 0.22
      const lx = lerp(start.x, end.x, t)
      const ly = lerp(start.y, end.y, t)
      drawPillLabel(ctx, lx, ly - 16, opts.label, opts.color, '#FFFDF9')
    }
  }
}

/** Draw intersection marker with axis guide lines */
function drawIntersectionMarker(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  pt: Vec2,
  opts?: { color?: string; label?: string; showAxisGuides?: boolean },
) {
  const color = opts?.color ?? PALETTE.vecBlue
  const sc = worldToScreen(vp, pt)

  ctx.save()
  if (opts?.showAxisGuides) {
    const scX = worldToScreen(vp, { x: pt.x, y: 0 })
    const scY = worldToScreen(vp, { x: 0, y: pt.y })
    ctx.strokeStyle = `${color}55`
    ctx.lineWidth = 1.5
    ctx.setLineDash([4, 4])
    ctx.beginPath()
    ctx.moveTo(sc.x, sc.y)
    ctx.lineTo(scX.x, scX.y)
    ctx.moveTo(sc.x, sc.y)
    ctx.lineTo(scY.x, scY.y)
    ctx.stroke()
    ctx.setLineDash([])
  }

  // Soft outer halo
  ctx.beginPath()
  ctx.arc(sc.x, sc.y, 14, 0, Math.PI * 2)
  ctx.fillStyle = `${color}22`
  ctx.fill()

  // Crisp inner ring
  ctx.beginPath()
  ctx.arc(sc.x, sc.y, 6.8, 0, Math.PI * 2)
  ctx.fillStyle = color
  ctx.fill()
  ctx.lineWidth = 2.6
  ctx.strokeStyle = '#FFFDF9'
  ctx.stroke()

  if (opts?.label) {
    const labelX = clamp(sc.x + 14, 72, vp.width - 72)
    const labelY = clamp(sc.y - 24, 88, vp.height - 46)
    drawPillLabel(ctx, labelX, labelY, opts.label, color, '#FFFDF9')
  }
  ctx.restore()
}

interface AugmentedMatrixBadgeProps {
  sys: AugSystem
  colorMode: 'row' | 'col'
}

const AugmentedMatrixBadge: React.FC<AugmentedMatrixBadgeProps> = ({ sys, colorMode }) => {
  const c11 = PALETTE.iHat
  const c12 = colorMode === 'row' ? PALETTE.iHat : PALETTE.jHat
  const cb1 = colorMode === 'row' ? PALETTE.iHat : PALETTE.gold

  const c21 = colorMode === 'row' ? PALETTE.jHat : PALETTE.iHat
  const c22 = PALETTE.jHat
  const cb2 = colorMode === 'row' ? PALETTE.jHat : PALETTE.gold

  return (
    <div className="pointer-events-auto inline-flex flex-col gap-1 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3.5 py-2 shadow-sm backdrop-blur-xs">
      <div className="flex items-center justify-between gap-2 text-[10px] font-bold tracking-wide text-[#8B857C]">
        <span>增广矩阵 [A | b]</span>
        <span className="font-mono">
          {colorMode === 'row' ? '红 R₁ · 绿 R₂' : '红 c₁ · 绿 c₂ · 金 b'}
        </span>
      </div>
      <div className="relative flex items-center px-2.5 py-0.5 font-mono text-sm font-bold tabular-nums">
        {/* Left bracket */}
        <span className="pointer-events-none absolute left-0 top-0 bottom-0 w-1.5 rounded-l-xs border-y-2 border-l-2 border-[#57534E]" />
        <div className="grid grid-cols-[1fr_1fr_auto_1fr] items-center gap-x-3 gap-y-0.5 text-right">
          {/* Row 1 */}
          <span style={{ color: c11 }}>{fmtNum(sys.a11, 2)}</span>
          <span style={{ color: c12 }}>{fmtNum(sys.a12, 2)}</span>
          <span className="h-4 border-l border-dashed border-[#CFC5B4]" />
          <span style={{ color: cb1 }}>{fmtNum(sys.b1, 2)}</span>

          {/* Row 2 */}
          <span style={{ color: c21 }}>{fmtNum(sys.a21, 2)}</span>
          <span style={{ color: c22 }}>{fmtNum(sys.a22, 2)}</span>
          <span className="h-4 border-l border-dashed border-[#CFC5B4]" />
          <span style={{ color: cb2 }}>{fmtNum(sys.b2, 2)}</span>
        </div>
        {/* Right bracket */}
        <span className="pointer-events-none absolute right-0 top-0 bottom-0 w-1.5 rounded-r-xs border-y-2 border-r-2 border-[#57534E]" />
      </div>
    </div>
  )
}

export const Ch4Elimination: React.FC<Ch4EliminationProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')
  const [exploreTab, setExploreTab] = useState<ExploreTab>('row')

  // Explore shared augmented system
  const [activePresetId, setActivePresetId] = useState<string>('unique')
  const [sys, setSys] = useState<AugSystem>(PRESETS[0].sys)
  const [opNote, setOpNote] = useState<string>('原始方程组')

  // Explore Column Picture weights
  const [colX, setColX] = useState<number>(1)
  const [colY, setColY] = useState<number>(1)

  // Level 1 state: draggable probe (x, y)
  const [lv1Probe, setLv1Probe] = useState<Vec2>(LV1_PROBE_INIT)

  // Level 2 state: manual Gaussian elimination multipliers
  const [lv2K, setLv2K] = useState<number>(0)
  const [lv2M, setLv2M] = useState<number>(0)

  // Level 3 state: fate of solutions
  const [lv3A21, setLv3A21] = useState<number>(LV3_INIT.a21)
  const [lv3B2, setLv3B2] = useState<number>(LV3_INIT.b2)
  const [lv3HitParallel, setLv3HitParallel] = useState<boolean>(false)
  const [lv3HitCoincident, setLv3HitCoincident] = useState<boolean>(false)

  // Animation ref for smooth row-op transitions
  const animRef = useRef<number | null>(null)
  const sysRef = useRef<AugSystem>(sys)
  sysRef.current = sys

  const cancelAnim = useCallback(() => {
    if (animRef.current !== null) {
      cancelAnimationFrame(animRef.current)
      animRef.current = null
    }
  }, [])

  useEffect(() => {
    return () => cancelAnim()
  }, [cancelAnim])

  const animateSysTo = useCallback(
    (target: AugSystem, duration = 420) => {
      cancelAnim()
      const start = { ...sysRef.current }
      const t0 = performance.now()
      const step = (now: number) => {
        const raw = Math.min(1, (now - t0) / duration)
        const eased = easeOutCubic(raw)
        if (raw < 1) {
          setSys(lerpAug(start, target, eased))
          animRef.current = requestAnimationFrame(step)
        } else {
          setSys({
            a11: cleanZero(target.a11),
            a12: cleanZero(target.a12),
            b1: cleanZero(target.b1),
            a21: cleanZero(target.a21),
            a22: cleanZero(target.a22),
            b2: cleanZero(target.b2),
          })
          animRef.current = null
        }
      }
      animRef.current = requestAnimationFrame(step)
    },
    [cancelAnim],
  )

  // Derived systems per mode
  const lv2Sys = useMemo<AugSystem>(() => {
    // Step 1: R2' = R2 + k * R1
    const a21 = cleanZero(LV2_BASE_SYS.a21 + lv2K * LV2_BASE_SYS.a11)
    const a22 = cleanZero(LV2_BASE_SYS.a22 + lv2K * LV2_BASE_SYS.a12)
    const b2 = cleanZero(LV2_BASE_SYS.b2 + lv2K * LV2_BASE_SYS.b1)
    // Step 2: R1' = R1 + m * R2'
    const a11 = cleanZero(LV2_BASE_SYS.a11 + lv2M * a21)
    const a12 = cleanZero(LV2_BASE_SYS.a12 + lv2M * a22)
    const b1 = cleanZero(LV2_BASE_SYS.b1 + lv2M * b2)
    return { a11, a12, b1, a21, a22, b2 }
  }, [lv2K, lv2M])

  const lv3Sys = useMemo<AugSystem>(
    () => ({ a11: 1, a12: -1, b1: 1, a21: lv3A21, a22: -2, b2: lv3B2 }),
    [lv3A21, lv3B2],
  )

  const exploreSol = useMemo(() => solveSystem(sys), [sys])
  const lv3Sol = useMemo(() => solveSystem(lv3Sys), [lv3Sys])

  // Latch Level 3 checkpoints when conditions are reached in level3
  useEffect(() => {
    if (mode !== 'level3') return
    const isParallel = Math.abs(lv3A21 - 2) < 0.06 && Math.abs(lv3B2 - 2) > 0.25
    const isCoincident = Math.abs(lv3A21 - 2) < 0.06 && Math.abs(lv3B2 - 2) < 0.08
    if (isParallel && !lv3HitParallel) setLv3HitParallel(true)
    if (isCoincident && !lv3HitCoincident) setLv3HitCoincident(true)
  }, [mode, lv3A21, lv3B2, lv3HitParallel, lv3HitCoincident])

  // Level solved flags
  const lv1Dist = dist(lv1Probe, LV1_SOLUTION)
  const lv1Res1 = Math.abs(lv1Probe.x + lv1Probe.y - 3)
  const lv1Res2 = Math.abs(2 * lv1Probe.x - lv1Probe.y)
  const lv1Solved = lv1Dist < 0.18

  const lv2Step1Done = Math.abs(lv2Sys.a21) < 0.08 && Math.abs(lv2Sys.a22) > 0.1
  const lv2Step2Done = Math.abs(lv2Sys.a12) < 0.08 && Math.abs(lv2Sys.a11) > 0.1
  const lv2Solved = lv2Step1Done && lv2Step2Done

  const lv3Solved = lv3HitParallel && lv3HitCoincident

  // Active system shown on canvas
  const activeSys: AugSystem =
    mode === 'explore'
      ? sys
      : mode === 'level1'
        ? LV1_SYS
        : mode === 'level2'
          ? lv2Sys
          : lv3Sys

  // Column picture vectors (Explore col tab)
  const colC1: Vec2 = useMemo(() => ({ x: sys.a11, y: sys.a21 }), [sys.a11, sys.a21])
  const colC2: Vec2 = useMemo(() => ({ x: sys.a12, y: sys.a22 }), [sys.a12, sys.a22])
  const colB: Vec2 = useMemo(() => ({ x: sys.b1, y: sys.b2 }), [sys.b1, sys.b2])
  const colComb = useMemo(
    () => add(scale(colC1, colX), scale(colC2, colY)),
    [colC1, colC2, colX, colY],
  )
  const colHit = dist(colComb, colB) < 0.14

  // Explore Elementary Row Operations
  const canElimX = Math.abs(sys.a11) > 1e-5 && Math.abs(sys.a21) > 1e-4
  const elimK = Math.abs(sys.a11) > 1e-5 ? sys.a21 / sys.a11 : 0

  const row1Lead = Math.abs(sys.a11) > 1e-5 ? sys.a11 : Math.abs(sys.a12) > 1e-5 ? sys.a12 : 0
  const row2Lead = Math.abs(sys.a21) > 1e-5 ? sys.a21 : Math.abs(sys.a22) > 1e-5 ? sys.a22 : 0
  const canNormalize =
    (row1Lead !== 0 && Math.abs(row1Lead - 1) > 1e-4) ||
    (row2Lead !== 0 && Math.abs(row2Lead - 1) > 1e-4)

  const canBackSub =
    Math.abs(sys.a22) > 1e-5 &&
    (Math.abs(sys.a12) > 1e-4 ||
      (Math.abs(sys.a21) < 1e-4 &&
        Math.abs(sys.a11) > 1e-5 &&
        (Math.abs(sys.a11 - 1) > 1e-4 || Math.abs(sys.a22 - 1) > 1e-4)))

  const handleSwapRows = () => {
    const cur = sysRef.current
    animateSysTo({
      a11: cur.a21,
      a12: cur.a22,
      b1: cur.b2,
      a21: cur.a11,
      a22: cur.a12,
      b2: cur.b1,
    })
    setOpNote('已执行：交换 R₁ ↔ R₂（直线本身不变，仅调换方程次序）')
  }

  const handleElimX = () => {
    const cur = sysRef.current
    if (Math.abs(cur.a11) <= 1e-5) return
    const k = cur.a21 / cur.a11
    animateSysTo({
      a11: cur.a11,
      a12: cur.a12,
      b1: cur.b1,
      a21: 0,
      a22: cleanZero(cur.a22 - k * cur.a12),
      b2: cleanZero(cur.b2 - k * cur.b1),
    })
    setOpNote(`已执行：R₂ ← R₂ − (${fmtNum(k, 2)})·R₁，绿线绕交点转平`)
  }

  const handleNormalize = () => {
    const cur = sysRef.current
    const l1 = Math.abs(cur.a11) > 1e-5 ? cur.a11 : Math.abs(cur.a12) > 1e-5 ? cur.a12 : 1
    const l2 = Math.abs(cur.a21) > 1e-5 ? cur.a21 : Math.abs(cur.a22) > 1e-5 ? cur.a22 : 1
    animateSysTo({
      a11: cleanZero(cur.a11 / l1),
      a12: cleanZero(cur.a12 / l1),
      b1: cleanZero(cur.b1 / l1),
      a21: cleanZero(cur.a21 / l2),
      a22: cleanZero(cur.a22 / l2),
      b2: cleanZero(cur.b2 / l2),
    })
    setOpNote('已执行：主元归一（每行除以首个非零系数，直线位置不变）')
  }

  const handleBackSub = () => {
    const cur = sysRef.current
    if (Math.abs(cur.a22) <= 1e-5) return
    const sol = solveSystem(cur)
    if (sol.kind === 'unique' && Math.abs(cur.a21) < 1e-4) {
      // Smoothly animate directly to RREF [1, 0 | x*; 0, 1 | y*]
      animateSysTo({
        a11: 1,
        a12: 0,
        b1: sol.x,
        a21: 0,
        a22: 1,
        b2: sol.y,
      })
      setOpNote(`已化成最简行阶梯形（RREF）：直接读出 x = ${fmtNum(sol.x, 2)}, y = ${fmtNum(sol.y, 2)}`)
    } else {
      const factor = cur.a12 / cur.a22
      animateSysTo({
        a11: cleanZero(cur.a11 - factor * cur.a21),
        a12: 0,
        b1: cleanZero(cur.b1 - factor * cur.b2),
        a21: cur.a21,
        a22: cur.a22,
        b2: cur.b2,
      })
      setOpNote(`已执行：R₁ ← R₁ − (${fmtNum(factor, 2)})·R₂，红线绕交点转竖`)
    }
  }

  const handleSelectPreset = (presetId: string) => {
    const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0]
    setActivePresetId(preset.id)
    animateSysTo(preset.sys, 360)
    setOpNote(`已载入预设：${preset.label}`)
    if (preset.id === 'unique') {
      setColX(1)
      setColY(1)
    } else {
      setColX(1)
      setColY(0)
    }
  }

  const handleResetExplore = () => {
    const preset = PRESETS.find((p) => p.id === activePresetId) ?? PRESETS[0]
    animateSysTo(preset.sys, 340)
    setOpNote(`已重置为：${preset.label}`)
  }

  // Canvas drag handles
  const handles: DragHandle[] = useMemo(() => {
    if (mode === 'explore' && exploreTab === 'col') {
      return [{ id: 'b', pos: colB, hitRadiusPx: 28 }]
    }
    if (mode === 'level1') {
      return [{ id: 'probe', pos: lv1Probe, hitRadiusPx: 32 }]
    }
    return []
  }, [mode, exploreTab, colB, lv1Probe])

  const handleDragHandle = useCallback(
    (id: string, worldPos: Vec2) => {
      const clamped: Vec2 = {
        x: clamp(worldPos.x, -4.8, 4.8),
        y: clamp(worldPos.y, -4.8, 4.8),
      }
      if (mode === 'explore' && exploreTab === 'col' && id === 'b') {
        cancelAnim()
        const snapped = snapVecIfClose(clamped, 0.5, 0.12)
        setSys((prev) => ({ ...prev, b1: snapped.x, b2: snapped.y }))
        setOpNote('已拖拽目标向量 b')
      } else if (mode === 'level1' && id === 'probe') {
        const snapped = snapVecIfClose(clamped, 0.25, 0.08)
        setLv1Probe(snapped)
      }
    },
    [mode, exploreTab, cancelAnim],
  )

  const handlePointerWorld = useCallback(
    (worldPos: Vec2) => {
      if (mode === 'level1') {
        const clamped: Vec2 = {
          x: clamp(worldPos.x, -4.4, 4.4),
          y: clamp(worldPos.y, -4.4, 4.4),
        }
        setLv1Probe(snapVecIfClose(clamped, 0.25, 0.08))
      }
    },
    [mode],
  )

  // Canvas Renderer
  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp)

      // 1. Explore Column Picture
      if (mode === 'explore' && exploreTab === 'col') {
        const detVal = sys.a11 * sys.a22 - sys.a12 * sys.a21
        const isCollinear = Math.abs(detVal) < 1e-3

        if (isCollinear) {
          const dir = len(colC1) > 0.05 ? colC1 : len(colC2) > 0.05 ? colC2 : { x: 1, y: 0 }
          drawLineThroughOrigin(ctx, vp, dir, {
            color: PALETTE.gold,
            lineWidth: 18,
            alpha: 0.14,
          })
          drawLineThroughOrigin(ctx, vp, dir, {
            color: PALETTE.gold,
            lineWidth: 2.2,
            dash: [7, 5],
            alpha: 0.85,
          })
        }

        const xc1 = scale(colC1, colX)
        const yc2 = scale(colC2, colY)

        if (!isCollinear && Math.abs(colX) > 0.05 && Math.abs(colY) > 0.05) {
          drawPolygon(ctx, vp, [{ x: 0, y: 0 }, xc1, colComb, yc2], {
            fill: 'rgba(37, 99, 235, 0.06)',
            stroke: 'rgba(37, 99, 235, 0.24)',
            lineWidth: 1.4,
            dash: [5, 5],
          })
        }

        if (len(xc1) > 0.08) {
          drawArrow(ctx, vp, { x: 0, y: 0 }, xc1, {
            color: 'rgba(232, 93, 74, 0.62)',
            lineWidth: 2.2,
            dashed: true,
            headSize: 9,
          })
        }
        if (len(yc2) > 0.08) {
          drawArrow(ctx, vp, xc1, colComb, {
            color: 'rgba(22, 163, 74, 0.68)',
            lineWidth: 2.2,
            dashed: true,
            headSize: 9,
          })
        }

        // Target b
        drawPointTarget(ctx, vp, colB, {
          color: PALETTE.gold,
          hit: colHit,
          label: colHit
            ? `命中 b (${fmtNum(colB.x, 1)}, ${fmtNum(colB.y, 1)})`
            : `目标 b (${fmtNum(colB.x, 1)}, ${fmtNum(colB.y, 1)})`,
        })

        // Column vectors c1, c2
        drawArrow(ctx, vp, { x: 0, y: 0 }, colC1, {
          color: PALETTE.iHat,
          lineWidth: 3.4,
          label: `c₁ (${fmtNum(colC1.x, 1)}, ${fmtNum(colC1.y, 1)})`,
          labelOffset: { x: 18, y: 16 },
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, colC2, {
          color: PALETTE.jHat,
          lineWidth: 3.4,
          label: `c₂ (${fmtNum(colC2.x, 1)}, ${fmtNum(colC2.y, 1)})`,
          labelOffset: { x: -18, y: -16 },
        })

        // Target b vector arrow (subtle gold dashed with draggable handle)
        drawArrow(ctx, vp, { x: 0, y: 0 }, colB, {
          color: PALETTE.gold,
          lineWidth: 2.4,
          dashed: true,
          headSize: 10,
          handle: true,
          active: activeHandleId === 'b',
        })

        // Combined vector x*c1 + y*c2
        drawArrow(ctx, vp, { x: 0, y: 0 }, colComb, {
          color: PALETTE.vecBlue,
          lineWidth: 4,
          headSize: 13,
          label: `(${fmtNum(colComb.x, 1)}, ${fmtNum(colComb.y, 1)})`,
          labelOffset: { x: 16, y: -18 },
        })

        drawOriginDot(ctx, vp)
        return
      }

      // 2. Row Picture (Explore row tab, Level 1, Level 2, Level 3)
      const sol = solveSystem(activeSys)

      // Level 2: show faint original ghost lines so user watches them pivot around (1, 2)
      if (mode === 'level2') {
        drawEquationLine(ctx, vp, LV2_BASE_SYS.a11, LV2_BASE_SYS.a12, LV2_BASE_SYS.b1, {
          color: PALETTE.iHat,
          lineWidth: 1.6,
          dash: [5, 5],
          alpha: 0.25,
        })
        drawEquationLine(ctx, vp, LV2_BASE_SYS.a21, LV2_BASE_SYS.a22, LV2_BASE_SYS.b2, {
          color: PALETTE.jHat,
          lineWidth: 1.6,
          dash: [5, 5],
          alpha: 0.25,
        })
      }

      const eq1Text = formatEquationText(activeSys.a11, activeSys.a12, activeSys.b1)
      const eq2Text = formatEquationText(activeSys.a21, activeSys.a22, activeSys.b2)

      // Coincident glow when two non-zero lines overlap
      const r1Norm = Math.hypot(activeSys.a11, activeSys.a12)
      const r2Norm = Math.hypot(activeSys.a21, activeSys.a22)
      const bothLinesVisible = r1Norm > 1e-4 && r2Norm > 1e-4
      const overlappingLines = sol.kind === 'infinite' && bothLinesVisible

      if (overlappingLines) {
        drawEquationLine(ctx, vp, activeSys.a11, activeSys.a12, activeSys.b1, {
          color: '#0284C7',
          lineWidth: 14,
          alpha: 0.14,
        })
      }

      // Draw Line 1 (coral red)
      drawEquationLine(ctx, vp, activeSys.a11, activeSys.a12, activeSys.b1, {
        color: PALETTE.iHat,
        lineWidth: overlappingLines ? 4.5 : 3.2,
        label: `R₁: ${eq1Text}`,
        labelPos: 0.24,
      })

      // Draw Line 2 (emerald green)
      drawEquationLine(ctx, vp, activeSys.a21, activeSys.a22, activeSys.b2, {
        color: PALETTE.jHat,
        lineWidth: 3.2,
        dash: overlappingLines ? [10, 7] : undefined,
        label: `R₂: ${eq2Text}`,
        labelPos: 0.74,
      })

      // Mode-specific foreground markers
      if (mode === 'level1') {
        const sc = worldToScreen(vp, lv1Probe)
        const probeColor = lv1Solved ? '#16A34A' : PALETTE.vecBlue

        // Soft axis guides from probe
        const scX = worldToScreen(vp, { x: lv1Probe.x, y: 0 })
        const scY = worldToScreen(vp, { x: 0, y: lv1Probe.y })
        ctx.save()
        ctx.strokeStyle = `${probeColor}44`
        ctx.lineWidth = 1.4
        ctx.setLineDash([4, 4])
        ctx.beginPath()
        ctx.moveTo(sc.x, sc.y)
        ctx.lineTo(scX.x, scX.y)
        ctx.moveTo(sc.x, sc.y)
        ctx.lineTo(scY.x, scY.y)
        ctx.stroke()
        ctx.setLineDash([])

        // Outer halo
        ctx.beginPath()
        ctx.arc(sc.x, sc.y, activeHandleId === 'probe' ? 20 : 15, 0, Math.PI * 2)
        ctx.fillStyle = `${probeColor}24`
        ctx.fill()

        // Draggable probe ring
        ctx.beginPath()
        ctx.arc(sc.x, sc.y, activeHandleId === 'probe' ? 9.5 : 8, 0, Math.PI * 2)
        ctx.fillStyle = '#FFFDF9'
        ctx.fill()
        ctx.lineWidth = 3
        ctx.strokeStyle = probeColor
        ctx.stroke()

        // Inner dot
        ctx.beginPath()
        ctx.arc(sc.x, sc.y, 3.2, 0, Math.PI * 2)
        ctx.fillStyle = probeColor
        ctx.fill()

        const label = lv1Solved
          ? `交点 (${fmtNum(LV1_SOLUTION.x, 1)}, ${fmtNum(LV1_SOLUTION.y, 1)}) ✓`
          : `探针 (${fmtNum(lv1Probe.x, 2)}, ${fmtNum(lv1Probe.y, 2)})`
        drawPillLabel(
          ctx,
          clamp(sc.x, 82, vp.width - 82),
          clamp(sc.y - 26, 88, vp.height - 46),
          label,
          probeColor,
          '#FFFDF9',
        )
        ctx.restore()
      } else if (mode === 'level2') {
        drawIntersectionMarker(ctx, vp, LV2_SOLUTION, {
          color: lv2Solved ? '#16A34A' : PALETTE.vecBlue,
          label: lv2Solved ? '已化为垂直/水平：解 (1, 2) ✓' : '不动交点 (1, 2)',
          showAxisGuides: true,
        })
      } else if (sol.kind === 'unique') {
        drawIntersectionMarker(ctx, vp, { x: sol.x, y: sol.y }, {
          color: PALETTE.vecBlue,
          label: `交点 (${fmtNum(sol.x, 2)}, ${fmtNum(sol.y, 2)})`,
          showAxisGuides: true,
        })
      }

      drawOriginDot(ctx, vp)
    },
    [mode, exploreTab, sys, colC1, colC2, colB, colX, colY, colComb, colHit, activeSys, lv1Probe, lv1Solved, lv2Solved],
  )

  // Live KaTeX augmented matrix for Formula Drawer
  const liveAugTex = useMemo(() => {
    return `\\left[\\begin{array}{cc|c} ${fmtNum(sys.a11, 2)} & ${fmtNum(sys.a12, 2)} & ${fmtNum(sys.b1, 2)} \\\\ ${fmtNum(sys.a21, 2)} & ${fmtNum(sys.a22, 2)} & ${fmtNum(sys.b2, 2)} \\end{array}\\right]`
  }, [sys])

  // 3 Progressive Levels
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch4-1',
      badge: '热身关',
      title: '行图像求交点',
      goal: '拖动画布上的蓝色探针 (x, y) 到红线 x + y = 3 与绿线 2x − y = 0 的交点，使两道方程残差同时归零。',
      hint: '把探针拖到第一象限两条直线相交的位置 (1, 2) 附近，观察两道方程残差都降到 0。',
      successText: '点 (1, 2) 同时落在红线和绿线上，这就是二元线性方程组的唯一解！',
      isSolved: lv1Solved,
      onReset: () => setLv1Probe(LV1_PROBE_INIT),
      controls: (
        <div className="space-y-3">
          {/* Live Residuals */}
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div
              className={`rounded-xl border p-2.5 transition ${
                lv1Res1 < 0.18
                  ? 'border-[#BBF7D0] bg-[#F0FDF4]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0]'
              }`}
            >
              <div className="font-bold text-[#E85D4A]">方程 1：x + y = 3</div>
              <div className="mt-1 font-mono text-xs text-[#3F3B36] tabular-nums">
                当前值：{fmtNum(lv1Probe.x + lv1Probe.y, 2)}
              </div>
              <div
                className="mt-0.5 font-mono text-[11px] font-extrabold tabular-nums"
                style={{ color: lv1Res1 < 0.18 ? '#16A34A' : '#B45309' }}
              >
                残差：{fmtNum(lv1Res1, 2)}
              </div>
            </div>
            <div
              className={`rounded-xl border p-2.5 transition ${
                lv1Res2 < 0.18
                  ? 'border-[#BBF7D0] bg-[#F0FDF4]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0]'
              }`}
            >
              <div className="font-bold text-[#16A34A]">方程 2：2x − y = 0</div>
              <div className="mt-1 font-mono text-xs text-[#3F3B36] tabular-nums">
                当前值：{fmtNum(2 * lv1Probe.x - lv1Probe.y, 2)}
              </div>
              <div
                className="mt-0.5 font-mono text-[11px] font-extrabold tabular-nums"
                style={{ color: lv1Res2 < 0.18 ? '#16A34A' : '#B45309' }}
              >
                残差：{fmtNum(lv1Res2, 2)}
              </div>
            </div>
          </div>

          <WarmSlider
            label="探针横坐标 x"
            value={lv1Probe.x}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.vecBlue}
            onChange={(x) => setLv1Probe((p) => ({ ...p, x }))}
          />
          <WarmSlider
            label="探针纵坐标 y"
            value={lv1Probe.y}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.vecBlue}
            onChange={(y) => setLv1Probe((p) => ({ ...p, y }))}
          />
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch4-2',
      badge: '实操关',
      title: '亲手执行高斯消元',
      goal: '通过两步行变换把增广矩阵化成对角形式：先调 k 消去 a₂₁ 让绿线变水平，再调 m 消去 a₁₂ 让红线变竖直。',
      hint: '第 1 步：a₂₁ = 2 + k·1，设 k = −2 消去 x；第 2 步：此时 R₂ = [0, −3 | −6]，设 m ≈ 0.33 即可把 a₁₂ 消成 0。',
      successText: '行变换让两直线绕交点 (1, 2) 旋转成竖直与水平——解被直接投影到了坐标轴上！',
      isSolved: lv2Solved,
      onReset: () => {
        setLv2K(0)
        setLv2M(0)
      },
      controls: (
        <div className="space-y-3.5">
          {/* 2-step checklist */}
          <div className="space-y-1.5">
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-semibold ${
                lv2Step1Done
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2
                  className={`h-3.5 w-3.5 shrink-0 ${lv2Step1Done ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
                />
                <span>第 1 步：消去 a₂₁（绿线变水平）</span>
              </span>
              <span className="font-mono font-extrabold tabular-nums">
                a₂₁ = {fmtNum(lv2Sys.a21, 2)}
              </span>
            </div>
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-semibold ${
                lv2Step2Done
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2
                  className={`h-3.5 w-3.5 shrink-0 ${lv2Step2Done ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
                />
                <span>第 2 步：消去 a₁₂（红线变竖直）</span>
              </span>
              <span className="font-mono font-extrabold tabular-nums">
                a₁₂ = {fmtNum(lv2Sys.a12, 2)}
              </span>
            </div>
          </div>

          <WarmSlider
            label={
              <span>
                乘数 <span className="text-[#16A34A]">k</span>（R₂ ← R₂ + k·R₁）
              </span>
            }
            value={lv2K}
            min={-3}
            max={3}
            step={0.1}
            color={PALETTE.jHat}
            onChange={setLv2K}
          />
          <WarmSlider
            label={
              <span>
                乘数 <span className="text-[#E85D4A]">m</span>（R₁ ← R₁ + m·R₂）
              </span>
            }
            value={lv2M}
            min={-1}
            max={1.5}
            step={0.01}
            color={PALETTE.iHat}
            onChange={setLv2M}
          />
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch4-3',
      badge: '脑洞关',
      title: '操控解的三种命运',
      goal: '固定方程 1 为 x − y = 1。调节方程 2（a₂₁x − 2y = b₂）的参数，依次构造出「无解（平行）」和「无穷多解（重合）」。',
      hint: '先设 a₂₁ = 2 让两直线斜率相同（平行无解，此时 det = 0）；保持 a₂₁ = 2，再把 b₂ 调到 2 让两直线完全重合。',
      successText: '当系数成比例（det = 0）时，常数项 b₂ 决定了方程组是互相矛盾（无解）还是完全等价（无穷多解）。',
      isSolved: lv3Solved,
      onReset: () => {
        setLv3A21(LV3_INIT.a21)
        setLv3B2(LV3_INIT.b2)
        setLv3HitParallel(false)
        setLv3HitCoincident(false)
      },
      controls: (
        <div className="space-y-3.5">
          {/* 2-step fate checklist */}
          <div className="space-y-1.5">
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-semibold ${
                lv3HitParallel
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2
                  className={`h-3.5 w-3.5 shrink-0 ${lv3HitParallel ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
                />
                <span>目标 1：无解（平行不重合）</span>
              </span>
              <span className="font-mono text-[11px] font-bold">
                {lv3HitParallel ? '已达成' : '待触发'}
              </span>
            </div>
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-semibold ${
                lv3HitCoincident
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2
                  className={`h-3.5 w-3.5 shrink-0 ${lv3HitCoincident ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
                />
                <span>目标 2：无穷多解（完全重合）</span>
              </span>
              <span className="font-mono text-[11px] font-bold">
                {lv3HitCoincident ? '已达成' : '待触发'}
              </span>
            </div>
          </div>

          <div className="flex items-center justify-between rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-xs">
            <span className="font-semibold text-[#57534E]">当前状态</span>
            <span
              className="font-mono font-extrabold tabular-nums"
              style={{
                color:
                  lv3Sol.kind === 'unique'
                    ? PALETTE.vecBlue
                    : lv3Sol.kind === 'none'
                      ? '#B45309'
                      : ACCENT,
              }}
            >
              {lv3Sol.kind === 'unique'
                ? `唯一解 · det = ${fmtNum(lv3Sol.det, 2)}`
                : lv3Sol.kind === 'none'
                  ? '无解（平行）· det = 0'
                  : '无穷多解（重合）· det = 0'}
            </span>
          </div>

          <WarmSlider
            label={
              <span>
                方程 2 系数 <span className="text-[#16A34A]">a₂₁</span>（a₂₂ 固定为 −2）
              </span>
            }
            value={lv3A21}
            min={-3}
            max={4}
            step={0.1}
            color={PALETTE.jHat}
            onChange={setLv3A21}
          />
          <WarmSlider
            label={
              <span>
                方程 2 常数项 <span className="text-[#D97706]">b₂</span>（控制平移）
              </span>
            }
            value={lv3B2}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.gold}
            onChange={setLv3B2}
          />
        </div>
      ),
    },
  ]

  // Canvas top-right status pill
  const renderStatusPill = () => {
    if (mode === 'explore' && exploreTab === 'col') {
      return (
        <div className="flex flex-col items-end gap-1.5">
          <div className="pointer-events-auto inline-flex items-center gap-1 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3 py-1.5 font-mono text-xs font-bold shadow-sm backdrop-blur-xs tabular-nums">
            <span style={{ color: PALETTE.iHat }}>{fmtNum(colX, 1)}·c₁</span>
            <span className="text-[#8B857C]">{colY >= 0 ? '+' : '−'}</span>
            <span style={{ color: PALETTE.jHat }}>{fmtNum(Math.abs(colY), 1)}·c₂</span>
            <span className="text-[#8B857C]">=</span>
            <span style={{ color: PALETTE.vecBlue }}>
              ({fmtNum(colComb.x, 1)}, {fmtNum(colComb.y, 1)})
            </span>
          </div>
          {exploreSol.kind !== 'unique' && (
            <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border border-[#FCD34D] bg-[#FFFBEB]/96 px-3 py-1.5 text-xs font-extrabold text-[#B45309] shadow-sm">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[#D97706]" />
              <span>
                {exploreSol.kind === 'none'
                  ? 'c₁, c₂ 共线且 b 不在线上：无解'
                  : 'c₁, c₂ 共线且 b 在线上：无穷多解'}
              </span>
            </div>
          )}
        </div>
      )
    }

    const sol = solveSystem(activeSys)
    if (mode === 'level1') {
      return (
        <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3 py-1.5 text-xs font-bold shadow-sm backdrop-blur-xs">
          <Crosshair className="h-3.5 w-3.5 text-[#2563EB]" />
          <span className="text-[#57534E]">当前探针</span>
          <span className="font-mono text-[#2563EB] tabular-nums">
            ({fmtNum(lv1Probe.x, 2)}, {fmtNum(lv1Probe.y, 2)})
          </span>
        </div>
      )
    }

    if (sol.kind === 'unique') {
      return (
        <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border border-[#BAE6FD] bg-[#F0F9FF]/96 px-3 py-1.5 text-xs font-extrabold text-[#0369A1] shadow-sm backdrop-blur-xs">
          <span>唯一解：</span>
          <span className="font-mono tabular-nums">
            ({fmtNum(sol.x, 2)}, {fmtNum(sol.y, 2)})
          </span>
        </div>
      )
    }

    if (sol.kind === 'none') {
      return (
        <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border border-[#FCD34D] bg-[#FFFBEB]/96 px-3 py-1.5 text-xs font-extrabold text-[#B45309] shadow-sm animate-pop-in">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[#D97706]" />
          <span>无解 · 两直线平行</span>
        </div>
      )
    }

    return (
      <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border border-[#BAE6FD] bg-[#F0F9FF]/96 px-3 py-1.5 text-xs font-extrabold text-[#0369A1] shadow-sm animate-pop-in">
        <InfinityIcon className="h-3.5 w-3.5 shrink-0 text-[#0284C7]" />
        <span>无穷多解 · 两直线重合</span>
      </div>
    )
  }

  const canvasHint =
    mode === 'explore'
      ? exploreTab === 'row'
        ? '点击左侧行变换按钮，观察两直线如何绕交点旋转成垂直与水平'
        : '调左侧 x, y 滑块拼出目标 b，或直接拖拽金色箭头 b'
      : mode === 'level1'
        ? '直接拖拽蓝色探针（或点击画布）精准停在红绿交点上'
        : mode === 'level2'
          ? '调节 k 和 m，观察红绿线绕 (1, 2) 旋转至完全竖直与水平'
          : '调左侧 a₂₁ 和 b₂，观察两直线如何从相交变为平行与重合'

  return (
    <ChapterLayout
      chapterId={4}
      mode={mode}
      onModeChange={(nextMode) => {
        cancelAnim()
        setMode(nextMode)
      }}
      onNavigate={onNavigate}
      metaphorIntro={
        exploreTab === 'row' ? (
          <>
            <p>
              方程组的每一行都是一条直线，解就是
              <strong className="text-[#E85D4A]">红线</strong>与
              <strong className="text-[#16A34A]">绿线</strong>的
              <strong className="text-[#2563EB]">交点</strong>。
            </p>
            <p>
              点击下方初等行变换，观察直线如何<strong>绕交点旋转</strong>成水平与竖直，直接读出坐标。
            </p>
          </>
        ) : (
          <>
            <p>
              把矩阵按列拆开，解方程变成寻找步数 <strong>x, y</strong>，用{' '}
              <strong className="text-[#E85D4A]">c₁</strong> 和{' '}
              <strong className="text-[#16A34A]">c₂</strong> 拼出目标{' '}
              <strong className="text-[#D97706]">b</strong>。
            </p>
            <p>
              调滑块凑出 <strong className="text-[#2563EB]">x·c₁ + y·c₂ = b</strong>，这组 (x, y) 正是行图像的交点。
            </p>
          </>
        )
      }
      exploreControls={
        <div className="space-y-4">
          {/* 2-tab switch: Row Picture vs Column Picture */}
          <div className="grid grid-cols-2 gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#F3EFE7] p-1">
            <button
              onClick={() => setExploreTab('row')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-xs font-bold transition cursor-pointer ${
                exploreTab === 'row'
                  ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                  : 'text-[#57534E] hover:text-[#1F1D1A]'
              }`}
            >
              <GitBranch className="h-3.5 w-3.5" style={{ color: ACCENT }} />
              <span>行图像 · 直线交点</span>
            </button>
            <button
              onClick={() => setExploreTab('col')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-xs font-bold transition cursor-pointer ${
                exploreTab === 'col'
                  ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                  : 'text-[#57534E] hover:text-[#1F1D1A]'
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" style={{ color: ACCENT }} />
              <span>列图像 · 向量组合</span>
            </button>
          </div>

          {/* Presets */}
          <div className="space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-bold text-[#8B857C]">
              <Compass className="h-3.5 w-3.5" />
              <span>典型方程组预设</span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {PRESETS.map((preset) => {
                const active = activePresetId === preset.id
                return (
                  <button
                    key={preset.id}
                    onClick={() => handleSelectPreset(preset.id)}
                    className={`rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition active:scale-[0.98] cursor-pointer ${
                      active
                        ? 'border-[#7DD3FC] bg-[#F0F9FF] text-[#0369A1]'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4] hover:bg-[#F2ECE0]'
                    }`}
                  >
                    {preset.label}
                  </button>
                )
              })}
            </div>
          </div>

          {exploreTab === 'row' ? (
            <div className="space-y-3.5">
              {/* Current Equations */}
              <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2.5 space-y-1 font-mono text-xs font-bold tabular-nums">
                <div className="flex items-center justify-between">
                  <span className="text-[#E85D4A]">R₁</span>
                  <span className="text-[#E85D4A]">
                    {formatEquationText(sys.a11, sys.a12, sys.b1)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[#16A34A]">R₂</span>
                  <span className="text-[#16A34A]">
                    {formatEquationText(sys.a21, sys.a22, sys.b2)}
                  </span>
                </div>
              </div>

              {/* Interactive Elementary Row Operations */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-[11px] font-bold text-[#8B857C]">
                  <span className="inline-flex items-center gap-1">
                    <Layers className="h-3.5 w-3.5" />
                    初等行变换（高斯消元）
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={handleSwapRows}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-2 text-xs font-bold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#F2ECE0] cursor-pointer"
                  >
                    <ArrowUpDown className="h-3.5 w-3.5 text-[#57534E]" />
                    <span>交换 R₁ ↔ R₂</span>
                  </button>
                  <button
                    onClick={handleElimX}
                    disabled={!canElimX}
                    title="执行消元：R₂ ← R₂ − k·R₁"
                    className="inline-flex items-center justify-center gap-1 rounded-xl border border-[#BAE6FD] bg-[#F0F9FF] px-2 py-2 text-xs font-bold text-[#0369A1] transition hover:bg-[#E0F2FE] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                  >
                    <Wand2 className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">
                      消去 x：R₂−{canElimX ? `${fmtNum(elimK, 2)}` : 'k'}R₁
                    </span>
                  </button>
                  <button
                    onClick={handleNormalize}
                    disabled={!canNormalize}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-2 text-xs font-bold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#F2ECE0] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                  >
                    <Divide className="h-3.5 w-3.5 text-[#57534E]" />
                    <span>归一主元</span>
                  </button>
                  <button
                    onClick={handleBackSub}
                    disabled={!canBackSub}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#BAE6FD] bg-[#F0F9FF] px-2.5 py-2 text-xs font-bold text-[#0369A1] transition hover:bg-[#E0F2FE] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                  >
                    <Sparkles className="h-3.5 w-3.5 shrink-0" />
                    <span>回代消去 y</span>
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2 pt-0.5">
                  <span className="truncate text-[11px] font-medium text-[#57534E]">{opNote}</span>
                  <button
                    onClick={handleResetExplore}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-[#E6DFD3] px-2 py-1 text-[11px] font-semibold text-[#57534E] hover:bg-[#F3EFE7] cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" />
                    <span>重置方程组</span>
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-[#57534E]">距离目标 b</span>
                <span
                  className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
                  style={{
                    backgroundColor: colHit ? '#DCFCE7' : '#FEF3C7',
                    color: colHit ? '#15803D' : '#B45309',
                  }}
                >
                  {colHit ? '已拼出 b ✓' : `${fmtNum(dist(colComb, colB), 2)} 格`}
                </span>
              </div>

              <WarmSlider
                label={
                  <span>
                    权重 <span className="text-[#E85D4A]">x</span>（沿 c₁ = ({fmtNum(colC1.x, 1)},{' '}
                    {fmtNum(colC1.y, 1)})）
                  </span>
                }
                value={colX}
                min={-4}
                max={4}
                step={0.1}
                color={PALETTE.iHat}
                onChange={setColX}
              />
              <WarmSlider
                label={
                  <span>
                    权重 <span className="text-[#16A34A]">y</span>（沿 c₂ = ({fmtNum(colC2.x, 1)},{' '}
                    {fmtNum(colC2.y, 1)})）
                  </span>
                }
                value={colY}
                min={-4}
                max={4}
                step={0.1}
                color={PALETTE.jHat}
                onChange={setColY}
              />

              {exploreSol.kind === 'unique' && (
                <button
                  onClick={() => {
                    setColX(clamp(exploreSol.x, -4, 4))
                    setColY(clamp(exploreSol.y, -4, 4))
                  }}
                  className="w-full rounded-xl border border-[#BAE6FD] bg-[#F0F9FF] px-3 py-2 text-xs font-bold text-[#0369A1] transition hover:bg-[#E0F2FE] cursor-pointer"
                >
                  一键填入行图像交点：x = {fmtNum(exploreSol.x, 2)}, y = {fmtNum(exploreSol.y, 2)}
                </button>
              )}
            </div>
          )}
        </div>
      }
      formulaContent={
        <div className="space-y-2">
          <p className="text-[#57534E]">
            线性方程组 <MathFormula tex="A\vec{x} = \vec{b}" /> 可写作<strong>增广矩阵</strong>：
          </p>
          <MathFormula block tex={liveAugTex} />
          <div className="rounded-xl bg-[#FAF7F0] p-2.5 text-xs leading-relaxed text-[#57534E] space-y-1">
            <p>
              <strong>行图像：</strong>每行定义一条直线，交点即解。<strong>列图像：</strong>
              <MathFormula tex="x\vec{c}_1 + y\vec{c}_2 = \vec{b}" />。
            </p>
            <p>
              <strong>高斯消元：</strong>行交换、非零数倍乘、某行倍数加到另一行均<strong>不改变解集</strong>，最终化为{' '}
              <MathFormula tex="[I \mid \vec{x}^*]" /> 直接读解。
            </p>
          </div>
        </div>
      }
      applicationNote={
        <p>
          <strong>电路节点电压分析</strong>（基尔霍夫方程）、<strong>桥梁与建筑有限元受力求解</strong>、以及图像透视标定和最小二乘拟合，底层都归结为用高斯消元（LU 分解）高效求解{' '}
          <MathFormula tex="A\vec{x}=\vec{b}" />。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={mode === 'explore' && exploreTab === 'col' ? 5.6 : 4.6}
          handles={handles}
          onDragHandle={handleDragHandle}
          onPointerWorld={mode === 'level1' ? handlePointerWorld : undefined}
          render={renderCanvas}
          hint={canvasHint}
          overlay={
            <>
              <AugmentedMatrixBadge
                sys={activeSys}
                colorMode={mode === 'explore' && exploreTab === 'col' ? 'col' : 'row'}
              />
              {renderStatusPill()}
            </>
          }
        />
      }
    />
  )
}
