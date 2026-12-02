import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, Compass, RotateCw, Sparkles, Undo2 } from 'lucide-react'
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
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  applyMat,
  clamp,
  fmtNum,
  len,
  rotMat,
  roundTo,
  scale,
  type Mat2,
  type Vec2,
} from '../math/vec2'

const ACCENT = '#BE185D' // Deep rose-magenta
const ACCENT_BG = '#FDF2F8'
const POS_COLOR = '#0D9488' // Warm teal-emerald
const NEG_COLOR = '#E85D4A' // Coral red
const CONTOUR_MAGNITUDES = [0.5, 1, 2, 4, 8]
const ZERO_EPS = 0.08

interface Ch11QuadraticFormsProps {
  onNavigate: (route: string) => void
}

/** 2x2 symmetric matrix [[a, b], [b, c]] */
interface SymMat2 {
  a: number
  b: number
  c: number
}

interface SymEigen {
  l1: number
  l2: number
  theta: number // principal angle of q1 (radians)
  q1: Vec2
  q2: Vec2
  det: number
}

type DefinitenessKind = 'pd' | 'psd' | 'nd' | 'nsd' | 'indef' | 'zero'

interface DefinitenessInfo {
  kind: DefinitenessKind
  label: string
  shortLabel: string
  shapeTag: string
  color: string
  bg: string
  border: string
}

interface QuadPreset {
  id: string
  name: string
  desc: string
  sym: SymMat2
}

const PRESETS: QuadPreset[] = [
  {
    id: 'pd',
    name: '正定（椭圆碗）',
    desc: 'λ₁ > 0, λ₂ > 0，等高线为闭合椭圆',
    sym: { a: 2, b: 0.8, c: 1.5 },
  },
  {
    id: 'nd',
    name: '负定（倒扣碗）',
    desc: 'λ₁ < 0, λ₂ < 0，处处为负的倒扣椭圆',
    sym: { a: -2, b: 0.5, c: -1.2 },
  },
  {
    id: 'indef',
    name: '不定（马鞍面）',
    desc: 'λ₁ > 0 > λ₂，双曲线等高线与 f = 0 渐近线',
    sym: { a: 1.5, b: 0.8, c: -1.2 },
  },
  {
    id: 'psd',
    name: '半正定（山谷槽）',
    desc: 'λ₁ = 2, λ₂ = 0，沿零特征轴退化为平行山谷',
    sym: { a: 1, b: 1, c: 1 },
  },
]

const LV1_A = 1.5
const LV1_B = 1.2
const LV1_INIT_C = -0.5

const LV2_SYM: SymMat2 = { a: 2, b: 1, c: 2 }
const LV2_INIT_DEG = 0
const LV2_AXIS_R = 2.5

const LV3_A = 2
const LV3_C = 0.5
const LV3_INIT_B = 0

function symToMat2(s: SymMat2): Mat2 {
  return { a: s.a, b: s.b, c: s.b, d: s.c }
}

function evalQuad(s: SymMat2, p: Vec2): number {
  return s.a * p.x * p.x + 2 * s.b * p.x * p.y + s.c * p.y * p.y
}

/** Exact spectral decomposition of symmetric [[a, b], [b, c]] with l1 >= l2 */
function symEigen(s: SymMat2): SymEigen {
  const tr = s.a + s.c
  const diff = s.a - s.c
  const disc = Math.hypot(diff, 2 * s.b)
  const l1 = (tr + disc) / 2
  const l2 = (tr - disc) / 2
  const theta = disc < 1e-8 ? 0 : 0.5 * Math.atan2(2 * s.b, diff)
  const cos = Math.cos(theta)
  const sin = Math.sin(theta)
  return {
    l1,
    l2,
    theta,
    q1: { x: cos, y: sin },
    q2: { x: -sin, y: cos },
    det: s.a * s.c - s.b * s.b,
  }
}

/** Compute A' = Q(theta)^T A Q(theta) where Q(theta) = [[cos, -sin], [sin, cos]] */
function rotateSym(s: SymMat2, theta: number): SymMat2 {
  const c2 = Math.cos(2 * theta)
  const s2 = Math.sin(2 * theta)
  const avg = (s.a + s.c) / 2
  const halfDiff = (s.a - s.c) / 2
  return {
    a: avg + halfDiff * c2 + s.b * s2,
    b: -halfDiff * s2 + s.b * c2,
    c: avg - halfDiff * c2 - s.b * s2,
  }
}

function classifyDefiniteness(eig: SymEigen): DefinitenessInfo {
  const { l1, l2 } = eig
  if (l1 > ZERO_EPS && l2 > ZERO_EPS) {
    return {
      kind: 'pd',
      label: '正定',
      shortLabel: '正定 · 椭圆碗',
      shapeTag: 'λ₁ > 0, λ₂ > 0',
      color: '#15803D',
      bg: '#F0FDF4',
      border: '#BBF7D0',
    }
  }
  if (l1 < -ZERO_EPS && l2 < -ZERO_EPS) {
    return {
      kind: 'nd',
      label: '负定',
      shortLabel: '负定 · 倒扣碗',
      shapeTag: 'λ₁ < 0, λ₂ < 0',
      color: '#B93827',
      bg: '#FEF2F0',
      border: '#FECACA',
    }
  }
  if (l1 > ZERO_EPS && l2 < -ZERO_EPS) {
    return {
      kind: 'indef',
      label: '不定',
      shortLabel: '不定 · 马鞍面',
      shapeTag: 'λ₁ > 0 > λ₂',
      color: ACCENT,
      bg: ACCENT_BG,
      border: '#FBCFE8',
    }
  }
  if (l1 > ZERO_EPS && Math.abs(l2) <= ZERO_EPS) {
    return {
      kind: 'psd',
      label: '半正定',
      shortLabel: '半正定 · 山谷槽',
      shapeTag: 'λ₁ > 0, λ₂ ≈ 0',
      color: '#0F766E',
      bg: '#F0FDFA',
      border: '#99F6E4',
    }
  }
  if (Math.abs(l1) <= ZERO_EPS && l2 < -ZERO_EPS) {
    return {
      kind: 'nsd',
      label: '半负定',
      shortLabel: '半负定 · 山脊槽',
      shapeTag: 'λ₁ ≈ 0, λ₂ < 0',
      color: '#B45309',
      bg: '#FFFBEB',
      border: '#FDE68A',
    }
  }
  return {
    kind: 'zero',
    label: '零二次型',
    shortLabel: '零二次型 · 平坦面',
    shapeTag: 'λ₁ ≈ 0, λ₂ ≈ 0',
    color: '#57534E',
    bg: '#F5F2EB',
    border: '#E6DFD3',
  }
}

/** Build crisp KaTeX formula for f(v1, v2) = a v1^2 + 2b v1 v2 + c v2^2 */
function buildQuadFormulaTex(
  s: SymMat2,
  v1 = 'x',
  v2 = 'y',
  highlightCross: 'normal' | 'accent' | 'vanished' = 'normal',
): string {
  const a = roundTo(s.a, 2)
  const b2 = roundTo(2 * s.b, 2)
  const c = roundTo(s.c, 2)

  const aStr = `${fmtNum(a, 2)}${v1}^2`
  const bSign = b2 >= 0 ? '+' : '-'
  const bAbs = fmtNum(Math.abs(b2), 2)
  let bStr: string
  if (Math.abs(b2) < 0.01) {
    bStr =
      highlightCross === 'vanished'
        ? `+ \\textcolor{#16A34A}{0\\,${v1}${v2}}`
        : `+ \\textcolor{#9A9287}{0\\,${v1}${v2}}`
  } else if (highlightCross === 'accent') {
    bStr = `\\textcolor{#BE185D}{${bSign} ${bAbs}${v1}${v2}}`
  } else {
    bStr = `${bSign} ${bAbs}${v1}${v2}`
  }

  const cSign = c >= 0 ? '+' : '-'
  const cAbs = fmtNum(Math.abs(c), 2)
  const cStr = `${cSign} ${cAbs}${v2}^2`

  return `f(${v1}, ${v2}) = ${aStr} ${bStr} ${cStr}`
}

/** Paint fast smooth warm-cool heatmap onto an offscreen canvas and blit to main ctx */
function drawHeatmap(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  s: SymMat2,
  offscreen: HTMLCanvasElement,
) {
  const gw = Math.min(168, Math.max(88, Math.round(vp.width / 4)))
  const gh = Math.min(144, Math.max(76, Math.round(vp.height / 4)))
  if (offscreen.width !== gw || offscreen.height !== gh) {
    offscreen.width = gw
    offscreen.height = gh
  }
  const octx = offscreen.getContext('2d')
  if (!octx) return

  const img = octx.createImageData(gw, gh)
  const data = img.data
  const twoB = 2 * s.b
  const stepX = vp.width / (gw * vp.scale)
  const stepY = vp.height / (gh * vp.scale)
  const startX = (0.5 * (vp.width / gw) - vp.originX) / vp.scale
  const startY = (vp.originY - 0.5 * (vp.height / gh)) / vp.scale

  let idx = 0
  for (let iy = 0; iy < gh; iy++) {
    const y = startY - iy * stepY
    const cy2 = s.c * y * y
    const twoBy = twoB * y
    for (let ix = 0; ix < gw; ix++) {
      const x = startX + ix * stepX
      const val = (s.a * x + twoBy) * x + cy2

      let r = 255
      let g = 253
      let b = 249

      if (val > 1e-4) {
        const t = Math.min(0.32, 0.115 * Math.log1p(val * 1.15))
        // Blend paper (255,253,249) toward warm emerald-teal (13, 148, 136)
        r = 255 + (13 - 255) * t
        g = 253 + (148 - 253) * t
        b = 249 + (136 - 249) * t
      } else if (val < -1e-4) {
        const t = Math.min(0.34, 0.12 * Math.log1p(-val * 1.15))
        // Blend paper (255,253,249) toward soft coral-red (232, 93, 74)
        r = 255 + (232 - 255) * t
        g = 253 + (93 - 253) * t
        b = 249 + (74 - 249) * t
      }

      data[idx++] = r
      data[idx++] = g
      data[idx++] = b
      data[idx++] = 255
    }
  }

  octx.putImageData(img, 0, 0)
  ctx.save()
  ctx.imageSmoothingEnabled = true
  ctx.drawImage(offscreen, 0, 0, vp.width, vp.height)
  ctx.restore()
}

/** Analytically stroke a single level curve f(x, y) = k in principal coordinates */
function strokeLevelCurve(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  eig: SymEigen,
  k: number,
  opts: { stroke: string; lineWidth: number; dash?: number[]; alpha?: number },
) {
  const { l1, l2, theta } = eig
  const degTol = 1e-3
  const o = worldToScreen(vp, { x: 0, y: 0 })
  const rWorld = Math.hypot(vp.width, vp.height) / vp.scale + 1.5

  ctx.save()
  ctx.translate(o.x, o.y)
  ctx.rotate(-theta)
  ctx.strokeStyle = opts.stroke
  ctx.lineWidth = opts.lineWidth
  if (opts.alpha !== undefined) ctx.globalAlpha = opts.alpha
  if (opts.dash) ctx.setLineDash(opts.dash)

  const abs1 = Math.abs(l1)
  const abs2 = Math.abs(l2)

  // Case 1: Zero contour (k === 0)
  if (Math.abs(k) < 1e-6) {
    if (l1 > degTol && l2 < -degTol) {
      // Saddle asymptotes: l1 u^2 + l2 w^2 = 0 => w = ±sqrt(l1 / -l2) u
      const slope = Math.sqrt(l1 / -l2)
      const norm = Math.hypot(1, slope)
      const du = (1 / norm) * rWorld * vp.scale
      const dw = (slope / norm) * rWorld * vp.scale
      ctx.beginPath()
      ctx.moveTo(-du, dw)
      ctx.lineTo(du, -dw)
      ctx.moveTo(-du, -dw)
      ctx.lineTo(du, dw)
      ctx.stroke()
    } else if (abs1 >= degTol && abs2 <= degTol) {
      // Rank-1 valley/ridge along q2 (u = 0)
      const span = rWorld * vp.scale
      ctx.beginPath()
      ctx.moveTo(0, -span)
      ctx.lineTo(0, span)
      ctx.stroke()
    } else if (abs2 >= degTol && abs1 <= degTol) {
      // Rank-1 valley/ridge along q1 (w = 0)
      const span = rWorld * vp.scale
      ctx.beginPath()
      ctx.moveTo(-span, 0)
      ctx.lineTo(span, 0)
      ctx.stroke()
    }
    ctx.restore()
    return
  }

  // Case 2: Non-zero ellipses (same sign eigenvalues & matching k)
  if (l1 * l2 > 0 && abs1 > degTol && abs2 > degTol) {
    if (k / l1 > 0 && k / l2 > 0) {
      const ru = Math.sqrt(k / l1) * vp.scale
      const rw = Math.sqrt(k / l2) * vp.scale
      if (ru < 40000 && rw < 40000) {
        ctx.beginPath()
        ctx.ellipse(0, 0, ru, rw, 0, 0, Math.PI * 2)
        ctx.stroke()
      }
    }
    ctx.restore()
    return
  }

  // Case 3: Hyperbolas (l1 > 0, l2 < 0)
  if (l1 > degTol && l2 < -degTol) {
    const steps = 64
    if (k > 0) {
      const aH = Math.sqrt(k / l1)
      const bH = Math.sqrt(k / -l2)
      if (aH <= rWorld) {
        const ratio = (rWorld + 1) / Math.max(0.05, Math.min(aH, bH))
        const tMax = Math.min(6, Math.acosh(Math.max(1.05, ratio)))
        for (const sign of [1, -1]) {
          ctx.beginPath()
          for (let i = 0; i <= steps; i++) {
            const t = -tMax + (2 * tMax * i) / steps
            const uPx = sign * aH * Math.cosh(t) * vp.scale
            const wPx = -bH * Math.sinh(t) * vp.scale
            if (i === 0) ctx.moveTo(uPx, wPx)
            else ctx.lineTo(uPx, wPx)
          }
          ctx.stroke()
        }
      }
    } else {
      const aH = Math.sqrt(-k / l1)
      const bH = Math.sqrt(-k / -l2)
      if (bH <= rWorld) {
        const ratio = (rWorld + 1) / Math.max(0.05, Math.min(aH, bH))
        const tMax = Math.min(6, Math.acosh(Math.max(1.05, ratio)))
        for (const sign of [1, -1]) {
          ctx.beginPath()
          for (let i = 0; i <= steps; i++) {
            const t = -tMax + (2 * tMax * i) / steps
            const uPx = aH * Math.sinh(t) * vp.scale
            const wPx = -sign * bH * Math.cosh(t) * vp.scale
            if (i === 0) ctx.moveTo(uPx, wPx)
            else ctx.lineTo(uPx, wPx)
          }
          ctx.stroke()
        }
      }
    }
    ctx.restore()
    return
  }

  // Case 4: Semi-definite parallel lines
  if (abs1 >= degTol && abs2 <= degTol && k / l1 > 0) {
    const u0 = Math.sqrt(k / l1) * vp.scale
    const span = rWorld * vp.scale
    ctx.beginPath()
    ctx.moveTo(u0, -span)
    ctx.lineTo(u0, span)
    ctx.moveTo(-u0, -span)
    ctx.lineTo(-u0, span)
    ctx.stroke()
  } else if (abs2 >= degTol && abs1 <= degTol && k / l2 > 0) {
    const w0 = Math.sqrt(k / l2) * vp.scale
    const span = rWorld * vp.scale
    ctx.beginPath()
    ctx.moveTo(-span, -w0)
    ctx.lineTo(span, -w0)
    ctx.moveTo(-span, w0)
    ctx.lineTo(span, w0)
    ctx.stroke()
  }

  ctx.restore()
}

/** Draw crisp right-angle square at origin between two orthogonal unit vectors */
function drawRightAngleAtOrigin(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  u1: Vec2,
  u2: Vec2,
  color: string,
  sizePx = 13,
) {
  const o = worldToScreen(vp, { x: 0, y: 0 })
  // Convert unit world directions into unit screen directions (y flipped)
  const s1 = { x: u1.x * sizePx, y: -u1.y * sizePx }
  const s2 = { x: u2.x * sizePx, y: -u2.y * sizePx }
  const p1 = { x: o.x + s1.x, y: o.y + s1.y }
  const p12 = { x: o.x + s1.x + s2.x, y: o.y + s1.y + s2.y }
  const p2 = { x: o.x + s2.x, y: o.y + s2.y }

  ctx.save()
  ctx.beginPath()
  ctx.moveTo(o.x, o.y)
  ctx.lineTo(p1.x, p1.y)
  ctx.lineTo(p12.x, p12.y)
  ctx.lineTo(p2.x, p2.y)
  ctx.closePath()
  ctx.fillStyle = `${color}22`
  ctx.fill()

  ctx.beginPath()
  ctx.moveTo(p1.x, p1.y)
  ctx.lineTo(p12.x, p12.y)
  ctx.lineTo(p2.x, p2.y)
  ctx.strokeStyle = color
  ctx.lineWidth = 1.9
  ctx.stroke()
  ctx.restore()
}

export const Ch11QuadraticForms: React.FC<Ch11QuadraticFormsProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  // Explore state
  const [presetId, setPresetId] = useState<string | null>('pd')
  const [exploreSym, setExploreSym] = useState<SymMat2>(PRESETS[0].sym)
  const [alignedToPrincipal, setAlignedToPrincipal] = useState<boolean>(false)
  const [viewAngle, setViewAngle] = useState<number>(0)

  // Shared draggable probe point (stored in unrotated world coords)
  const [probe, setProbe] = useState<Vec2>({ x: 1.5, y: 1.0 })

  // Level 1 state: saddle -> positive definite (starts UNSOLVED at c = -0.5)
  const [lv1C, setLv1C] = useState<number>(LV1_INIT_C)

  // Level 2 state: orthogonal frame rotation angle in degrees [0, 180] (starts UNSOLVED at 0°)
  const [lv2Deg, setLv2Deg] = useState<number>(LV2_INIT_DEG)

  // Level 3 state: construct PSD valley (starts UNSOLVED at b = 0)
  const [lv3B, setLv3B] = useState<number>(LV3_INIT_B)

  // Offscreen canvas for fast heatmap rendering
  const heatmapCanvasRef = useRef<HTMLCanvasElement | null>(null)
  if (!heatmapCanvasRef.current && typeof document !== 'undefined') {
    heatmapCanvasRef.current = document.createElement('canvas')
  }

  // Smooth animation ref for principal-axis rotation and preset morphing
  const animRef = useRef<number | null>(null)
  const cancelAnim = useCallback(() => {
    if (animRef.current !== null) {
      cancelAnimationFrame(animRef.current)
      animRef.current = null
    }
  }, [])

  useEffect(() => cancelAnim, [cancelAnim])

  const exploreBaseEig = useMemo(() => symEigen(exploreSym), [exploreSym])

  const animateViewAngle = useCallback(
    (fromAngle: number, toAngle: number) => {
      cancelAnim()
      const t0 = performance.now()
      const duration = 460
      const step = (now: number) => {
        const p = Math.min(1, (now - t0) / duration)
        const ease = 1 - (1 - p) ** 3
        setViewAngle(fromAngle + (toAngle - fromAngle) * ease)
        if (p < 1) {
          animRef.current = requestAnimationFrame(step)
        } else {
          animRef.current = null
        }
      }
      animRef.current = requestAnimationFrame(step)
    },
    [cancelAnim],
  )

  const togglePrincipalAlignment = useCallback(() => {
    if (alignedToPrincipal) {
      setAlignedToPrincipal(false)
      animateViewAngle(viewAngle, 0)
    } else {
      setAlignedToPrincipal(true)
      animateViewAngle(viewAngle, exploreBaseEig.theta)
    }
  }, [alignedToPrincipal, animateViewAngle, exploreBaseEig.theta, viewAngle])

  const updateExploreParam = useCallback(
    (patch: Partial<SymMat2>) => {
      cancelAnim()
      setPresetId(null)
      setAlignedToPrincipal(false)
      setViewAngle(0)
      setExploreSym((prev) => ({ ...prev, ...patch }))
    },
    [cancelAnim],
  )

  const selectPreset = useCallback(
    (preset: QuadPreset) => {
      cancelAnim()
      setPresetId(preset.id)
      setAlignedToPrincipal(false)
      setViewAngle(0)
      const start = { ...exploreSym }
      const target = preset.sym
      const t0 = performance.now()
      const duration = 260
      const step = (now: number) => {
        const p = Math.min(1, (now - t0) / duration)
        const ease = 1 - (1 - p) ** 3
        setExploreSym({
          a: start.a + (target.a - start.a) * ease,
          b: start.b + (target.b - start.b) * ease,
          c: start.c + (target.c - start.c) * ease,
        })
        if (p < 1) {
          animRef.current = requestAnimationFrame(step)
        } else {
          animRef.current = null
        }
      }
      animRef.current = requestAnimationFrame(step)
    },
    [cancelAnim, exploreSym],
  )

  // Active symmetric matrix rendered on the canvas
  const exploreDispSym = useMemo(
    () => (Math.abs(viewAngle) < 1e-5 ? exploreSym : rotateSym(exploreSym, viewAngle)),
    [exploreSym, viewAngle],
  )
  const lv1Sym: SymMat2 = useMemo(() => ({ a: LV1_A, b: LV1_B, c: lv1C }), [lv1C])
  const lv3Sym: SymMat2 = useMemo(() => ({ a: LV3_A, b: lv3B, c: LV3_C }), [lv3B])

  const canvasSym: SymMat2 =
    mode === 'level1'
      ? lv1Sym
      : mode === 'level2'
        ? LV2_SYM
        : mode === 'level3'
          ? lv3Sym
          : exploreDispSym

  const canvasEig = useMemo(() => symEigen(canvasSym), [canvasSym])
  const canvasDef = useMemo(() => classifyDefiniteness(canvasEig), [canvasEig])

  // Level 2 rotated matrix A' = Q(theta)^T A Q(theta)
  const lv2Rad = (lv2Deg * Math.PI) / 180
  const lv2APrime = useMemo(() => rotateSym(LV2_SYM, lv2Rad), [lv2Rad])
  const lv2CrossTerm = 2 * lv2APrime.b

  // Level solved states (all start UNSOLVED!)
  const lv1Eig = useMemo(() => symEigen(lv1Sym), [lv1Sym])
  const lv1Solved = lv1Eig.l1 > 0.15 && lv1Eig.l2 > 0.15

  const lv2Solved = Math.abs(lv2CrossTerm) < 0.08

  const lv3Eig = useMemo(() => symEigen(lv3Sym), [lv3Sym])
  const lv3Solved = Math.abs(lv3Eig.l2) < ZERO_EPS && lv3Eig.l1 > 0.5

  // Displayed probe position on canvas (rotates smoothly with surface in Explore mode so f(p) stays invariant)
  const dispProbe: Vec2 = useMemo(() => {
    if (mode === 'explore' && Math.abs(viewAngle) > 1e-5) {
      return applyMat(rotMat(-viewAngle), probe)
    }
    return probe
  }, [mode, probe, viewAngle])

  const probeVal = useMemo(() => evalQuad(canvasSym, dispProbe), [canvasSym, dispProbe])

  // Level 2 draggable rotation frame handle on y1 axis
  const lv2FrameHandlePos: Vec2 = useMemo(
    () => ({ x: Math.cos(lv2Rad) * LV2_AXIS_R, y: Math.sin(lv2Rad) * LV2_AXIS_R }),
    [lv2Rad],
  )

  const handles: DragHandle[] = useMemo(() => {
    const list: DragHandle[] = [{ id: 'probe', pos: dispProbe, hitRadiusPx: 26 }]
    if (mode === 'level2') {
      list.unshift({ id: 'frame', pos: lv2FrameHandlePos, hitRadiusPx: 28 })
    }
    return list
  }, [dispProbe, lv2FrameHandlePos, mode])

  const setProbeFromCanvas = useCallback(
    (worldPos: Vec2) => {
      const clamped: Vec2 = {
        x: clamp(worldPos.x, -4.2, 4.2),
        y: clamp(worldPos.y, -4.2, 4.2),
      }
      if (mode === 'explore' && Math.abs(viewAngle) > 1e-5) {
        setProbe(applyMat(rotMat(viewAngle), clamped))
      } else {
        setProbe(clamped)
      }
    },
    [mode, viewAngle],
  )

  const handleDrag = useCallback(
    (id: string, worldPos: Vec2) => {
      if (id === 'frame' && mode === 'level2') {
        if (len(worldPos) < 0.15) return
        let deg = (Math.atan2(worldPos.y, worldPos.x) * 180) / Math.PI
        if (deg < 0) deg += 180
        setLv2Deg(Math.round(clamp(deg, 0, 180)))
        return
      }
      setProbeFromCanvas(worldPos)
    },
    [mode, setProbeFromCanvas],
  )

  const handlePointerWorld = useCallback(
    (worldPos: Vec2) => {
      setProbeFromCanvas(worldPos)
    },
    [setProbeFromCanvas],
  )

  // Main Canvas Render
  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)

      // 1. Subtle warm-cool heatmap
      if (heatmapCanvasRef.current) {
        drawHeatmap(ctx, vp, canvasSym, heatmapCanvasRef.current)
      }

      // 2. Subtle reference coordinate grid on top of heatmap
      ctx.save()
      ctx.globalAlpha = 0.65
      drawStaticGrid(ctx, vp, { showNumbers: true })
      ctx.restore()

      // 3. Crisp analytic contour lines (±0.5, ±1, ±2, ±4, ±8)
      for (const mag of CONTOUR_MAGNITUDES) {
        const weight = mag === 1 || mag === 4 ? 1.55 : 1.15
        strokeLevelCurve(ctx, vp, canvasEig, mag, {
          stroke: POS_COLOR,
          lineWidth: weight,
          alpha: 0.52,
        })
        strokeLevelCurve(ctx, vp, canvasEig, -mag, {
          stroke: NEG_COLOR,
          lineWidth: weight,
          alpha: 0.56,
        })
      }

      // Zero contour f = 0 (indefinite saddle asymptotes or semi-definite valley floor!)
      const hasZeroLine =
        (canvasEig.l1 > 1e-3 && canvasEig.l2 < -1e-3) ||
        (Math.abs(canvasEig.l1) >= 1e-3 && Math.abs(canvasEig.l2) <= 1e-3) ||
        (Math.abs(canvasEig.l2) >= 1e-3 && Math.abs(canvasEig.l1) <= 1e-3)

      if (hasZeroLine) {
        strokeLevelCurve(ctx, vp, canvasEig, 0, {
          stroke: '#57534E',
          lineWidth: 2.1,
          dash: [7, 5],
          alpha: 0.85,
        })

        // Subtle f = 0 label placed cleanly away from q1/q2 arrow tips
        let zeroLabelWorld: Vec2 | null = null
        if (canvasEig.l1 > 1e-3 && canvasEig.l2 < -1e-3) {
          const slope = Math.sqrt(canvasEig.l1 / -canvasEig.l2)
          const invNorm = 1 / Math.hypot(1, slope)
          const u = -invNorm * 3.05
          const w = -slope * invNorm * 3.05
          const cT = Math.cos(canvasEig.theta)
          const sT = Math.sin(canvasEig.theta)
          zeroLabelWorld = { x: u * cT - w * sT, y: u * sT + w * cT }
        } else if (Math.abs(canvasEig.l1) >= 1e-3 && Math.abs(canvasEig.l2) <= 1e-3) {
          zeroLabelWorld = scale(canvasEig.q2, -3.0)
        } else if (Math.abs(canvasEig.l2) >= 1e-3 && Math.abs(canvasEig.l1) <= 1e-3) {
          zeroLabelWorld = scale(canvasEig.q1, -3.0)
        }
        if (zeroLabelWorld) {
          const zSc = worldToScreen(vp, zeroLabelWorld)
          const zx = clamp(zSc.x, 48, vp.width - 48)
          const zy = clamp(zSc.y, 68, vp.height - 46)
          drawPillLabel(ctx, zx, zy, 'f = 0', '#57534E', '#FFFDF9')
        }
      }

      // Highlighted level curve passing through probe point p
      if (Math.abs(probeVal) > 0.04) {
        strokeLevelCurve(ctx, vp, canvasEig, probeVal, {
          stroke: probeVal > 0 ? '#0F766E' : '#B93827',
          lineWidth: 2.5,
          dash: [4, 3],
          alpha: 0.88,
        })
      }

      // 4. Orthogonal eigen-axes (Explore, Level 1, Level 3) OR Rotating Q(theta) frame (Level 2)
      if (mode === 'level2') {
        const y1: Vec2 = { x: Math.cos(lv2Rad), y: Math.sin(lv2Rad) }
        const y2: Vec2 = { x: -Math.sin(lv2Rad), y: Math.cos(lv2Rad) }
        const frameColor = lv2Solved ? '#16A34A' : ACCENT

        // Dashed rotation ring for handle clarity
        drawCircle(ctx, vp, { x: 0, y: 0 }, LV2_AXIS_R, {
          stroke: 'rgba(190, 24, 93, 0.24)',
          lineWidth: 1.5,
          dash: [5, 5],
        })

        // Infinite orthogonal coordinate lines for y1, y2
        drawLineThroughOrigin(ctx, vp, y1, {
          color: frameColor,
          lineWidth: lv2Solved ? 2.6 : 1.9,
          dash: lv2Solved ? undefined : [7, 5],
          alpha: 0.82,
        })
        drawLineThroughOrigin(ctx, vp, y2, {
          color: lv2Solved ? '#16A34A' : PALETTE.vecBlue,
          lineWidth: lv2Solved ? 2.6 : 1.9,
          dash: lv2Solved ? undefined : [7, 5],
          alpha: 0.82,
        })

        drawRightAngleAtOrigin(ctx, vp, y1, y2, frameColor, 14)

        // Draggable y1 axis arrow & y2 axis arrow
        drawArrow(ctx, vp, { x: 0, y: 0 }, scale(y1, LV2_AXIS_R), {
          color: frameColor,
          lineWidth: 3.2,
          headSize: 11,
          label: `y₁ (${lv2Deg}°)`,
          labelOffset: { x: 18, y: -16 },
          handle: true,
          active: activeHandleId === 'frame',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, scale(y2, LV2_AXIS_R), {
          color: lv2Solved ? '#16A34A' : PALETTE.vecBlue,
          lineWidth: 2.8,
          headSize: 10,
          label: 'y₂',
          labelOffset: { x: -16, y: -14 },
        })
      } else {
        // Principal axes q1, q2 with right-angle mark at origin
        const { q1, q2, l1, l2 } = canvasEig
        const axisLen = 2.05

        drawLineThroughOrigin(ctx, vp, q1, {
          color: ACCENT,
          lineWidth: 1.8,
          dash: [6, 5],
          alpha: 0.55,
        })
        drawLineThroughOrigin(ctx, vp, q2, {
          color: PALETTE.vecBlue,
          lineWidth: 1.8,
          dash: [6, 5],
          alpha: 0.55,
        })

        drawRightAngleAtOrigin(ctx, vp, q1, q2, ACCENT, 13)

        // Emphasize zero-eigenvalue valley line in Level 3 / PSD
        if (Math.abs(l2) <= ZERO_EPS && l1 > ZERO_EPS) {
          drawLineThroughOrigin(ctx, vp, q2, {
            color: '#0D9488',
            lineWidth: 8,
            alpha: 0.16,
          })
        }

        drawArrow(ctx, vp, { x: 0, y: 0 }, scale(q1, axisLen), {
          color: ACCENT,
          lineWidth: 3,
          headSize: 10,
          label: `q₁ · λ₁=${fmtNum(l1, 2)}`,
          labelOffset: { x: 18, y: -16 },
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, scale(q2, axisLen), {
          color: PALETTE.vecBlue,
          lineWidth: 3,
          headSize: 10,
          label: `q₂ · λ₂=${fmtNum(l2, 2)}`,
          labelOffset: { x: -18, y: -16 },
        })
      }

      drawOriginDot(ctx, vp)

      // 5. Draggable probe point p = (x, y) with live f(p) value pill
      const pSc = worldToScreen(vp, dispProbe)
      const pColor =
        probeVal > ZERO_EPS ? '#0F766E' : probeVal < -ZERO_EPS ? '#B93827' : '#57534E'
      const isProbeActive = activeHandleId === 'probe'

      ctx.save()
      ctx.beginPath()
      ctx.arc(pSc.x, pSc.y, isProbeActive ? 19 : 14, 0, Math.PI * 2)
      ctx.fillStyle = `${pColor}24`
      ctx.fill()

      ctx.beginPath()
      ctx.arc(pSc.x, pSc.y, isProbeActive ? 8.5 : 7, 0, Math.PI * 2)
      ctx.fillStyle = '#FFFDF9'
      ctx.fill()
      ctx.lineWidth = 3
      ctx.strokeStyle = pColor
      ctx.stroke()
      ctx.restore()

      const signStr = probeVal > 0.005 ? '+' : ''
      const labelText = `p(${fmtNum(dispProbe.x, 1)}, ${fmtNum(dispProbe.y, 1)})  f = ${signStr}${fmtNum(probeVal, 2)}`
      const lx = clamp(pSc.x, 108, vp.width - 108)
      const ly = pSc.y > 68 ? pSc.y - 24 : pSc.y + 26
      drawPillLabel(ctx, lx, ly, labelText, pColor, '#FFFDF9')
    },
    [canvasSym, canvasEig, probeVal, mode, lv2Rad, lv2Solved, lv2Deg, dispProbe],
  )

  // Live canvas overlay
  const badgeSym = mode === 'level2' ? lv2APrime : canvasSym
  const badgeLabel =
    mode === 'level2' ? "A'" : mode === 'explore' && Math.abs(viewAngle) > 1e-4 ? "A'" : 'A'

  const canvasOverlay = (
    <>
      <MatrixBadge
        matrix={symToMat2(badgeSym)}
        label={badgeLabel}
        iColor={ACCENT}
        jColor={PALETTE.vecBlue}
        extra={
          <div className="flex flex-col gap-0.5 font-mono text-[11px] font-bold tabular-nums">
            <span className="text-[#3F3B36]">
              <span style={{ color: ACCENT }}>λ₁={fmtNum(canvasEig.l1, 2)}</span>
              {' · '}
              <span style={{ color: PALETTE.vecBlue }}>λ₂={fmtNum(canvasEig.l2, 2)}</span>
            </span>
            <span className="text-[#8B857C]">det = {fmtNum(canvasEig.det, 2)}</span>
          </div>
        }
      />

      {mode === 'level2' ? (
        <div
          className={`pointer-events-auto inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-extrabold shadow-sm ${
            lv2Solved
              ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
              : 'border-[#FBCFE8] bg-[#FDF2F8] text-[#BE185D]'
          }`}
        >
          <Compass className="h-3.5 w-3.5" />
          <span>
            {lv2Solved
              ? '交叉项已归零！主轴对齐'
              : `交叉项 |2b'| = ${fmtNum(Math.abs(lv2CrossTerm), 2)}`}
          </span>
        </div>
      ) : (
        <div
          className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-extrabold shadow-sm"
          style={{
            backgroundColor: canvasDef.bg,
            borderColor: canvasDef.border,
            color: canvasDef.color,
          }}
        >
          <Sparkles className="h-3.5 w-3.5" />
          <span>{canvasDef.shortLabel}</span>
        </div>
      )}
    </>
  )

  // 3 Progressive Levels
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch11-1',
      badge: '热身关',
      title: '把马鞍变正定椭圆',
      goal: '固定 a = 1.5、b = 1.2，调大参数 c，将红绿交错的马鞍面收拢成严格正定的椭圆碗（λ₁, λ₂ > 0.15）。',
      hint: '光让 c > 0 还不够！正定需要 det = ac - b² > 0，即 c > 1.2² / 1.5 = 0.96，继续往上调直到 λ₂ > 0.15。',
      successText: '当 c 超过 0.96 后两个特征值全部转正，红色负值区彻底闭合消失，曲面成为纯正椭圆碗。',
      isSolved: lv1Solved,
      onReset: () => setLv1C(LV1_INIT_C),
      controls: (
        <div className="space-y-3.5">
          <div className="flex items-center justify-between gap-2 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2 text-xs">
            <span className="font-bold text-[#57534E]">当前定性</span>
            <span
              className="rounded-full border px-2.5 py-0.5 font-extrabold"
              style={{
                backgroundColor: canvasDef.bg,
                borderColor: canvasDef.border,
                color: canvasDef.color,
              }}
            >
              {canvasDef.shortLabel}
            </span>
          </div>

          <WarmSlider
            label="调节右下角参数 c"
            value={lv1C}
            min={-2}
            max={3}
            step={0.05}
            color={ACCENT}
            onChange={setLv1C}
          />

          <div className="grid grid-cols-3 gap-2 font-mono text-[11px] tabular-nums">
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2 text-center">
              <div className="text-[#8B857C]">λ₁</div>
              <div className="font-extrabold text-[#15803D]">{fmtNum(lv1Eig.l1, 2)}</div>
            </div>
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2 text-center">
              <div className="text-[#8B857C]">λ₂ (需 &gt; 0.15)</div>
              <div
                className="font-extrabold"
                style={{ color: lv1Eig.l2 > 0.15 ? '#15803D' : NEG_COLOR }}
              >
                {fmtNum(lv1Eig.l2, 2)}
              </div>
            </div>
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2 text-center">
              <div className="text-[#8B857C]">det = ac - b²</div>
              <div
                className="font-extrabold"
                style={{ color: lv1Eig.det > 0 ? '#15803D' : NEG_COLOR }}
              >
                {fmtNum(lv1Eig.det, 2)}
              </div>
            </div>
          </div>

          <MathFormula block tex={buildQuadFormulaTex(lv1Sym, 'x', 'y')} />
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch11-2',
      badge: '实操关',
      title: '旋转主轴消去交叉项',
      goal: '固定倾斜椭圆 A = [[2, 1], [1, 2]]。旋转正交坐标系 Q(θ) 计算 A\' = QᵀAQ，使交叉项 |2b\'| < 0.08。',
      hint: '观察倾斜椭圆的两条对称轴：将坐标系转到 45° 或 135° 时与特征轴重合，交叉项归零。',
      successText: '坐标轴与正交特征方向重合后，A\' 化为对角矩阵 diag(3, 1) 或 diag(1, 3)，交叉项彻底消失。',
      isSolved: lv2Solved,
      onReset: () => setLv2Deg(LV2_INIT_DEG),
      controls: (
        <div className="space-y-3.5">
          <WarmSlider
            label="正交旋转角 θ"
            value={lv2Deg}
            min={0}
            max={180}
            step={1}
            unit="°"
            color={lv2Solved ? '#16A34A' : ACCENT}
            onChange={setLv2Deg}
          />

          <div
            className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-bold ${
              lv2Solved
                ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#3F3B36]'
            }`}
          >
            <span className="inline-flex items-center gap-1.5">
              <CheckCircle2
                className={`h-4 w-4 ${lv2Solved ? 'text-[#16A34A]' : 'text-[#CFC5B4]'}`}
              />
              <span>交叉项系数 |2b&apos;|（目标 &lt; 0.08）</span>
            </span>
            <span
              className="font-mono font-extrabold tabular-nums"
              style={{ color: lv2Solved ? '#16A34A' : ACCENT }}
            >
              {fmtNum(Math.abs(lv2CrossTerm), 2)}
            </span>
          </div>

          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-bold text-[#57534E]">
              <span>旋转后的矩阵 A&apos; = Q(θ)ᵀ A Q(θ)</span>
              <span className="font-mono text-[#8B857C]">
                a&apos;={fmtNum(lv2APrime.a, 2)}, b&apos;={fmtNum(lv2APrime.b, 2)}, c&apos;=
                {fmtNum(lv2APrime.c, 2)}
              </span>
            </div>
            <MathFormula
              block
              className="my-0!"
              tex={buildQuadFormulaTex(lv2APrime, 'y_1', 'y_2', lv2Solved ? 'vanished' : 'accent')}
            />
          </div>
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch11-3',
      badge: '脑洞关',
      title: '构造半正定山谷',
      goal: '固定 a = 2、c = 0.5，调节非对角项 b，把椭圆碗压成“半正定山谷”（|λ₂| ≈ 0 且 λ₁ > 0.5），沿一整条直线恒有 f = 0。',
      hint: '半正定要求行列式 ac - b² = 0，即 2 × 0.5 - b² = 0，试试把 b 调到 +1 或 -1。',
      successText: '当 b = ±1 时 det = 0、λ₂ = 0，二次型退化为完全平方，椭圆拉成无限长的平行山谷槽。',
      isSolved: lv3Solved,
      onReset: () => setLv3B(LV3_INIT_B),
      controls: (
        <div className="space-y-3.5">
          <WarmSlider
            label="非对角对称项 b"
            value={lv3B}
            min={-2}
            max={2}
            step={0.05}
            color={lv3Solved ? '#0D9488' : ACCENT}
            onChange={setLv3B}
          />

          <div className="grid grid-cols-3 gap-2 font-mono text-[11px] tabular-nums">
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2 text-center">
              <div className="text-[#8B857C]">λ₁</div>
              <div className="font-extrabold text-[#15803D]">{fmtNum(lv3Eig.l1, 2)}</div>
            </div>
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2 text-center">
              <div className="text-[#8B857C]">λ₂ (需 ≈ 0)</div>
              <div
                className="font-extrabold"
                style={{
                  color: lv3Solved ? '#0F766E' : lv3Eig.l2 < 0 ? NEG_COLOR : '#57534E',
                }}
              >
                {fmtNum(lv3Eig.l2, 2)}
              </div>
            </div>
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2 text-center">
              <div className="text-[#8B857C]">det = ac - b²</div>
              <div
                className="font-extrabold"
                style={{ color: Math.abs(lv3Eig.det) < 0.12 ? '#0F766E' : '#57534E' }}
              >
                {fmtNum(lv3Eig.det, 2)}
              </div>
            </div>
          </div>

          <MathFormula block tex={buildQuadFormulaTex(lv3Sym, 'x', 'y')} />
        </div>
      ),
    },
  ]

  return (
    <ChapterLayout
      chapterId={11}
      mode={mode}
      onModeChange={(nextMode) => {
        cancelAnim()
        setMode(nextMode)
      }}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            任意实对称矩阵 <MathFormula tex="A = A^T" /> 都定义了一张等高线地形{' '}
            <MathFormula tex="f(\mathbf{x}) = \mathbf{x}^T A \mathbf{x}" />
            ，正值呈绿、负值呈红。
          </p>
          <p>
            实对称矩阵的特征轴<strong>必然互相正交</strong>——转到主轴坐标系，交叉项{' '}
            <MathFormula tex="2bxy" /> 消失，形状完全由 <MathFormula tex="\lambda_1, \lambda_2" />{' '}
            的符号决定。
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-4">
          {/* 4 Presets */}
          <div className="space-y-1.5">
            <div className="text-xs font-bold text-[#57534E]">典型二次型预设</div>
            <div className="grid grid-cols-2 gap-1.5">
              {PRESETS.map((preset) => {
                const active = presetId === preset.id && !alignedToPrincipal
                return (
                  <button
                    key={preset.id}
                    onClick={() => selectPreset(preset)}
                    className={`rounded-xl border px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
                      active
                        ? 'border-[#BE185D] bg-[#FDF2F8] text-[#BE185D] shadow-xs'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4]'
                    }`}
                  >
                    {preset.name}
                  </button>
                )
              })}
            </div>
            {presetId && (
              <p className="text-[11px] text-[#8B857C]">
                {PRESETS.find((p) => p.id === presetId)?.desc}
              </p>
            )}
          </div>

          {/* Symmetric matrix sliders: a, b, c */}
          <div className="space-y-3">
            <WarmSlider
              label="a（x² 系数）"
              value={exploreSym.a}
              min={-3}
              max={3}
              step={0.1}
              color={POS_COLOR}
              onChange={(v) => updateExploreParam({ a: v })}
            />
            <WarmSlider
              label="b（非对角对称项，交叉项 2b·xy）"
              value={exploreSym.b}
              min={-2.5}
              max={2.5}
              step={0.1}
              color={ACCENT}
              onChange={(v) => updateExploreParam({ b: v })}
            />
            <WarmSlider
              label="c（y² 系数）"
              value={exploreSym.c}
              min={-3}
              max={3}
              step={0.1}
              color={PALETTE.vecBlue}
              onChange={(v) => updateExploreParam({ c: v })}
            />
          </div>

          {/* Principal-axis diagonalization animation button */}
          <button
            onClick={togglePrincipalAlignment}
            className="flex w-full items-center justify-center gap-2 rounded-xl border px-3.5 py-2.5 text-xs font-extrabold transition cursor-pointer shadow-xs"
            style={
              alignedToPrincipal
                ? {
                    backgroundColor: '#FAF7F0',
                    borderColor: '#CFC5B4',
                    color: '#3F3B36',
                  }
                : {
                    backgroundColor: ACCENT,
                    borderColor: ACCENT,
                    color: '#FFFFFF',
                  }
            }
          >
            {alignedToPrincipal ? (
              <>
                <Undo2 className="h-3.5 w-3.5" />
                <span>还原至原坐标系</span>
              </>
            ) : (
              <>
                <RotateCw className="h-3.5 w-3.5" />
                <span>旋转至主轴化标准形</span>
              </>
            )}
          </button>

          {/* Live Definiteness Pill + Eigenvalues + Formula */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span
                className="inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-extrabold"
                style={{
                  backgroundColor: canvasDef.bg,
                  borderColor: canvasDef.border,
                  color: canvasDef.color,
                }}
              >
                {canvasDef.label} · {canvasDef.shapeTag}
              </span>
              <span className="font-mono text-[11px] font-bold text-[#57534E] tabular-nums">
                λ₁={fmtNum(canvasEig.l1, 2)}, λ₂={fmtNum(canvasEig.l2, 2)}
              </span>
            </div>
            <MathFormula
              block
              className="my-0!"
              tex={buildQuadFormulaTex(
                exploreDispSym,
                alignedToPrincipal ? 'y_1' : 'x',
                alignedToPrincipal ? 'y_2' : 'y',
                alignedToPrincipal ? 'vanished' : 'normal',
              )}
            />
          </div>
        </div>
      }
      formulaContent={
        <div className="space-y-2.5">
          <p className="text-[#57534E]">
            实对称矩阵 <MathFormula tex="A = A^T" /> 对应的二次型展开为：
          </p>
          <MathFormula
            block
            tex="f(x, y) = \mathbf{x}^T A \mathbf{x} = ax^2 + 2bxy + cy^2"
          />
          <p className="text-[#57534E]">
            由<strong>谱定理</strong>，存在正交矩阵 <MathFormula tex="Q" />（列向量{' '}
            <MathFormula tex="q_1 \perp q_2" />）使 <MathFormula tex="Q^T A Q = \Lambda" />
            ，令 <MathFormula tex="\mathbf{x} = Q\mathbf{y}" /> 即可消去交叉项化为标准形：
          </p>
          <MathFormula
            block
            tex="f(Q\mathbf{y}) = \textcolor{#BE185D}{\lambda_1} y_1^2 + \textcolor{#2563EB}{\lambda_2} y_2^2"
          />
          <div className="grid grid-cols-2 gap-1.5 text-[11px] text-[#57534E]">
            <div className="rounded-lg bg-[#F0FDF4] px-2.5 py-1.5 font-semibold text-[#166534]">
              正定：λ₁, λ₂ &gt; 0（椭圆碗）
            </div>
            <div className="rounded-lg bg-[#FEF2F0] px-2.5 py-1.5 font-semibold text-[#B93827]">
              负定：λ₁, λ₂ &lt; 0（倒扣碗）
            </div>
            <div className="rounded-lg bg-[#FDF2F8] px-2.5 py-1.5 font-semibold text-[#BE185D]">
              不定：λ₁ &gt; 0 &gt; λ₂（马鞍面）
            </div>
            <div className="rounded-lg bg-[#F0FDFA] px-2.5 py-1.5 font-semibold text-[#0F766E]">
              半正定：λ₁ &gt; 0, λ₂ = 0（山谷）
            </div>
          </div>
        </div>
      }
      applicationNote={
        <p>
          多元微积分用 <strong>Hessian 矩阵</strong>的正定性区分极小值（碗底）与鞍点；机器学习损失曲面、牛顿法优化以及高斯分布的协方差等高椭圆，本质都是实对称矩阵与二次型。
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
            mode === 'level2'
              ? '拖动坐标轴 y₁ 旋钮或左侧滑块旋转正交架 Q(θ)，也可拖动探针 p 测高度'
              : '拖动探针点 p 查看实时高度 f(p) = pᵀAp，观察正交特征主轴 q₁ ⊥ q₂'
          }
        />
      }
    />
  )
}
