import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, Compass, Radar, Sparkles, Sun } from 'lucide-react'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { VectorBadge } from '../components/MatrixBadge'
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
  drawPointTarget,
  drawStaticGrid,
  roundRect,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  add,
  clamp,
  cosineSim,
  dist,
  dot,
  fmtNum,
  len,
  lerpVec,
  normalize,
  projectOnto,
  scale,
  snapVecIfClose,
  sub,
  type Vec2,
} from '../math/vec2'

interface Ch5DotProductProps {
  onNavigate: (route: string) => void
}

type ExploreTab = 'shadow' | 'radar'

interface EmbeddingWord {
  word: string
  category: '动物组' | '美食组' | '科技组' | '自然组'
  color: string
  bg: string
  vec: Vec2
}

function polar(deg: number, r: number): Vec2 {
  const rad = (deg * Math.PI) / 180
  return { x: Math.cos(rad) * r, y: Math.sin(rad) * r }
}

const EMBEDDING_WORDS: EmbeddingWord[] = [
  // 动物组 (top-right)
  { word: '小狗', category: '动物组', color: '#E85D4A', bg: '#FEF2F0', vec: polar(26, 2.65) },
  { word: '小猫', category: '动物组', color: '#E85D4A', bg: '#FEF2F0', vec: polar(45, 3.45) },
  { word: '小狐狸', category: '动物组', color: '#E85D4A', bg: '#FEF2F0', vec: polar(66, 2.55) },
  // 美食组 (top-left)
  { word: '咖啡', category: '美食组', color: '#D97706', bg: '#FFFBEB', vec: polar(118, 2.6) },
  { word: '拿铁', category: '美食组', color: '#D97706', bg: '#FFFBEB', vec: polar(140, 3.45) },
  { word: '奶茶', category: '美食组', color: '#D97706', bg: '#FFFBEB', vec: polar(162, 2.65) },
  // 科技组 (bottom-left)
  { word: '芯片', category: '科技组', color: '#2563EB', bg: '#EFF6FF', vec: polar(204, 2.65) },
  { word: '算法', category: '科技组', color: '#2563EB', bg: '#EFF6FF', vec: polar(226, 3.45) },
  { word: '火箭', category: '科技组', color: '#2563EB', bg: '#EFF6FF', vec: polar(248, 2.6) },
  // 自然组 (bottom-right)
  { word: '森林', category: '自然组', color: '#16A34A', bg: '#F0FDF4', vec: polar(296, 2.6) },
  { word: '大海', category: '自然组', color: '#16A34A', bg: '#F0FDF4', vec: polar(318, 3.45) },
  { word: '山峰', category: '自然组', color: '#16A34A', bg: '#F0FDF4', vec: polar(340, 2.65) },
]

const QUADRANT_LABELS: Array<{ label: string; color: string; pos: Vec2 }> = [
  { label: '动物组', color: '#E85D4A', pos: polar(48, 4.05) },
  { label: '美食组', color: '#D97706', pos: polar(140, 4.05) },
  { label: '科技组', color: '#2563EB', pos: polar(226, 4.05) },
  { label: '自然组', color: '#16A34A', pos: polar(320, 4.05) },
]

const RADAR_PRESETS: Array<{ label: string; vec: Vec2 }> = [
  { label: '毛茸茸宠物', vec: polar(42, 2.55) },
  { label: '提神饮品', vec: polar(135, 2.55) },
  { label: '人工智能', vec: polar(222, 2.55) },
  { label: '户外自然', vec: polar(320, 2.55) },
]

const LV1_U: Vec2 = { x: 2, y: 1 }
const LV1_V_INIT: Vec2 = { x: 2, y: 2.5 }

const LV2_U: Vec2 = { x: 0.8, y: 0.6 } // exact unit vector
const LV2_TARGET_SCALAR = 2.5
const LV2_V_INIT: Vec2 = { x: -1, y: 2 }

const LV3_QUERY_INIT: Vec2 = { x: -2.5, y: -1.5 }

function clampWorld(v: Vec2, limit = 4.1): Vec2 {
  return { x: clamp(v.x, -limit, limit), y: clamp(v.y, -limit, limit) }
}

/** Draw angle arc between two vectors from origin */
function drawAngleArc(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  u: Vec2,
  v: Vec2,
  opts?: { radiusWorld?: number; color?: string; showLabel?: boolean },
) {
  if (len(u) < 0.15 || len(v) < 0.15) return
  const o = worldToScreen(vp, { x: 0, y: 0 })
  const r = (opts?.radiusWorld ?? 0.65) * vp.scale
  const color = opts?.color ?? PALETTE.violet

  // Canvas y points downward, so screen angle = atan2(-y, x)
  const a1 = Math.atan2(-u.y, u.x)
  const a2 = Math.atan2(-v.y, v.x)
  let diff = a2 - a1
  while (diff > Math.PI) diff -= Math.PI * 2
  while (diff < -Math.PI) diff += Math.PI * 2

  const absDeg = (Math.abs(diff) * 180) / Math.PI
  if (absDeg < 1.5) return

  ctx.save()
  ctx.beginPath()
  ctx.moveTo(o.x, o.y)
  ctx.arc(o.x, o.y, r, a1, a1 + diff, diff < 0)
  ctx.closePath()
  ctx.fillStyle = `${color}18`
  ctx.fill()

  ctx.beginPath()
  ctx.arc(o.x, o.y, r, a1, a1 + diff, diff < 0)
  ctx.strokeStyle = color
  ctx.lineWidth = 2
  ctx.stroke()

  if (opts?.showLabel !== false && absDeg >= 10) {
    const mid = a1 + diff / 2
    const labelR = r + 18
    const lx = o.x + Math.cos(mid) * labelR
    const ly = o.y + Math.sin(mid) * labelR
    ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillStyle = color
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(`${Math.round(absDeg)}°`, lx, ly)
  }
  ctx.restore()
}

/** Draw right-angle square at a corner vertex given two unit edge directions */
function drawRightAngleCorner(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  vertex: Vec2,
  dirA: Vec2,
  dirB: Vec2,
  sizeWorld = 0.24,
  color: string = PALETTE.gold,
  filled = false,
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
    ctx.fillStyle = `${color}28`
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

/** Draw the glowing amber sunlight projection shadow */
function drawSunlightProjection(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  u: Vec2,
  v: Vec2,
  opts?: { showShadowLabel?: boolean },
) {
  if (len(u) < 0.1) return
  const { proj, scalar } = projectOnto(v, u)
  const oSc = worldToScreen(vp, { x: 0, y: 0 })
  const vSc = worldToScreen(vp, v)
  const pSc = worldToScreen(vp, proj)

  ctx.save()
  // Soft golden sunlight beam perpendicular from tip of v to proj
  if (dist(v, proj) > 0.12) {
    ctx.beginPath()
    ctx.moveTo(vSc.x, vSc.y)
    ctx.lineTo(pSc.x, pSc.y)
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.72)'
    ctx.lineWidth = 2
    ctx.setLineDash([5, 4])
    ctx.stroke()
    ctx.setLineDash([])

    // Right angle corner mark at proj
    const alongAxis = Math.abs(scalar) > 0.15 ? scale(normalize(u), scalar >= 0 ? -1 : 1) : normalize(u)
    const towardV = sub(v, proj)
    drawRightAngleCorner(ctx, vp, proj, alongAxis, towardV, 0.22, PALETTE.gold, false)
  }

  // Thick glowing amber shadow segment from origin to proj
  if (Math.abs(scalar) > 0.06) {
    // Outer soft glow
    ctx.beginPath()
    ctx.moveTo(oSc.x, oSc.y)
    ctx.lineTo(pSc.x, pSc.y)
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.32)'
    ctx.lineWidth = 11
    ctx.lineCap = 'round'
    ctx.stroke()

    // Core glowing amber bar
    ctx.beginPath()
    ctx.moveTo(oSc.x, oSc.y)
    ctx.lineTo(pSc.x, pSc.y)
    ctx.strokeStyle = '#D97706'
    ctx.lineWidth = 5
    ctx.lineCap = 'round'
    ctx.stroke()

    // End cap dot at proj
    ctx.beginPath()
    ctx.arc(pSc.x, pSc.y, 4.8, 0, Math.PI * 2)
    ctx.fillStyle = '#FFFDF9'
    ctx.fill()
    ctx.lineWidth = 2.4
    ctx.strokeStyle = '#D97706'
    ctx.stroke()

    if (opts?.showShadowLabel !== false) {
      const midSc = worldToScreen(vp, scale(proj, 0.5))
      const uNorm = normalize(u)
      // Offset perpendicular away from v so label stays legible
      const perp = { x: -uNorm.y, y: uNorm.x }
      const side = dot(sub(v, proj), perp) >= 0 ? -1 : 1
      const lx = midSc.x + perp.x * side * 22
      const ly = midSc.y - perp.y * side * 22
      drawPillLabel(ctx, lx, ly, `影子 ${scalar >= 0 ? '+' : ''}${fmtNum(scalar, 2)}`, '#B45309', '#FFFBEB')
    }
  }
  ctx.restore()
}

export const Ch5DotProduct: React.FC<Ch5DotProductProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')
  const [exploreTab, setExploreTab] = useState<ExploreTab>('shadow')

  // Explore: Shadow lab vectors
  const [uVec, setUVec] = useState<Vec2>({ x: 2.5, y: 1.0 })
  const [vVec, setVVec] = useState<Vec2>({ x: 2.0, y: 2.5 })

  // Explore: AI Radar query vector
  const [queryVec, setQueryVec] = useState<Vec2>(polar(42, 2.55))

  // Level states (each starts UNSOLVED)
  const [lv1V, setLv1V] = useState<Vec2>(LV1_V_INIT)
  const [lv2V, setLv2V] = useState<Vec2>(LV2_V_INIT)
  const [lv3Query, setLv3Query] = useState<Vec2>(LV3_QUERY_INIT)

  // Smooth transition animation ref
  const animRef = useRef<number | null>(null)
  const cancelAnim = useCallback(() => {
    if (animRef.current !== null) {
      cancelAnimationFrame(animRef.current)
      animRef.current = null
    }
  }, [])

  useEffect(() => cancelAnim, [cancelAnim])

  const animateShadowPreset = useCallback(
    (targetU: Vec2, targetV: Vec2) => {
      cancelAnim()
      const startU = { ...uVec }
      const startV = { ...vVec }
      const t0 = performance.now()
      const duration = 240
      const step = (now: number) => {
        const p = Math.min(1, (now - t0) / duration)
        const ease = 1 - (1 - p) ** 3
        setUVec(lerpVec(startU, targetU, ease))
        setVVec(lerpVec(startV, targetV, ease))
        if (p < 1) {
          animRef.current = requestAnimationFrame(step)
        } else {
          animRef.current = null
        }
      }
      animRef.current = requestAnimationFrame(step)
    },
    [cancelAnim, uVec, vVec],
  )

  const animateRadarPreset = useCallback(
    (targetQ: Vec2) => {
      cancelAnim()
      const startQ = { ...queryVec }
      const t0 = performance.now()
      const duration = 240
      const step = (now: number) => {
        const p = Math.min(1, (now - t0) / duration)
        const ease = 1 - (1 - p) ** 3
        setQueryVec(lerpVec(startQ, targetQ, ease))
        if (p < 1) {
          animRef.current = requestAnimationFrame(step)
        } else {
          animRef.current = null
        }
      }
      animRef.current = requestAnimationFrame(step)
    },
    [cancelAnim, queryVec],
  )

  // Active radar vector for Explore-Radar or Level 3
  const activeRadarVec = mode === 'level3' ? lv3Query : queryVec

  const rankedWords = useMemo(() => {
    return EMBEDDING_WORDS.map((item) => ({
      ...item,
      sim: cosineSim(activeRadarVec, item.vec),
    })).sort((a, b) => b.sim - a.sim)
  }, [activeRadarVec])

  // Shadow metrics (Explore-Shadow / Level 1 / Level 2)
  const activeShadowU = mode === 'level1' ? LV1_U : mode === 'level2' ? LV2_U : uVec
  const activeShadowV = mode === 'level1' ? lv1V : mode === 'level2' ? lv2V : vVec

  const dotVal = dot(activeShadowU, activeShadowV)
  const cosVal = cosineSim(activeShadowU, activeShadowV)
  const angleDeg = (Math.acos(clamp(cosVal, -1, 1)) * 180) / Math.PI
  const projInfo = projectOnto(activeShadowV, activeShadowU)

  // Level solved checks
  const lv1Dot = dot(LV1_U, lv1V)
  const lv1Len = len(lv1V)
  const lv1Solved = lv1Len >= 1 && Math.abs(lv1Dot) < 0.16

  const lv2Proj = projectOnto(lv2V, LV2_U)
  const lv2Solved = Math.abs(lv2Proj.scalar - LV2_TARGET_SCALAR) <= 0.18

  const lv3CatSim = useMemo(() => {
    const cat = EMBEDDING_WORDS.find((w) => w.word === '小猫')!
    const dog = EMBEDDING_WORDS.find((w) => w.word === '小狗')!
    const chip = EMBEDDING_WORDS.find((w) => w.word === '芯片')!
    const catSim = cosineSim(lv3Query, cat.vec)
    const dogSim = cosineSim(lv3Query, dog.vec)
    const chipSim = cosineSim(lv3Query, chip.vec)
    const ranked = EMBEDDING_WORDS.map((w) => ({ word: w.word, sim: cosineSim(lv3Query, w.vec) })).sort(
      (a, b) => b.sim - a.sim,
    )
    const top2Set = new Set([ranked[0].word, ranked[1].word])
    const top2IsCatDog = top2Set.has('小猫') && top2Set.has('小狗')
    return { catSim, dogSim, chipSim, top2IsCatDog }
  }, [lv3Query])

  const lv3Solved =
    len(lv3Query) >= 0.4 &&
    lv3CatSim.catSim >= 0.88 &&
    lv3CatSim.dogSim >= 0.88 &&
    lv3CatSim.top2IsCatDog &&
    lv3CatSim.chipSim < 0

  const isRadarCanvas = (mode === 'explore' && exploreTab === 'radar') || mode === 'level3'

  // Mood badge for dot product
  const moodBadge = useMemo(() => {
    if (Math.abs(dotVal) <= 0.16) {
      return { text: '垂直零干扰 ≈ 0', color: '#7C3AED', bg: '#F5F3FF', border: '#DDD6FE' }
    }
    if (dotVal > 0) {
      return { text: '全力助攻 > 0', color: '#15803D', bg: '#F0FDF4', border: '#BBF7D0' }
    }
    return { text: '反向扯后腿 < 0', color: '#C2410C', bg: '#FFF7ED', border: '#FED7AA' }
  }, [dotVal])

  // Canvas Handles
  const handles: DragHandle[] = useMemo(() => {
    if (isRadarCanvas) {
      return [{ id: 'query', pos: activeRadarVec, hitRadiusPx: 30 }]
    }
    if (mode === 'explore') {
      return [
        { id: 'u', pos: uVec, hitRadiusPx: 26 },
        { id: 'v', pos: vVec, hitRadiusPx: 26 },
      ]
    }
    return [{ id: 'v', pos: activeShadowV, hitRadiusPx: 28 }]
  }, [isRadarCanvas, activeRadarVec, mode, uVec, vVec, activeShadowV])

  const handleDrag = useCallback(
    (id: string, worldPos: Vec2) => {
      cancelAnim()
      const clamped = clampWorld(worldPos, 4.1)
      if (isRadarCanvas) {
        const clampedRadar = len(clamped) < 0.5 ? scale(normalize(clamped.x === 0 && clamped.y === 0 ? { x: 1, y: 0 } : clamped), 0.5) : clamped
        if (mode === 'level3') setLv3Query(clampedRadar)
        else setQueryVec(clampedRadar)
        return
      }
      const snapped = snapVecIfClose(clamped, 0.25, 0.08)
      if (mode === 'explore') {
        if (id === 'u') {
          if (len(snapped) >= 0.35) setUVec(snapped)
        } else if (id === 'v') {
          setVVec(snapped)
        }
      } else if (mode === 'level1') {
        setLv1V(snapped)
      } else if (mode === 'level2') {
        setLv2V(snapped)
      }
    },
    [cancelAnim, isRadarCanvas, mode],
  )

  const handlePointerWorld = useCallback(
    (worldPos: Vec2) => {
      if (!isRadarCanvas) return
      cancelAnim()
      const clamped = clampWorld(worldPos, 3.85)
      if (len(clamped) < 0.45) return
      if (mode === 'level3') setLv3Query(clamped)
      else setQueryVec(clamped)
    },
    [cancelAnim, isRadarCanvas, mode],
  )

  // Canvas Render Callback
  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)

      if (isRadarCanvas) {
        // Subtle radar grid & concentric rings
        drawStaticGrid(ctx, vp, { showNumbers: false })
        drawCircle(ctx, vp, { x: 0, y: 0 }, 1.5, {
          stroke: 'rgba(140, 133, 123, 0.22)',
          lineWidth: 1.2,
          dash: [4, 4],
        })
        drawCircle(ctx, vp, { x: 0, y: 0 }, 3.0, {
          stroke: 'rgba(140, 133, 123, 0.26)',
          lineWidth: 1.2,
          dash: [5, 5],
        })

        // Quadrant semantic tags
        ctx.save()
        ctx.font = '700 11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        for (const q of QUADRANT_LABELS) {
          const sc = worldToScreen(vp, q.pos)
          const clampedX = clamp(sc.x, 42, vp.width - 42)
          const clampedY = clamp(sc.y, 44, vp.height - 42)
          ctx.fillStyle = `${q.color}20`
          const w = ctx.measureText(q.label).width + 16
          roundRect(ctx, clampedX - w / 2, clampedY - 11, w, 22, 999)
          ctx.fill()
          ctx.fillStyle = q.color
          ctx.fillText(q.label, clampedX, clampedY + 0.5)
        }
        ctx.restore()

        // Query beam cone (subtle spotlight cone around query direction)
        if (len(activeRadarVec) > 0.2) {
          const o = worldToScreen(vp, { x: 0, y: 0 })
          const qAngle = Math.atan2(-activeRadarVec.y, activeRadarVec.x)
          const coneSpan = (26 * Math.PI) / 180
          ctx.save()
          ctx.beginPath()
          ctx.moveTo(o.x, o.y)
          ctx.arc(o.x, o.y, 3.65 * vp.scale, qAngle - coneSpan, qAngle + coneSpan)
          ctx.closePath()
          ctx.fillStyle = 'rgba(37, 99, 235, 0.08)'
          ctx.fill()
          ctx.restore()
        }

        // Top-3 set for glowing emphasis
        const top3Map = new Map<string, number>()
        rankedWords.slice(0, 3).forEach((item, idx) => {
          top3Map.set(item.word, idx + 1)
        })

        const oSc = worldToScreen(vp, { x: 0, y: 0 })

        // Draw rays to all 12 word nodes
        for (const item of rankedWords) {
          const rank = top3Map.get(item.word)
          const pSc = worldToScreen(vp, item.vec)

          ctx.save()
          if (rank) {
            // Glowing halo ray for Top-3
            ctx.beginPath()
            ctx.moveTo(oSc.x, oSc.y)
            ctx.lineTo(pSc.x, pSc.y)
            ctx.strokeStyle = `${item.color}2E`
            ctx.lineWidth = rank === 1 ? 8 : 5.5
            ctx.lineCap = 'round'
            ctx.stroke()

            ctx.beginPath()
            ctx.moveTo(oSc.x, oSc.y)
            ctx.lineTo(pSc.x, pSc.y)
            ctx.strokeStyle = item.color
            ctx.lineWidth = rank === 1 ? 2.6 : 1.8
            ctx.stroke()
          } else {
            ctx.beginPath()
            ctx.moveTo(oSc.x, oSc.y)
            ctx.lineTo(pSc.x, pSc.y)
            ctx.strokeStyle = 'rgba(140, 133, 123, 0.22)'
            ctx.lineWidth = 1.1
            ctx.setLineDash([3, 4])
            ctx.stroke()
          }
          ctx.restore()
        }

        // Draw all 12 word nodes & labels
        for (const item of rankedWords) {
          const rank = top3Map.get(item.word)
          const pSc = worldToScreen(vp, item.vec)
          const isTargetWordInLv3 =
            mode === 'level3' && (item.word === '小猫' || item.word === '小狗' || item.word === '芯片')

          ctx.save()
          if (rank) {
            ctx.beginPath()
            ctx.arc(pSc.x, pSc.y, rank === 1 ? 14 : 11.5, 0, Math.PI * 2)
            ctx.fillStyle = `${item.color}24`
            ctx.fill()
          }

          // Node dot
          ctx.beginPath()
          ctx.arc(pSc.x, pSc.y, rank ? 6.5 : 5, 0, Math.PI * 2)
          ctx.fillStyle = item.color
          ctx.fill()
          ctx.lineWidth = 2
          ctx.strokeStyle = '#FFFDF9'
          ctx.stroke()

          // Word label pill
          const simText = rank ? ` ${fmtNum(item.sim, 2)}` : ''
          const label = rank ? `#${rank} ${item.word}${simText}` : item.word
          ctx.font = rank
            ? '700 12px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif'
            : '600 11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif'
          const tw = ctx.measureText(label).width + 14
          const th = rank ? 22 : 19
          const lx = pSc.x
          const ly = pSc.y - (rank ? 20 : 16)

          ctx.fillStyle = rank ? '#FFFDF9' : 'rgba(255, 253, 249, 0.9)'
          ctx.strokeStyle = rank ? item.color : isTargetWordInLv3 ? `${item.color}99` : '#E2DACB'
          ctx.lineWidth = rank ? 1.8 : isTargetWordInLv3 ? 1.5 : 1.1
          roundRect(ctx, lx - tw / 2, ly - th / 2, tw, th, 999)
          ctx.fill()
          ctx.stroke()

          ctx.fillStyle = rank ? item.color : '#3F3B36'
          ctx.textAlign = 'center'
          ctx.textBaseline = 'middle'
          ctx.fillText(label, lx, ly + 0.5)
          ctx.restore()
        }

        // Draw draggable blue Query Probe arrow
        drawArrow(ctx, vp, { x: 0, y: 0 }, activeRadarVec, {
          color: PALETTE.vecBlue,
          lineWidth: 3.6,
          headSize: 13,
          label: '查询探针',
          labelOffset: { x: 16, y: 18 },
          handle: true,
          active: activeHandleId === 'query',
        })
        drawOriginDot(ctx, vp)
        return
      }

      // --- Shadow / Dot Product Mode (Explore-Shadow, Level 1, Level 2) ---
      drawStaticGrid(ctx, vp, { showNumbers: true })

      // Infinite dashed axis of u
      drawLineThroughOrigin(ctx, vp, activeShadowU, {
        color: 'rgba(22, 163, 74, 0.42)',
        lineWidth: 1.8,
        dash: [7, 5],
      })

      // Level 1 celebratory orthogonal line & right-angle square when solved
      if (mode === 'level1') {
        const orthoDir = { x: -LV1_U.y, y: LV1_U.x }
        drawLineThroughOrigin(ctx, vp, orthoDir, {
          color: lv1Solved ? 'rgba(22, 163, 74, 0.45)' : 'rgba(124, 58, 237, 0.16)',
          lineWidth: lv1Solved ? 2.4 : 1.4,
          dash: [5, 5],
        })
        if (lv1Solved) {
          drawRightAngleCorner(ctx, vp, { x: 0, y: 0 }, LV1_U, lv1V, 0.42, '#16A34A', true)
        }
      }

      // Level 2 golden target tick at +2.5 along u = (0.8, 0.6)
      if (mode === 'level2') {
        const targetPt = scale(LV2_U, LV2_TARGET_SCALAR) // (2.0, 1.5)
        // Draw subtle perpendicular sunlight target gate passing through targetPt
        const perp = { x: -LV2_U.y, y: LV2_U.x }
        const g1 = worldToScreen(vp, add(targetPt, scale(perp, -2.8)))
        const g2 = worldToScreen(vp, add(targetPt, scale(perp, 2.8)))
        ctx.save()
        ctx.beginPath()
        ctx.moveTo(g1.x, g1.y)
        ctx.lineTo(g2.x, g2.y)
        ctx.strokeStyle = lv2Solved ? 'rgba(22, 163, 74, 0.55)' : 'rgba(217, 119, 6, 0.35)'
        ctx.lineWidth = 2
        ctx.setLineDash([6, 5])
        ctx.stroke()
        ctx.restore()

        drawPointTarget(ctx, vp, targetPt, {
          color: PALETTE.gold,
          label: '目标影子 = +2.5',
          hit: lv2Solved,
          radius: 13,
        })
      }

      // Angle arc θ
      drawAngleArc(ctx, vp, activeShadowU, activeShadowV, {
        radiusWorld: 0.72,
        color: mode === 'level1' && lv1Solved ? '#16A34A' : PALETTE.violet,
        showLabel: true,
      })

      // Sunlight perpendicular projection line + thick glowing amber shadow
      drawSunlightProjection(ctx, vp, activeShadowU, activeShadowV, {
        showShadowLabel: true,
      })

      // Reference vector u (green)
      drawArrow(ctx, vp, { x: 0, y: 0 }, activeShadowU, {
        color: PALETTE.jHat,
        lineWidth: 3.4,
        label: mode === 'level2' ? 'u (单位长度 1)' : 'u',
        labelOffset: { x: 14, y: 18 },
        handle: mode === 'explore',
        active: activeHandleId === 'u',
      })

      // Test vector v (blue)
      drawArrow(ctx, vp, { x: 0, y: 0 }, activeShadowV, {
        color: PALETTE.vecBlue,
        lineWidth: 3.6,
        label: 'v',
        labelOffset: { x: 14, y: -16 },
        handle: true,
        active: activeHandleId === 'v',
      })

      drawOriginDot(ctx, vp)
    },
    [
      isRadarCanvas,
      activeRadarVec,
      rankedWords,
      mode,
      activeShadowU,
      activeShadowV,
      lv1Solved,
      lv2Solved,
    ],
  )

  // Shared Top-4 bar chart component for Radar mode & Level 3
  const renderTop4Chart = () => (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs">
        <span className="font-bold text-[#3F3B36]">实时语义 Top-4 相似度排行</span>
        <span className="font-mono text-[11px] text-[#8B857C]">cos(θ)</span>
      </div>
      <div className="space-y-1.5">
        {rankedWords.slice(0, 4).map((item, idx) => {
          const pct = Math.max(0, Math.round(item.sim * 100))
          return (
            <div
              key={item.word}
              className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-2.5 py-2"
            >
              <div className="mb-1 flex items-center justify-between text-xs">
                <div className="flex items-center gap-1.5">
                  <span
                    className="inline-flex h-4 w-4 items-center justify-center rounded-full text-[10px] font-extrabold text-white"
                    style={{ backgroundColor: item.color }}
                  >
                    {idx + 1}
                  </span>
                  <span className="font-bold text-[#1F1D1A]">{item.word}</span>
                  <span
                    className="rounded-full px-1.5 py-0.5 text-[10px] font-semibold"
                    style={{ backgroundColor: item.bg, color: item.color }}
                  >
                    {item.category}
                  </span>
                </div>
                <span className="font-mono font-extrabold tabular-nums" style={{ color: item.color }}>
                  {fmtNum(item.sim, 2)}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#E6DFD3]">
                <div
                  className="h-full rounded-full transition-all duration-150"
                  style={{ width: `${pct}%`, backgroundColor: item.color }}
                />
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )

  // 3 Progressive Levels
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch5-1',
      badge: '热身关',
      title: '找到零干扰正交方向',
      goal: '绿色参考箭头 u = (2, 1) 已固定。请拖拽蓝色箭头 v（保持长度 ≥ 1），让它在 u 上完全没有影子——也就是点积 u · v 几乎为 0！',
      hint: '点积 u · v = 2·vx + 1·vy。想要结果为 0，可以把蓝箭头拖到 (-1, 2) 或 (1, -2) 附近，让两根箭头成 90° 直角！',
      successText: '漂亮！当两个向量互相垂直（正交）时，点积严格等于 0——谁也不顺着谁，谁也不妨碍谁。',
      isSolved: lv1Solved,
      onReset: () => setLv1V(LV1_V_INIT),
      controls: (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
              <div className="text-[11px] text-[#8B857C]">当前点积 |u · v|</div>
              <div
                className="mt-0.5 font-mono text-base font-extrabold tabular-nums"
                style={{ color: Math.abs(lv1Dot) < 0.16 ? '#16A34A' : '#2563EB' }}
              >
                {fmtNum(Math.abs(lv1Dot), 2)}
                <span className="ml-1 text-[11px] font-normal text-[#8B857C]">(需 &lt; 0.16)</span>
              </div>
            </div>
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
              <div className="text-[11px] text-[#8B857C]">蓝色箭头长度 ||v||</div>
              <div
                className="mt-0.5 font-mono text-base font-extrabold tabular-nums"
                style={{ color: lv1Len >= 1 ? '#16A34A' : '#E85D4A' }}
              >
                {fmtNum(lv1Len, 2)}
                <span className="ml-1 text-[11px] font-normal text-[#8B857C]">(需 ≥ 1.0)</span>
              </div>
            </div>
          </div>
          <WarmSlider
            label="蓝箭头 vx"
            value={lv1V.x}
            min={-4}
            max={4}
            step={0.1}
            color="#2563EB"
            onChange={(x) => setLv1V((p) => ({ ...p, x }))}
          />
          <WarmSlider
            label="蓝箭头 vy"
            value={lv1V.y}
            min={-4}
            max={4}
            step={0.1}
            color="#2563EB"
            onChange={(y) => setLv1V((p) => ({ ...p, y }))}
          />
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch5-2',
      badge: '实操关',
      title: '精准控制阳光影子',
      goal: '单位参考方向 u = (0.8, 0.6) 已经铺好，金色目标标尺位于影子长度 +2.5 处。拖拽蓝色箭头 v，让它的金色投影影子恰好落在 +2.5！',
      hint: '因为 ||u|| = 1，影子长度就等于 u · v = 0.8·vx + 0.6·vy。只要把蓝箭头尖端拖到穿过金色目标点 (2.0, 1.5) 的虚线日光带上即可！',
      successText: '太准了！你会发现整条垂直于 u 的虚线上的任意箭头，投下来的影子都是 +2.5——这就是点积“投影长度”的几何本质。',
      isSolved: lv2Solved,
      onReset: () => setLv2V(LV2_V_INIT),
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-3 py-2.5 text-xs">
            <span className="font-semibold text-[#57534E]">当前投影影子长度</span>
            <span
              className="font-mono text-base font-extrabold tabular-nums"
              style={{ color: lv2Solved ? '#16A34A' : '#D97706' }}
            >
              {lv2Proj.scalar >= 0 ? '+' : ''}
              {fmtNum(lv2Proj.scalar, 2)}
              <span className="ml-1.5 text-[11px] font-normal text-[#8B857C]">/ 目标 +2.50</span>
            </span>
          </div>
          <WarmSlider
            label="蓝箭头 vx"
            value={lv2V.x}
            min={-3.5}
            max={4}
            step={0.1}
            color="#2563EB"
            onChange={(x) => setLv2V((p) => ({ ...p, x }))}
          />
          <WarmSlider
            label="蓝箭头 vy"
            value={lv2V.y}
            min={-3.5}
            max={4}
            step={0.1}
            color="#2563EB"
            onChange={(y) => setLv2V((p) => ({ ...p, y }))}
          />
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch5-3',
      badge: '脑洞关',
      title: 'AI 词向量语义雷达',
      goal: '右侧是一个迷你 AI 词向量星空图。请拖动蓝色「查询探针」，同时命中「小猫」和「小狗」（余弦相似度都 ≥ 0.88 且霸榜 Top-2），同时让「芯片」相似度 < 0！',
      hint: '直接把蓝色探针从左下角拖向右上角「动物组」，瞄准「小猫」和「小狗」正中间的夹角方向，稍微避开上方的「小狐狸」。',
      successText: '语义检索命中！大模型做知识库问答时，就是把你的提问变成高维“查询探针”，用余弦相似度瞬间找出夹角最近的答案。',
      isSolved: lv3Solved,
      onReset: () => setLv3Query(LV3_QUERY_INIT),
      controls: (
        <div className="space-y-3">
          <div className="space-y-1.5">
            {[
              {
                ok: lv3CatSim.catSim >= 0.88,
                label: '「小猫」余弦相似度 ≥ 0.88',
                val: fmtNum(lv3CatSim.catSim, 2),
              },
              {
                ok: lv3CatSim.dogSim >= 0.88,
                label: '「小狗」余弦相似度 ≥ 0.88',
                val: fmtNum(lv3CatSim.dogSim, 2),
              },
              {
                ok: lv3CatSim.top2IsCatDog,
                label: '「小猫」与「小狗」霸榜 Top-2',
                val: lv3CatSim.top2IsCatDog ? '已霸榜' : '未达标',
              },
              {
                ok: lv3CatSim.chipSim < 0,
                label: '「芯片」余弦相似度 < 0（完全无关）',
                val: fmtNum(lv3CatSim.chipSim, 2),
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
          {renderTop4Chart()}
        </div>
      ),
    },
  ]

  // Canvas Overlay
  const canvasOverlay = isRadarCanvas ? (
    <>
      <div className="pointer-events-auto inline-flex items-center gap-2 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3 py-1.5 text-xs font-bold text-[#1F1D1A] shadow-sm backdrop-blur-xs">
        <Radar className="h-3.5 w-3.5 text-[#2563EB]" />
        <span>最匹配：</span>
        <span style={{ color: rankedWords[0].color }}>
          {rankedWords[0].word} ({fmtNum(rankedWords[0].sim, 2)})
        </span>
      </div>
      <VectorBadge vec={activeRadarVec} label="探针" color={PALETTE.vecBlue} />
    </>
  ) : (
    <>
      <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3.5 py-2 text-xs shadow-sm backdrop-blur-xs">
        <span className="font-mono font-extrabold text-[#1F1D1A] tabular-nums">
          <span className="text-[#16A34A]">u</span> · <span className="text-[#2563EB]">v</span> ={' '}
          <span className="text-[#D97706]">{fmtNum(dotVal, 2)}</span>
        </span>
        <span className="text-[#D6CEC0]">|</span>
        <span className="font-mono font-bold text-[#57534E] tabular-nums">
          cos(θ) = <span className="text-[#7C3AED]">{fmtNum(cosVal, 2)}</span>
        </span>
        <span className="text-[#D6CEC0]">|</span>
        <span className="font-mono font-bold text-[#57534E] tabular-nums">
          θ = {Math.round(angleDeg)}°
        </span>
        <span
          className="rounded-full border px-2 py-0.5 text-[11px] font-bold"
          style={{
            backgroundColor: moodBadge.bg,
            color: moodBadge.color,
            borderColor: moodBadge.border,
          }}
        >
          {moodBadge.text}
        </span>
      </div>
      <div className="flex flex-wrap gap-1.5">
        <VectorBadge vec={activeShadowU} label="u" color={PALETTE.jHat} />
        <VectorBadge vec={activeShadowV} label="v" color={PALETTE.vecBlue} />
      </div>
    </>
  )

  return (
    <ChapterLayout
      chapterId={5}
      mode={mode}
      onModeChange={setMode}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            想象正午的阳光垂直照在<strong className="text-[#16A34A]">绿色跑道 u</strong> 上，
            <strong className="text-[#2563EB]">蓝色箭头 v</strong> 会在跑道上投下一道
            <strong className="text-[#D97706]">金色影子</strong>。
          </p>
          <p>
            <strong>点积（Dot Product）</strong>衡量的是两个方向的<strong>默契程度</strong>：方向越一致，影子越长、点积越大；正好垂直时，影子和点积都是 0；反着来就会变成负数“扯后腿”！去掉长度影响后，它就成了驱动现代 AI 搜索的<strong>余弦相似度</strong>。
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-4">
          {/* 2-button mode switch */}
          <div className="grid grid-cols-2 gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#F3EFE7] p-1">
            <button
              onClick={() => setExploreTab('shadow')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
                exploreTab === 'shadow'
                  ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                  : 'text-[#57534E] hover:text-[#1F1D1A]'
              }`}
            >
              <Sun className="h-3.5 w-3.5 text-[#D97706]" />
              <span>阳光影子实验</span>
            </button>
            <button
              onClick={() => setExploreTab('radar')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
                exploreTab === 'radar'
                  ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                  : 'text-[#57534E] hover:text-[#1F1D1A]'
              }`}
            >
              <Compass className="h-3.5 w-3.5 text-[#7C3AED]" />
              <span>AI 词向量雷达</span>
            </button>
          </div>

          {exploreTab === 'shadow' ? (
            <div className="space-y-3.5">
              {/* Quick Presets */}
              <div className="flex flex-wrap gap-1.5">
                {[
                  { label: '同向助攻', u: { x: 2.5, y: 1.0 }, v: { x: 2.5, y: 1.5 } },
                  { label: '垂直正交 90°', u: { x: 2.0, y: 1.0 }, v: { x: -1.0, y: 2.0 } },
                  { label: '反向扯后腿', u: { x: 2.5, y: 0.5 }, v: { x: -2.0, y: 1.2 } },
                  { label: '重置', u: { x: 2.5, y: 1.0 }, v: { x: 2.0, y: 2.5 } },
                ].map((preset) => (
                  <button
                    key={preset.label}
                    onClick={() => animateShadowPreset(preset.u, preset.v)}
                    className="rounded-lg border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1 text-xs font-semibold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#F3EFE7] cursor-pointer"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              {/* Live Shadow Readout */}
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
                  <div className="text-[11px] text-[#8B857C]">影子长度（标量投影）</div>
                  <div className="mt-0.5 font-mono text-sm font-extrabold text-[#D97706] tabular-nums">
                    {projInfo.scalar >= 0 ? '+' : ''}
                    {fmtNum(projInfo.scalar, 2)}
                  </div>
                </div>
                <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-2.5">
                  <div className="text-[11px] text-[#8B857C]">夹角余弦 cos(θ)</div>
                  <div className="mt-0.5 font-mono text-sm font-extrabold text-[#7C3AED] tabular-nums">
                    {fmtNum(cosVal, 2)} ({Math.round(angleDeg)}°)
                  </div>
                </div>
              </div>

              {/* Sliders */}
              <div className="space-y-2.5">
                <WarmSlider
                  label="测试向量 vx"
                  value={vVec.x}
                  min={-4}
                  max={4}
                  step={0.1}
                  color={PALETTE.vecBlue}
                  onChange={(x) => setVVec((p) => ({ ...p, x }))}
                />
                <WarmSlider
                  label="测试向量 vy"
                  value={vVec.y}
                  min={-4}
                  max={4}
                  step={0.1}
                  color={PALETTE.vecBlue}
                  onChange={(y) => setVVec((p) => ({ ...p, y }))}
                />
                <div className="h-px bg-[#EFEAE0]" />
                <WarmSlider
                  label="参考方向 ux"
                  value={uVec.x}
                  min={-4}
                  max={4}
                  step={0.1}
                  color={PALETTE.jHat}
                  onChange={(x) => {
                    if (Math.hypot(x, uVec.y) >= 0.35) setUVec((p) => ({ ...p, x }))
                  }}
                />
                <WarmSlider
                  label="参考方向 uy"
                  value={uVec.y}
                  min={-4}
                  max={4}
                  step={0.1}
                  color={PALETTE.jHat}
                  onChange={(y) => {
                    if (Math.hypot(uVec.x, y) >= 0.35) setUVec((p) => ({ ...p, y }))
                  }}
                />
              </div>
            </div>
          ) : (
            <div className="space-y-3.5">
              <div className="space-y-1.5">
                <div className="flex items-center gap-1.5 text-xs font-bold text-[#57534E]">
                  <Sparkles className="h-3.5 w-3.5 text-[#7C3AED]" />
                  <span>试试快捷语义查询</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {RADAR_PRESETS.map((preset) => (
                    <button
                      key={preset.label}
                      onClick={() => animateRadarPreset(preset.vec)}
                      className="rounded-lg border border-[#DDD6FE] bg-[#F5F3FF] px-2.5 py-1 text-xs font-bold text-[#6D28D9] transition hover:bg-[#EDE9FE] cursor-pointer"
                    >
                      “{preset.label}”
                    </button>
                  ))}
                </div>
              </div>
              {renderTop4Chart()}
            </div>
          )}
        </div>
      }
      formulaContent={
        <div className="space-y-2.5">
          <p className="text-xs text-[#57534E]">
            点积既可以用坐标直接相乘相加，也等价于“两箭头长度 × 夹角余弦”：
          </p>
          <MathFormula
            block
            tex="\textcolor{#16A34A}{\vec{u}} \cdot \textcolor{#2563EB}{\vec{v}} = \textcolor{#16A34A}{u_x}\textcolor{#2563EB}{v_x} + \textcolor{#16A34A}{u_y}\textcolor{#2563EB}{v_y} = \|\textcolor{#16A34A}{\vec{u}}\|\,\|\textcolor{#2563EB}{\vec{v}}\|\cos\theta"
          />
          <p className="text-xs text-[#57534E]">
            把长度除掉，就得到只看方向默契度、不受长短干扰的<strong>余弦相似度</strong>：
          </p>
          <MathFormula
            block
            tex="\cos\theta = \frac{\textcolor{#16A34A}{\vec{u}} \cdot \textcolor{#2563EB}{\vec{v}}}{\|\textcolor{#16A34A}{\vec{u}}\|\,\|\textcolor{#2563EB}{\vec{v}}\|} \in [-1,\, 1]"
          />
        </div>
      }
      applicationNote={
        <p>
          <strong>大模型 Embedding 语义检索</strong>把每段文字映射成上千维向量，通过余弦相似度毫秒级召回最相关内容；
          <strong>推荐系统</strong>用用户兴趣向量与商品向量的点积预测点击意愿；
          <strong>3D 游戏光照（Lambert 漫反射）</strong>则用物体表面法线与光线方向的点积实时计算明暗阴影。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={4.5}
          handles={handles}
          onDragHandle={handleDrag}
          onPointerWorld={isRadarCanvas ? handlePointerWorld : undefined}
          render={renderCanvas}
          overlay={canvasOverlay}
          hint={
            isRadarCanvas
              ? '拖动蓝色「查询探针」或在星空图任意位置点击，实时观察余弦相似度排行'
              : mode === 'explore'
                ? '直接拖拽绿色 u 或蓝色 v 的圆点，观察金色阳光影子与点积的同步变化'
                : '拖拽蓝色箭头 v 的圆点完成本关目标'
          }
        />
      }
    />
  )
}
