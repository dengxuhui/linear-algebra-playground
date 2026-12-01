import { applyMat, det, len, type Mat2, type Vec2 } from '../math/vec2'
import { FOX_OUTLINE, FOX_SHAPES, UNIT_SQUARE, type ShapePolygon } from '../math/shapes'

export const PALETTE = {
  paper: '#FFFDF9',
  paperWarm: '#FAF7F0',
  gridMinor: '#EFEAE0',
  gridMajor: '#E2DACB',
  axis: '#8C857B',
  ink: '#1F1D1A',
  inkSoft: '#57534E',
  iHat: '#E85D4A', // Coral red
  jHat: '#16A34A', // Emerald green
  vecBlue: '#2563EB', // Cobalt blue
  gold: '#D97706', // Amber gold
  violet: '#7C3AED', // Violet
  teal: '#0D9488',
  target: '#7C3AED',
  transformedGrid: 'rgba(37, 99, 235, 0.22)',
  transformedAxis: 'rgba(37, 99, 235, 0.46)',
} as const

export interface Viewport {
  width: number
  height: number
  scale: number // pixels per math unit
  originX: number
  originY: number
}

export function createViewport(width: number, height: number, unitsRadius = 5): Viewport {
  const minSide = Math.min(width, height)
  const scale = minSide / (unitsRadius * 2)
  return {
    width,
    height,
    scale,
    originX: width / 2,
    originY: height / 2,
  }
}

export function worldToScreen(vp: Viewport, p: Vec2): Vec2 {
  return {
    x: vp.originX + p.x * vp.scale,
    y: vp.originY - p.y * vp.scale,
  }
}

export function screenToWorld(vp: Viewport, p: Vec2): Vec2 {
  return {
    x: (p.x - vp.originX) / vp.scale,
    y: (vp.originY - p.y) / vp.scale,
  }
}

export function clearPaper(ctx: CanvasRenderingContext2D, vp: Viewport) {
  ctx.fillStyle = PALETTE.paper
  ctx.fillRect(0, 0, vp.width, vp.height)
}

export function drawStaticGrid(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  opts?: { showNumbers?: boolean; range?: number },
) {
  const range = opts?.range ?? Math.ceil(Math.max(vp.width, vp.height) / vp.scale) + 2
  const showNumbers = opts?.showNumbers ?? true

  ctx.save()
  ctx.lineWidth = 1
  for (let i = -range; i <= range; i++) {
    const p1 = worldToScreen(vp, { x: i, y: -range })
    const p2 = worldToScreen(vp, { x: i, y: range })
    ctx.strokeStyle = i === 0 ? PALETTE.axis : PALETTE.gridMinor
    ctx.lineWidth = i === 0 ? 1.6 : 1
    ctx.beginPath()
    ctx.moveTo(p1.x, p1.y)
    ctx.lineTo(p2.x, p2.y)
    ctx.stroke()

    const q1 = worldToScreen(vp, { x: -range, y: i })
    const q2 = worldToScreen(vp, { x: range, y: i })
    ctx.strokeStyle = i === 0 ? PALETTE.axis : PALETTE.gridMinor
    ctx.lineWidth = i === 0 ? 1.6 : 1
    ctx.beginPath()
    ctx.moveTo(q1.x, q1.y)
    ctx.lineTo(q2.x, q2.y)
    ctx.stroke()
  }

  if (showNumbers) {
    ctx.fillStyle = '#9A9287'
    ctx.font = '500 11px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    const maxTick = Math.min(range, 8)
    for (let i = -maxTick; i <= maxTick; i++) {
      if (i === 0) continue
      const px = worldToScreen(vp, { x: i, y: 0 })
      if (px.x > 16 && px.x < vp.width - 16) {
        ctx.fillText(String(i), px.x, px.y + 5)
      }
      const py = worldToScreen(vp, { x: 0, y: i })
      if (py.y > 16 && py.y < vp.height - 16) {
        ctx.textAlign = 'right'
        ctx.textBaseline = 'middle'
        ctx.fillText(String(i), py.x - 6, py.y)
        ctx.textAlign = 'center'
        ctx.textBaseline = 'top'
      }
    }
  }
  ctx.restore()
}

export function drawTransformedGrid(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  mat: Mat2,
  opts?: { range?: number; color?: string; axisColor?: string },
) {
  const range = opts?.range ?? 8
  const color = opts?.color ?? PALETTE.transformedGrid
  const axisColor = opts?.axisColor ?? PALETTE.transformedAxis

  ctx.save()
  for (let i = -range; i <= range; i++) {
    const vStart = worldToScreen(vp, applyMat(mat, { x: i, y: -range }))
    const vEnd = worldToScreen(vp, applyMat(mat, { x: i, y: range }))
    ctx.strokeStyle = i === 0 ? axisColor : color
    ctx.lineWidth = i === 0 ? 2 : 1.1
    ctx.beginPath()
    ctx.moveTo(vStart.x, vStart.y)
    ctx.lineTo(vEnd.x, vEnd.y)
    ctx.stroke()

    const hStart = worldToScreen(vp, applyMat(mat, { x: -range, y: i }))
    const hEnd = worldToScreen(vp, applyMat(mat, { x: range, y: i }))
    ctx.strokeStyle = i === 0 ? axisColor : color
    ctx.lineWidth = i === 0 ? 2 : 1.1
    ctx.beginPath()
    ctx.moveTo(hStart.x, hStart.y)
    ctx.lineTo(hEnd.x, hEnd.y)
    ctx.stroke()
  }
  ctx.restore()
}

export function drawPolygon(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  points: Vec2[],
  opts: {
    fill?: string
    stroke?: string
    lineWidth?: number
    dash?: number[]
  },
) {
  if (points.length < 2) return
  ctx.save()
  ctx.beginPath()
  const first = worldToScreen(vp, points[0])
  ctx.moveTo(first.x, first.y)
  for (let i = 1; i < points.length; i++) {
    const p = worldToScreen(vp, points[i])
    ctx.lineTo(p.x, p.y)
  }
  ctx.closePath()
  if (opts.fill) {
    ctx.fillStyle = opts.fill
    ctx.fill()
  }
  if (opts.stroke) {
    ctx.strokeStyle = opts.stroke
    ctx.lineWidth = opts.lineWidth ?? 2
    if (opts.dash) ctx.setLineDash(opts.dash)
    ctx.stroke()
  }
  ctx.restore()
}

export function drawUnitSquareArea(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  mat: Mat2,
  opts?: { showLabel?: boolean; positiveFill?: string; negativeFill?: string },
) {
  const d = det(mat)
  const transformed = UNIT_SQUARE.map((p) => applyMat(mat, p))
  const isNeg = d < -1e-4
  const isZero = Math.abs(d) <= 1e-4
  const fill = isZero
    ? 'rgba(217, 119, 6, 0.25)'
    : isNeg
      ? (opts?.negativeFill ?? 'rgba(232, 93, 74, 0.22)')
      : (opts?.positiveFill ?? 'rgba(22, 163, 74, 0.18)')
  const stroke = isZero ? '#D97706' : isNeg ? '#E85D4A' : '#16A34A'

  drawPolygon(ctx, vp, transformed, {
    fill,
    stroke,
    lineWidth: 2,
    dash: isNeg ? [6, 4] : undefined,
  })

  if (opts?.showLabel) {
    const center = applyMat(mat, { x: 0.5, y: 0.5 })
    const sc = worldToScreen(vp, center)
    ctx.save()
    ctx.font = '700 13px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    const text = isZero ? '面积 = 0' : `det = ${d.toFixed(2).replace(/\.?0+$/, '')}`
    const w = ctx.measureText(text).width + 16
    ctx.fillStyle = 'rgba(255, 253, 249, 0.92)'
    ctx.strokeStyle = stroke
    ctx.lineWidth = 1.5
    roundRect(ctx, sc.x - w / 2, sc.y - 12, w, 24, 999)
    ctx.fill()
    ctx.stroke()
    ctx.fillStyle = stroke
    ctx.fillText(text, sc.x, sc.y + 0.5)
    ctx.restore()
  }
}

export function drawFox(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  mat: Mat2,
  opts?: { alpha?: number; shapes?: ShapePolygon[] },
) {
  const shapes = opts?.shapes ?? FOX_SHAPES
  ctx.save()
  if (opts?.alpha !== undefined) ctx.globalAlpha = opts.alpha
  for (const poly of shapes) {
    const pts = poly.points.map((p) => applyMat(mat, p))
    drawPolygon(ctx, vp, pts, {
      fill: poly.fill,
      stroke: poly.stroke,
      lineWidth: poly.lineWidth ?? 1.2,
    })
  }
  ctx.restore()
}

export function drawFoxTargetOutline(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  mat: Mat2,
  opts?: { color?: string; label?: string },
) {
  const color = opts?.color ?? PALETTE.violet
  const pts = FOX_OUTLINE.map((p) => applyMat(mat, p))
  drawPolygon(ctx, vp, pts, {
    fill: 'rgba(124, 58, 237, 0.08)',
    stroke: color,
    lineWidth: 2.4,
    dash: [7, 5],
  })
  if (opts?.label) {
    const top = worldToScreen(vp, applyMat(mat, { x: 0.5, y: 1.05 }))
    drawPillLabel(ctx, top.x, top.y, opts.label, color, '#FFFDF9')
  }
}

export function drawArrow(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  from: Vec2,
  to: Vec2,
  opts: {
    color: string
    lineWidth?: number
    dashed?: boolean
    headSize?: number
    label?: string
    labelOffset?: Vec2
    handle?: boolean
    active?: boolean
  },
) {
  const a = worldToScreen(vp, from)
  const b = worldToScreen(vp, to)
  const dx = b.x - a.x
  const dy = b.y - a.y
  const pixelLen = Math.hypot(dx, dy)
  const lw = opts.lineWidth ?? 3.2
  const head = opts.headSize ?? 11

  ctx.save()
  ctx.strokeStyle = opts.color
  ctx.fillStyle = opts.color
  ctx.lineWidth = lw
  ctx.lineCap = 'round'
  if (opts.dashed) ctx.setLineDash([6, 5])

  if (pixelLen > 4) {
    const angle = Math.atan2(dy, dx)
    const trim = Math.min(head * 0.72, pixelLen * 0.45)
    ctx.beginPath()
    ctx.moveTo(a.x, a.y)
    ctx.lineTo(b.x - Math.cos(angle) * trim, b.y - Math.sin(angle) * trim)
    ctx.stroke()

    ctx.setLineDash([])
    ctx.beginPath()
    ctx.moveTo(b.x, b.y)
    ctx.lineTo(
      b.x - head * Math.cos(angle - Math.PI / 6.5),
      b.y - head * Math.sin(angle - Math.PI / 6.5),
    )
    ctx.lineTo(
      b.x - head * Math.cos(angle + Math.PI / 6.5),
      b.y - head * Math.sin(angle + Math.PI / 6.5),
    )
    ctx.closePath()
    ctx.fill()
  }

  if (opts.handle) {
    ctx.setLineDash([])
    if (opts.active) {
      ctx.beginPath()
      ctx.arc(b.x, b.y, 17, 0, Math.PI * 2)
      ctx.fillStyle = `${opts.color}22`
      ctx.fill()
    }
    ctx.beginPath()
    ctx.arc(b.x, b.y, opts.active ? 9 : 7.5, 0, Math.PI * 2)
    ctx.fillStyle = '#FFFDF9'
    ctx.fill()
    ctx.lineWidth = 2.8
    ctx.strokeStyle = opts.color
    ctx.stroke()
  }

  if (opts.label) {
    const offset = opts.labelOffset ?? { x: 14, y: -14 }
    const lx = b.x + offset.x
    const ly = b.y + offset.y
    drawPillLabel(ctx, lx, ly, opts.label, opts.color, '#FFFDF9')
  }
  ctx.restore()
}

export function drawPointTarget(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  pos: Vec2,
  opts?: { color?: string; label?: string; hit?: boolean; radius?: number },
) {
  const sc = worldToScreen(vp, pos)
  const color = opts?.hit ? '#16A34A' : (opts?.color ?? PALETTE.gold)
  const r = opts?.radius ?? 14

  ctx.save()
  // Soft pulsing halo
  ctx.beginPath()
  ctx.arc(sc.x, sc.y, r + 6, 0, Math.PI * 2)
  ctx.fillStyle = opts?.hit ? 'rgba(22, 163, 74, 0.16)' : 'rgba(217, 119, 6, 0.16)'
  ctx.fill()

  ctx.beginPath()
  ctx.arc(sc.x, sc.y, r, 0, Math.PI * 2)
  ctx.strokeStyle = color
  ctx.lineWidth = 2.4
  ctx.setLineDash([4, 3])
  ctx.stroke()

  ctx.setLineDash([])
  ctx.beginPath()
  ctx.arc(sc.x, sc.y, 4.5, 0, Math.PI * 2)
  ctx.fillStyle = color
  ctx.fill()

  if (opts?.label) {
    drawPillLabel(ctx, sc.x, sc.y - r - 15, opts.label, color, '#FFFDF9')
  }
  ctx.restore()
}

export function drawLineThroughOrigin(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  dir: Vec2,
  opts: { color: string; lineWidth?: number; dash?: number[]; alpha?: number },
) {
  const l = len(dir)
  if (l < 1e-6) return
  const ux = dir.x / l
  const uy = dir.y / l
  const span = Math.max(vp.width, vp.height) / vp.scale + 4
  const p1 = worldToScreen(vp, { x: -ux * span, y: -uy * span })
  const p2 = worldToScreen(vp, { x: ux * span, y: uy * span })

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

export function drawOriginDot(ctx: CanvasRenderingContext2D, vp: Viewport) {
  const o = worldToScreen(vp, { x: 0, y: 0 })
  ctx.save()
  ctx.beginPath()
  ctx.arc(o.x, o.y, 4.2, 0, Math.PI * 2)
  ctx.fillStyle = PALETTE.ink
  ctx.fill()
  ctx.restore()
}

export function drawPillLabel(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  text: string,
  color: string,
  bg = '#FFFDF9',
) {
  ctx.save()
  ctx.font = '700 12px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif'
  const w = ctx.measureText(text).width + 14
  const h = 22
  ctx.fillStyle = bg
  ctx.strokeStyle = color
  ctx.lineWidth = 1.5
  roundRect(ctx, cx - w / 2, cy - h / 2, w, h, 999)
  ctx.fill()
  ctx.stroke()
  ctx.fillStyle = color
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, cx, cy + 0.5)
  ctx.restore()
}

export function drawCircle(
  ctx: CanvasRenderingContext2D,
  vp: Viewport,
  center: Vec2,
  radiusWorld: number,
  opts: { fill?: string; stroke?: string; lineWidth?: number; dash?: number[] },
) {
  const sc = worldToScreen(vp, center)
  ctx.save()
  ctx.beginPath()
  ctx.arc(sc.x, sc.y, radiusWorld * vp.scale, 0, Math.PI * 2)
  if (opts.fill) {
    ctx.fillStyle = opts.fill
    ctx.fill()
  }
  if (opts.stroke) {
    ctx.strokeStyle = opts.stroke
    ctx.lineWidth = opts.lineWidth ?? 1.8
    if (opts.dash) ctx.setLineDash(opts.dash)
    ctx.stroke()
  }
  ctx.restore()
}

export function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  const radius = Math.min(r, w / 2, h / 2)
  ctx.beginPath()
  ctx.moveTo(x + radius, y)
  ctx.arcTo(x + w, y, x + w, y + h, radius)
  ctx.arcTo(x + w, y + h, x, y + h, radius)
  ctx.arcTo(x, y + h, x, y, radius)
  ctx.arcTo(x, y, x + w, y, radius)
  ctx.closePath()
}
