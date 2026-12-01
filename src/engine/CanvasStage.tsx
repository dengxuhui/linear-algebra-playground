import React, { useEffect, useRef, useState } from 'react'
import { type Vec2 } from '../math/vec2'
import { createViewport, screenToWorld, worldToScreen, type Viewport } from './draw'

export interface DragHandle {
  id: string
  pos: Vec2
  hitRadiusPx?: number
}

interface CanvasStageProps {
  /** Radius in math units from origin to nearest edge */
  unitsRadius?: number
  /** Draggable handles in world coordinates */
  handles?: DragHandle[]
  /** Called while user drags a handle */
  onDragHandle?: (id: string, worldPos: Vec2) => void
  /** Called when user clicks or drags anywhere without handles */
  onPointerWorld?: (worldPos: Vec2, isDragging: boolean) => void
  /** Render callback called on every state/resize change */
  render: (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => void
  /** Optional React overlay pinned inside the canvas frame (e.g. live matrix badge) */
  overlay?: React.ReactNode
  /** Optional bottom hint text inside canvas */
  hint?: string
  className?: string
}

export const CanvasStage: React.FC<CanvasStageProps> = ({
  unitsRadius = 4.6,
  handles = [],
  onDragHandle,
  onPointerWorld,
  render,
  overlay,
  hint,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [size, setSize] = useState({ width: 640, height: 520 })
  const [activeId, setActiveId] = useState<string | null>(null)
  const [hoverId, setHoverId] = useState<string | null>(null)
  const draggingIdRef = useRef<string | null>(null)
  const freeDragRef = useRef(false)

  // Observe container inner content box for crisp Retina rendering without resize feedback loops
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const update = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (w > 10 && h > 10) {
        setSize((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }))
      }
    }
    update()
    const obs = new ResizeObserver(update)
    obs.observe(el)
    return () => obs.disconnect()
  }, [])

  // Draw on canvas whenever size, render callback, or active handle changes
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const dpr = window.devicePixelRatio || 1
    canvas.width = Math.floor(size.width * dpr)
    canvas.height = Math.floor(size.height * dpr)
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    const vp = createViewport(size.width, size.height, unitsRadius)
    render(ctx, vp, activeId ?? hoverId)
  }, [size, unitsRadius, render, activeId, hoverId])

  const getLocalPoint = (e: React.PointerEvent<HTMLCanvasElement>): Vec2 => {
    const rect = e.currentTarget.getBoundingClientRect()
    return { x: e.clientX - rect.left, y: e.clientY - rect.top }
  }

  const findHitHandle = (screenPt: Vec2, vp: Viewport): string | null => {
    let bestId: string | null = null
    let bestDist = Infinity
    for (const h of handles) {
      const sc = worldToScreen(vp, h.pos)
      const d = Math.hypot(sc.x - screenPt.x, sc.y - screenPt.y)
      const threshold = h.hitRadiusPx ?? 26
      if (d <= threshold && d < bestDist) {
        bestDist = d
        bestId = h.id
      }
    }
    return bestId
  }

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const vp = createViewport(size.width, size.height, unitsRadius)
    const sc = getLocalPoint(e)
    const hit = findHitHandle(sc, vp)
    if (hit && onDragHandle) {
      draggingIdRef.current = hit
      setActiveId(hit)
      e.currentTarget.setPointerCapture(e.pointerId)
      return
    }
    if (onPointerWorld) {
      freeDragRef.current = true
      e.currentTarget.setPointerCapture(e.pointerId)
      onPointerWorld(screenToWorld(vp, sc), true)
    }
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const vp = createViewport(size.width, size.height, unitsRadius)
    const sc = getLocalPoint(e)
    if (draggingIdRef.current && onDragHandle) {
      const w = screenToWorld(vp, sc)
      onDragHandle(draggingIdRef.current, w)
      return
    }
    if (freeDragRef.current && onPointerWorld) {
      onPointerWorld(screenToWorld(vp, sc), true)
      return
    }
    const hit = findHitHandle(sc, vp)
    if (hit !== hoverId) setHoverId(hit)
  }

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingIdRef.current) {
      draggingIdRef.current = null
      setActiveId(null)
    }
    if (freeDragRef.current) {
      freeDragRef.current = false
    }
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
  }

  const cursorClass = activeId
    ? 'cursor-grabbing'
    : hoverId
      ? 'cursor-grab'
      : onPointerWorld
        ? 'cursor-crosshair'
        : 'cursor-default'

  return (
    <div
      ref={containerRef}
      className={`relative w-full min-w-0 flex-1 h-full min-h-[380px] rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] shadow-[0_6px_28px_rgba(31,29,26,0.06)] overflow-hidden select-none ${className}`}
    >
      <canvas
        ref={canvasRef}
        style={{ touchAction: 'none' }}
        className={`absolute inset-0 block w-full h-full ${cursorClass}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => {
          if (!draggingIdRef.current) setHoverId(null)
        }}
      />
      {overlay && (
        <div className="pointer-events-none absolute top-3.5 left-3.5 right-3.5 flex flex-wrap items-start justify-between gap-2">
          {overlay}
        </div>
      )}
      {hint && (
        <div className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full border border-[#E6DFD3] bg-[#FFFDF9]/92 px-3.5 py-1 text-xs font-medium text-[#57534E] shadow-sm backdrop-blur-xs whitespace-nowrap">
          {hint}
        </div>
      )}
    </div>
  )
}
