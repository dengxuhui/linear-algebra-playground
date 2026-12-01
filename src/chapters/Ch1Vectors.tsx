import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, Compass, Sparkles, Unlock } from 'lucide-react'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { VectorBadge } from '../components/MatrixBadge'
import { WarmSlider } from '../components/WarmSlider'
import { CanvasStage, type DragHandle } from '../engine/CanvasStage'
import {
  PALETTE,
  clearPaper,
  drawArrow,
  drawLineThroughOrigin,
  drawOriginDot,
  drawPointTarget,
  drawPolygon,
  drawStaticGrid,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  add,
  clamp,
  cross,
  dist,
  fmtNum,
  len,
  lerp,
  lerpVec,
  scale,
  snapVecIfClose,
  type Vec2,
} from '../math/vec2'

interface Ch1VectorsProps {
  onNavigate: (route: string) => void
}

interface VectorSceneState {
  u: Vec2
  v: Vec2
  a: number
  b: number
}

const EXPLORE_INITIAL: VectorSceneState = {
  u: { x: 1, y: 0 },
  v: { x: 0, y: 1 },
  a: 2,
  b: 1,
}

const LEVEL1_INITIAL: VectorSceneState = {
  u: { x: 1, y: 0 },
  v: { x: 0, y: 1 },
  a: 1,
  b: 1,
}
const LEVEL1_TARGET: Vec2 = { x: 3, y: -2 }

const LEVEL2_INITIAL: VectorSceneState = {
  u: { x: 2, y: 1 },
  v: { x: -1, y: 1 },
  a: 0.5,
  b: 0.5,
}
const LEVEL2_TARGET: Vec2 = { x: 3, y: 3 }

const LEVEL3_INITIAL: VectorSceneState = {
  u: { x: 1, y: 0.5 },
  v: { x: 2, y: 1 },
  a: 1,
  b: 0,
}
const LEVEL3_TARGET: Vec2 = { x: -1, y: 3 }

const EXPLORE_PRESETS: Array<{
  label: string
  u: Vec2
  v: Vec2
  a: number
  b: number
}> = [
  {
    label: '标准东西/南北',
    u: { x: 1, y: 0 },
    v: { x: 0, y: 1 },
    a: 2,
    b: 1,
  },
  {
    label: '斜交地铁线 (2,1) & (-1,1)',
    u: { x: 2, y: 1 },
    v: { x: -1, y: 1 },
    a: 1.5,
    b: 1,
  },
  {
    label: '共线塌缩 (1,0.5) & (2,1)',
    u: { x: 1, y: 0.5 },
    v: { x: 2, y: 1 },
    a: 1,
    b: 0.5,
  },
]

function easeOutCubic(t: number): number {
  return 1 - (1 - t) ** 3
}

export const Ch1Vectors: React.FC<Ch1VectorsProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  const [exploreState, setExploreState] = useState<VectorSceneState>(EXPLORE_INITIAL)
  const [level1State, setLevel1State] = useState<VectorSceneState>(LEVEL1_INITIAL)
  const [level2State, setLevel2State] = useState<VectorSceneState>(LEVEL2_INITIAL)
  const [level3State, setLevel3State] = useState<VectorSceneState>(LEVEL3_INITIAL)

  const animFrameRef = useRef<number | null>(null)

  const cancelAnimation = useCallback(() => {
    if (animFrameRef.current !== null) {
      cancelAnimationFrame(animFrameRef.current)
      animFrameRef.current = null
    }
  }, [])

  useEffect(() => {
    return () => cancelAnimation()
  }, [cancelAnimation])

  const animateExploreTo = useCallback(
    (target: VectorSceneState) => {
      cancelAnimation()
      const start = exploreState
      const startTime = performance.now()
      const duration = 320

      const step = (now: number) => {
        const rawT = Math.min(1, (now - startTime) / duration)
        const t = easeOutCubic(rawT)
        setExploreState({
          u: lerpVec(start.u, target.u, t),
          v: lerpVec(start.v, target.v, t),
          a: lerp(start.a, target.a, t),
          b: lerp(start.b, target.b, t),
        })
        if (rawT < 1) {
          animFrameRef.current = requestAnimationFrame(step)
        } else {
          animFrameRef.current = null
        }
      }
      animFrameRef.current = requestAnimationFrame(step)
    },
    [cancelAnimation, exploreState],
  )

  const currentState =
    mode === 'explore'
      ? exploreState
      : mode === 'level1'
        ? level1State
        : mode === 'level2'
          ? level2State
          : level3State

  const { u, v, a, b } = currentState
  const au = useMemo(() => scale(u, a), [u, a])
  const bv = useMemo(() => scale(v, b), [v, b])
  const w = useMemo(() => add(au, bv), [au, bv])

  const crossVal = cross(u, v)
  const isCollinear = Math.abs(crossVal) < 0.15

  // Level solved states
  const l1W = add(scale(level1State.u, level1State.a), scale(level1State.v, level1State.b))
  const l1Solved = dist(l1W, LEVEL1_TARGET) < 0.22

  const l2W = add(scale(level2State.u, level2State.a), scale(level2State.v, level2State.b))
  const l2Solved = dist(l2W, LEVEL2_TARGET) < 0.22

  const l3W = add(scale(level3State.u, level3State.a), scale(level3State.v, level3State.b))
  const l3Collinear = Math.abs(cross(level3State.u, level3State.v)) < 0.15
  const l3Solved = !l3Collinear && dist(l3W, LEVEL3_TARGET) < 0.25

  const activeTarget =
    mode === 'level1'
      ? LEVEL1_TARGET
      : mode === 'level2'
        ? LEVEL2_TARGET
        : mode === 'level3'
          ? LEVEL3_TARGET
          : null

  const activeTargetHit =
    mode === 'level1'
      ? l1Solved
      : mode === 'level2'
        ? l2Solved
        : mode === 'level3'
          ? l3Solved
          : false

  const handles: DragHandle[] = useMemo(() => {
    if (mode === 'explore') {
      return [
        { id: 'u', pos: exploreState.u },
        { id: 'v', pos: exploreState.v },
      ]
    }
    if (mode === 'level3') {
      return [{ id: 'v', pos: level3State.v }]
    }
    return []
  }, [mode, exploreState.u, exploreState.v, level3State.v])

  const handleDragHandle = useCallback(
    (id: string, worldPos: Vec2) => {
      cancelAnimation()
      const clamped: Vec2 = {
        x: clamp(worldPos.x, -4.2, 4.2),
        y: clamp(worldPos.y, -4.2, 4.2),
      }
      const snapped = snapVecIfClose(clamped, 0.5, 0.12)

      if (mode === 'explore') {
        setExploreState((prev) => ({
          ...prev,
          [id]: snapped,
        }))
      } else if (mode === 'level3' && id === 'v') {
        setLevel3State((prev) => ({
          ...prev,
          v: snapped,
        }))
      }
    },
    [cancelAnimation, mode],
  )

  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp)

      // Highlight 1D collapse line when u & v are collinear
      if (isCollinear) {
        const dir = len(u) > 0.08 ? u : len(v) > 0.08 ? v : { x: 1, y: 0 }
        drawLineThroughOrigin(ctx, vp, dir, {
          color: PALETTE.gold,
          lineWidth: 18,
          alpha: 0.14,
        })
        drawLineThroughOrigin(ctx, vp, dir, {
          color: PALETTE.gold,
          lineWidth: 2.4,
          dash: [8, 6],
          alpha: 0.9,
        })
      }

      // Light dashed parallelogram (only when u and v span 2D and both steps are non-zero)
      if (!isCollinear && Math.abs(a) > 0.04 && Math.abs(b) > 0.04) {
        drawPolygon(ctx, vp, [{ x: 0, y: 0 }, au, w, bv], {
          fill: 'rgba(37, 99, 235, 0.06)',
          stroke: 'rgba(37, 99, 235, 0.25)',
          lineWidth: 1.4,
          dash: [5, 5],
        })
      }

      // Head-to-tail walking path: 0 -> a*u -> a*u + b*v
      if (len(au) > 0.08) {
        drawArrow(ctx, vp, { x: 0, y: 0 }, au, {
          color: 'rgba(232, 93, 74, 0.62)',
          lineWidth: 2.3,
          dashed: true,
          headSize: 9,
        })
      }

      if (len(bv) > 0.08) {
        drawArrow(ctx, vp, au, w, {
          color: 'rgba(22, 163, 74, 0.68)',
          lineWidth: 2.3,
          dashed: true,
          headSize: 9,
        })
      }

      // Intermediate transfer station dot at a*u
      if (len(au) > 0.12 && len(bv) > 0.12) {
        const midSc = worldToScreen(vp, au)
        ctx.save()
        ctx.beginPath()
        ctx.arc(midSc.x, midSc.y, 4.5, 0, Math.PI * 2)
        ctx.fillStyle = '#FFFDF9'
        ctx.fill()
        ctx.lineWidth = 2
        ctx.strokeStyle = PALETTE.iHat
        ctx.stroke()
        ctx.restore()
      }

      // Target treasure point in level modes
      if (activeTarget) {
        drawPointTarget(ctx, vp, activeTarget, {
          color: PALETTE.gold,
          hit: activeTargetHit,
          label: activeTargetHit
            ? '找到宝藏！'
            : `宝藏 (${fmtNum(activeTarget.x, 1)}, ${fmtNum(activeTarget.y, 1)})`,
        })
      }

      // Solid basis vectors u (coral red) and v (emerald green)
      const uDraggable = mode === 'explore'
      const vDraggable = mode === 'explore' || mode === 'level3'

      drawArrow(ctx, vp, { x: 0, y: 0 }, u, {
        color: PALETTE.iHat,
        lineWidth: 3.4,
        label: 'u',
        labelOffset: { x: 14, y: 14 },
        handle: uDraggable,
        active: activeHandleId === 'u',
      })

      drawArrow(ctx, vp, { x: 0, y: 0 }, v, {
        color: PALETTE.jHat,
        lineWidth: 3.4,
        label: 'v',
        labelOffset: { x: -16, y: -14 },
        handle: vDraggable,
        active: activeHandleId === 'v',
      })

      // Prominent cobalt blue composite vector w = a*u + b*v
      drawArrow(ctx, vp, { x: 0, y: 0 }, w, {
        color: PALETTE.vecBlue,
        lineWidth: 4.2,
        headSize: 13,
        label: `w (${fmtNum(w.x, 1)}, ${fmtNum(w.y, 1)})`,
        labelOffset: { x: 18, y: -18 },
      })

      drawOriginDot(ctx, vp)
    },
    [isCollinear, u, v, a, b, au, bv, w, activeTarget, activeTargetHit, mode],
  )

  const liveTex = useMemo(() => {
    const aStr = fmtNum(a, 1)
    const bSign = b >= 0 ? '+' : '-'
    const bAbs = fmtNum(Math.abs(b), 1)
    return `\\textcolor{#2563EB}{\\begin{bmatrix} ${fmtNum(w.x, 2)} \\\\ ${fmtNum(w.y, 2)} \\end{bmatrix}} = ${aStr}\\textcolor{#E85D4A}{\\begin{bmatrix} ${fmtNum(u.x, 2)} \\\\ ${fmtNum(u.y, 2)} \\end{bmatrix}} ${bSign} ${bAbs}\\textcolor{#16A34A}{\\begin{bmatrix} ${fmtNum(v.x, 2)} \\\\ ${fmtNum(v.y, 2)} \\end{bmatrix}}`
  }, [a, b, u, v, w])

  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch1-1',
      badge: '热身关',
      title: '标准指令寻宝',
      goal: '当前使用标准东西/南北线路 u=(1,0)、v=(0,1)。调整步数滑块 a 与 b，让蓝色合成箭头 w 精准停在金色宝藏点 (3, -2) 上！',
      hint: '东西方向 u=(1,0) 负责左右，向东走 3 步（a = 3）；南北方向 v=(0,1) 负责上下，向南退 2 步（b = -2）。',
      successText: '漂亮！坐标 (3, -2) 的本质就是：沿 u 走 3 步，再沿 v 倒退 2 步。',
      isSolved: l1Solved,
      onReset: () => setLevel1State(LEVEL1_INITIAL),
      controls: (
        <div className="space-y-3.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">当前距离宝藏</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l1Solved ? '#DCFCE7' : '#FEF3C7',
                color: l1Solved ? '#15803D' : '#B45309',
              }}
            >
              {l1Solved ? '已命中 ✓' : `${fmtNum(dist(l1W, LEVEL1_TARGET), 2)} 格`}
            </span>
          </div>
          <WarmSlider
            label={
              <span>
                1 号线步数 <span className="text-[#E85D4A]">a</span>（沿 u = (1, 0)）
              </span>
            }
            value={level1State.a}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.iHat}
            onChange={(val) => setLevel1State((prev) => ({ ...prev, a: val }))}
          />
          <WarmSlider
            label={
              <span>
                2 号线步数 <span className="text-[#16A34A]">b</span>（沿 v = (0, 1)）
              </span>
            }
            value={level1State.b}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.jHat}
            onChange={(val) => setLevel1State((prev) => ({ ...prev, b: val }))}
          />
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch1-2',
      badge: '实操关',
      title: '斜交地铁组合',
      goal: '城市地铁不一定要正南正北！现在 1 号线指向 u=(2,1)，2 号线指向 v=(-1,1)。通过组合步数 a 和 b，把蓝色终点送到 (3, 3) 吧！',
      hint: '试试先沿红线走 2 步（a = 2）到达 (4, 2)，再沿绿线走 1 步（b = 1）就能刚好拐到 (3, 3)！',
      successText: '太棒了！哪怕两条路线斜着交错，只要不共线，它们照样能像新坐标系一样覆盖全城！',
      isSolved: l2Solved,
      onReset: () => setLevel2State(LEVEL2_INITIAL),
      controls: (
        <div className="space-y-3.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">当前距离宝藏</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l2Solved ? '#DCFCE7' : '#FEF3C7',
                color: l2Solved ? '#15803D' : '#B45309',
              }}
            >
              {l2Solved ? '已命中 ✓' : `${fmtNum(dist(l2W, LEVEL2_TARGET), 2)} 格`}
            </span>
          </div>
          <WarmSlider
            label={
              <span>
                斜向 1 号线步数 <span className="text-[#E85D4A]">a</span>（u = (2, 1)）
              </span>
            }
            value={level2State.a}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.iHat}
            onChange={(val) => setLevel2State((prev) => ({ ...prev, a: val }))}
          />
          <WarmSlider
            label={
              <span>
                斜向 2 号线步数 <span className="text-[#16A34A]">b</span>（v = (-1, 1)）
              </span>
            }
            value={level2State.b}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.jHat}
            onChange={(val) => setLevel2State((prev) => ({ ...prev, b: val }))}
          />
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch1-3',
      badge: '脑洞关',
      title: '冲破线性相关困局',
      goal: '糟糕！u=(1,0.5) 和 v=(2,1) 指向完全同一条直线，不管怎么调 a、b 都碰不到线外的宝藏 (-1, 3)。在右侧画布拖拽绿色箭头 v 打破共线，再调步数拿到宝藏！',
      hint: '先把画布上的绿色圆形手柄 v 拖离橙色虚线（比如拖到 (-1, 2) 或 (0, 2)），二维平面立即解锁！然后再调节 a 和 b 对准 (-1, 3)（如果 v=(0, 2)，则 a=-1, b=1.75 即可命中）。',
      successText: '恭喜破局！你亲手把“线性相关”变成了“线性无关”，把 1 维轨道瞬间拓展成了整个 2 维平面！',
      isSolved: l3Solved,
      onReset: () => setLevel3State(LEVEL3_INITIAL),
      controls: (
        <div className="space-y-3.5">
          {/* Live Linear Independence Status Pill */}
          <div
            className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-bold ${
              l3Collinear
                ? 'border-[#FCD34D] bg-[#FFFBEB] text-[#B45309]'
                : 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
            }`}
          >
            {l3Collinear ? (
              <>
                <AlertTriangle className="h-4 w-4 shrink-0 text-[#D97706]" />
                <span>当前状态：线性相关（被困在 1 维直线上，请拖拽绿色 v！）</span>
              </>
            ) : (
              <>
                <Unlock className="h-4 w-4 shrink-0 text-[#16A34A]" />
                <span>当前状态：线性无关（二维平面已解锁！调滑块抓宝藏）</span>
              </>
            )}
          </div>

          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">当前距离宝藏 (-1, 3)</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l3Solved ? '#DCFCE7' : '#FEF3C7',
                color: l3Solved ? '#15803D' : '#B45309',
              }}
            >
              {l3Solved ? '已命中 ✓' : `${fmtNum(dist(l3W, LEVEL3_TARGET), 2)} 格`}
            </span>
          </div>

          <WarmSlider
            label={
              <span>
                1 号线步数 <span className="text-[#E85D4A]">a</span>（固定 u = (1, 0.5)）
              </span>
            }
            value={level3State.a}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.iHat}
            onChange={(val) => setLevel3State((prev) => ({ ...prev, a: val }))}
          />
          <WarmSlider
            label={
              <span>
                2 号线步数 <span className="text-[#16A34A]">b</span>（当前 v = ({fmtNum(level3State.v.x, 1)},{' '}
                {fmtNum(level3State.v.y, 1)})）
              </span>
            }
            value={level3State.b}
            min={-4}
            max={4}
            step={0.1}
            color={PALETTE.jHat}
            onChange={(val) => setLevel3State((prev) => ({ ...prev, b: val }))}
          />
        </div>
      ),
    },
  ]

  const canvasHint =
    mode === 'explore'
      ? '拖拽红色 u 或绿色 v 的圆形手柄改变线路方向（自动轻吸附 0.5 网格）'
      : mode === 'level3'
        ? '直接拖拽绿色箭头 v 打破共线困局，再微调左侧步数滑块'
        : '调节左侧 a、b 步数滑块，观察虚线折步路径如何拼出蓝色合成向量'

  return (
    <ChapterLayout
      chapterId={1}
      mode={mode}
      onModeChange={(nextMode) => {
        cancelAnimation()
        setMode(nextMode)
      }}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            把二维平面想象成一座大城市，红色箭头 <strong className="text-[#E85D4A]">u</strong>{' '}
            和绿色箭头 <strong className="text-[#16A34A]">v</strong> 是两条基础地铁线路的“单步指令”。
          </p>
          <p>
            只要决定沿红线走 <strong>a</strong> 步、再换乘绿线走 <strong>b</strong> 步，就能拼接出蓝色终点{' '}
            <strong className="text-[#2563EB]">w</strong>。但如果两条线路意外修在了同一条直线上，你就再也去不了线外的任何地方！
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-4">
          <div className="space-y-3">
            <WarmSlider
              label={
                <span>
                  沿 <span className="text-[#E85D4A]">u</span> 走的步数 a
                </span>
              }
              value={exploreState.a}
              min={-3}
              max={3}
              step={0.1}
              color={PALETTE.iHat}
              onChange={(val) => {
                cancelAnimation()
                setExploreState((prev) => ({ ...prev, a: val }))
              }}
            />
            <WarmSlider
              label={
                <span>
                  沿 <span className="text-[#16A34A]">v</span> 走的步数 b
                </span>
              }
              value={exploreState.b}
              min={-3}
              max={3}
              step={0.1}
              color={PALETTE.jHat}
              onChange={(val) => {
                cancelAnimation()
                setExploreState((prev) => ({ ...prev, b: val }))
              }}
            />
          </div>

          <div className="space-y-1.5 pt-1 border-t border-[#EFEAE0]">
            <div className="flex items-center gap-1.5 text-[11px] font-bold text-[#8B857C]">
              <Compass className="h-3.5 w-3.5" />
              <span>一键切换地铁线路预设</span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {EXPLORE_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  onClick={() =>
                    animateExploreTo({
                      u: preset.u,
                      v: preset.v,
                      a: preset.a,
                      b: preset.b,
                    })
                  }
                  className="rounded-xl border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1.5 text-xs font-semibold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#F2ECE0] active:scale-[0.98] cursor-pointer"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      }
      formulaContent={
        <div className="space-y-2.5">
          <p className="text-xs text-[#57534E]">
            把两条基向量按倍数相加，称为<strong>线性组合（Linear Combination）</strong>：
          </p>
          <MathFormula
            block
            tex="\textcolor{#2563EB}{\vec{w}} = a\textcolor{#E85D4A}{\vec{u}} + b\textcolor{#16A34A}{\vec{v}}"
          />
          <p className="text-xs text-[#57534E]">当前画布实时数值代入：</p>
          <MathFormula block tex={liveTex} />
          <div className="rounded-xl bg-[#FAF7F0] p-3 text-xs leading-relaxed text-[#57534E] space-y-1.5">
            <p>
              <Sparkles className="mr-1 inline h-3.5 w-3.5 text-[#D97706]" />
              <strong>张成空间（Span）：</strong>所有可能的步数 <MathFormula tex="(a, b)" /> 能抵达的全部地点集合。
            </p>
            <p>
              • 当 <MathFormula tex="\vec{u}, \vec{v}" /> 不共线（<strong>线性无关</strong>）时，它们张成整个二维平面；
              <br />• 当它们共线（<strong>线性相关</strong>）时，其中一根只是另一根的“冗余翻倍”，张成空间塌缩成一条直线！
            </p>
          </div>
        </div>
      }
      applicationNote={
        <p>
          <strong>游戏摇杆位移合成</strong>（左右轴与前后轴的线性叠加）、屏幕像素的{' '}
          <strong>RGB 色彩空间调色</strong>（用红绿蓝三根基向量混合出千万种颜色），以及全向轮
          <strong>机器人平面导航</strong>，底层都在实时计算向量的线性组合。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={4.6}
          handles={handles}
          onDragHandle={handleDragHandle}
          render={renderCanvas}
          hint={canvasHint}
          overlay={
            <>
              <div className="flex flex-wrap items-center gap-2">
                <VectorBadge vec={u} label="u" color={PALETTE.iHat} />
                <VectorBadge vec={v} label="v" color={PALETTE.jHat} />
                <VectorBadge vec={w} label="w" color={PALETTE.vecBlue} />
              </div>

              <div className="flex flex-col items-end gap-1.5">
                <div className="pointer-events-auto inline-flex items-center gap-1 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3 py-1.5 font-mono text-xs font-bold shadow-sm backdrop-blur-xs tabular-nums">
                  <span style={{ color: PALETTE.iHat }}>{fmtNum(a, 1)}·u</span>
                  <span className="text-[#8B857C]">{b >= 0 ? '+' : '−'}</span>
                  <span style={{ color: PALETTE.jHat }}>{fmtNum(Math.abs(b), 1)}·v</span>
                  <span className="text-[#8B857C]">=</span>
                  <span style={{ color: PALETTE.vecBlue }}>
                    ({fmtNum(w.x, 1)}, {fmtNum(w.y, 1)})
                  </span>
                </div>

                {isCollinear && (
                  <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border border-[#FCD34D] bg-[#FFFBEB]/96 px-3 py-1.5 text-xs font-extrabold text-[#B45309] shadow-sm animate-pop-in">
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[#D97706]" />
                    <span>两根方向共线：只能沿这条线移动！</span>
                  </div>
                )}
              </div>
            </>
          }
        />
      }
    />
  )
}
