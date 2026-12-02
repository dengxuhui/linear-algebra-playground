import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Sparkles, Wand2 } from 'lucide-react'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { MatrixBadge } from '../components/MatrixBadge'
import { WarmSlider } from '../components/WarmSlider'
import { CanvasStage, type DragHandle } from '../engine/CanvasStage'
import {
  PALETTE,
  clearPaper,
  drawArrow,
  drawFox,
  drawFoxTargetOutline,
  drawOriginDot,
  drawStaticGrid,
  drawTransformedGrid,
  drawUnitSquareArea,
  type Viewport,
} from '../engine/draw'
import {
  IDENTITY_MAT,
  clamp,
  det,
  fmtNum,
  lerpMat,
  matBasis,
  matDist,
  snapVecIfClose,
  type Mat2,
  type Vec2,
} from '../math/vec2'

interface Ch2TransformProps {
  onNavigate: (route: string) => void
}

const EXPLORE_PRESETS: Array<{ label: string; mat: Mat2 }> = [
  { label: '还原单位阵', mat: { a: 1, b: 0, c: 0, d: 1 } },
  { label: '放大 1.8x', mat: { a: 1.8, b: 0, c: 0, d: 1.8 } },
  { label: '逆时针 90°', mat: { a: 0, b: 1, c: -1, d: 0 } },
  { label: '水平错切', mat: { a: 1, b: 0, c: 1, d: 1 } },
  { label: '左右镜像', mat: { a: -1, b: 0, c: 0, d: 1 } },
  { label: '降维压扁', mat: { a: 1.5, b: 0.75, c: 1, d: 0.5 } },
]

const LEVEL1_TARGET: Mat2 = { a: 2, b: 0, c: 0, d: 1.5 }
const LEVEL2_TARGET: Mat2 = { a: 0, b: 1, c: -1, d: 1 }
const LEVEL3_TARGET: Mat2 = { a: -1.5, b: 0, c: 0, d: 1.5 }

const SOLVE_TOLERANCE = 0.18

function easeOutCubic(t: number): number {
  return 1 - (1 - t) ** 3
}

export const Ch2Transform: React.FC<Ch2TransformProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  const [exploreMat, setExploreMat] = useState<Mat2>(IDENTITY_MAT)
  const [level1Mat, setLevel1Mat] = useState<Mat2>(IDENTITY_MAT)
  const [level2Mat, setLevel2Mat] = useState<Mat2>(IDENTITY_MAT)
  const [level3Mat, setLevel3Mat] = useState<Mat2>(IDENTITY_MAT)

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

  const animateMatrix = useCallback(
    (
      fromMat: Mat2,
      toMat: Mat2,
      setter: React.Dispatch<React.SetStateAction<Mat2>>,
      duration = 350,
    ) => {
      cancelAnimation()
      const startTime = performance.now()
      const step = (now: number) => {
        const rawT = Math.min(1, (now - startTime) / duration)
        const t = easeOutCubic(rawT)
        setter(lerpMat(fromMat, toMat, t))
        if (rawT < 1) {
          animFrameRef.current = requestAnimationFrame(step)
        } else {
          animFrameRef.current = null
        }
      }
      animFrameRef.current = requestAnimationFrame(step)
    },
    [cancelAnimation],
  )

  const currentMat =
    mode === 'explore'
      ? exploreMat
      : mode === 'level1'
        ? level1Mat
        : mode === 'level2'
          ? level2Mat
          : level3Mat

  const setCurrentMat = useCallback(
    (updater: Mat2 | ((prev: Mat2) => Mat2)) => {
      if (mode === 'explore') setExploreMat(updater)
      else if (mode === 'level1') setLevel1Mat(updater)
      else if (mode === 'level2') setLevel2Mat(updater)
      else setLevel3Mat(updater)
    },
    [mode],
  )

  const { iHat, jHat } = useMemo(() => matBasis(currentMat), [currentMat])
  const curDet = det(currentMat)

  const l1Dist = matDist(level1Mat, LEVEL1_TARGET)
  const l1Solved = l1Dist < SOLVE_TOLERANCE

  const l2Dist = matDist(level2Mat, LEVEL2_TARGET)
  const l2Solved = l2Dist < SOLVE_TOLERANCE

  const l3Dist = matDist(level3Mat, LEVEL3_TARGET)
  const l3Solved = l3Dist < SOLVE_TOLERANCE

  const activeTargetMat =
    mode === 'level1'
      ? LEVEL1_TARGET
      : mode === 'level2'
        ? LEVEL2_TARGET
        : mode === 'level3'
          ? LEVEL3_TARGET
          : null

  const activeSolved =
    mode === 'level1'
      ? l1Solved
      : mode === 'level2'
        ? l2Solved
        : mode === 'level3'
          ? l3Solved
          : false

  const activeError =
    mode === 'level1' ? l1Dist : mode === 'level2' ? l2Dist : mode === 'level3' ? l3Dist : 0

  const handles: DragHandle[] = useMemo(
    () => [
      { id: 'iHat', pos: iHat },
      { id: 'jHat', pos: jHat },
    ],
    [iHat, jHat],
  )

  const handleDragHandle = useCallback(
    (id: string, worldPos: Vec2) => {
      cancelAnimation()
      const clamped: Vec2 = {
        x: clamp(worldPos.x, -3.1, 3.1),
        y: clamp(worldPos.y, -3.1, 3.1),
      }
      const snapped = snapVecIfClose(clamped, 0.5, 0.12)
      setCurrentMat((prev) =>
        id === 'iHat'
          ? { ...prev, a: snapped.x, b: snapped.y }
          : { ...prev, c: snapped.x, d: snapped.y },
      )
    },
    [cancelAnimation, setCurrentMat],
  )

  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)

      // Faint static reference grid
      drawStaticGrid(ctx, vp, { showNumbers: true })

      // Blue transformed coordinate grid
      drawTransformedGrid(ctx, vp, currentMat)

      // Unit square area (green normal, red dashed flipped, amber collapsed)
      drawUnitSquareArea(ctx, vp, currentMat, { showLabel: false })

      // Storybook fox painted on the rubber sheet
      drawFox(ctx, vp, currentMat)

      // Target dashed silhouette in level modes
      if (activeTargetMat) {
        drawFoxTargetOutline(ctx, vp, activeTargetMat, {
          color: activeSolved ? '#16A34A' : PALETTE.violet,
          label: activeSolved ? '套框成功！' : '目标轮廓',
        })
      }

      // Draggable basis vectors i-hat and j-hat
      drawArrow(ctx, vp, { x: 0, y: 0 }, iHat, {
        color: PALETTE.iHat,
        lineWidth: 3.6,
        label: 'î',
        labelOffset: { x: 15, y: 15 },
        handle: true,
        active: activeHandleId === 'iHat',
      })

      drawArrow(ctx, vp, { x: 0, y: 0 }, jHat, {
        color: PALETTE.jHat,
        lineWidth: 3.6,
        label: 'ĵ',
        labelOffset: { x: -15, y: -15 },
        handle: true,
        active: activeHandleId === 'jHat',
      })

      drawOriginDot(ctx, vp)
    },
    [currentMat, activeTargetMat, activeSolved, iHat, jHat],
  )

  const renderFineTuneSliders = (
    mat: Mat2,
    onChange: (updater: (prev: Mat2) => Mat2) => void,
  ) => (
    <div className="grid grid-cols-2 gap-x-4 gap-y-2.5">
      <WarmSlider
        label={
          <span>
            <span className="text-[#E85D4A]">î</span> 横坐标 a
          </span>
        }
        value={mat.a}
        min={-3}
        max={3}
        step={0.1}
        color={PALETTE.iHat}
        onChange={(val) => {
          cancelAnimation()
          onChange((prev) => ({ ...prev, a: val }))
        }}
      />
      <WarmSlider
        label={
          <span>
            <span className="text-[#16A34A]">ĵ</span> 横坐标 c
          </span>
        }
        value={mat.c}
        min={-3}
        max={3}
        step={0.1}
        color={PALETTE.jHat}
        onChange={(val) => {
          cancelAnimation()
          onChange((prev) => ({ ...prev, c: val }))
        }}
      />
      <WarmSlider
        label={
          <span>
            <span className="text-[#E85D4A]">î</span> 纵坐标 b
          </span>
        }
        value={mat.b}
        min={-3}
        max={3}
        step={0.1}
        color={PALETTE.iHat}
        onChange={(val) => {
          cancelAnimation()
          onChange((prev) => ({ ...prev, b: val }))
        }}
      />
      <WarmSlider
        label={
          <span>
            <span className="text-[#16A34A]">ĵ</span> 纵坐标 d
          </span>
        }
        value={mat.d}
        min={-3}
        max={3}
        step={0.1}
        color={PALETTE.jHat}
        onChange={(val) => {
          cancelAnimation()
          onChange((prev) => ({ ...prev, d: val }))
        }}
      />
    </div>
  )

  const liveMatrixTex = useMemo(() => {
    const aS = fmtNum(currentMat.a, 2)
    const bS = fmtNum(currentMat.b, 2)
    const cS = fmtNum(currentMat.c, 2)
    const dS = fmtNum(currentMat.d, 2)
    return `\\begin{bmatrix} \\textcolor{#E85D4A}{${aS}} & \\textcolor{#16A34A}{${cS}} \\\\ \\textcolor{#E85D4A}{${bS}} & \\textcolor{#16A34A}{${dS}} \\end{bmatrix} \\begin{bmatrix} x \\\\ y \\end{bmatrix} = x\\,\\textcolor{#E85D4A}{\\begin{bmatrix} ${aS} \\\\ ${bS} \\end{bmatrix}} + y\\,\\textcolor{#16A34A}{\\begin{bmatrix} ${cS} \\\\ ${dS} \\end{bmatrix}}`
  }, [currentMat])

  const fitPercent = Math.round(clamp(1 - activeError / 2.2, 0, 1) * 100)

  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch2-1',
      badge: '热身关',
      title: '缩放套框',
      goal: '拖动红绿箭头 î、ĵ（或调下方滑块），让小狐狸套进紫色目标框。',
      hint: '把红色 î 拉到 (2, 0)，绿色 ĵ 拉到 (0, 1.5)。',
      successText: '对角矩阵 [[2, 0], [0, 1.5]] 就是沿横轴拉长 2 倍、纵轴拉长 1.5 倍。',
      isSolved: l1Solved,
      onReset: () => animateMatrix(level1Mat, IDENTITY_MAT, setLevel1Mat, 300),
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">轮廓贴合进度</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l1Solved ? '#DCFCE7' : '#EFF6FF',
                color: l1Solved ? '#15803D' : '#2563EB',
              }}
            >
              {l1Solved ? '完美匹配 ✓' : `贴合度 ${fitPercent}%`}
            </span>
          </div>
          {renderFineTuneSliders(level1Mat, setLevel1Mat)}
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch2-2',
      badge: '实操关',
      title: '旋转与错切',
      goal: '观察目标轮廓的朝向与倾斜，将 î、ĵ 拖到对应整数格点完成套框。',
      hint: '脚底边 î 朝正上方 (0, 1)，背脊方向 ĵ 指向左上方 (-1, 1)。',
      successText: '盯住基向量 î 和 ĵ 的去向，就能立刻读出任意变换矩阵的两列。',
      isSolved: l2Solved,
      onReset: () => animateMatrix(level2Mat, IDENTITY_MAT, setLevel2Mat, 300),
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">轮廓贴合进度</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l2Solved ? '#DCFCE7' : '#EFF6FF',
                color: l2Solved ? '#15803D' : '#2563EB',
              }}
            >
              {l2Solved ? '完美匹配 ✓' : `贴合度 ${fitPercent}%`}
            </span>
          </div>
          {renderFineTuneSliders(level2Mat, setLevel2Mat)}
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch2-3',
      badge: '脑洞关',
      title: '镜像翻面',
      goal: '目标狐狸左右翻面且变大了。拖动 î、ĵ 让整张弹性网格“翻面”套框。',
      hint: '把红箭头 î 拖过原点到左侧 (-1.5, 0)，绿箭头 ĵ 拉到 (0, 1.5)。',
      successText: '当 î 跨过 ĵ 的另一侧，整个平面就会像翻纸一样镜像反转（det < 0）。',
      isSolved: l3Solved,
      onReset: () => animateMatrix(level3Mat, IDENTITY_MAT, setLevel3Mat, 300),
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-[#57534E]">轮廓贴合进度</span>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono font-extrabold tabular-nums"
              style={{
                backgroundColor: l3Solved ? '#DCFCE7' : '#EFF6FF',
                color: l3Solved ? '#15803D' : '#2563EB',
              }}
            >
              {l3Solved ? '完美匹配 ✓' : `贴合度 ${fitPercent}%`}
            </span>
          </div>
          {renderFineTuneSliders(level3Mat, setLevel3Mat)}
        </div>
      ),
    },
  ]

  const detStatus = useMemo(() => {
    if (Math.abs(curDet) < 0.04) {
      return { text: '降维压扁 (det = 0)', color: '#D97706' }
    }
    if (curDet < 0) {
      return { text: `镜像翻转 · det = ${fmtNum(curDet, 2)}`, color: '#E85D4A' }
    }
    return { text: `面积 ×${fmtNum(curDet, 2)}`, color: '#16A34A' }
  }, [curDet])

  return (
    <ChapterLayout
      chapterId={2}
      mode={mode}
      onModeChange={(nextMode) => {
        cancelAnimation()
        setMode(nextMode)
      }}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            把平面想成一张<strong>弹性网格</strong>：拖动红色{' '}
            <strong className="text-[#E85D4A]">î</strong> 和绿色{' '}
            <strong className="text-[#16A34A]">ĵ</strong>，整个空间会均匀拉伸、旋转或翻面（原点不动，网格线保持笔直）。
          </p>
          <p>矩阵的两列，记录的正是 î 与 ĵ 变换后的新位置。</p>
        </>
      }
      exploreControls={
        <div className="space-y-4">
          {/* Animated Preset Buttons */}
          <div className="space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-bold text-[#8B857C]">
              <Wand2 className="h-3.5 w-3.5" />
              <span>常见变换预设</span>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {EXPLORE_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  onClick={() => animateMatrix(exploreMat, preset.mat, setExploreMat, 350)}
                  className="rounded-xl border border-[#E6DFD3] bg-[#FAF7F0] px-2 py-2 text-xs font-semibold text-[#3F3B36] transition hover:border-[#CFC5B4] hover:bg-[#F2ECE0] active:scale-[0.98] cursor-pointer"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          {/* Compact Fine-Tune Sliders for (a, b) and (c, d) */}
          <div className="space-y-2 border-t border-[#EFEAE0] pt-3">
            <div className="flex items-center justify-between text-[11px] font-bold text-[#8B857C]">
              <span>微调矩阵两列</span>
              <span>î(a,b) · ĵ(c,d)</span>
            </div>
            {renderFineTuneSliders(exploreMat, setExploreMat)}
          </div>
        </div>
      }
      formulaContent={
        <div className="space-y-2">
          <p className="text-[#57534E]">
            矩阵乘向量，就是用 <MathFormula tex="(x, y)" /> 去线性组合变换后的两根基向量：
          </p>
          <MathFormula
            block
            tex="\begin{bmatrix} \textcolor{#E85D4A}{a} & \textcolor{#16A34A}{c} \\ \textcolor{#E85D4A}{b} & \textcolor{#16A34A}{d} \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = x\,\textcolor{#E85D4A}{\begin{bmatrix} a \\ b \end{bmatrix}} + y\,\textcolor{#16A34A}{\begin{bmatrix} c \\ d \end{bmatrix}}"
          />
          <MathFormula block tex={liveMatrixTex} />
          <p className="rounded-xl bg-[#FAF7F0] p-2.5 text-xs leading-relaxed text-[#57534E]">
            <Sparkles className="mr-1 inline h-3.5 w-3.5 text-[#D97706]" />
            <span className="font-bold text-[#E85D4A]">第 1 列</span> = 变换后的 <MathFormula tex="\hat{i}" />，
            <span className="font-bold text-[#16A34A]">第 2 列</span> = 变换后的 <MathFormula tex="\hat{j}" />。
          </p>
        </div>
      }
      applicationNote={
        <p>
          网页里的 <strong>CSS <code>transform: matrix(...)</code></strong>、
          <strong>Photoshop 自由变换</strong>与 <strong>2D/3D 游戏渲染</strong>，都是把图形顶点乘以变换矩阵。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={3.4}
          handles={handles}
          onDragHandle={handleDragHandle}
          render={renderCanvas}
          hint="拖拽红色 î 或绿色 ĵ 变换网格（自动吸附 0.5）"
          overlay={
            <>
              <MatrixBadge
                matrix={currentMat}
                label="M"
                iColor={PALETTE.iHat}
                jColor={PALETTE.jHat}
                extra={
                  <span className="font-bold whitespace-nowrap" style={{ color: detStatus.color }}>
                    {detStatus.text}
                  </span>
                }
              />

              {mode !== 'explore' && (
                <div
                  className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-extrabold shadow-sm backdrop-blur-xs"
                  style={{
                    borderColor: activeSolved ? '#BBF7D0' : '#DDD6FE',
                    backgroundColor: activeSolved
                      ? 'rgba(240, 253, 244, 0.95)'
                      : 'rgba(245, 243, 255, 0.94)',
                    color: activeSolved ? '#15803D' : '#6D28D9',
                  }}
                >
                  <span>{activeSolved ? '小狐狸完美套框 ✓' : `目标贴合度 ${fitPercent}%`}</span>
                </div>
              )}
            </>
          }
        />
      }
    />
  )
}
