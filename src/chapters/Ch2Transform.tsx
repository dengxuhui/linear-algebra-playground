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
      title: '放大镜缩放套框',
      goal: '紫色虚线轮廓展示了被“横向拉宽、纵向拉高”后的小狐狸。拖拽红色 î 和绿色 ĵ 手柄（或用下方滑块），让小狐狸稳稳套进目标虚线框！',
      hint: '观察虚线框的宽和高：只需要把红色 î 水平拉长到 (2, 0)，再把绿色 ĵ 竖直拉长到 (0, 1.5)，就能完美套框！',
      successText: '精准套框！对角矩阵 [[2, 0], [0, 1.5]] 的几何含义，就是纯粹沿着横纵轴分别缩放 2 倍和 1.5 倍。',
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
      title: '旋转与错切变形',
      goal: '这次小狐狸不仅转了方向，身子还斜着歪了一点！留意狐狸鼻子与尾巴的朝向，把 î 和 ĵ 拖到合适整数格点上，套进紫色虚线框。',
      hint: '先看狐狸脚底边（红色 î 方向）指向正上方 (0, 1)；再看狐狸站立的背脊方向（绿色 ĵ）斜指向左上方 (-1, 1)。两个基向量都在整格点上！',
      successText: '眼光真毒！只要盯住小狐狸身上的“底边”和“左边”，就能瞬间反推出矩阵的两列 [(0,1), (-1,1)]。',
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
      title: '镜像翻转大挑战',
      goal: '仔细看紫色目标轮廓——小狐狸的大尾巴竟然翻到了右边，鼻子朝左，而且个头还变大了！怎样拉动橡胶画布才能把小狐狸“照镜子”般翻过来？',
      hint: '把红色 î 直接拖过原点拉到左侧负半轴 (-1.5, 0)，让橡胶布像翻书一样“翻面”！绿色 ĵ 保持向上拉到 (0, 1.5)。你会看到单位正方形变成红色虚线，表示空间发生了镜像翻转！',
      successText: '太酷了！当 î 跨过 ĵ 的另一侧，整个二维空间就像翻饼一样发生镜像翻转（行列式变为负数 -2.25）。',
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
            把整个二维坐标系想象成一张画着小狐狸的<strong>弹性橡胶画布</strong>。
            你只要抓住红色 <strong className="text-[#E85D4A]">î</strong> 和绿色{' '}
            <strong className="text-[#16A34A]">ĵ</strong> 两个把手，整张画布就会顺滑地拉伸、旋转、错切，甚至翻面！
          </p>
          <p>
            而右侧浮窗里那个 2×2 的<strong>矩阵</strong>，其实毫无神秘感——它只是如实记下了红色{' '}
            <strong className="text-[#E85D4A]">î</strong>（第 1 列）和绿色{' '}
            <strong className="text-[#16A34A]">ĵ</strong>（第 2 列）最终落在了哪里。
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-4">
          {/* Animated Preset Buttons */}
          <div className="space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-bold text-[#8B857C]">
              <Wand2 className="h-3.5 w-3.5" />
              <span>一键触发空间变换动画</span>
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
              <span>精细微调两列坐标</span>
              <span>第1列 î(a,b) · 第2列 ĵ(c,d)</span>
            </div>
            {renderFineTuneSliders(exploreMat, setExploreMat)}
          </div>
        </div>
      }
      formulaContent={
        <div className="space-y-2.5">
          <p className="text-xs text-[#57534E]">
            线性变换把任意点 <MathFormula tex="(x, y)" /> 映射到新位置，只需把它的坐标当作步数，去组合变换后的两根新基向量：
          </p>
          <MathFormula
            block
            tex="\begin{bmatrix} \textcolor{#E85D4A}{a} & \textcolor{#16A34A}{c} \\ \textcolor{#E85D4A}{b} & \textcolor{#16A34A}{d} \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = x\,\textcolor{#E85D4A}{\begin{bmatrix} a \\ b \end{bmatrix}} + y\,\textcolor{#16A34A}{\begin{bmatrix} c \\ d \end{bmatrix}}"
          />
          <p className="text-xs text-[#57534E]">当前画布矩阵实时对应：</p>
          <MathFormula block tex={liveMatrixTex} />
          <div className="rounded-xl bg-[#FAF7F0] p-3 text-xs leading-relaxed text-[#57534E] space-y-1">
            <p>
              <Sparkles className="mr-1 inline h-3.5 w-3.5 text-[#D97706]" />
              <strong>记住最核心的直觉：</strong>矩阵的
              <span className="font-bold text-[#E85D4A]">第 1 列</span>就是{' '}
              <MathFormula tex="\hat{i}" /> 变换后的落点，
              <span className="font-bold text-[#16A34A]">第 2 列</span>就是{' '}
              <MathFormula tex="\hat{j}" /> 变换后的落点！
            </p>
            <p>
              在线性变换下，原点永远钉死不动，所有网格线保持笔直、平行且等距。
            </p>
          </div>
        </div>
      }
      applicationNote={
        <p>
          网页里的 <strong>CSS <code>transform: matrix(a, b, c, d, ...)</code></strong>、
          <strong>Photoshop 自由变换</strong>（缩放/斜切/翻转），以及{' '}
          <strong>2D/3D 游戏引擎</strong>每帧渲染角色动画与骨骼朝向，本质上都在把图形顶点乘以变换矩阵。
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={3.4}
          handles={handles}
          onDragHandle={handleDragHandle}
          render={renderCanvas}
          hint="拖拽红色 î 或绿色 ĵ 手柄揉捏整张橡胶画布（自动轻吸附 0.5 网格）"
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
