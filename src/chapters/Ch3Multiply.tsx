import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeftRight, Eye, EyeOff, Pause, Play, RotateCcw, Sparkles } from 'lucide-react'
import {
  IDENTITY_MAT,
  clamp,
  fmtNum,
  lerpMat,
  matBasis,
  matDist,
  matFromBasis,
  mulMat,
  rotMat,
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
  drawOriginDot,
  drawStaticGrid,
  drawTransformedGrid,
  drawUnitSquareArea,
  type Viewport,
} from '../engine/draw'
import { CanvasStage, type DragHandle } from '../engine/CanvasStage'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { MatrixBadge } from '../components/MatrixBadge'
import { WarmSlider } from '../components/WarmSlider'

type ActionId = 'rot90' | 'scaleX2' | 'shearX' | 'mirrorX' | 'scaleY05'

interface ActionCard {
  id: ActionId
  name: string
  shortLabel: string
  desc: string
  color: string
  mat: Mat2
}

const ACTION_CARDS: ActionCard[] = [
  {
    id: 'rot90',
    name: '逆时针转 90°',
    shortLabel: '转 90°',
    desc: '整体逆时针转四分之一圈',
    color: '#2563EB',
    mat: { a: 0, b: 1, c: -1, d: 0 },
  },
  {
    id: 'scaleX2',
    name: '横向拉长 2x',
    shortLabel: '横拉 2x',
    desc: '水平宽度拉长到两倍',
    color: '#E85D4A',
    mat: { a: 2, b: 0, c: 0, d: 1 },
  },
  {
    id: 'shearX',
    name: '水平错切',
    shortLabel: '水平错切',
    desc: '像把一叠扑克牌向右推斜',
    color: '#D97706',
    mat: { a: 1, b: 0, c: 1, d: 1 },
  },
  {
    id: 'mirrorX',
    name: '左右镜像',
    shortLabel: '左右镜像',
    desc: '沿纵轴左右翻面照镜子',
    color: '#7C3AED',
    mat: { a: -1, b: 0, c: 0, d: 1 },
  },
  {
    id: 'scaleY05',
    name: '纵向压扁 0.5x',
    shortLabel: '纵压 0.5x',
    desc: '垂直高度压缩成一半',
    color: '#16A34A',
    mat: { a: 1, b: 0, c: 0, d: 0.5 },
  },
]

const CARD_MAP: Record<ActionId, ActionCard> = ACTION_CARDS.reduce(
  (acc, card) => {
    acc[card.id] = card
    return acc
  },
  {} as Record<ActionId, ActionCard>,
)

function easeInOut(t: number): number {
  const c = clamp(t, 0, 1)
  return c < 0.5 ? 2 * c * c : 1 - (-2 * c + 2) ** 2 / 2
}

/** Smoothly interpolate a single action from Identity (t=0) to its full matrix (t=1) */
function interpSingleAction(id: ActionId | null, t: number): Mat2 {
  if (!id) return IDENTITY_MAT
  const e = easeInOut(t)
  if (id === 'rot90') {
    return rotMat((Math.PI / 2) * e)
  }
  return lerpMat(IDENTITY_MAT, CARD_MAP[id].mat, e)
}

/** Two-phase pipeline matrix at progress p in [0, 2]: 0->1 applies B, 1->2 applies A after B */
function pipelineMatAt(step1: ActionId | null, step2: ActionId | null, progress: number): Mat2 {
  const p = clamp(progress, 0, 2)
  if (p <= 1) {
    return interpSingleAction(step1, p)
  }
  const B = step1 ? CARD_MAP[step1].mat : IDENTITY_MAT
  const APartial = interpSingleAction(step2, p - 1)
  return mulMat(APartial, B)
}

const L1_TARGET: Mat2 = mulMat(CARD_MAP.rot90.mat, CARD_MAP.scaleX2.mat) // { a: 0, b: 2, c: -1, d: 0 }
const L2_TARGET: Mat2 = mulMat(CARD_MAP.rot90.mat, CARD_MAP.shearX.mat) // { a: 0, b: 1, c: -1, d: 1 }
const L3_TARGET: Mat2 = mulMat(CARD_MAP.shearX.mat, CARD_MAP.scaleX2.mat) // { a: 2, b: 0, c: 1, d: 1 }

interface Ch3MultiplyProps {
  onNavigate: (route: string) => void
}

export const Ch3Multiply: React.FC<Ch3MultiplyProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  // Explore state: Step 1 = B (先做), Step 2 = A (后做)
  const [expStep1, setExpStep1] = useState<ActionId>('scaleX2')
  const [expStep2, setExpStep2] = useState<ActionId>('rot90')
  const [progress, setProgress] = useState<number>(2)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [showReverseGhost, setShowReverseGhost] = useState<boolean>(true)

  // Level 1 state (start empty -> Identity, unsolved)
  const [l1Step1, setL1Step1] = useState<ActionId | null>(null)
  const [l1Step2, setL1Step2] = useState<ActionId | null>(null)
  const [l1Progress, setL1Progress] = useState<number>(2)
  const [l1Playing, setL1Playing] = useState<boolean>(false)

  // Level 2 state (start with WRONG reversed order: Step1=rot90, Step2=shearX => shearX·rot90)
  const [l2Step1, setL2Step1] = useState<ActionId>('rot90')
  const [l2Step2, setL2Step2] = useState<ActionId>('shearX')
  const [l2Progress, setL2Progress] = useState<number>(2)
  const [l2Playing, setL2Playing] = useState<boolean>(false)

  // Level 3 state (direct canvas basis dragging, start at Identity)
  const [l3Mat, setL3Mat] = useState<Mat2>(IDENTITY_MAT)

  const rafRef = useRef<number | null>(null)

  // Explore animation loop (0 -> 2)
  useEffect(() => {
    if (!isPlaying || mode !== 'explore') return
    let lastTime = performance.now()

    const tick = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05)
      lastTime = now
      let reachedEnd = false
      setProgress((prev) => {
        const next = prev + dt * 0.85
        if (next >= 2) {
          reachedEnd = true
          return 2
        }
        return next
      })
      if (reachedEnd) {
        setIsPlaying(false)
        return
      }
      rafRef.current = requestAnimationFrame(tick)
    }

    rafRef.current = requestAnimationFrame(tick)
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current)
    }
  }, [isPlaying, mode])

  // Level 1 animation loop
  useEffect(() => {
    if (!l1Playing || mode !== 'level1') return
    let lastTime = performance.now()
    let id = 0
    const tick = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05)
      lastTime = now
      let done = false
      setL1Progress((prev) => {
        const next = prev + dt * 1.2
        if (next >= 2) {
          done = true
          return 2
        }
        return next
      })
      if (done) {
        setL1Playing(false)
        return
      }
      id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [l1Playing, mode])

  // Level 2 animation loop
  useEffect(() => {
    if (!l2Playing || mode !== 'level2') return
    let lastTime = performance.now()
    let id = 0
    const tick = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05)
      lastTime = now
      let done = false
      setL2Progress((prev) => {
        const next = prev + dt * 1.15
        if (next >= 2) {
          done = true
          return 2
        }
        return next
      })
      if (done) {
        setL2Playing(false)
        return
      }
      id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [l2Playing, mode])

  const triggerExploreReplay = useCallback(() => {
    setProgress(0)
    setIsPlaying(true)
  }, [])

  const handleExploreStep1 = (id: ActionId) => {
    setExpStep1(id)
    setProgress(0)
    setIsPlaying(true)
  }

  const handleExploreStep2 = (id: ActionId) => {
    setExpStep2(id)
    setProgress(0)
    setIsPlaying(true)
  }

  const handleExploreSwap = () => {
    setExpStep1(expStep2)
    setExpStep2(expStep1)
    setProgress(0)
    setIsPlaying(true)
  }

  const handleTogglePlay = () => {
    if (isPlaying) {
      setIsPlaying(false)
    } else {
      if (progress >= 1.98) setProgress(0)
      setIsPlaying(true)
    }
  }

  const handleModeChange = (nextMode: ChapterMode) => {
    setIsPlaying(false)
    setL1Playing(false)
    setL2Playing(false)
    setMode(nextMode)
    if (nextMode === 'level1') {
      setL1Progress(2)
    } else if (nextMode === 'level2') {
      setL2Progress(2)
    }
  }

  // Derived matrices
  const expB = CARD_MAP[expStep1].mat
  const expA = CARD_MAP[expStep2].mat
  const expAB = useMemo(() => mulMat(expA, expB), [expA, expB])
  const expBA = useMemo(() => mulMat(expB, expA), [expA, expB])
  const isNonCommutative = matDist(expAB, expBA) > 0.01
  const expDisplayMat = useMemo(
    () => pipelineMatAt(expStep1, expStep2, progress),
    [expStep1, expStep2, progress],
  )

  const l1B = l1Step1 ? CARD_MAP[l1Step1].mat : IDENTITY_MAT
  const l1A = l1Step2 ? CARD_MAP[l1Step2].mat : IDENTITY_MAT
  const l1FinalMat = useMemo(() => mulMat(l1A, l1B), [l1A, l1B])
  const l1DisplayMat = useMemo(
    () => pipelineMatAt(l1Step1, l1Step2, l1Progress),
    [l1Step1, l1Step2, l1Progress],
  )
  const isL1Solved = matDist(l1FinalMat, L1_TARGET) < 0.05

  const l2B = CARD_MAP[l2Step1].mat
  const l2A = CARD_MAP[l2Step2].mat
  const l2FinalMat = useMemo(() => mulMat(l2A, l2B), [l2A, l2B])
  const l2DisplayMat = useMemo(
    () => pipelineMatAt(l2Step1, l2Step2, l2Progress),
    [l2Step1, l2Step2, l2Progress],
  )
  const isL2Solved = matDist(l2FinalMat, L2_TARGET) < 0.05

  const l3Error = matDist(l3Mat, L3_TARGET)
  const isL3Solved = l3Error < 0.16

  // Handles for Level 3 only
  const handles: DragHandle[] = useMemo(() => {
    if (mode !== 'level3') return []
    const { iHat, jHat } = matBasis(l3Mat)
    return [
      { id: 'iHat', pos: iHat },
      { id: 'jHat', pos: jHat },
    ]
  }, [mode, l3Mat])

  const handleDragHandle = useCallback((id: string, worldPos: Vec2) => {
    const clamped = {
      x: clamp(worldPos.x, -4, 4),
      y: clamp(worldPos.y, -4, 4),
    }
    const snapped = snapVecIfClose(clamped, 0.5, 0.14)
    setL3Mat((prev) => {
      const { iHat, jHat } = matBasis(prev)
      return id === 'iHat' ? matFromBasis(snapped, jHat) : matFromBasis(iHat, snapped)
    })
  }, [])

  // Active matrix rendered on canvas
  const activeCanvasMat =
    mode === 'explore'
      ? expDisplayMat
      : mode === 'level1'
        ? l1DisplayMat
        : mode === 'level2'
          ? l2DisplayMat
          : l3Mat

  const renderCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp)
      drawTransformedGrid(ctx, vp, activeCanvasMat)

      // Faint ghost of original fox at identity so user always feels the starting pose
      drawFox(ctx, vp, IDENTITY_MAT, { alpha: 0.14 })

      // Target / reference outlines
      if (mode === 'explore' && showReverseGhost && isNonCommutative) {
        drawFoxTargetOutline(ctx, vp, expBA, {
          color: PALETTE.violet,
          label: '反序 B·A 对照',
        })
      } else if (mode === 'level1') {
        drawFoxTargetOutline(ctx, vp, L1_TARGET, {
          color: isL1Solved ? '#16A34A' : PALETTE.violet,
          label: isL1Solved ? '✓ 完美命中' : '目标姿态',
        })
      } else if (mode === 'level2') {
        drawFoxTargetOutline(ctx, vp, L2_TARGET, {
          color: isL2Solved ? '#16A34A' : PALETTE.violet,
          label: isL2Solved ? '✓ 顺序正确' : '目标姿态',
        })
      } else if (mode === 'level3') {
        drawFoxTargetOutline(ctx, vp, L3_TARGET, {
          color: isL3Solved ? '#16A34A' : PALETTE.violet,
          label: isL3Solved ? '✓ 复刻成功' : '复合目标姿态',
        })
      }

      drawUnitSquareArea(ctx, vp, activeCanvasMat, { showLabel: false })
      drawFox(ctx, vp, activeCanvasMat, { alpha: 0.94 })

      const { iHat, jHat } = matBasis(activeCanvasMat)
      const isDraggable = mode === 'level3'
      drawArrow(ctx, vp, { x: 0, y: 0 }, iHat, {
        color: PALETTE.iHat,
        label: `î (${fmtNum(iHat.x, 1)}, ${fmtNum(iHat.y, 1)})`,
        labelOffset: { x: 16, y: 16 },
        handle: isDraggable,
        active: activeHandleId === 'iHat',
      })
      drawArrow(ctx, vp, { x: 0, y: 0 }, jHat, {
        color: PALETTE.jHat,
        label: `ĵ (${fmtNum(jHat.x, 1)}, ${fmtNum(jHat.y, 1)})`,
        labelOffset: { x: -16, y: -18 },
        handle: isDraggable,
        active: activeHandleId === 'jHat',
      })

      drawOriginDot(ctx, vp)
    },
    [
      activeCanvasMat,
      mode,
      showReverseGhost,
      isNonCommutative,
      expBA,
      isL1Solved,
      isL2Solved,
      isL3Solved,
    ],
  )

  const phaseBadgeText =
    progress < 0.02
      ? '起点：单位矩阵 I'
      : progress < 1
        ? `阶段 1/2：正在执行 B（${CARD_MAP[expStep1].shortLabel}）`
        : progress < 1.98
          ? `阶段 2/2：正在执行 A（${CARD_MAP[expStep2].shortLabel}）`
          : `完成：A · B 合成结果`

  const canvasOverlay = useMemo(() => {
    if (mode === 'explore') {
      return (
        <>
          <div className="flex flex-wrap items-center gap-1.5">
            <MatrixBadge
              matrix={expA}
              label="A(后)"
              iColor={CARD_MAP[expStep2].color}
              jColor={CARD_MAP[expStep2].color}
            />
            <span className="rounded-lg bg-[#FFFDF9]/90 px-1.5 py-0.5 font-mono text-sm font-black text-[#8B857C]">
              ×
            </span>
            <MatrixBadge
              matrix={expB}
              label="B(先)"
              iColor={CARD_MAP[expStep1].color}
              jColor={CARD_MAP[expStep1].color}
            />
            <span className="rounded-lg bg-[#FFFDF9]/90 px-1.5 py-0.5 font-mono text-sm font-black text-[#8B857C]">
              =
            </span>
            <MatrixBadge
              matrix={progress >= 1.98 ? expAB : expDisplayMat}
              label={progress >= 1.98 ? 'A·B' : '实时'}
            />
          </div>
          <div
            className={`pointer-events-auto rounded-full border px-3 py-1 text-xs font-bold shadow-xs backdrop-blur-xs ${
              progress < 1
                ? 'border-[#FDE68A] bg-[#FFFBEB]/95 text-[#B45309]'
                : progress < 1.98
                  ? 'border-[#BFDBFE] bg-[#EFF6FF]/95 text-[#1D4ED8]'
                  : 'border-[#E6DFD3] bg-[#FFFDF9]/95 text-[#3F3B36]'
            }`}
          >
            {phaseBadgeText}
          </div>
        </>
      )
    }

    if (mode === 'level1' || mode === 'level2') {
      const mat = mode === 'level1' ? l1FinalMat : l2FinalMat
      const solved = mode === 'level1' ? isL1Solved : isL2Solved
      return (
        <>
          <MatrixBadge
            matrix={mat}
            label="A·B"
            extra={
              <span
                className={`font-bold ${solved ? 'text-[#16A34A]' : 'text-[#8B857C]'}`}
              >
                {solved ? '✓ 命中目标' : '继续调整积木'}
              </span>
            }
          />
        </>
      )
    }

    return (
      <MatrixBadge
        matrix={l3Mat}
        label="M"
        extra={
          <span className={`font-bold ${isL3Solved ? 'text-[#16A34A]' : 'text-[#D97706]'}`}>
            {isL3Solved ? '✓ 完美复刻' : `偏差 ${fmtNum(l3Error, 2)}`}
          </span>
        }
      />
    )
  }, [
    mode,
    expA,
    expB,
    expAB,
    expDisplayMat,
    expStep1,
    expStep2,
    progress,
    phaseBadgeText,
    l1FinalMat,
    l2FinalMat,
    isL1Solved,
    isL2Solved,
    l3Mat,
    isL3Solved,
    l3Error,
  ])

  const renderActionPicker = (
    selected: ActionId | null,
    onSelect: (id: ActionId) => void,
    stepTag: string,
    accentColor: string,
  ) => (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="font-extrabold text-[#1F1D1A]">{stepTag}</span>
        <span
          className="rounded-full px-2 py-0.5 text-[11px] font-bold"
          style={{
            backgroundColor: selected ? `${CARD_MAP[selected].color}18` : '#F3EFE7',
            color: selected ? CARD_MAP[selected].color : '#8B857C',
          }}
        >
          {selected ? CARD_MAP[selected].name : '未选择（保持不动）'}
        </span>
      </div>
      <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-5 lg:grid-cols-3">
        {ACTION_CARDS.map((card) => {
          const active = selected === card.id
          return (
            <button
              key={card.id}
              onClick={() => onSelect(card.id)}
              className={`rounded-xl border px-2 py-2 text-left transition cursor-pointer ${
                active
                  ? 'shadow-xs ring-2 ring-offset-1'
                  : 'border-[#E6DFD3] bg-[#FAF8F4] hover:border-[#CFC5B4] hover:bg-[#FFFDF9]'
              }`}
              style={
                active
                  ? {
                      borderColor: card.color,
                      backgroundColor: `${card.color}14`,
                      ['--tw-ring-color' as string]: `${card.color}55`,
                    }
                  : undefined
              }
            >
              <div className="flex items-center gap-1.5">
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: card.color }}
                />
                <span className="truncate text-xs font-extrabold text-[#1F1D1A]">
                  {card.shortLabel}
                </span>
              </div>
              <div className="mt-0.5 truncate text-[10px] text-[#78716C]">{card.name}</div>
            </button>
          )
        })}
      </div>
      <div className="h-0.5 w-full rounded-full opacity-20" style={{ backgroundColor: accentColor }} />
    </div>
  )

  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch3-1',
      badge: '热身关',
      title: '积木流水线拼装',
      goal: '观察右侧紫色虚线轮廓里的目标小狐狸：它明显变得又高又细，而且朝向转了 90°！请挑选「第 1 步 B」和「第 2 步 A」两块动作积木，让小狐狸刚好滑进目标轮廓。',
      hint: '先想小狐狸的“变长”发生在哪个方向：如果先把原本朝右的小狐狸「横向拉长 2x」，再整体「逆时针转 90°」，拉长的身体就会竖起来！',
      successText: '太棒了！先横向拉长 2x（B），再逆时针转 90°（A），合起来就是矩阵 A · B！',
      isSolved: isL1Solved,
      onReset: () => {
        setL1Step1(null)
        setL1Step2(null)
        setL1Progress(2)
        setL1Playing(false)
      },
      controls: (
        <div className="space-y-3">
          {renderActionPicker(
            l1Step1,
            (id) => {
              setL1Step1(id)
              setL1Progress(0)
              setL1Playing(true)
            },
            '第 1 步 · 先做 B（右矩阵）',
            '#D97706',
          )}
          {renderActionPicker(
            l1Step2,
            (id) => {
              setL1Step2(id)
              setL1Progress(0)
              setL1Playing(true)
            },
            '第 2 步 · 后做 A（左矩阵）',
            '#2563EB',
          )}
          <div className="flex gap-2 pt-1">
            <button
              onClick={() => {
                setL1Progress(0)
                setL1Playing(true)
              }}
              className="flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF8F4] px-3 py-2 text-xs font-bold text-[#3F3B36] transition hover:bg-[#F3EFE7] cursor-pointer"
            >
              <Play className="h-3.5 w-3.5 text-[#D97706]" />
              重播两步动画
            </button>
            <button
              onClick={() => {
                setL1Step1(l1Step2)
                setL1Step2(l1Step1)
                setL1Progress(0)
                setL1Playing(true)
              }}
              className="flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF8F4] px-3 py-2 text-xs font-bold text-[#3F3B36] transition hover:bg-[#F3EFE7] cursor-pointer"
            >
              <ArrowLeftRight className="h-3.5 w-3.5 text-[#7C3AED]" />
              对调两步顺序
            </button>
          </div>
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch3-2',
      badge: '实操关',
      title: '颠倒顺序的秘密',
      goal: '流水线上已经放好了「逆时针转 90°」和「水平错切」两块积木，但小狐狸竟然歪到了完全不同的位置！试试调整它们的先后顺序，看看为何 AB ≠ BA。',
      hint: '现在是「先转 90°，再水平错切」，错切把已经转正的头向右推歪了；如果改成「先水平错切（B），再逆时针转 90°（A）」，整个斜着的狐狸就会一起旋转！',
      successText: '你亲眼见证了矩阵乘法的灵魂特性：顺序不同，结果截然不同（AB ≠ BA）！',
      isSolved: isL2Solved,
      onReset: () => {
        setL2Step1('rot90')
        setL2Step2('shearX')
        setL2Progress(2)
        setL2Playing(false)
      },
      controls: (
        <div className="space-y-3">
          <div className="flex items-center justify-between rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-xs text-[#92400E]">
            <span>
              当前顺序：先 <b>{CARD_MAP[l2Step1].shortLabel}</b> → 后{' '}
              <b>{CARD_MAP[l2Step2].shortLabel}</b>
            </span>
            <button
              onClick={() => {
                setL2Step1(l2Step2)
                setL2Step2(l2Step1)
                setL2Progress(0)
                setL2Playing(true)
              }}
              className="inline-flex items-center gap-1 rounded-lg bg-[#D97706] px-2.5 py-1 text-xs font-bold text-white shadow-xs transition hover:brightness-105 cursor-pointer"
            >
              <ArrowLeftRight className="h-3.5 w-3.5" />
              一键对调顺序
            </button>
          </div>
          {renderActionPicker(
            l2Step1,
            (id) => {
              setL2Step1(id)
              setL2Progress(0)
              setL2Playing(true)
            },
            '第 1 步 · 先做 B',
            '#D97706',
          )}
          {renderActionPicker(
            l2Step2,
            (id) => {
              setL2Step2(id)
              setL2Progress(0)
              setL2Playing(true)
            },
            '第 2 步 · 后做 A',
            '#2563EB',
          )}
          <button
            onClick={() => {
              setL2Progress(0)
              setL2Playing(true)
            }}
            className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF8F4] px-3 py-2 text-xs font-bold text-[#3F3B36] transition hover:bg-[#F3EFE7] cursor-pointer"
          >
            <Play className="h-3.5 w-3.5 text-[#D97706]" />
            分步播放当前流水线
          </button>
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch3-3',
      badge: '脑洞关',
      title: '单矩阵复刻复合动作',
      goal: '不用积木卡！紫色虚线框代表「先横向拉长 2x，再水平错切」的合成效果。请直接在右侧画布拖拽红绿基向量 î 和 ĵ，亲手造出等价的单个复合矩阵！',
      hint: '跟着两根基向量走一遍流水线：î = (1, 0) 先横向拉长 2x 变成 (2, 0)，再水平错切（高度 y=0 不受影响）仍在 (2, 0)；ĵ = (0, 1) 先横拉不变，再水平错切向右挪 1 格变成 (1, 1)！',
      successText: '彻底打通！连续做两次变换，最终永远等价于一个合成矩阵——它的两列就是 î 和 ĵ 经过流水线后的最终落点！',
      isSolved: isL3Solved,
      onReset: () => setL3Mat(IDENTITY_MAT),
      controls: (
        <div className="space-y-3">
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 text-xs leading-relaxed text-[#57534E]">
            <p className="font-bold text-[#1F1D1A]">目标流水线：先横向拉长 2x，再水平错切</p>
            <p className="mt-1">
              试着在脑海里追踪两根基础坐标轴的去向，然后直接拖动右侧画布上的{' '}
              <span className="font-bold text-[#E85D4A]">红箭头 î</span> 与{' '}
              <span className="font-bold text-[#16A34A]">绿箭头 ĵ</span>：
            </p>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-xl border border-[#FECACA] bg-[#FEF2F0] px-3 py-2">
              <div className="font-bold text-[#E85D4A]">当前 î（第 1 列）</div>
              <div className="mt-0.5 font-mono text-sm font-extrabold text-[#1F1D1A] tabular-nums">
                ({fmtNum(l3Mat.a, 1)}, {fmtNum(l3Mat.b, 1)})
              </div>
            </div>
            <div className="rounded-xl border border-[#BBF7D0] bg-[#F0FDF4] px-3 py-2">
              <div className="font-bold text-[#16A34A]">当前 ĵ（第 2 列）</div>
              <div className="mt-0.5 font-mono text-sm font-extrabold text-[#1F1D1A] tabular-nums">
                ({fmtNum(l3Mat.c, 1)}, {fmtNum(l3Mat.d, 1)})
              </div>
            </div>
          </div>
          <div className="flex items-center justify-between text-xs text-[#78716C]">
            <span>已开启 0.5 网格磁吸，松手即对齐</span>
            <button
              onClick={() => setL3Mat(IDENTITY_MAT)}
              className="inline-flex items-center gap-1 font-bold text-[#57534E] hover:text-[#1F1D1A] cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              复位基向量
            </button>
          </div>
        </div>
      ),
    },
  ]

  return (
    <ChapterLayout
      chapterId={3}
      mode={mode}
      onModeChange={handleModeChange}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            早上出门时，<strong>「先穿袜子，再穿鞋」</strong>很顺脚；可要是反过来{' '}
            <strong>「先穿鞋，再穿袜子」</strong>，画面就完全不对劲了！
          </p>
          <p>
            <strong>矩阵乘法</strong>就是一条<strong>动作积木流水线</strong>：写下{' '}
            <MathFormula tex="\textcolor{#2563EB}{A}\textcolor{#D97706}{B}" />{' '}
            时，是从右往左依次加工——先执行右边的动作{' '}
            <strong className="text-[#D97706]">B</strong>，再在结果上接着执行左边的动作{' '}
            <strong className="text-[#2563EB]">A</strong>。
          </p>
        </>
      }
      exploreControls={
        <div className="space-y-3.5">
          {renderActionPicker(
            expStep1,
            handleExploreStep1,
            '第 1 步 · 先做 B（写在右边）',
            '#D97706',
          )}
          {renderActionPicker(
            expStep2,
            handleExploreStep2,
            '第 2 步 · 后做 A（写在左边）',
            '#2563EB',
          )}

          {/* Action buttons */}
          <div className="grid grid-cols-2 gap-2 pt-1">
            <button
              onClick={handleTogglePlay}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#D97706] px-3 py-2 text-xs font-bold text-white shadow-xs transition hover:brightness-105 cursor-pointer"
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              <span>{isPlaying ? '暂停播放' : '分步播放动画'}</span>
            </button>
            <button
              onClick={handleExploreSwap}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF8F4] px-3 py-2 text-xs font-bold text-[#1F1D1A] transition hover:border-[#CFC5B4] hover:bg-[#F3EFE7] cursor-pointer"
            >
              <ArrowLeftRight className="h-3.5 w-3.5 text-[#7C3AED]" />
              <span>一键对调 (AB ↔ BA)</span>
            </button>
          </div>

          {/* 2-phase timeline scrubber */}
          <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3 space-y-2">
            <WarmSlider
              label={
                <span className="inline-flex items-center gap-1.5">
                  <span>流水线时间轴</span>
                  <span className="rounded-md bg-[#FFFDF9] px-1.5 py-0.5 text-[10px] font-semibold text-[#78716C]">
                    {progress <= 1 ? '0→1 执行 B' : '1→2 执行 A'}
                  </span>
                </span>
              }
              value={progress}
              min={0}
              max={2}
              step={0.02}
              color={progress <= 1 ? '#D97706' : '#2563EB'}
              onChange={(v) => {
                setIsPlaying(false)
                setProgress(v)
              }}
            />
            <div className="flex justify-between text-[10px] font-semibold text-[#8B857C]">
              <button
                onClick={() => {
                  setIsPlaying(false)
                  setProgress(0)
                }}
                className="hover:text-[#1F1D1A] cursor-pointer"
              >
                0 · 原貌 I
              </button>
              <button
                onClick={() => {
                  setIsPlaying(false)
                  setProgress(1)
                }}
                className="hover:text-[#D97706] cursor-pointer"
              >
                1 · 完成 B
              </button>
              <button
                onClick={() => {
                  setIsPlaying(false)
                  setProgress(2)
                }}
                className="hover:text-[#2563EB] cursor-pointer"
              >
                2 · 完成 A·B
              </button>
            </div>
          </div>

          {/* Reverse ghost toggle + Commutativity badge */}
          <div className="flex items-center justify-between gap-2 rounded-xl border border-[#EAE2D6] bg-[#FFFDF9] px-3 py-2">
            <button
              onClick={() => setShowReverseGhost((v) => !v)}
              className="inline-flex items-center gap-1.5 text-xs font-bold text-[#57534E] hover:text-[#1F1D1A] cursor-pointer"
            >
              {showReverseGhost ? (
                <Eye className="h-3.5 w-3.5 text-[#7C3AED]" />
              ) : (
                <EyeOff className="h-3.5 w-3.5 text-[#A8A29E]" />
              )}
              <span>叠显反向顺序 (BA) 虚线对照</span>
            </button>
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-extrabold ${
                isNonCommutative
                  ? 'bg-[#F5F3FF] text-[#7C3AED]'
                  : 'bg-[#F0FDF4] text-[#16A34A]'
              }`}
            >
              {isNonCommutative ? 'AB ≠ BA' : '恰巧 AB = BA'}
            </span>
          </div>

          <button
            onClick={triggerExploreReplay}
            className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-dashed border-[#D6CEC0] py-1.5 text-[11px] font-semibold text-[#78716C] hover:border-[#B8AE9E] hover:text-[#1F1D1A] cursor-pointer"
          >
            <Sparkles className="h-3 w-3 text-[#D97706]" />
            从头再看一遍两步变形
          </button>
        </div>
      }
      formulaContent={
        <div className="space-y-2.5">
          <p>
            把向量 <MathFormula tex="\vec{v}" /> 送进流水线时，离{' '}
            <MathFormula tex="\vec{v}" /> 最近的右边矩阵先作用，所以顺序是<strong>从右向左读</strong>
            ：
          </p>
          <MathFormula
            block
            tex="\textcolor{#2563EB}{A}\textcolor{#D97706}{B}\vec{v} = \textcolor{#2563EB}{A}\big(\textcolor{#D97706}{B}\vec{v}\big)"
          />
          <p>
            两步合成矩阵 <MathFormula tex="AB" /> 的两列，其实就是把{' '}
            <MathFormula tex="\textcolor{#E85D4A}{\hat{\imath}}" /> 和{' '}
            <MathFormula tex="\textcolor{#16A34A}{\hat{\jmath}}" /> 依次经过{' '}
            <MathFormula tex="B" /> 和 <MathFormula tex="A" /> 后的最终位置。因为动作先后次序会影响空间朝向，矩阵乘法一般<strong>不满足交换律</strong>：
          </p>
          <MathFormula
            block
            tex="\textcolor{#2563EB}{A}\textcolor{#D97706}{B} \neq \textcolor{#D97706}{B}\textcolor{#2563EB}{A}"
          />
        </div>
      }
      applicationNote={
        <p>
          在 <strong>3D 游戏角色骨骼动画</strong> 中，角色抬起手臂会依次叠加「缩放 → 旋转 → 平移」矩阵；
          在 <strong>GPU 图形渲染管线</strong> 里，模型、相机与投影矩阵会提前相乘合成一个 MVP
          总矩阵，这样千百万个顶点只需做一次矩阵乘法就能完成整条流水线！
        </p>
      }
      levels={levels}
      canvas={
        <CanvasStage
          unitsRadius={4.2}
          handles={handles}
          onDragHandle={mode === 'level3' ? handleDragHandle : undefined}
          render={renderCanvas}
          overlay={canvasOverlay}
          hint={
            mode === 'level3'
              ? '拖拽红色 î 与绿色 ĵ 箭头，把小狐狸严丝合缝地放进紫色目标框'
              : mode === 'explore'
                ? '拖动左侧时间轴或点击「一键对调」，对比实心狐狸 AB 与紫色虚线 BA'
                : '在左侧选择两块动作积木，观察小狐狸如何分两步滑向紫色目标框'
          }
        />
      }
    />
  )
}
