import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CheckCircle2,
  Circle,
  Image as ImageIcon,
  Layers,
  Minus,
  Pause,
  Play,
  Plus,
  RotateCw,
  Sparkles,
  Upload,
} from 'lucide-react'
import { ChapterLayout, type ChapterMode, type LevelSpec } from '../components/ChapterLayout'
import { MathFormula } from '../components/MathFormula'
import { MatrixBadge } from '../components/MatrixBadge'
import { WarmSlider } from '../components/WarmSlider'
import { CanvasStage, type DragHandle } from '../engine/CanvasStage'
import {
  clearPaper,
  drawArrow,
  drawCircle,
  drawFox,
  drawOriginDot,
  drawPillLabel,
  drawStaticGrid,
  drawTransformedGrid,
  PALETTE,
  worldToScreen,
  type Viewport,
} from '../engine/draw'
import {
  computeImageSVDFromCanvas,
  createBuiltInSampleCanvases,
  reconstructImageRGBA,
  type ImageSVDData,
  type SampleCanvasSpec,
} from '../math/svd'
import {
  applyMat,
  clamp,
  fmtNum,
  lerp,
  matBasis,
  matFromBasis,
  mulMat,
  rotMat,
  snapVecIfClose,
  svd2x2,
  type Mat2,
  type SVD2x2,
  type Vec2,
} from '../math/vec2'

interface Ch7SVDProps {
  onNavigate: (route: string) => void
}

type ExploreTab = 'geometry' | 'image'

const ACCENT_ROSE = '#DB2777'

interface GeometryPreset {
  id: string
  label: string
  desc: string
  mat: Mat2
}

const GEOMETRY_PRESETS: GeometryPreset[] = [
  {
    id: 'slant',
    label: '斜向拉伸',
    desc: '经典斜向椭圆形变',
    mat: { a: 1.75, b: 0.85, c: 0.65, d: 1.45 },
  },
  {
    id: 'shear',
    label: '错切变形',
    desc: '水平错切也能拆成旋转+拉伸+旋转',
    mat: { a: 1, b: 0, c: 1.35, d: 1 },
  },
  {
    id: 'rot-scale',
    label: '旋转+缩放',
    desc: '先拉伸再旋转 45°',
    mat: mulMat(rotMat(Math.PI / 4), { a: 2.1, b: 0, c: 0, d: 0.8 }),
  },
  {
    id: 'flat',
    label: '扁平压缩',
    desc: '一个奇异值很大、另一个很小（低秩直觉！）',
    mat: { a: 1.8, b: 0.9, c: 1.25, d: 0.8 },
  },
]

// Exact Level 1 matrix: M = R(30°) * diag(2.5, 0.8), so σ₁ = 2.5, σ₂ = 0.8
const LEVEL1_MATRIX: Mat2 = mulMat(rotMat(Math.PI / 6), { a: 2.5, b: 0, c: 0, d: 0.8 })

/** Compute cumulative 2x2 transformation matrix at SVD animation timeline step in [0, 3] */
function computeStepMatrix(svd: SVD2x2, step: number): Mat2 {
  const s = clamp(step, 0, 3)
  if (s <= 1) {
    return rotMat(lerp(0, svd.thetaV, s))
  }
  const vt = rotMat(svd.thetaV)
  if (s <= 2) {
    const t = s - 1
    const sigma: Mat2 = {
      a: lerp(1, svd.S.s1, t),
      b: 0,
      c: 0,
      d: lerp(1, svd.signedS2, t),
    }
    return mulMat(sigma, vt)
  }
  const t = s - 2
  const sigma: Mat2 = { a: svd.S.s1, b: 0, c: 0, d: svd.signedS2 }
  return mulMat(rotMat(lerp(0, svd.thetaU, t)), mulMat(sigma, vt))
}

function getStepStageMeta(step: number): { index: 0 | 1 | 2 | 3; badge: string; desc: string; color: string } {
  if (step < 0.05) {
    return {
      index: 0,
      badge: '初始状态 I',
      desc: '单位圆与小狐狸尚未变形，注意圆内那对互相垂直的红绿输入主轴。',
      color: '#57534E',
    }
  }
  if (step <= 1.0) {
    return {
      index: 1,
      badge: '第 1 步 · Vᵀ 旋转对齐',
      desc: '纯旋转！把输入空间里最关键的一对垂直主轴，精准转到横轴和纵轴上。',
      color: '#2563EB',
    }
  }
  if (step <= 2.0) {
    return {
      index: 2,
      badge: '第 2 步 · Σ 沿轴拉伸',
      desc: '纯粹的横竖伸缩！单位圆沿横轴拉成 σ₁、沿纵轴拉成 σ₂，变成标准椭圆。',
      color: ACCENT_ROSE,
    }
  }
  return {
    index: 3,
    badge: '第 3 步 · U 最终旋转',
    desc: '纯旋转！把拉伸好的椭圆整体摆正到最终朝向——完整复原原矩阵 M！',
    color: '#7C3AED',
  }
}

// Module-level lazy cache for built-in 80x80 procedural image SVDs
let builtInSpecsCache: SampleCanvasSpec[] | null = null
const builtInSVDCache = new Map<string, ImageSVDData>()

function getBuiltInSpecs(): SampleCanvasSpec[] {
  if (!builtInSpecsCache) {
    builtInSpecsCache = createBuiltInSampleCanvases()
  }
  return builtInSpecsCache
}

function getBuiltInSVD(id: string): ImageSVDData {
  const cached = builtInSVDCache.get(id)
  if (cached) return cached
  const spec = getBuiltInSpecs().find((s) => s.id === id) ?? getBuiltInSpecs()[0]
  const data = computeImageSVDFromCanvas(spec.canvas, spec.id, spec.name, spec.desc, 80)
  builtInSVDCache.set(spec.id, data)
  return data
}

/** Crisp RGBA buffer renderer */
const RgbaCanvas: React.FC<{
  rgba: Uint8ClampedArray
  width: number
  height: number
  pixelated?: boolean
  className?: string
}> = ({ rgba, width, height, pixelated = false, className = '' }) => {
  const ref = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const imgData = ctx.createImageData(width, height)
    imgData.data.set(rgba)
    ctx.putImageData(imgData, 0, 0)
  }, [rgba, width, height])

  return (
    <canvas
      ref={ref}
      style={{ imageRendering: pixelated ? 'pixelated' : 'auto' }}
      className={className}
    />
  )
}

/** Interactive Singular Value Spectrum Bar Chart */
const SingularValueSpectrum: React.FC<{
  values: number[]
  rankK: number
  maxDisplayBars?: number
  onSelectK?: (k: number) => void
}> = ({ values, rankK, maxDisplayBars = 40, onSelectK }) => {
  const barCount = Math.min(values.length, maxDisplayBars)
  const maxVal = Math.max(values[0] ?? 1, 1e-6)
  // Mild power transform so tail decay remains readable while preserving dramatic drop
  const normHeight = (v: number) => {
    if (v <= 1e-6) return 0
    return Math.pow(v / maxVal, 0.45)
  }

  const svgW = 480
  const svgH = 92
  const padL = 6
  const padR = 6
  const padT = 10
  const padB = 18
  const plotW = svgW - padL - padR
  const plotH = svgH - padT - padB
  const stepW = plotW / barCount
  const barW = Math.max(2, stepW - 2)

  const clampedK = clamp(rankK, 1, values.length)
  const cutoffX = padL + Math.min(clampedK, barCount) * stepW

  return (
    <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
      <div className="mb-1.5 flex items-center justify-between text-[11px]">
        <span className="font-bold text-[#3F3B36]">
          奇异值能量谱 <span className="font-normal text-[#8B857C]">(点击柱子可直达对应秩 k)</span>
        </span>
        <span className="font-mono font-bold text-[#DB2777]">
          保留前 {clampedK} / {values.length} 个
        </span>
      </div>
      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        className="w-full h-[88px] overflow-visible select-none"
      >
        {/* Subtle horizontal baseline */}
        <line
          x1={padL}
          y1={padT + plotH}
          x2={svgW - padR}
          y2={padT + plotH}
          stroke="#DDD6C9"
          strokeWidth={1}
        />

        {Array.from({ length: barCount }, (_, i) => {
          const val = values[i] ?? 0
          const h = Math.max(val > 1e-4 ? 2 : 0, normHeight(val) * plotH)
          const x = padL + i * stepW + (stepW - barW) / 2
          const y = padT + plotH - h
          const active = i < clampedK
          return (
            <g
              key={i}
              onClick={() => onSelectK?.(i + 1)}
              className={onSelectK ? 'cursor-pointer' : undefined}
            >
              {/* Invisible taller hit area for easy clicking */}
              <rect
                x={padL + i * stepW}
                y={padT}
                width={stepW}
                height={plotH}
                fill="transparent"
              />
              <rect
                x={x}
                y={y}
                width={barW}
                height={h}
                rx={1.5}
                fill={active ? ACCENT_ROSE : '#D6CFC2'}
                opacity={active ? 0.92 : 0.72}
              />
            </g>
          )
        })}

        {/* Cutoff line */}
        {clampedK <= barCount && (
          <line
            x1={cutoffX}
            y1={padT - 4}
            x2={cutoffX}
            y2={padT + plotH + 2}
            stroke={ACCENT_ROSE}
            strokeWidth={1.6}
            strokeDasharray="3 2"
          />
        )}

        {/* Axis labels */}
        <text x={padL + 2} y={svgH - 4} fontSize={9.5} fill="#8B857C" fontFamily="ui-monospace, monospace">
          σ₁ (主轮廓)
        </text>
        <text
          x={svgW / 2}
          y={svgH - 4}
          textAnchor="middle"
          fontSize={9.5}
          fill="#8B857C"
          fontFamily="ui-monospace, monospace"
        >
          σ_{Math.round(barCount / 2)}
        </text>
        <text
          x={svgW - padR - 2}
          y={svgH - 4}
          textAnchor="end"
          fontSize={9.5}
          fill="#8B857C"
          fontFamily="ui-monospace, monospace"
        >
          σ_{barCount} (细节/噪点)
        </text>
      </svg>
    </div>
  )
}

export const Ch7SVD: React.FC<Ch7SVDProps> = ({ onNavigate }) => {
  const [mode, setMode] = useState<ChapterMode>('explore')

  // Explore sub-tab: geometry vs image compressor
  const [exploreTab, setExploreTab] = useState<ExploreTab>('geometry')

  // --- Geometry Explore State ---
  const [geoPresetId, setGeoPresetId] = useState<string>(GEOMETRY_PRESETS[0].id)
  const [geoMatrix, setGeoMatrix] = useState<Mat2>(GEOMETRY_PRESETS[0].mat)
  const [geoStep, setGeoStep] = useState<number>(3)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)

  // --- Image Explore State ---
  const [exploreImageId, setExploreImageId] = useState<string>('sunset')
  const [exploreRank, setExploreRank] = useState<number>(8)
  const [customImageSVD, setCustomImageSVD] = useState<ImageSVDData | null>(null)
  const [isComputingUpload, setIsComputingUpload] = useState<boolean>(false)
  const [uploadError, setUploadError] = useState<string | null>(null)

  // --- Level 1 State (Geometry: Read σ₁ = 2.5, σ₂ = 0.8) ---
  const [l1Step, setL1Step] = useState<number>(3)
  const [l1Playing, setL1Playing] = useState<boolean>(false)
  const [guessS1, setGuessS1] = useState<number>(1.0)
  const [guessS2, setGuessS2] = useState<number>(1.0)

  // --- Level 2 State (Image: Sunset sweet spot, start k = 1) ---
  const [l2Rank, setL2Rank] = useState<number>(1)

  // --- Level 3 State (Image: Compare noisy vs geometric, start noisy k = 20) ---
  const [l3ImageId, setL3ImageId] = useState<'noisy' | 'geometric'>('noisy')
  const [l3Rank, setL3Rank] = useState<number>(20)

  // Stop animations when switching modes/tabs
  useEffect(() => {
    setIsPlaying(false)
    setL1Playing(false)
  }, [mode, exploreTab])

  // Smooth rAF playback for Explore geometry
  useEffect(() => {
    if (!isPlaying) return
    let rafId = 0
    let lastTs = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000)
      lastTs = now
      setGeoStep((prev) => {
        const next = prev + dt * 0.72
        if (next >= 3) {
          setIsPlaying(false)
          return 3
        }
        return next
      })
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [isPlaying])

  // Smooth rAF playback for Level 1 geometry
  useEffect(() => {
    if (!l1Playing) return
    let rafId = 0
    let lastTs = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000)
      lastTs = now
      setL1Step((prev) => {
        const next = prev + dt * 0.72
        if (next >= 3) {
          setL1Playing(false)
          return 3
        }
        return next
      })
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [l1Playing])

  // Determine whether right pane shows Geometry Canvas or Image Compressor
  const showImageStage =
    mode === 'level2' || mode === 'level3' || (mode === 'explore' && exploreTab === 'image')

  // Active geometry matrix & step
  const activeGeoMatrix = mode === 'level1' ? LEVEL1_MATRIX : geoMatrix
  const activeGeoStep = mode === 'level1' ? l1Step : geoStep
  const activeGeoSVD = useMemo(() => svd2x2(activeGeoMatrix), [activeGeoMatrix])
  const currentStepMat = useMemo(
    () => computeStepMatrix(activeGeoSVD, activeGeoStep),
    [activeGeoSVD, activeGeoStep],
  )

  // Level 1 solved check
  const l1Solved = Math.abs(guessS1 - 2.5) <= 0.15 && Math.abs(guessS2 - 0.8) <= 0.15

  // Active image SVD data (lazy computed & cached on demand!)
  const activeImageData: ImageSVDData | null = useMemo(() => {
    if (!showImageStage) return null
    if (mode === 'level2') return getBuiltInSVD('sunset')
    if (mode === 'level3') return getBuiltInSVD(l3ImageId)
    if (exploreImageId === 'custom' && customImageSVD) return customImageSVD
    return getBuiltInSVD(exploreImageId)
  }, [showImageStage, mode, l3ImageId, exploreImageId, customImageSVD])

  const activeRankK = useMemo(() => {
    if (!activeImageData) return 1
    const raw = mode === 'level2' ? l2Rank : mode === 'level3' ? l3Rank : exploreRank
    return clamp(Math.round(raw), 1, activeImageData.rank)
  }, [activeImageData, mode, l2Rank, l3Rank, exploreRank])

  const reconstructedRgba = useMemo(() => {
    if (!activeImageData) return null
    return reconstructImageRGBA(activeImageData, activeRankK)
  }, [activeImageData, activeRankK])

  // Level 2 metrics & solved check (only evaluate when needed or cheaply from cache when in level2)
  const l2Data = useMemo(() => (mode === 'level2' ? getBuiltInSVD('sunset') : null), [mode])
  const l2Energy = l2Data ? (l2Data.energyAtK[clamp(l2Rank, 1, l2Data.rank)] ?? 0) : 0
  const l2Storage = l2Data ? (l2Data.storageRatioAtK[clamp(l2Rank, 1, l2Data.rank)] ?? 1) : 1
  const l2EnergyOk = l2Energy >= 0.9
  const l2StorageOk = l2Storage <= 0.35
  const l2Solved = mode === 'level2' && l2EnergyOk && l2StorageOk

  // Level 3 metrics & solved check
  const l3Data = useMemo(() => (mode === 'level3' ? getBuiltInSVD(l3ImageId) : null), [mode, l3ImageId])
  const l3Energy = l3Data ? (l3Data.energyAtK[clamp(l3Rank, 1, l3Data.rank)] ?? 0) : 0
  const l3Storage = l3Data ? (l3Data.storageRatioAtK[clamp(l3Rank, 1, l3Data.rank)] ?? 1) : 1
  const l3IsGeo = l3ImageId === 'geometric'
  const l3RankOk = l3Rank <= 4
  const l3EnergyOk = l3Energy >= 0.98
  const l3Solved = mode === 'level3' && l3IsGeo && l3RankOk && l3EnergyOk

  // Handle local image file upload -> real in-browser SVD
  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    setUploadError(null)
    setIsComputingUpload(true)

    const reader = new FileReader()
    reader.onload = () => {
      const img = new Image()
      img.onload = () => {
        // Yield a frame so "正在计算 SVD..." paints cleanly
        window.setTimeout(() => {
          try {
            const tempCanvas = document.createElement('canvas')
            tempCanvas.width = img.naturalWidth || img.width
            tempCanvas.height = img.naturalHeight || img.height
            const ctx = tempCanvas.getContext('2d')
            if (!ctx) throw new Error('无法读取图片像素')
            ctx.drawImage(img, 0, 0)
            const data = computeImageSVDFromCanvas(
              tempCanvas,
              'custom',
              file.name.replace(/\.[^.]+$/, '').slice(0, 18) || '我的图片',
              `本地上传图片（自动缩放至 ${Math.min(80, tempCanvas.width)}×${Math.min(80, tempCanvas.height)} 实时分解）`,
              80,
            )
            setCustomImageSVD(data)
            setExploreImageId('custom')
            setExploreRank(Math.min(10, data.rank))
          } catch {
            setUploadError('解析图片失败，请尝试换一张 PNG/JPG 图片。')
          } finally {
            setIsComputingUpload(false)
          }
        }, 20)
      }
      img.onerror = () => {
        setUploadError('无法读取该图片文件，请检查格式。')
        setIsComputingUpload(false)
      }
      img.src = String(reader.result)
    }
    reader.onerror = () => {
      setUploadError('读取本地文件失败。')
      setIsComputingUpload(false)
    }
    reader.readAsDataURL(file)
    // Reset input so re-uploading the same file triggers onChange
    e.target.value = ''
  }

  // Geometry direct drag handles (enabled in Explore Geometry when step >= 2.98)
  const geoHandles: DragHandle[] = useMemo(() => {
    if (mode !== 'explore' || exploreTab !== 'geometry' || geoStep < 2.98) return []
    const { iHat, jHat } = matBasis(geoMatrix)
    return [
      { id: 'iHat', pos: iHat },
      { id: 'jHat', pos: jHat },
    ]
  }, [mode, exploreTab, geoStep, geoMatrix])

  const handleDragGeoBasis = useCallback((id: string, worldPos: Vec2) => {
    const snapped = snapVecIfClose(
      { x: clamp(worldPos.x, -3.5, 3.5), y: clamp(worldPos.y, -3.5, 3.5) },
      0.25,
      0.1,
    )
    setGeoPresetId('custom')
    setGeoMatrix((prev) => {
      const { iHat, jHat } = matBasis(prev)
      return id === 'iHat' ? matFromBasis(snapped, jHat) : matFromBasis(iHat, snapped)
    })
  }, [])

  // Render callback for Geometry SVD CanvasStage
  const renderGeometryCanvas = useCallback(
    (ctx: CanvasRenderingContext2D, vp: Viewport, activeHandleId: string | null) => {
      clearPaper(ctx, vp)
      drawStaticGrid(ctx, vp, { showNumbers: true })

      // Soft rose transformed grid
      drawTransformedGrid(ctx, vp, currentStepMat, {
        range: 6,
        color: 'rgba(219, 39, 119, 0.11)',
        axisColor: 'rgba(219, 39, 119, 0.28)',
      })

      // Faint dashed reference unit circle (original before SVD)
      drawCircle(ctx, vp, { x: 0, y: 0 }, 1, {
        stroke: '#A8A29E',
        lineWidth: 1.5,
        dash: [5, 5],
      })

      // Transforming unit circle -> ellipse!
      const segments = 96
      ctx.save()
      ctx.beginPath()
      for (let i = 0; i <= segments; i++) {
        const ang = (i / segments) * Math.PI * 2
        const pt = applyMat(currentStepMat, { x: Math.cos(ang), y: Math.sin(ang) })
        const sc = worldToScreen(vp, pt)
        if (i === 0) ctx.moveTo(sc.x, sc.y)
        else ctx.lineTo(sc.x, sc.y)
      }
      ctx.closePath()
      ctx.fillStyle = 'rgba(219, 39, 119, 0.09)'
      ctx.fill()
      ctx.strokeStyle = ACCENT_ROSE
      ctx.lineWidth = 2.6
      ctx.stroke()
      ctx.restore()

      // Storybook fox transforming along with the space
      drawFox(ctx, vp, currentStepMat, { alpha: 0.86 })

      // Input principal axes v1, v2 (orthogonal unit vectors mapped by V^T onto x/y)
      const v1: Vec2 = { x: Math.cos(-activeGeoSVD.thetaV), y: Math.sin(-activeGeoSVD.thetaV) }
      const v2: Vec2 = { x: -Math.sin(-activeGeoSVD.thetaV), y: Math.cos(-activeGeoSVD.thetaV) }
      const p1 = applyMat(currentStepMat, v1)
      const p2 = applyMat(currentStepMat, v2)

      // Full ellipse diameter guide lines (from -p1 to +p1 and -p2 to +p2)
      const drawDiameter = (p: Vec2, color: string) => {
        const a = worldToScreen(vp, { x: -p.x, y: -p.y })
        const b = worldToScreen(vp, p)
        ctx.save()
        ctx.strokeStyle = color
        ctx.globalAlpha = 0.35
        ctx.lineWidth = 1.6
        ctx.setLineDash([4, 4])
        ctx.beginPath()
        ctx.moveTo(a.x, a.y)
        ctx.lineTo(b.x, b.y)
        ctx.stroke()
        ctx.restore()
      }
      drawDiameter(p1, PALETTE.iHat)
      drawDiameter(p2, PALETTE.jHat)

      // Right-angle perpendicularity square between p1 and p2 (always 90° throughout all 3 steps!)
      const l1 = Math.hypot(p1.x, p1.y)
      const l2 = Math.hypot(p2.x, p2.y)
      if (l1 > 0.25 && l2 > 0.25) {
        const u1 = { x: p1.x / l1, y: p1.y / l1 }
        const u2 = { x: p2.x / l2, y: p2.y / l2 }
        const sq = Math.min(0.24, l1 * 0.35, l2 * 0.35)
        const c1 = worldToScreen(vp, { x: u1.x * sq, y: u1.y * sq })
        const c2 = worldToScreen(vp, { x: (u1.x + u2.x) * sq, y: (u1.y + u2.y) * sq })
        const c3 = worldToScreen(vp, { x: u2.x * sq, y: u2.y * sq })
        ctx.save()
        ctx.strokeStyle = PALETTE.gold
        ctx.lineWidth = 1.8
        ctx.beginPath()
        ctx.moveTo(c1.x, c1.y)
        ctx.lineTo(c2.x, c2.y)
        ctx.lineTo(c3.x, c3.y)
        ctx.stroke()
        ctx.restore()
      }

      // Labels for principal axes (hide exact answer in Level 1 until solved!)
      const hideExactInL1 = mode === 'level1' && !l1Solved
      const label1 = hideExactInL1
        ? '长半轴 σ₁ = ?'
        : activeGeoStep < 1.05
          ? 'v₁ (长度 1)'
          : `σ₁ = ${fmtNum(l1, 2)}`
      const label2 = hideExactInL1
        ? '短半轴 σ₂ = ?'
        : activeGeoStep < 1.05
          ? 'v₂ (长度 1)'
          : `σ₂ = ${fmtNum(l2, 2)}`

      // Draw principal axis arrows
      drawArrow(ctx, vp, { x: 0, y: 0 }, p1, {
        color: PALETTE.iHat,
        lineWidth: 3.4,
        label: label1,
        labelOffset: { x: 18, y: -16 },
      })
      drawArrow(ctx, vp, { x: 0, y: 0 }, p2, {
        color: PALETTE.jHat,
        lineWidth: 3.4,
        label: label2,
        labelOffset: { x: -16, y: -18 },
      })

      // In Explore Geometry at final step = 3, also draw draggable basis handles (subtle)
      if (geoHandles.length > 0) {
        const { iHat, jHat } = matBasis(geoMatrix)
        drawArrow(ctx, vp, { x: 0, y: 0 }, iHat, {
          color: '#2563EB',
          lineWidth: 1.8,
          dashed: true,
          headSize: 8,
          handle: true,
          active: activeHandleId === 'iHat',
        })
        drawArrow(ctx, vp, { x: 0, y: 0 }, jHat, {
          color: '#7C3AED',
          lineWidth: 1.8,
          dashed: true,
          headSize: 8,
          handle: true,
          active: activeHandleId === 'jHat',
        })
        const scI = worldToScreen(vp, iHat)
        const scJ = worldToScreen(vp, jHat)
        drawPillLabel(ctx, scI.x, scI.y + 18, '拖 î', '#2563EB')
        drawPillLabel(ctx, scJ.x, scJ.y + 18, '拖 ĵ', '#7C3AED')
      }

      drawOriginDot(ctx, vp)
    },
    [currentStepMat, activeGeoSVD, activeGeoStep, mode, l1Solved, geoHandles.length, geoMatrix],
  )

  // Step setter helper for Explore / Levels
  const setActiveRank = (nextK: number) => {
    if (mode === 'level2') setL2Rank(nextK)
    else if (mode === 'level3') setL3Rank(nextK)
    else setExploreRank(nextK)
  }

  // --- Levels Configuration ---
  const levels: [LevelSpec, LevelSpec, LevelSpec] = [
    {
      id: 'level1',
      storageKey: 'ch7-1',
      badge: '热身关',
      title: '读懂椭圆奇异值半轴',
      goal: '右侧画布展示了一个被未知矩阵 M 变形后的斜椭圆。请拖动下方三步拆解滑块观察椭圆变形过程，并测出它的两个奇异值（长半轴 σ₁ 与短半轴 σ₂）！',
      hint: '把步骤滑块拖到第 2 步（Σ 沿轴拉伸）！此时红绿主轴刚好平躺在横轴和纵轴上，对着坐标网格刻度一眼就能读出 σ₁ ≈ 2.5、σ₂ ≈ 0.8。',
      successText: '精准命中！旋转不会改变长度，矩阵的奇异值 σ₁ = 2.5、σ₂ = 0.8 就是单位圆变形后椭圆的长短半轴长度！',
      isSolved: l1Solved,
      onReset: () => {
        setL1Step(3)
        setL1Playing(false)
        setGuessS1(1.0)
        setGuessS2(1.0)
      },
      controls: (
        <div className="space-y-4">
          {/* Step scrubber + Play + Quick align */}
          <div className="space-y-2 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-extrabold text-[#3F3B36]">三步拆解观察器</span>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => {
                    setL1Playing(false)
                    setL1Step(2)
                  }}
                  className="rounded-lg border border-[#DB2777]/35 bg-[#FDF2F8] px-2.5 py-1 text-[11px] font-bold text-[#DB2777] hover:bg-[#FCE7F3] cursor-pointer"
                >
                  跳到第 2 步测量
                </button>
                <button
                  onClick={() => {
                    if (l1Playing) {
                      setL1Playing(false)
                    } else {
                      if (l1Step >= 2.98) setL1Step(0)
                      setL1Playing(true)
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#DB2777] px-2.5 py-1 text-[11px] font-bold text-white hover:brightness-105 cursor-pointer"
                >
                  {l1Playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                  {l1Playing ? '暂停' : '播放'}
                </button>
              </div>
            </div>
            <WarmSlider
              label={getStepStageMeta(l1Step).badge}
              value={l1Step}
              min={0}
              max={3}
              step={0.02}
              color={getStepStageMeta(l1Step).color}
              onChange={(v) => {
                setL1Playing(false)
                setL1Step(v)
              }}
            />
          </div>

          {/* Guess sliders */}
          <div className="space-y-3">
            <WarmSlider
              label="猜一猜长半轴 σ₁"
              value={guessS1}
              min={0.2}
              max={3.5}
              step={0.1}
              color={PALETTE.iHat}
              onChange={setGuessS1}
            />
            <WarmSlider
              label="猜一猜短半轴 σ₂"
              value={guessS2}
              min={0.2}
              max={3.5}
              step={0.1}
              color={PALETTE.jHat}
              onChange={setGuessS2}
            />
          </div>

          {/* Live tolerance feedback */}
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div
              className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-2 font-bold ${
                Math.abs(guessS1 - 2.5) <= 0.15
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
              }`}
            >
              {Math.abs(guessS1 - 2.5) <= 0.15 ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#16A34A]" />
              ) : (
                <Circle className="h-3.5 w-3.5 shrink-0 text-[#A8A29E]" />
              )}
              <span>σ₁ 读数：{Math.abs(guessS1 - 2.5) <= 0.15 ? '准确！' : '再对对格子'}</span>
            </div>
            <div
              className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-2 font-bold ${
                Math.abs(guessS2 - 0.8) <= 0.15
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
              }`}
            >
              {Math.abs(guessS2 - 0.8) <= 0.15 ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#16A34A]" />
              ) : (
                <Circle className="h-3.5 w-3.5 shrink-0 text-[#A8A29E]" />
              )}
              <span>σ₂ 读数：{Math.abs(guessS2 - 0.8) <= 0.15 ? '准确！' : '再对对格子'}</span>
            </div>
          </div>
        </div>
      ),
    },
    {
      id: 'level2',
      storageKey: 'ch7-2',
      badge: '实操关',
      title: '图片压缩黄金甜点区',
      goal: '当前「暖色日落山峦」只保留了 k = 1 个奇异值，画面糊成一团。请调节秩 k，同时达成：保留信息能量 ≥ 90% 且 存储占比 ≤ 35%！',
      hint: '试着把 k 从 1 慢慢往右拖到 4 ~ 12 之间！你会发现只需 10% ~ 30% 的存储体积，日落、群山与帆船就已经清晰还原，能量早已突破 90%！',
      successText: `太棒了！只用前 ${l2Rank} 个奇异值（仅占原图 ${(l2Storage * 100).toFixed(1)}% 存储空间），就留住了 ${(l2Energy * 100).toFixed(1)}% 的画面精华，这就是低秩压缩的威力！`,
      isSolved: l2Solved,
      onReset: () => setL2Rank(1),
      controls: (
        <div className="space-y-3.5">
          <div className="space-y-2">
            <WarmSlider
              label="保留奇异值个数 k"
              value={l2Rank}
              min={1}
              max={l2Data?.rank ?? 80}
              step={1}
              color={ACCENT_ROSE}
              onChange={(v) => setL2Rank(Math.round(v))}
            />
            <div className="flex items-center justify-between gap-2">
              <button
                onClick={() => setL2Rank((k) => Math.max(1, k - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1 text-xs font-bold text-[#57534E] hover:bg-[#EFEAE0] cursor-pointer"
              >
                <Minus className="h-3.5 w-3.5" /> 减 1
              </button>
              <span className="text-[11px] font-medium text-[#8B857C]">
                也可点击右侧柱状图快速选秩
              </span>
              <button
                onClick={() => setL2Rank((k) => Math.min(l2Data?.rank ?? 80, k + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1 text-xs font-bold text-[#57534E] hover:bg-[#EFEAE0] cursor-pointer"
              >
                加 1 <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Two live requirement pills */}
          <div className="space-y-2">
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-bold ${
                l2EnergyOk
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#FDE68A] bg-[#FFFBEB] text-[#B45309]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                {l2EnergyOk ? (
                  <CheckCircle2 className="h-4 w-4 text-[#16A34A]" />
                ) : (
                  <Circle className="h-4 w-4 text-[#D97706]" />
                )}
                信息能量 ≥ 90%
              </span>
              <span className="font-mono">{(l2Energy * 100).toFixed(1)}%</span>
            </div>
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs font-bold ${
                l2StorageOk
                  ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                  : 'border-[#FDE68A] bg-[#FFFBEB] text-[#B45309]'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                {l2StorageOk ? (
                  <CheckCircle2 className="h-4 w-4 text-[#16A34A]" />
                ) : (
                  <Circle className="h-4 w-4 text-[#D97706]" />
                )}
                存储占比 ≤ 35%
              </span>
              <span className="font-mono">{(l2Storage * 100).toFixed(1)}%</span>
            </div>
          </div>
        </div>
      ),
    },
    {
      id: 'level3',
      storageKey: 'ch7-3',
      badge: '脑洞关',
      title: '极简图与噪点图洞察',
      goal: '在「高频纹理噪点」与「极简几何旗帜」之间来回切换，对比它们的奇异值衰减速度！随后切到「极简几何旗帜」，找出一个极小的秩 k ≤ 4，却已留住 ≥ 98% 的能量！',
      hint: '先看看「高频纹理噪点」在 k=20 时能量还不到 90%，柱子平缓拖尾；再点「极简几何旗帜」，横平竖直的色块矩阵天生极低秩，把 k 调到 3 或 4 就接近 100% 完美还原！',
      successText: `洞察满分！「极简几何旗帜」本质上只有极少种横竖条纹组合，k = ${l3Rank} 就锁住了 ${(l3Energy * 100).toFixed(2)}% 的能量；而随机噪点毫无规律可压缩——SVD 一眼就能看穿数据的内在复杂度（有效秩）！`,
      isSolved: l3Solved,
      onReset: () => {
        setL3ImageId('noisy')
        setL3Rank(20)
      },
      controls: (
        <div className="space-y-3.5">
          {/* Toggle between noisy & geometric */}
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                { id: 'noisy', label: '高频纹理噪点', sub: '随机杂乱 · 难压缩' },
                { id: 'geometric', label: '极简几何旗帜', sub: '横平竖直 · 极低秩' },
              ] as const
            ).map((opt) => {
              const active = l3ImageId === opt.id
              return (
                <button
                  key={opt.id}
                  onClick={() => setL3ImageId(opt.id)}
                  className={`rounded-xl border p-2.5 text-left transition cursor-pointer ${
                    active
                      ? 'border-[#DB2777] bg-[#FDF2F8] shadow-xs'
                      : 'border-[#E6DFD3] bg-[#FAF7F0] hover:border-[#CFC5B4]'
                  }`}
                >
                  <div className="text-xs font-extrabold text-[#1F1D1A]">{opt.label}</div>
                  <div className="mt-0.5 text-[11px] text-[#57534E]">{opt.sub}</div>
                </button>
              )
            })}
          </div>

          <div className="space-y-2">
            <WarmSlider
              label="调节保留秩 k"
              value={l3Rank}
              min={1}
              max={l3Data?.rank ?? 80}
              step={1}
              color={ACCENT_ROSE}
              onChange={(v) => setL3Rank(Math.round(v))}
            />
            <div className="flex items-center justify-between gap-2">
              <button
                onClick={() => setL3Rank((k) => Math.max(1, k - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1 text-xs font-bold text-[#57534E] hover:bg-[#EFEAE0] cursor-pointer"
              >
                <Minus className="h-3.5 w-3.5" /> 减 1
              </button>
              <span className="font-mono text-[11px] font-bold text-[#57534E]">
                存储占比 {(l3Storage * 100).toFixed(1)}%
              </span>
              <button
                onClick={() => setL3Rank((k) => Math.min(l3Data?.rank ?? 80, k + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E6DFD3] bg-[#FAF7F0] px-2.5 py-1 text-xs font-bold text-[#57534E] hover:bg-[#EFEAE0] cursor-pointer"
              >
                加 1 <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* 3 live goal checks */}
          <div className="space-y-1.5 text-xs">
            {[
              { ok: l3IsGeo, label: '切换到「极简几何旗帜」', val: l3IsGeo ? '已选中' : '当前是噪点图' },
              { ok: l3RankOk, label: '使用极小秩 k ≤ 4', val: `k = ${l3Rank}` },
              { ok: l3EnergyOk, label: '保留信息能量 ≥ 98%', val: `${(l3Energy * 100).toFixed(1)}%` },
            ].map((item, idx) => (
              <div
                key={idx}
                className={`flex items-center justify-between rounded-xl border px-3 py-1.5 font-bold ${
                  item.ok
                    ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                    : 'border-[#EAE2D6] bg-[#FAF7F0] text-[#57534E]'
                }`}
              >
                <span className="inline-flex items-center gap-1.5">
                  {item.ok ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-[#16A34A]" />
                  ) : (
                    <Circle className="h-3.5 w-3.5 text-[#A8A29E]" />
                  )}
                  {item.label}
                </span>
                <span className="font-mono">{item.val}</span>
              </div>
            ))}
          </div>
        </div>
      ),
    },
  ]

  // --- Explore Left Controls ---
  const exploreControls = (
    <div className="space-y-4">
      {/* 2-Tab Sub-switcher right inside Explore */}
      <div className="grid grid-cols-2 gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#F3EFE7] p-1">
        <button
          onClick={() => setExploreTab('geometry')}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
            exploreTab === 'geometry'
              ? 'bg-[#FFFDF9] text-[#DB2777] shadow-xs'
              : 'text-[#57534E] hover:text-[#1F1D1A]'
          }`}
        >
          <RotateCw className="h-3.5 w-3.5" />
          <span>几何三步拆解</span>
        </button>
        <button
          onClick={() => setExploreTab('image')}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-bold transition cursor-pointer ${
            exploreTab === 'image'
              ? 'bg-[#FFFDF9] text-[#DB2777] shadow-xs'
              : 'text-[#57534E] hover:text-[#1F1D1A]'
          }`}
        >
          <ImageIcon className="h-3.5 w-3.5" />
          <span>本地图片压缩台</span>
        </button>
      </div>

      {exploreTab === 'geometry' ? (
        <div className="space-y-3.5">
          {/* Presets */}
          <div>
            <div className="mb-1.5 text-[11px] font-bold text-[#8B857C]">选择 2×2 变换矩阵</div>
            <div className="grid grid-cols-2 gap-1.5">
              {GEOMETRY_PRESETS.map((p) => {
                const active = geoPresetId === p.id
                return (
                  <button
                    key={p.id}
                    onClick={() => {
                      setGeoPresetId(p.id)
                      setGeoMatrix(p.mat)
                      setIsPlaying(false)
                      setGeoStep(0)
                      window.setTimeout(() => setIsPlaying(true), 40)
                    }}
                    className={`rounded-xl border px-2.5 py-2 text-left transition cursor-pointer ${
                      active
                        ? 'border-[#DB2777] bg-[#FDF2F8] text-[#9D174D]'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4]'
                    }`}
                  >
                    <div className="text-xs font-extrabold">{p.label}</div>
                    <div className="mt-0.5 text-[10px] text-[#57534E] line-clamp-1">{p.desc}</div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* 3-Step Timeline Scrubber + Play/Pause */}
          <div className="space-y-2.5 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
            <div className="flex items-center justify-between gap-2">
              <span
                className="rounded-full px-2.5 py-0.5 text-[11px] font-extrabold text-white"
                style={{ backgroundColor: getStepStageMeta(geoStep).color }}
              >
                {getStepStageMeta(geoStep).badge}
              </span>
              <button
                onClick={() => {
                  if (isPlaying) {
                    setIsPlaying(false)
                  } else {
                    if (geoStep >= 2.98) setGeoStep(0)
                    setIsPlaying(true)
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#DB2777] px-3 py-1 text-xs font-bold text-white shadow-xs hover:brightness-105 cursor-pointer"
              >
                {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{isPlaying ? '暂停' : geoStep >= 2.98 ? '重播三步' : '播放三步'}</span>
              </button>
            </div>

            <WarmSlider
              label="三步变形进度 (Vᵀ → Σ → U)"
              value={geoStep}
              min={0}
              max={3}
              step={0.02}
              color={getStepStageMeta(geoStep).color}
              onChange={(v) => {
                setIsPlaying(false)
                setGeoStep(v)
              }}
            />

            {/* Quick stage snap pills */}
            <div className="grid grid-cols-4 gap-1">
              {[
                { val: 0, label: '0 原态' },
                { val: 1, label: '1 Vᵀ对齐' },
                { val: 2, label: '2 Σ拉伸' },
                { val: 3, label: '3 U终态' },
              ].map((st) => (
                <button
                  key={st.val}
                  onClick={() => {
                    setIsPlaying(false)
                    setGeoStep(st.val)
                  }}
                  className={`rounded-lg py-1 text-[11px] font-bold transition cursor-pointer ${
                    Math.abs(geoStep - st.val) < 0.08
                      ? 'bg-[#1F1D1A] text-[#FFFDF9]'
                      : 'bg-[#FFFDF9] text-[#57534E] border border-[#E6DFD3] hover:bg-[#EFEAE0]'
                  }`}
                >
                  {st.label}
                </button>
              ))}
            </div>

            <p className="text-xs leading-relaxed text-[#57534E]">
              {getStepStageMeta(geoStep).desc}
            </p>
          </div>

          {/* Live Singular Values Readout */}
          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-xl border border-[#FECACA] bg-[#FEF2F2] px-3 py-2">
              <div className="text-[10px] font-bold text-[#B91C1C]">第一奇异值（长半轴）</div>
              <div className="font-mono text-base font-extrabold text-[#E85D4A]">
                σ₁ = {fmtNum(activeGeoSVD.S.s1, 2)}
              </div>
            </div>
            <div className="rounded-xl border border-[#BBF7D0] bg-[#F0FDF4] px-3 py-2">
              <div className="text-[10px] font-bold text-[#15803D]">第二奇异值（短半轴）</div>
              <div className="font-mono text-base font-extrabold text-[#16A34A]">
                σ₂ = {fmtNum(activeGeoSVD.S.s2, 2)}
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-3.5">
          {/* Built-in Sample Selector + Upload Local Image */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-bold text-[#8B857C]">选择示例图片或上传本地照片</span>
              <label className="inline-flex items-center gap-1 rounded-lg border border-[#DB2777]/40 bg-[#FDF2F8] px-2.5 py-1 text-[11px] font-bold text-[#DB2777] hover:bg-[#FCE7F3] cursor-pointer">
                <Upload className="h-3 w-3" />
                <span>{isComputingUpload ? '分解中...' : '上传本地图片'}</span>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {getBuiltInSpecs().map((spec) => {
                const active = exploreImageId === spec.id
                return (
                  <button
                    key={spec.id}
                    onClick={() => {
                      setExploreImageId(spec.id)
                      setExploreRank(spec.id === 'geometric' ? 3 : spec.id === 'sunset' ? 8 : 20)
                    }}
                    className={`rounded-xl border px-2 py-2 text-center text-xs font-bold transition cursor-pointer ${
                      active
                        ? 'border-[#DB2777] bg-[#FDF2F8] text-[#9D174D]'
                        : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#3F3B36] hover:border-[#CFC5B4]'
                    }`}
                  >
                    {spec.name}
                  </button>
                )
              })}
            </div>
            {customImageSVD && (
              <button
                onClick={() => setExploreImageId('custom')}
                className={`mt-1.5 w-full rounded-xl border px-3 py-1.5 text-left text-xs font-bold transition cursor-pointer ${
                  exploreImageId === 'custom'
                    ? 'border-[#DB2777] bg-[#FDF2F8] text-[#9D174D]'
                    : 'border-[#E6DFD3] bg-[#FAF7F0] text-[#57534E]'
                }`}
              >
                已上传：{customImageSVD.name}（{customImageSVD.width}×{customImageSVD.height}）
              </button>
            )}
            {uploadError && (
              <p className="mt-1.5 text-xs font-semibold text-[#DC2626]">{uploadError}</p>
            )}
          </div>

          {/* Rank k slider */}
          <div className="space-y-2 rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
            <WarmSlider
              label="保留前 k 个奇异值（清晰度调音台）"
              value={activeRankK}
              min={1}
              max={activeImageData?.rank ?? 80}
              step={1}
              color={ACCENT_ROSE}
              onChange={(v) => setExploreRank(Math.round(v))}
            />
            <div className="flex flex-wrap gap-1.5 pt-0.5">
              {[1, 3, 6, 12, 25, activeImageData?.rank ?? 80].map((presetK) => (
                <button
                  key={presetK}
                  onClick={() => setExploreRank(Math.min(presetK, activeImageData?.rank ?? 80))}
                  className={`rounded-lg px-2 py-0.5 font-mono text-[11px] font-bold transition cursor-pointer ${
                    activeRankK === presetK
                      ? 'bg-[#DB2777] text-white'
                      : 'border border-[#E6DFD3] bg-[#FFFDF9] text-[#57534E] hover:bg-[#EFEAE0]'
                  }`}
                >
                  {presetK === (activeImageData?.rank ?? 80) ? `满秩 ${presetK}` : `k=${presetK}`}
                </button>
              ))}
            </div>
          </div>

          {activeImageData && (
            <p className="text-xs leading-relaxed text-[#57534E]">{activeImageData.desc}</p>
          )}
        </div>
      )}
    </div>
  )

  // --- Right Stage Area ---
  const rightStage = showImageStage && activeImageData && reconstructedRgba ? (
    <div className="flex h-full w-full flex-col gap-3.5 overflow-y-auto rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] p-4 sm:p-5 shadow-[0_6px_28px_rgba(31,29,26,0.06)]">
      {/* Header strip */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="inline-flex h-7 w-7 items-center justify-center rounded-xl bg-[#FDF2F8] text-[#DB2777]">
            <Layers className="h-4 w-4" />
          </span>
          <div>
            <h3 className="text-sm font-extrabold text-[#1F1D1A]">
              {activeImageData.name} · 浏览器本地实时 SVD 压缩
            </h3>
            <p className="text-[11px] text-[#8B857C]">
              RGB 三通道矩阵尺寸 {activeImageData.width} × {activeImageData.height}（最大秩 {activeImageData.rank}）
            </p>
          </div>
        </div>
        {mode === 'explore' && (
          <label className="inline-flex items-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF7F0] px-3 py-1.5 text-xs font-bold text-[#3F3B36] hover:border-[#DB2777] hover:text-[#DB2777] cursor-pointer">
            <Upload className="h-3.5 w-3.5" />
            <span>换一张本地图</span>
            <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" />
          </label>
        )}
      </div>

      {/* Side-by-Side Original vs Rank-k Reconstructed Images */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 items-center">
        {/* Original */}
        <div className="flex flex-col items-center rounded-2xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
          <div className="mb-2 flex w-full items-center justify-between text-xs">
            <span className="font-extrabold text-[#3F3B36]">原图（满秩 {activeImageData.rank}）</span>
            <span className="rounded-full bg-[#EFEAE0] px-2 py-0.5 font-mono text-[10px] font-bold text-[#57534E]">
              100% 原始像素
            </span>
          </div>
          <div className="relative flex aspect-square w-full max-w-[260px] items-center justify-center overflow-hidden rounded-xl border border-[#DFD7C8] bg-[#1F1D1A] shadow-inner">
            <RgbaCanvas
              rgba={activeImageData.originalRgba}
              width={activeImageData.width}
              height={activeImageData.height}
              pixelated={activeImageData.id === 'geometric' || activeImageData.id === 'noisy'}
              className="h-full w-full object-contain"
            />
          </div>
        </div>

        {/* Reconstructed */}
        <div className="flex flex-col items-center rounded-2xl border-2 border-[#FBCFE8] bg-[#FFF8FB] p-3">
          <div className="mb-2 flex w-full items-center justify-between text-xs">
            <span className="font-extrabold text-[#9D174D]">
              前 {activeRankK} 个奇异值重建图
            </span>
            <span className="rounded-full bg-[#DB2777] px-2 py-0.5 font-mono text-[10px] font-bold text-white">
              Rank k = {activeRankK}
            </span>
          </div>
          <div className="relative flex aspect-square w-full max-w-[260px] items-center justify-center overflow-hidden rounded-xl border border-[#F5C2DB] bg-[#1F1D1A] shadow-inner">
            <RgbaCanvas
              rgba={reconstructedRgba}
              width={activeImageData.width}
              height={activeImageData.height}
              pixelated={activeImageData.id === 'geometric' || activeImageData.id === 'noisy'}
              className="h-full w-full object-contain"
            />
            {isComputingUpload && (
              <div className="absolute inset-0 flex items-center justify-center bg-[#1F1D1A]/65 text-xs font-bold text-white backdrop-blur-xs">
                正在本地计算 RGB SVD...
              </div>
            )}
          </div>
        </div>
      </div>

      {/* 3 Live Stat Cards */}
      {(() => {
        const energy = activeImageData.energyAtK[activeRankK] ?? 0
        const storage = activeImageData.storageRatioAtK[activeRankK] ?? 0
        const savedPct = Math.round((1 - storage) * 100)
        return (
          <div className="grid grid-cols-3 gap-2.5">
            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
              <div className="text-[11px] font-bold text-[#8B857C]">当前保留秩 k</div>
              <div className="mt-0.5 font-mono text-lg font-extrabold text-[#1F1D1A]">
                {activeRankK}
                <span className="text-xs font-semibold text-[#8B857C]"> / {activeImageData.rank}</span>
              </div>
              <div className="mt-0.5 text-[10px] text-[#57534E]">
                叠加 {activeRankK} 层简单条纹
              </div>
            </div>

            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
              <div className="text-[11px] font-bold text-[#8B857C]">信息能量保留率</div>
              <div
                className={`mt-0.5 font-mono text-lg font-extrabold ${
                  energy >= 0.9 ? 'text-[#16A34A]' : energy >= 0.78 ? 'text-[#D97706]' : 'text-[#E85D4A]'
                }`}
              >
                {(energy * 100).toFixed(1)}%
              </div>
              <div className="mt-0.5 text-[10px] text-[#57534E]">
                {energy >= 0.98 ? '几乎与原图无异' : energy >= 0.9 ? '主体已清晰保留' : '细节大量丢失'}
              </div>
            </div>

            <div className="rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] p-3">
              <div className="text-[11px] font-bold text-[#8B857C]">存储占用比</div>
              <div
                className={`mt-0.5 font-mono text-lg font-extrabold ${
                  storage <= 0.35 ? 'text-[#2563EB]' : storage <= 0.85 ? 'text-[#D97706]' : 'text-[#E85D4A]'
                }`}
              >
                {(storage * 100).toFixed(1)}%
              </div>
              <div className="mt-0.5 text-[10px] font-bold">
                {savedPct > 0 ? (
                  <span className="text-[#16A34A]">体积节省 {savedPct}%！</span>
                ) : (
                  <span className="text-[#D97706]">超过原图体积</span>
                )}
              </div>
            </div>
          </div>
        )
      })()}

      {/* Singular Value Spectrum Bar Chart */}
      <SingularValueSpectrum
        values={activeImageData.singularValuesCombined}
        rankK={activeRankK}
        maxDisplayBars={40}
        onSelectK={setActiveRank}
      />
    </div>
  ) : (
    <CanvasStage
      unitsRadius={3.8}
      handles={geoHandles}
      onDragHandle={handleDragGeoBasis}
      render={renderGeometryCanvas}
      hint={
        mode === 'level1'
          ? '把左侧步骤滑块拖到第 2 步（Σ 沿轴拉伸），即可对着坐标格子直接读出 σ₁ 和 σ₂！'
          : geoStep >= 2.98
            ? '拖动蓝色 î 或紫色 ĵ 手柄可自定义矩阵 M，然后点「重播三步」观看实时分解！'
            : '观察单位圆（灰虚线）如何在三步中旋转、沿轴拉伸成椭圆、再转到最终位置'
      }
      overlay={
        <>
          {mode === 'level1' ? (
            <div className="pointer-events-auto inline-flex items-center gap-2 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3.5 py-2 text-xs font-bold text-[#1F1D1A] shadow-sm backdrop-blur-xs">
              <Sparkles className="h-3.5 w-3.5 text-[#DB2777]" />
              <span>神秘矩阵 M · {getStepStageMeta(l1Step).badge}</span>
            </div>
          ) : (
            <MatrixBadge
              matrix={geoMatrix}
              label="M"
              iColor="#2563EB"
              jColor="#7C3AED"
              extra={
                <div className="font-mono text-[11px] font-bold text-[#DB2777]">
                  σ₁={fmtNum(activeGeoSVD.S.s1, 2)}, σ₂={fmtNum(activeGeoSVD.S.s2, 2)}
                </div>
              }
            />
          )}
          <div
            className="pointer-events-auto rounded-full px-3 py-1 text-xs font-extrabold text-white shadow-xs"
            style={{ backgroundColor: getStepStageMeta(activeGeoStep).color }}
          >
            {getStepStageMeta(activeGeoStep).badge}
          </div>
        </>
      }
    />
  )

  return (
    <ChapterLayout
      chapterId={7}
      mode={mode}
      onModeChange={setMode}
      onNavigate={onNavigate}
      metaphorIntro={
        <>
          <p>
            再复杂的矩阵变换（哪怕斜着扯、错切、扭来扭去），<strong>奇异值分解（SVD）</strong>都能把它拆成一台
            <strong>“三步变形拆解机”</strong>：① 先原地转个身（<span className="font-bold text-[#2563EB]">Vᵀ</span>），② 再纯粹横竖拉伸把圆压成椭圆（<span className="font-bold text-[#DB2777]">Σ</span>），③ 最后摆正角度（<span className="font-bold text-[#7C3AED]">U</span>）！
          </p>
          <p>
            而一张彩色图片其实就是像素数字矩阵！SVD 就像<strong>“图片清晰度调音台”</strong>：按重要程度把画面拆成一层层简单条纹，排在最前面的大奇异值藏着主体轮廓，后面的小尾巴大多是噪点——<strong>只留前几个，就能大幅瘦身！</strong>
          </p>
        </>
      }
      exploreControls={exploreControls}
      formulaContent={
        <div className="space-y-3">
          <p className="text-xs text-[#57534E]">
            任意实矩阵 <MathFormula tex="A \in \mathbb{R}^{m \times n}" /> 都可以精确分解为三个矩阵的乘积：
          </p>
          <MathFormula
            block
            tex="A = \textcolor{#7C3AED}{U}\,\textcolor{#DB2777}{\Sigma}\,\textcolor{#2563EB}{V^T}"
          />
          <ul className="space-y-1 text-xs text-[#57534E] list-disc pl-4">
            <li>
              <MathFormula tex="\textcolor{#2563EB}{V^T}" />：正交旋转矩阵，把输入主方向对齐到坐标轴。
            </li>
            <li>
              <MathFormula tex="\textcolor{#DB2777}{\Sigma}" />：对角矩阵，对角线上的非负数{' '}
              <MathFormula tex="\sigma_1 \ge \sigma_2 \ge \cdots \ge 0" /> 就是<strong>奇异值</strong>（椭圆各半轴长度）。
            </li>
            <li>
              <MathFormula tex="\textcolor{#7C3AED}{U}" />：正交旋转矩阵，把拉伸后的椭圆摆正到输出空间朝向。
            </li>
          </ul>
          <p className="text-xs text-[#57534E]">
            把矩阵写成外积之和并只保留前 <MathFormula tex="k" /> 项，就得到最优的<strong>低秩压缩近似</strong>（Eckart–Young 定理）：
          </p>
          <MathFormula
            block
            tex="A_k = \sum_{i=1}^{k} \textcolor{#DB2777}{\sigma_i}\,\textcolor{#7C3AED}{\vec{u}_i}\,\textcolor{#2563EB}{\vec{v}_i^T}"
          />
          <p className="text-[11px] text-[#8B857C]">
            存储 <MathFormula tex="A_k" /> 只需 <MathFormula tex="k(m + n + 1)" /> 个数，当 <MathFormula tex="k \ll \min(m,n)" /> 时远小于原矩阵的 <MathFormula tex="m \times n" /> 个像素！
          </p>
        </div>
      }
      applicationNote={
        <>
          <strong>图像压缩、大模型 LoRA 微调与推荐系统</strong>的核心引擎都是低秩 SVD 思想！
          AI 大模型微调（<strong>LoRA</strong>）正是假设参数改变量 <MathFormula tex="\Delta W" /> 具有极低秩，只训练两个极瘦小的矩阵就能撬动百亿参数；
          在推荐系统（如 Netflix 电影评分矩阵）与医学影像去噪中，丢掉微小奇异值还能自动滤除随机噪声、补全缺失偏好。
        </>
      }
      levels={levels}
      canvas={rightStage}
    />
  )
}
