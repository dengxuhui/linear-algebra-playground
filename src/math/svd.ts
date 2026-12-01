/**
 * Pure TypeScript Numerical SVD (One-Sided Jacobi) & In-Browser Image Compression Engine
 *
 * Matrix storage convention in ChannelSVD:
 * - U is stored column-major: column k (0 <= k < rank) occupies U[k * rows + row]
 * - V is stored column-major: column k (0 <= k < rank) occupies V[k * cols + col]
 * - S has length rank = Math.min(rows, cols), sorted descending: S[0] >= S[1] >= ... >= 0
 * - Reconstruction: A[row, col] ≈ sum_{k=0}^{rank-1} S[k] * U[k * rows + row] * V[k * cols + col]
 */

export interface ChannelSVD {
  rows: number
  cols: number
  rank: number
  /** Column-major left singular vectors (rank columns of length rows) */
  U: Float64Array
  /** Singular values sorted descending (length rank) */
  S: Float64Array
  /** Column-major right singular vectors (rank columns of length cols) */
  V: Float64Array
  /** 1-indexed cumulative energy ratio in [0, 1], length rank + 1 (cumulativeEnergy[0] = 0) */
  cumulativeEnergy: number[]
}

export interface ImageSVDData {
  id: string
  name: string
  desc: string
  width: number
  height: number
  rank: number
  originalRgba: Uint8ClampedArray
  r: ChannelSVD
  g: ChannelSVD
  b: ChannelSVD
  totalEnergy: number
  /** Combined RGB singular values sqrt(sr^2 + sg^2 + sb^2), 0-indexed, length rank */
  singularValuesCombined: number[]
  /** 1-indexed energy retention ratio in [0, 1] for top k singular values (length rank + 1) */
  energyAtK: number[]
  /** 1-indexed storage ratio (k * (w + h + 1)) / (w * h) for top k singular values (length rank + 1) */
  storageRatioAtK: number[]
}

export interface SampleCanvasSpec {
  id: string
  name: string
  desc: string
  canvas: HTMLCanvasElement
}

/**
 * Core One-Sided Jacobi SVD for a real m x n matrix with m >= n.
 * Input `matColMajor` is column-major (length m * n).
 * Returns column-major U (m x n), S (n), and V (n x n) with S sorted descending.
 */
function jacobiSVDTall(
  matColMajor: Float64Array,
  m: number,
  n: number,
  maxSweeps = 30,
): { U: Float64Array; S: Float64Array; V: Float64Array } {
  const W = new Float64Array(matColMajor)
  const V = new Float64Array(n * n)
  for (let j = 0; j < n; j++) {
    V[j * n + j] = 1
  }

  const eps = 1e-12

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let rotated = false

    for (let p = 0; p < n - 1; p++) {
      const pOffW = p * m
      const pOffV = p * n

      for (let q = p + 1; q < n; q++) {
        const qOffW = q * m
        const qOffV = q * n

        let app = 0
        let aqq = 0
        let apq = 0

        for (let i = 0; i < m; i++) {
          const wp = W[pOffW + i]
          const wq = W[qOffW + i]
          app += wp * wp
          aqq += wq * wq
          apq += wp * wq
        }

        if (app === 0 || aqq === 0) continue
        if (Math.abs(apq) <= eps * Math.sqrt(app * aqq)) continue

        rotated = true

        // Compute Jacobi rotation angle to orthogonalize columns p and q
        const tau = (aqq - app) / (2 * apq)
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau))
        const c = 1 / Math.sqrt(1 + t * t)
        const s = t * c

        for (let i = 0; i < m; i++) {
          const wp = W[pOffW + i]
          const wq = W[qOffW + i]
          W[pOffW + i] = c * wp - s * wq
          W[qOffW + i] = s * wp + c * wq
        }

        for (let i = 0; i < n; i++) {
          const vp = V[pOffV + i]
          const vq = V[qOffV + i]
          V[pOffV + i] = c * vp - s * vq
          V[qOffV + i] = s * vp + c * vq
        }
      }
    }

    if (!rotated) break
  }

  // Extract singular values (column norms of W)
  const rawS = new Float64Array(n)
  const order = new Int32Array(n)
  for (let j = 0; j < n; j++) {
    const off = j * m
    let normSq = 0
    for (let i = 0; i < m; i++) {
      const val = W[off + i]
      normSq += val * val
    }
    rawS[j] = Math.sqrt(normSq)
    order[j] = j
  }

  // Sort singular values descending
  order.sort((a, b) => rawS[b] - rawS[a])

  const U = new Float64Array(m * n)
  const S = new Float64Array(n)
  const Vsorted = new Float64Array(n * n)

  for (let k = 0; k < n; k++) {
    const origIdx = order[k]
    const sigma = rawS[origIdx]
    const srcW = origIdx * m
    const dstU = k * m
    const srcV = origIdx * n
    const dstV = k * n

    if (sigma > 1e-12) {
      S[k] = sigma
      const invSigma = 1 / sigma
      for (let i = 0; i < m; i++) {
        U[dstU + i] = W[srcW + i] * invSigma
      }
    } else {
      S[k] = 0
    }

    for (let i = 0; i < n; i++) {
      Vsorted[dstV + i] = V[srcV + i]
    }
  }

  return { U, S, V: Vsorted }
}

/**
 * Compute compact SVD for a real `rows x cols` matrix stored row-major (`data[r * cols + c]`).
 */
export function computeChannelSVD(
  dataRowMajor: Float64Array,
  rows: number,
  cols: number,
): ChannelSVD {
  const rank = Math.min(rows, cols)
  let U: Float64Array
  let S: Float64Array
  let V: Float64Array

  if (rows >= cols) {
    // Convert row-major (rows x cols) -> column-major (rows x cols)
    const colMajor = new Float64Array(rows * cols)
    for (let r = 0; r < rows; r++) {
      const rOff = r * cols
      for (let c = 0; c < cols; c++) {
        colMajor[c * rows + r] = dataRowMajor[rOff + c]
      }
    }
    const res = jacobiSVDTall(colMajor, rows, cols)
    U = res.U
    S = res.S
    V = res.V
  } else {
    // Transpose A (rows x cols) -> A^T (cols x rows), which is tall (cols > rows).
    // Row-major of A is ALREADY column-major of A^T!
    const res = jacobiSVDTall(dataRowMajor, cols, rows)
    // A^T = U_t * S * V_t^T => A = V_t * S * U_t^T
    U = res.V
    S = res.S
    V = res.U
  }

  let totalEnergy = 0
  for (let k = 0; k < rank; k++) {
    totalEnergy += S[k] * S[k]
  }

  const cumulativeEnergy = new Array<number>(rank + 1)
  cumulativeEnergy[0] = 0
  let running = 0
  for (let k = 1; k <= rank; k++) {
    running += S[k - 1] * S[k - 1]
    cumulativeEnergy[k] = totalEnergy > 1e-12 ? Math.min(1, running / totalEnergy) : 1
  }

  return { rows, cols, rank, U, S, V, cumulativeEnergy }
}

/**
 * Compute full RGB SVD from an HTMLCanvasElement.
 * Resizes proportionally to fit within `maxDim x maxDim` (default 80x80) for instant browser execution.
 */
export function computeImageSVDFromCanvas(
  canvas: HTMLCanvasElement,
  id: string,
  name: string,
  desc: string,
  maxDim = 80,
): ImageSVDData {
  let width = canvas.width
  let height = canvas.height

  if (width > maxDim || height > maxDim) {
    const scale = Math.min(maxDim / width, maxDim / height)
    width = Math.max(1, Math.round(width * scale))
    height = Math.max(1, Math.round(height * scale))
  }

  const workCanvas = document.createElement('canvas')
  workCanvas.width = width
  workCanvas.height = height
  const ctx = workCanvas.getContext('2d')
  if (!ctx) {
    throw new Error('无法创建 2D Canvas 上下文以执行 SVD 分解')
  }

  ctx.imageSmoothingEnabled = width !== canvas.width || height !== canvas.height
  ctx.drawImage(canvas, 0, 0, width, height)
  const imgData = ctx.getImageData(0, 0, width, height)
  const rgba = new Uint8ClampedArray(imgData.data)

  const pixels = width * height
  const rMat = new Float64Array(pixels)
  const gMat = new Float64Array(pixels)
  const bMat = new Float64Array(pixels)

  for (let i = 0; i < pixels; i++) {
    const p = i * 4
    rMat[i] = rgba[p]
    gMat[i] = rgba[p + 1]
    bMat[i] = rgba[p + 2]
  }

  const r = computeChannelSVD(rMat, height, width)
  const g = computeChannelSVD(gMat, height, width)
  const b = computeChannelSVD(bMat, height, width)

  const rank = Math.min(height, width)
  const singularValuesCombined = new Array<number>(rank)
  let totalEnergy = 0

  for (let i = 0; i < rank; i++) {
    const e = r.S[i] * r.S[i] + g.S[i] * g.S[i] + b.S[i] * b.S[i]
    singularValuesCombined[i] = Math.sqrt(e)
    totalEnergy += e
  }

  const energyAtK = new Array<number>(rank + 1)
  const storageRatioAtK = new Array<number>(rank + 1)
  energyAtK[0] = 0
  storageRatioAtK[0] = 0

  let accEnergy = 0
  for (let k = 1; k <= rank; k++) {
    const s = singularValuesCombined[k - 1]
    accEnergy += s * s
    energyAtK[k] = totalEnergy > 1e-12 ? Math.min(1, accEnergy / totalEnergy) : 1
    storageRatioAtK[k] = (k * (width + height + 1)) / (width * height)
  }

  return {
    id,
    name,
    desc,
    width,
    height,
    rank,
    originalRgba: rgba,
    r,
    g,
    b,
    totalEnergy,
    singularValuesCombined,
    energyAtK,
    storageRatioAtK,
  }
}

/**
 * Fast rank-k image reconstruction returning RGBA Uint8ClampedArray (alpha = 255).
 */
export function reconstructImageRGBA(data: ImageSVDData, k: number): Uint8ClampedArray {
  const { width, height, rank, r, g, b } = data
  const kk = Math.max(1, Math.min(rank, Math.round(k)))
  const pixels = width * height

  const bufR = new Float64Array(pixels)
  const bufG = new Float64Array(pixels)
  const bufB = new Float64Array(pixels)

  for (let t = 0; t < kk; t++) {
    const sr = r.S[t]
    const sg = g.S[t]
    const sb = b.S[t]
    const uOff = t * height
    const vOff = t * width

    for (let row = 0; row < height; row++) {
      const ur = sr * r.U[uOff + row]
      const ug = sg * g.U[uOff + row]
      const ub = sb * b.U[uOff + row]
      const rowOff = row * width

      for (let col = 0; col < width; col++) {
        bufR[rowOff + col] += ur * r.V[vOff + col]
        bufG[rowOff + col] += ug * g.V[vOff + col]
        bufB[rowOff + col] += ub * b.V[vOff + col]
      }
    }
  }

  const out = new Uint8ClampedArray(pixels * 4)
  for (let i = 0; i < pixels; i++) {
    const p = i * 4
    out[p] = Math.round(bufR[i])
    out[p + 1] = Math.round(bufG[i])
    out[p + 2] = Math.round(bufB[i])
    out[p + 3] = 255
  }

  return out
}

/** Deterministic PRNG (Mulberry32) so procedural textures are 100% reproducible */
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/**
 * Sample 1: 极简几何旗帜 (Mondrian-style crisp axis-aligned color blocks)
 * Uses strictly 4 distinct horizontal row patterns (bands), so its exact rank is <= 4!
 * Rank 1-2 is visibly incomplete, while rank 3-4 recovers >= 98% (100% at rank 4) energy.
 */
function buildGeometricCanvas(size = 80): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!

  const fillRectInt = (x: number, y: number, w: number, h: number, color: string) => {
    ctx.fillStyle = color
    ctx.fillRect(x, y, w, h)
  }

  // Deep charcoal background (creates bold Mondrian grid lines)
  fillRectInt(0, 0, size, size, '#1F1D1A')

  // Band 1: y in [0, 26)
  fillRectInt(0, 0, 28, 26, '#E85D4A') // Coral red
  fillRectInt(32, 0, 22, 26, '#FFF7EB') // Warm cream
  fillRectInt(58, 0, 22, 26, '#1D4ED8') // Deep cobalt

  // Band 2: y in [26, 30) -> solid horizontal charcoal stripe (identical to Band 4)

  // Band 3: y in [30, 54)
  fillRectInt(0, 30, 28, 24, '#0F766E') // Deep teal
  fillRectInt(32, 30, 22, 24, '#F59E0B') // Warm amber gold
  fillRectInt(58, 30, 22, 24, '#FFF7EB') // Warm cream

  // Band 4: y in [54, 58) -> solid horizontal charcoal stripe (identical to Band 2)

  // Band 5: y in [58, 80)
  fillRectInt(0, 58, 28, 22, '#FFF7EB') // Warm cream
  fillRectInt(32, 58, 22, 22, '#7C3AED') // Rich violet
  fillRectInt(58, 58, 22, 22, '#E85D4A') // Coral red

  return canvas
}

/**
 * Sample 2: 暖色日落山峦 (Storybook woodblock-style sunset landscape)
 * Asymmetric diagonal lighting (twilight indigo top-left & dark shore bottom-right vs
 * blazing golden sun top-right & sunlit golden lake reflection + sailboat bottom-left)
 * ensures k=1 is visibly blurry (~78% energy, well below 90%) while k=3..13 hits the
 * golden compression sweet spot (energy >= 90%, storage <= 35%).
 */
function buildSunsetCanvas(size = 80): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!

  // 1. Diagonal sunset sky: deep twilight indigo (top-left) -> blazing coral-gold (top-right)
  const sky = ctx.createLinearGradient(0, 0, size, 50)
  sky.addColorStop(0, '#131633')
  sky.addColorStop(0.32, '#4A2252')
  sky.addColorStop(0.62, '#E05A47')
  sky.addColorStop(0.84, '#F59E0B')
  sky.addColorStop(1, '#FEF08A')
  ctx.fillStyle = sky
  ctx.fillRect(0, 0, size, 52)

  // 2. Twinkling stars in the dark upper-left twilight sky
  ctx.fillStyle = 'rgba(255, 250, 224, 0.9)'
  const stars = [
    [8, 7],
    [17, 12],
    [25, 6],
    [12, 20],
    [32, 11],
  ]
  for (const [sx, sy] of stars) {
    ctx.fillRect(sx, sy, 1.5, 1.5)
  }

  // 3. Blazing golden sun & warm halo in upper-right
  const sunX = 61
  const sunY = 19
  const halo = ctx.createRadialGradient(sunX, sunY, 4, sunX, sunY, 22)
  halo.addColorStop(0, 'rgba(255, 252, 218, 1)')
  halo.addColorStop(0.42, 'rgba(253, 224, 71, 0.65)')
  halo.addColorStop(1, 'rgba(245, 158, 11, 0)')
  ctx.fillStyle = halo
  ctx.beginPath()
  ctx.arc(sunX, sunY, 22, 0, Math.PI * 2)
  ctx.fill()

  ctx.fillStyle = '#FFFCE8'
  ctx.beginPath()
  ctx.arc(sunX, sunY, 9.5, 0, Math.PI * 2)
  ctx.fill()

  // 4. Diagonal golden cloud ribbons
  ctx.strokeStyle = 'rgba(254, 215, 130, 0.85)'
  ctx.lineWidth = 2.6
  ctx.lineCap = 'round'
  ctx.beginPath()
  ctx.moveTo(10, 22)
  ctx.lineTo(36, 13)
  ctx.moveTo(22, 29)
  ctx.lineTo(44, 23)
  ctx.stroke()

  // 5. Left towering faceted mountain (deep shadow left face, warm coral sunlit right face)
  ctx.fillStyle = '#11142B'
  ctx.beginPath()
  ctx.moveTo(0, 52)
  ctx.lineTo(0, 42)
  ctx.lineTo(25, 16)
  ctx.lineTo(25, 52)
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = '#E86248'
  ctx.beginPath()
  ctx.moveTo(25, 16)
  ctx.lineTo(48, 52)
  ctx.lineTo(25, 52)
  ctx.closePath()
  ctx.fill()

  // 6. Right faceted mountain (deep teal shadow left face, bright amber sunlit right face)
  ctx.fillStyle = '#124957'
  ctx.beginPath()
  ctx.moveTo(34, 52)
  ctx.lineTo(58, 25)
  ctx.lineTo(58, 52)
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = '#F5B841'
  ctx.beginPath()
  ctx.moveTo(58, 25)
  ctx.lineTo(80, 49)
  ctx.lineTo(80, 52)
  ctx.lineTo(58, 52)
  ctx.closePath()
  ctx.fill()

  // 7. Midground silhouette peak
  ctx.fillStyle = '#151E38'
  ctx.beginPath()
  ctx.moveTo(26, 52)
  ctx.lineTo(42, 34)
  ctx.lineTo(58, 52)
  ctx.closePath()
  ctx.fill()

  // 8. Lake: bright sunlit golden-coral water on LEFT, deep twilight night on RIGHT (diagonal balance!)
  const lake = ctx.createLinearGradient(0, 52, size, size)
  lake.addColorStop(0, '#FDE047')
  lake.addColorStop(0.32, '#F59E0B')
  lake.addColorStop(0.56, '#A8424B')
  lake.addColorStop(0.8, '#1E2444')
  lake.addColorStop(1, '#0F1322')
  ctx.fillStyle = lake
  ctx.fillRect(0, 52, size, size - 52)

  // Shimmering bright water ripples on the left-center lake
  for (let row = 55; row < 78; row += 3) {
    const w = Math.max(8, 28 - (row - 55) * 0.7)
    const x0 = 6 + ((row * 5) % 9)
    ctx.fillStyle = row < 66 ? 'rgba(255, 251, 214, 0.85)' : 'rgba(253, 186, 116, 0.55)'
    ctx.fillRect(x0, row, w, 1.5)
  }

  // 9. Crisp white-sailed sailboat on left lake (adds charming storybook focal detail)
  ctx.fillStyle = '#FFFDF7'
  ctx.beginPath()
  ctx.moveTo(18, 45)
  ctx.lineTo(18, 65)
  ctx.lineTo(31, 65)
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = '#FEF3C7'
  ctx.beginPath()
  ctx.moveTo(16.5, 49)
  ctx.lineTo(16.5, 65)
  ctx.lineTo(10, 65)
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = '#B91C1C'
  ctx.beginPath()
  ctx.moveTo(9, 66)
  ctx.lineTo(33, 66)
  ctx.lineTo(29, 71)
  ctx.lineTo(13, 71)
  ctx.closePath()
  ctx.fill()

  // 10. Dark rocky headland + pine trees + little coral fox silhouette on bottom-right
  ctx.fillStyle = '#0E111D'
  ctx.beginPath()
  ctx.moveTo(80, 80)
  ctx.lineTo(42, 80)
  ctx.quadraticCurveTo(56, 61, 80, 56)
  ctx.closePath()
  ctx.fill()

  const drawPine = (cx: number, baseY: number, h: number, w: number) => {
    ctx.fillStyle = '#0A0D16'
    ctx.beginPath()
    ctx.moveTo(cx, baseY - h)
    ctx.lineTo(cx - w, baseY)
    ctx.lineTo(cx + w, baseY)
    ctx.closePath()
    ctx.fill()
    ctx.beginPath()
    ctx.moveTo(cx, baseY - h * 0.62)
    ctx.lineTo(cx - w * 1.25, baseY + 3)
    ctx.lineTo(cx + w * 1.25, baseY + 3)
    ctx.closePath()
    ctx.fill()
  }
  drawPine(73, 62, 16, 4.5)
  drawPine(65, 65, 11, 3.6)

  // Little warm coral fox sitting on the headland watching the sunset
  ctx.fillStyle = '#E85D4A'
  ctx.beginPath()
  ctx.moveTo(54, 71)
  ctx.lineTo(60, 71)
  ctx.lineTo(58.5, 64)
  ctx.lineTo(55, 65)
  ctx.closePath()
  ctx.fill()
  ctx.beginPath()
  ctx.moveTo(55, 65)
  ctx.lineTo(55.2, 61)
  ctx.lineTo(57, 64.5)
  ctx.moveTo(57.2, 64.5)
  ctx.lineTo(59, 61)
  ctx.lineTo(59.2, 64.8)
  ctx.fill()

  return canvas
}

/**
 * Sample 3: 高频纹理噪点 (Deterministic colorful confetti + diagonal stripes + pixel noise)
 * High-frequency, non-aligned structure so singular values decay slowly and rank ~20+ is needed for 90% energy!
 */
function buildNoisyCanvas(size = 80): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!
  const rand = createSeededRng(202607)

  const img = ctx.createImageData(size, size)
  const data = img.data

  // Base high-contrast seeded RGB pixel noise mixed with sharp diagonal checkerboard harmonics
  const palette: [number, number, number][] = [
    [15, 23, 42],
    [232, 93, 74],
    [37, 99, 235],
    [22, 163, 74],
    [245, 158, 11],
    [219, 39, 119],
    [255, 250, 235],
    [124, 58, 237],
  ]

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4
      const diagStripe = ((x + y) >> 2) & 1
      const antiDiag = ((x - y + size) >> 3) & 1

      if (rand() < 0.72) {
        // Pure high-frequency random color pixel
        const col = palette[Math.floor(rand() * palette.length)]
        const jitterR = Math.floor((rand() - 0.5) * 60)
        const jitterG = Math.floor((rand() - 0.5) * 60)
        const jitterB = Math.floor((rand() - 0.5) * 60)
        data[idx] = col[0] + jitterR
        data[idx + 1] = col[1] + jitterG
        data[idx + 2] = col[2] + jitterB
      } else {
        // Sharp diagonal weave texture
        const c = diagStripe ^ antiDiag ? palette[0] : palette[6]
        data[idx] = c[0]
        data[idx + 1] = c[1]
        data[idx + 2] = c[2]
      }
      data[idx + 3] = 255
    }
  }

  ctx.putImageData(img, 0, 0)

  // Overlay crisp diagonal confetti shards (hard to compress with axis-aligned outer products)
  const confettiColors = ['#E85D4A', '#2563EB', '#16A34A', '#F59E0B', '#DB2777', '#FFFDF9', '#111827']
  for (let i = 0; i < 42; i++) {
    const cx = rand() * size
    const cy = rand() * size
    const angle = rand() * Math.PI
    const len = 4 + rand() * 9
    const thick = 1.5 + rand() * 2.5
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(angle)
    ctx.fillStyle = confettiColors[Math.floor(rand() * confettiColors.length)]
    ctx.fillRect(-len / 2, -thick / 2, len, thick)
    ctx.restore()
  }

  return canvas
}

/**
 * Generate the 3 built-in 80x80 procedural canvases for Chapter 7's Image SVD Compressor.
 */
export function createBuiltInSampleCanvases(): SampleCanvasSpec[] {
  return [
    {
      id: 'geometric',
      name: '极简几何旗帜',
      desc: '横平竖直的蒙德里安色块——天生极低秩，仅需前 3~4 个奇异值就能几乎完美还原！',
      canvas: buildGeometricCanvas(80),
    },
    {
      id: 'sunset',
      name: '暖色日落山峦',
      desc: '渐变晚霞、层叠群山与湖面倒影——像真实照片一样，前 10% 奇异值就能留住 90%+ 精华！',
      canvas: buildSunsetCanvas(80),
    },
    {
      id: 'noisy',
      name: '高频纹理噪点',
      desc: '随机像素与斜向彩屑——信息均匀摊平在所有奇异值上，很难用少量秩来压缩！',
      canvas: buildNoisyCanvas(80),
    },
  ]
}
