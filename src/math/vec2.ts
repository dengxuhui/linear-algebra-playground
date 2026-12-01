export interface Vec2 {
  x: number
  y: number
}

/**
 * Column-major 2x2 matrix:
 * | a  c |   where iHat = (a, b), jHat = (c, d)
 * | b  d |
 */
export interface Mat2 {
  a: number
  b: number
  c: number
  d: number
}

export const IDENTITY_MAT: Mat2 = { a: 1, b: 0, c: 0, d: 1 }

export function vec(x: number, y: number): Vec2 {
  return { x, y }
}

export function add(u: Vec2, v: Vec2): Vec2 {
  return { x: u.x + v.x, y: u.y + v.y }
}

export function sub(u: Vec2, v: Vec2): Vec2 {
  return { x: u.x - v.x, y: u.y - v.y }
}

export function scale(v: Vec2, s: number): Vec2 {
  return { x: v.x * s, y: v.y * s }
}

export function dot(u: Vec2, v: Vec2): number {
  return u.x * v.x + u.y * v.y
}

export function cross(u: Vec2, v: Vec2): number {
  return u.x * v.y - u.y * v.x
}

export function len(v: Vec2): number {
  return Math.hypot(v.x, v.y)
}

export function dist(u: Vec2, v: Vec2): number {
  return Math.hypot(u.x - v.x, u.y - v.y)
}

export function normalize(v: Vec2): Vec2 {
  const l = len(v)
  if (l < 1e-9) return { x: 0, y: 0 }
  return { x: v.x / l, y: v.y / l }
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

export function lerpVec(u: Vec2, v: Vec2, t: number): Vec2 {
  return { x: lerp(u.x, v.x, t), y: lerp(u.y, v.y, t) }
}

export function lerpMat(m1: Mat2, m2: Mat2, t: number): Mat2 {
  return {
    a: lerp(m1.a, m2.a, t),
    b: lerp(m1.b, m2.b, t),
    c: lerp(m1.c, m2.c, t),
    d: lerp(m1.d, m2.d, t),
  }
}

export function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v))
}

export function roundTo(v: number, decimals = 2): number {
  const p = 10 ** decimals
  const r = Math.round(v * p) / p
  return Object.is(r, -0) ? 0 : r
}

export function fmtNum(v: number, decimals = 2): string {
  const r = roundTo(v, decimals)
  if (Math.abs(r) < 10 ** -decimals) return '0'
  return Number.isInteger(r) ? String(r) : r.toFixed(decimals).replace(/\.?0+$/, '')
}

export function matFromBasis(iHat: Vec2, jHat: Vec2): Mat2 {
  return { a: iHat.x, b: iHat.y, c: jHat.x, d: jHat.y }
}

export function matBasis(m: Mat2): { iHat: Vec2; jHat: Vec2 } {
  return {
    iHat: { x: m.a, y: m.b },
    jHat: { x: m.c, y: m.d },
  }
}

export function applyMat(m: Mat2, v: Vec2): Vec2 {
  return {
    x: m.a * v.x + m.c * v.y,
    y: m.b * v.x + m.d * v.y,
  }
}

/** Matrix multiplication: first applies B, then applies A (i.e. A * B) */
export function mulMat(A: Mat2, B: Mat2): Mat2 {
  return {
    a: A.a * B.a + A.c * B.b,
    b: A.b * B.a + A.d * B.b,
    c: A.a * B.c + A.c * B.d,
    d: A.b * B.c + A.d * B.d,
  }
}

export function det(m: Mat2): number {
  return m.a * m.d - m.b * m.c
}

export function invMat(m: Mat2): Mat2 | null {
  const d = det(m)
  if (Math.abs(d) < 1e-6) return null
  return {
    a: m.d / d,
    b: -m.b / d,
    c: -m.c / d,
    d: m.a / d,
  }
}

export function transpose(m: Mat2): Mat2 {
  return { a: m.a, b: m.c, c: m.b, d: m.d }
}

export function rotMat(rad: number): Mat2 {
  const c = Math.cos(rad)
  const s = Math.sin(rad)
  return { a: c, b: s, c: -s, d: c }
}

export function matDist(m1: Mat2, m2: Mat2): number {
  return Math.max(
    Math.abs(m1.a - m2.a),
    Math.abs(m1.b - m2.b),
    Math.abs(m1.c - m2.c),
    Math.abs(m1.d - m2.d),
  )
}

export function projectOnto(v: Vec2, onto: Vec2): { proj: Vec2; scalar: number } {
  const denom = dot(onto, onto)
  if (denom < 1e-9) return { proj: { x: 0, y: 0 }, scalar: 0 }
  const s = dot(v, onto) / denom
  return {
    proj: scale(onto, s),
    scalar: dot(v, onto) / Math.sqrt(denom),
  }
}

export function cosineSim(u: Vec2, v: Vec2): number {
  const lu = len(u)
  const lv = len(v)
  if (lu < 1e-9 || lv < 1e-9) return 0
  return clamp(dot(u, v) / (lu * lv), -1, 1)
}

export interface RealEigenPair {
  value: number
  vector: Vec2 // unit vector
}

/** Real eigenpairs for a 2x2 matrix */
export function realEigen2x2(m: Mat2): RealEigenPair[] {
  const tr = m.a + m.d
  const d = det(m)
  const disc = tr * tr - 4 * d
  if (disc < -1e-6) return []

  const sqrtDisc = Math.sqrt(Math.max(0, disc))
  const l1 = (tr + sqrtDisc) / 2
  const l2 = (tr - sqrtDisc) / 2

  const findVec = (lambda: number): Vec2 => {
    // (A - lambda I) v = 0
    const r1x = m.a - lambda
    const r1y = m.c
    const r2x = m.b
    const r2y = m.d - lambda
    const n1 = Math.hypot(r1x, r1y)
    const n2 = Math.hypot(r2x, r2y)
    if (n1 < 1e-7 && n2 < 1e-7) return { x: 1, y: 0 }
    if (n1 >= n2) return normalize({ x: -r1y, y: r1x })
    return normalize({ x: -r2y, y: r2x })
  }

  if (Math.abs(l1 - l2) < 1e-5) {
    // Check if scalar multiple of identity
    if (Math.abs(m.b) < 1e-5 && Math.abs(m.c) < 1e-5 && Math.abs(m.a - m.d) < 1e-5) {
      return [
        { value: l1, vector: { x: 1, y: 0 } },
        { value: l1, vector: { x: 0, y: 1 } },
      ]
    }
    return [{ value: l1, vector: findVec(l1) }]
  }

  return [
    { value: l1, vector: findVec(l1) },
    { value: l2, vector: findVec(l2) },
  ]
}

export interface SVD2x2 {
  U: Mat2
  S: { s1: number; s2: number }
  VT: Mat2
  /** Signed version for smooth geometric animation (V rotation angle, U rotation angle, signed sigma2) */
  thetaV: number
  thetaU: number
  signedS2: number
}

/** Exact analytic 2x2 SVD: M = U * diag(s1, s2) * VT */
export function svd2x2(m: Mat2): SVD2x2 {
  // Using symmetric/polar angle decomposition for exact 2x2 SVD
  const E = (m.a + m.d) / 2
  const F = (m.a - m.d) / 2
  const G = (m.b + m.c) / 2
  const H = (m.b - m.c) / 2

  const Q = Math.hypot(E, H)
  const R = Math.hypot(F, G)

  const sx = Q + R
  const sy = Q - R

  const a1 = Math.atan2(G, F)
  const a2 = Math.atan2(H, E)

  const theta = (a2 - a1) / 2 // V rotation angle (so VT rotates by -theta)
  const phi = (a2 + a1) / 2 // U rotation angle

  const U = rotMat(phi)
  const VT = rotMat(theta)

  // Verify M = U * diag(sx, sy) * VT; note sx >= |sy|
  // If sy < 0, we can either keep signedS2 for pure-rotation U, VT,
  // or absorb sign into U for standard nonnegative s2.
  const s1 = sx
  const s2 = Math.abs(sy)

  const Ustd: Mat2 = sy >= 0 ? U : { a: U.a, b: U.b, c: -U.c, d: -U.d }

  return {
    U: Ustd,
    S: { s1, s2 },
    VT,
    thetaV: theta,
    thetaU: phi,
    signedS2: sy,
  }
}

export function snapIfClose(value: number, step = 0.5, threshold = 0.08): number {
  const nearest = Math.round(value / step) * step
  return Math.abs(value - nearest) < threshold ? nearest : value
}

export function snapVecIfClose(v: Vec2, step = 0.5, threshold = 0.1): Vec2 {
  return {
    x: snapIfClose(v.x, step, threshold),
    y: snapIfClose(v.y, step, threshold),
  }
}
