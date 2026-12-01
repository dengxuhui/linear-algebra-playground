import type { Vec2 } from './vec2'

export interface ShapePolygon {
  points: Vec2[]
  fill: string
  stroke?: string
  lineWidth?: number
  closed?: boolean
}

/**
 * Friendly geometric storybook fox inscribed inside [0, 1] x [0, 1]
 * Asymmetric (ear/tail/eye placement) so rotation, shear, and mirror flips are immediately obvious!
 */
export const FOX_SHAPES: ShapePolygon[] = [
  // Tail (left-bottom bush, makes chirality/mirroring unmistakable!)
  {
    points: [
      { x: 0.14, y: 0.22 },
      { x: 0.02, y: 0.42 },
      { x: 0.16, y: 0.52 },
      { x: 0.28, y: 0.34 },
    ],
    fill: 'rgba(232, 93, 74, 0.88)',
    stroke: '#B93827',
    lineWidth: 1.5,
  },
  // Tail tip (warm cream)
  {
    points: [
      { x: 0.02, y: 0.42 },
      { x: 0.08, y: 0.48 },
      { x: 0.12, y: 0.38 },
    ],
    fill: '#FFFDF9',
  },
  // Body
  {
    points: [
      { x: 0.22, y: 0.12 },
      { x: 0.72, y: 0.12 },
      { x: 0.66, y: 0.52 },
      { x: 0.28, y: 0.52 },
    ],
    fill: 'rgba(242, 125, 66, 0.92)',
    stroke: '#B93827',
    lineWidth: 1.5,
  },
  // Belly patch
  {
    points: [
      { x: 0.44, y: 0.14 },
      { x: 0.65, y: 0.14 },
      { x: 0.60, y: 0.42 },
      { x: 0.44, y: 0.42 },
    ],
    fill: '#FFF6E8',
  },
  // Left ear
  {
    points: [
      { x: 0.34, y: 0.78 },
      { x: 0.32, y: 0.98 },
      { x: 0.48, y: 0.84 },
    ],
    fill: '#E85D4A',
    stroke: '#B93827',
    lineWidth: 1.5,
  },
  // Right ear (slightly taller / angled for clear asymmetry)
  {
    points: [
      { x: 0.58, y: 0.84 },
      { x: 0.74, y: 0.96 },
      { x: 0.72, y: 0.76 },
    ],
    fill: '#E85D4A',
    stroke: '#B93827',
    lineWidth: 1.5,
  },
  // Head (pointing slightly right)
  {
    points: [
      { x: 0.30, y: 0.52 },
      { x: 0.72, y: 0.50 },
      { x: 0.90, y: 0.62 },
      { x: 0.74, y: 0.82 },
      { x: 0.34, y: 0.82 },
    ],
    fill: '#F58A42',
    stroke: '#B93827',
    lineWidth: 1.5,
  },
  // Cheek white
  {
    points: [
      { x: 0.58, y: 0.51 },
      { x: 0.89, y: 0.62 },
      { x: 0.72, y: 0.62 },
    ],
    fill: '#FFFDF9',
  },
  // Nose
  {
    points: [
      { x: 0.85, y: 0.60 },
      { x: 0.92, y: 0.62 },
      { x: 0.87, y: 0.66 },
    ],
    fill: '#1F1D1A',
  },
  // Eye
  {
    points: [
      { x: 0.64, y: 0.68 },
      { x: 0.69, y: 0.68 },
      { x: 0.69, y: 0.73 },
      { x: 0.64, y: 0.73 },
    ],
    fill: '#1F1D1A',
  },
]

/** Simple outer silhouette of the fox for dashed target outlines */
export const FOX_OUTLINE: Vec2[] = [
  { x: 0.14, y: 0.22 },
  { x: 0.02, y: 0.42 },
  { x: 0.16, y: 0.52 },
  { x: 0.30, y: 0.52 },
  { x: 0.34, y: 0.82 },
  { x: 0.32, y: 0.98 },
  { x: 0.48, y: 0.84 },
  { x: 0.58, y: 0.84 },
  { x: 0.74, y: 0.96 },
  { x: 0.74, y: 0.82 },
  { x: 0.90, y: 0.62 },
  { x: 0.72, y: 0.50 },
  { x: 0.72, y: 0.12 },
  { x: 0.22, y: 0.12 },
]

/** Unit square corners */
export const UNIT_SQUARE: Vec2[] = [
  { x: 0, y: 0 },
  { x: 1, y: 0 },
  { x: 1, y: 1 },
  { x: 0, y: 1 },
]
