import React from 'react'
import { fmtNum, type Mat2, type Vec2 } from '../math/vec2'

interface MatrixBadgeProps {
  matrix: Mat2
  label?: string
  iColor?: string
  jColor?: string
  extra?: React.ReactNode
}

export const MatrixBadge: React.FC<MatrixBadgeProps> = ({
  matrix,
  label = 'M',
  iColor = '#E85D4A',
  jColor = '#16A34A',
  extra,
}) => {
  return (
    <div className="pointer-events-auto inline-flex items-center gap-2.5 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3.5 py-2 shadow-sm backdrop-blur-xs">
      {label && (
        <span className="font-mono text-sm font-bold text-[#1F1D1A]">
          {label} <span className="text-[#8B857C]">=</span>
        </span>
      )}
      <div className="relative flex items-center px-2 py-0.5 font-mono text-sm font-bold tabular-nums">
        {/* Left bracket */}
        <span className="pointer-events-none absolute left-0 top-0 bottom-0 w-1.5 rounded-l-xs border-y-2 border-l-2 border-[#57534E]" />
        <div className="grid grid-cols-2 gap-x-3.5 gap-y-0.5 text-right">
          <span style={{ color: iColor }}>{fmtNum(matrix.a, 2)}</span>
          <span style={{ color: jColor }}>{fmtNum(matrix.c, 2)}</span>
          <span style={{ color: iColor }}>{fmtNum(matrix.b, 2)}</span>
          <span style={{ color: jColor }}>{fmtNum(matrix.d, 2)}</span>
        </div>
        {/* Right bracket */}
        <span className="pointer-events-none absolute right-0 top-0 bottom-0 w-1.5 rounded-r-xs border-y-2 border-r-2 border-[#57534E]" />
      </div>
      {extra && <div className="border-l border-[#EAE2D6] pl-2.5 text-xs">{extra}</div>}
    </div>
  )
}

interface VectorBadgeProps {
  vec: Vec2
  label: string
  color: string
}

export const VectorBadge: React.FC<VectorBadgeProps> = ({ vec, label, color }) => {
  return (
    <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9]/94 px-3 py-1.5 font-mono text-xs font-bold shadow-sm backdrop-blur-xs tabular-nums">
      <span style={{ color }}>{label}</span>
      <span className="text-[#8B857C]">=</span>
      <span style={{ color }}>
        ({fmtNum(vec.x, 2)}, {fmtNum(vec.y, 2)})
      </span>
    </div>
  )
}
