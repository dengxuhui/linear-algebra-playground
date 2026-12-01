import React from 'react'
import { fmtNum } from '../math/vec2'

interface WarmSliderProps {
  label: React.ReactNode
  value: number
  min: number
  max: number
  step?: number
  color?: string
  unit?: string
  disabled?: boolean
  onChange: (value: number) => void
}

export const WarmSlider: React.FC<WarmSliderProps> = ({
  label,
  value,
  min,
  max,
  step = 0.1,
  color = '#2563EB',
  unit = '',
  disabled = false,
  onChange,
}) => {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="font-bold text-[#3F3B36]">{label}</span>
        <span
          className="font-mono font-extrabold tabular-nums"
          style={{ color: disabled ? '#8B857C' : color }}
        >
          {fmtNum(value, step < 0.1 ? 2 : 1)}
          {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ '--slider-color': color } as React.CSSProperties}
        className="warm-slider w-full disabled:opacity-45"
      />
    </div>
  )
}
