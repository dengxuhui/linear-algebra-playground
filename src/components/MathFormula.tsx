import React, { useMemo } from 'react'
import katex from 'katex'

interface MathFormulaProps {
  tex: string
  block?: boolean
  className?: string
}

export const MathFormula: React.FC<MathFormulaProps> = ({ tex, block = false, className = '' }) => {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode: block,
        throwOnError: false,
        trust: true,
        strict: false,
      })
    } catch {
      return tex
    }
  }, [tex, block])

  if (block) {
    return (
      <div
        className={`my-2 overflow-x-auto rounded-xl border border-[#EAE2D6] bg-[#FAF7F0] px-4 py-3 text-center ${className}`}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    )
  }

  return (
    <span
      className={`inline-block align-middle ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}
