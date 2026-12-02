import React, { useEffect, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  Award,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  HelpCircle,
  Home,
  RotateCcw,
  Sparkles,
  Trophy,
} from 'lucide-react'
import { CHAPTERS, getChapterMeta } from '../chapters/registry'
import { useProgress } from '../store/progress'

export type ChapterMode = 'explore' | 'level1' | 'level2' | 'level3'

export interface LevelSpec {
  id: 'level1' | 'level2' | 'level3'
  storageKey: string // e.g. "ch1-1"
  badge: string // e.g. "热身关" | "实操关" | "脑洞关"
  title: string
  goal: string
  hint: string
  successText: string
  isSolved: boolean
  onReset: () => void
  controls?: React.ReactNode
}

interface ChapterLayoutProps {
  chapterId: number
  mode: ChapterMode
  onModeChange: (mode: ChapterMode) => void
  onNavigate: (route: string) => void
  /** Left panel content when in Explore mode */
  metaphorIntro: React.ReactNode
  exploreControls: React.ReactNode
  formulaContent: React.ReactNode
  applicationNote: React.ReactNode
  /** 3 progressive levels */
  levels: [LevelSpec, LevelSpec, LevelSpec]
  /** Right persistent interactive canvas */
  canvas: React.ReactNode
}

export const ChapterLayout: React.FC<ChapterLayoutProps> = ({
  chapterId,
  mode,
  onModeChange,
  onNavigate,
  metaphorIntro,
  exploreControls,
  formulaContent,
  applicationNote,
  levels,
  canvas,
}) => {
  const meta = getChapterMeta(chapterId)!
  const { isCompleted, completeLevel, countChapterCompleted } = useProgress()
  const [formulaOpen, setFormulaOpen] = useState(false)
  const [appOpen, setAppOpen] = useState(false)
  const [showHint, setShowHint] = useState(false)
  const [justSolvedId, setJustSolvedId] = useState<string | null>(null)

  const activeLevel =
    mode === 'level1' ? levels[0] : mode === 'level2' ? levels[1] : mode === 'level3' ? levels[2] : null

  // Reset drawers when switching mode or chapter
  useEffect(() => {
    setShowHint(false)
  }, [mode, chapterId])

  useEffect(() => {
    setFormulaOpen(false)
    setAppOpen(false)
  }, [chapterId])

  // Auto-record completion whenever the active level reports solved
  useEffect(() => {
    if (activeLevel && activeLevel.isSolved) {
      if (!isCompleted(activeLevel.storageKey)) {
        completeLevel(activeLevel.storageKey)
        setJustSolvedId(activeLevel.storageKey)
      }
    }
  }, [activeLevel, isCompleted, completeLevel])

  const chapterDoneCount = countChapterCompleted(chapterId)
  const prevChapter = CHAPTERS.find((c) => c.id === chapterId - 1)
  const nextChapter = CHAPTERS.find((c) => c.id === chapterId + 1)

  const nextLevelMode: ChapterMode | null =
    mode === 'level1' ? 'level2' : mode === 'level2' ? 'level3' : null

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF8F4] text-[#1F1D1A]">
      {/* Sticky Top Header */}
      <header className="sticky top-0 z-30 border-b border-[#E6DFD3] bg-[#FFFDF9]/92 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              onClick={() => onNavigate('/')}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FAF8F4] px-3 py-1.5 text-xs font-semibold text-[#57534E] transition hover:border-[#CFC5B4] hover:text-[#1F1D1A] cursor-pointer"
            >
              <Home className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">课程地图</span>
            </button>
            <div className="h-4 w-px bg-[#E6DFD3]" />
            <div className="flex items-center gap-2 min-w-0">
              <span
                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg text-xs font-extrabold text-white"
                style={{ backgroundColor: meta.accent }}
              >
                {meta.id}
              </span>
              <h1 className="truncate text-sm font-bold sm:text-base">{meta.title}</h1>
            </div>
          </div>

          {/* Right Quick Chapter Switcher + Progress */}
          <div className="flex items-center gap-2">
            <div className="hidden xl:flex items-center gap-0.5 rounded-xl border border-[#E6DFD3] bg-[#FAF8F4] p-1">
              {CHAPTERS.map((ch) => {
                const done = countChapterCompleted(ch.id) === 3
                const current = ch.id === chapterId
                return (
                  <button
                    key={ch.id}
                    onClick={() => onNavigate(`/chapter/${ch.id}`)}
                    title={`第 ${ch.id} 章：${ch.title}`}
                    className={`relative flex h-6 w-6 items-center justify-center rounded-md text-[11px] font-bold transition cursor-pointer ${
                      current
                        ? 'text-white shadow-xs'
                        : done
                          ? 'bg-[#E9F8EE] text-[#16A34A] hover:bg-[#DCF4E4]'
                          : 'text-[#57534E] hover:bg-[#EFEAE0]'
                    }`}
                    style={current ? { backgroundColor: ch.accent } : undefined}
                  >
                    {ch.id}
                    {done && !current && (
                      <span className="absolute -top-0.5 -right-0.5 h-1.5 w-1.5 rounded-full bg-[#16A34A]" />
                    )}
                  </button>
                )
              })}
            </div>

            <div className="inline-flex items-center gap-1.5 rounded-full border border-[#E6DFD3] bg-[#FFFDF9] px-3 py-1 text-xs font-bold text-[#57534E]">
              <Trophy className="h-3.5 w-3.5 text-[#D97706]" />
              <span>{chapterDoneCount} / 3</span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Split-Screen Workspace */}
      <main className="mx-auto flex w-full max-w-[1440px] flex-1 flex-col lg:flex-row gap-4 p-4 sm:p-5">
        {/* Left Narrative + Controls Panel */}
        <section className="flex w-full flex-col gap-3.5 lg:w-[440px] xl:w-[470px] lg:shrink-0">
          {/* Mode Tabs: Explore + 3 Levels */}
          <div className="grid grid-cols-4 gap-1.5 rounded-2xl border border-[#E6DFD3] bg-[#F3EFE7] p-1.5">
            <button
              onClick={() => onModeChange('explore')}
              className={`flex items-center justify-center gap-1 rounded-xl px-2 py-2 text-xs font-bold transition cursor-pointer ${
                mode === 'explore'
                  ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                  : 'text-[#57534E] hover:text-[#1F1D1A]'
              }`}
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span>直觉实验</span>
            </button>

            {levels.map((lvl, idx) => {
              const solved = isCompleted(lvl.storageKey)
              const active = mode === lvl.id
              return (
                <button
                  key={lvl.id}
                  onClick={() => onModeChange(lvl.id)}
                  className={`flex items-center justify-center gap-1 rounded-xl px-2 py-2 text-xs font-bold transition cursor-pointer ${
                    active
                      ? 'bg-[#FFFDF9] text-[#1F1D1A] shadow-xs'
                      : 'text-[#57534E] hover:text-[#1F1D1A]'
                  }`}
                >
                  {solved ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-[#16A34A] shrink-0" />
                  ) : (
                    <span
                      className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-[10px] font-extrabold"
                      style={{
                        backgroundColor: active ? meta.accentBg : '#E6DFD3',
                        color: active ? meta.accent : '#57534E',
                      }}
                    >
                      {idx + 1}
                    </span>
                  )}
                  <span>第{idx + 1}关</span>
                </button>
              )
            })}
          </div>

          {/* Left Panel Body */}
          <div className="flex-1 space-y-3.5 lg:max-h-[calc(100vh-146px)] lg:overflow-y-auto lg:pr-1">
            {mode === 'explore' ? (
              <>
                {/* 1. Core Intuition Card */}
                <div className="rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] px-4 py-3.5 shadow-[0_2px_12px_rgba(31,29,26,0.03)]">
                  <div className="mb-1.5 flex items-center gap-2">
                    <span
                      className="rounded-full px-2 py-0.5 text-[11px] font-bold"
                      style={{ backgroundColor: meta.accentBg, color: meta.accent }}
                    >
                      核心直觉
                    </span>
                  </div>
                  <div className="space-y-1 text-[13px] leading-relaxed text-[#3F3B36]">
                    {metaphorIntro}
                  </div>
                </div>

                {/* 2. Interactive Controls */}
                <div className="rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] p-4 shadow-[0_2px_12px_rgba(31,29,26,0.03)]">
                  <div className="mb-3 flex items-center justify-between">
                    <h2 className="text-xs font-extrabold uppercase tracking-wider text-[#8B857C]">
                      动手试试
                    </h2>
                    <span className="text-[11px] text-[#8B857C]">支持直接拖拽画布</span>
                  </div>
                  {exploreControls}
                </div>

                {/* 3. Progressive Formula Reveal Drawer */}
                <div className="rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] overflow-hidden shadow-[0_2px_12px_rgba(31,29,26,0.03)]">
                  <button
                    onClick={() => setFormulaOpen((v) => !v)}
                    className="flex w-full items-center justify-between px-4 py-2.5 text-left transition hover:bg-[#FAF7F0] cursor-pointer"
                  >
                    <div className="flex items-center gap-2">
                      <Sparkles className="h-4 w-4 text-[#D97706]" />
                      <span className="text-xs font-bold text-[#1F1D1A]">数学公式</span>
                    </div>
                    {formulaOpen ? (
                      <ChevronUp className="h-4 w-4 text-[#8B857C]" />
                    ) : (
                      <ChevronDown className="h-4 w-4 text-[#8B857C]" />
                    )}
                  </button>
                  {formulaOpen && (
                    <div className="border-t border-[#EFEAE0] px-4 py-3 text-xs leading-relaxed text-[#3F3B36] animate-pop-in">
                      {formulaContent}
                    </div>
                  )}
                </div>

                {/* 4. Collapsible Real-World Application Drawer */}
                <div className="rounded-2xl border border-[#E6DFD3] bg-[#FAF6EE] overflow-hidden">
                  <button
                    onClick={() => setAppOpen((v) => !v)}
                    className="flex w-full items-center justify-between px-4 py-2.5 text-left transition hover:bg-[#F3ECE0] cursor-pointer"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <Compass className="h-4 w-4 shrink-0 text-[#57534E]" />
                      <span className="text-xs font-bold text-[#1F1D1A] shrink-0">现实应用</span>
                      <span className="truncate text-[11px] text-[#8B857C]">{meta.appTag}</span>
                    </div>
                    {appOpen ? (
                      <ChevronUp className="h-4 w-4 shrink-0 text-[#8B857C]" />
                    ) : (
                      <ChevronDown className="h-4 w-4 shrink-0 text-[#8B857C]" />
                    )}
                  </button>
                  {appOpen && (
                    <div className="border-t border-[#EAE2D6] px-4 py-3 text-xs leading-relaxed text-[#57534E] animate-pop-in">
                      {applicationNote}
                    </div>
                  )}
                </div>

                {/* CTA to start challenges */}
                <button
                  onClick={() => onModeChange('level1')}
                  className="flex items-center justify-center gap-2 rounded-2xl px-4 py-3 text-sm font-bold text-white shadow-sm transition hover:brightness-105 active:scale-[0.99] cursor-pointer"
                  style={{ backgroundColor: meta.accent }}
                >
                  <Award className="h-4 w-4" />
                  <span>开始第 1 关挑战</span>
                  <ArrowRight className="h-4 w-4" />
                </button>
              </>
            ) : (
              activeLevel && (
                <div className="flex flex-col gap-3.5 animate-pop-in">
                  {/* Challenge Goal Card */}
                  <div className="rounded-2xl border-2 bg-[#FFFDF9] p-4 shadow-xs" style={{ borderColor: activeLevel.isSolved ? '#16A34A' : '#E6DFD3' }}>
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span
                          className="rounded-full px-2.5 py-0.5 text-[11px] font-bold"
                          style={{ backgroundColor: meta.accentBg, color: meta.accent }}
                        >
                          {activeLevel.badge}
                        </span>
                        <h2 className="text-base font-extrabold text-[#1F1D1A]">
                          {activeLevel.title}
                        </h2>
                      </div>
                      <button
                        onClick={activeLevel.onReset}
                        className="inline-flex items-center gap-1 rounded-lg border border-[#E6DFD3] px-2.5 py-1 text-xs font-semibold text-[#57534E] hover:bg-[#F3EFE7] cursor-pointer"
                        title="重置本关"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        重置
                      </button>
                    </div>
                    <p className="text-sm leading-relaxed text-[#3F3B36]">{activeLevel.goal}</p>

                    {/* Solved Banner */}
                    {(activeLevel.isSolved || isCompleted(activeLevel.storageKey)) && (
                      <div className="relative mt-3.5 overflow-hidden rounded-xl border border-[#BBF7D0] bg-[#F0FDF4] p-3.5 animate-pop-in">
                        {justSolvedId === activeLevel.storageKey && (
                          <div className="pointer-events-none absolute inset-x-0 top-0 flex justify-around">
                            {['#E85D4A', '#2563EB', '#16A34A', '#D97706', '#7C3AED'].map((c, i) => (
                              <span
                                key={i}
                                className="confetti-piece inline-block h-2 w-2 rounded-xs"
                                style={{ backgroundColor: c, animationDelay: `${i * 70}ms` }}
                              />
                            ))}
                          </div>
                        )}
                        <div className="flex items-start gap-2.5">
                          <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-[#16A34A]" />
                          <div className="flex-1">
                            <p className="text-sm font-extrabold text-[#166534]">
                              {activeLevel.isSolved ? '通关成功！' : '已获得本关徽章'}
                            </p>
                            <p className="mt-0.5 text-xs leading-relaxed text-[#15803D]">
                              {activeLevel.successText}
                            </p>
                          </div>
                        </div>

                        <div className="mt-3 flex flex-wrap gap-2">
                          {nextLevelMode ? (
                            <button
                              onClick={() => onModeChange(nextLevelMode)}
                              className="inline-flex items-center gap-1.5 rounded-xl bg-[#16A34A] px-3.5 py-1.5 text-xs font-bold text-white shadow-xs hover:bg-[#15803D] cursor-pointer"
                            >
                              <span>进入下一关</span>
                              <ArrowRight className="h-3.5 w-3.5" />
                            </button>
                          ) : nextChapter ? (
                            <button
                              onClick={() => onNavigate(`/chapter/${nextChapter.id}`)}
                              className="inline-flex items-center gap-1.5 rounded-xl bg-[#16A34A] px-3.5 py-1.5 text-xs font-bold text-white shadow-xs hover:bg-[#15803D] cursor-pointer"
                            >
                              <span>下一章：{nextChapter.title}</span>
                              <ArrowRight className="h-3.5 w-3.5" />
                            </button>
                          ) : (
                            <button
                              onClick={() => onNavigate('/')}
                              className="inline-flex items-center gap-1.5 rounded-xl bg-[#16A34A] px-3.5 py-1.5 text-xs font-bold text-white shadow-xs hover:bg-[#15803D] cursor-pointer"
                            >
                              <span>返回地图查看全站成就</span>
                              <Trophy className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Level-specific Controls */}
                  {activeLevel.controls && (
                    <div className="rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] p-4 shadow-[0_2px_12px_rgba(31,29,26,0.03)]">
                      {activeLevel.controls}
                    </div>
                  )}

                  {/* Hint Drawer */}
                  <div className="rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] overflow-hidden">
                    <button
                      onClick={() => setShowHint((h) => !h)}
                      className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-bold text-[#57534E] hover:bg-[#FAF7F0] cursor-pointer"
                    >
                      <span className="inline-flex items-center gap-1.5">
                        <HelpCircle className="h-4 w-4 text-[#D97706]" />
                        需要一点提示？
                      </span>
                      {showHint ? (
                        <ChevronUp className="h-4 w-4" />
                      ) : (
                        <ChevronDown className="h-4 w-4" />
                      )}
                    </button>
                    {showHint && (
                      <div className="border-t border-[#EFEAE0] bg-[#FFFDF9] px-4 py-3 text-xs leading-relaxed text-[#57534E]">
                        {activeLevel.hint}
                      </div>
                    )}
                  </div>
                </div>
              )
            )}

            {/* Chapter Footer Nav */}
            <div className="mt-auto flex items-center justify-between pt-2 text-xs font-semibold text-[#57534E]">
              {prevChapter ? (
                <button
                  onClick={() => onNavigate(`/chapter/${prevChapter.id}`)}
                  className="inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 hover:bg-[#EFEAE0] cursor-pointer"
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  <span>第{prevChapter.id}章 {prevChapter.title}</span>
                </button>
              ) : (
                <span />
              )}
              {nextChapter && (
                <button
                  onClick={() => onNavigate(`/chapter/${nextChapter.id}`)}
                  className="inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 hover:bg-[#EFEAE0] cursor-pointer"
                >
                  <span>第{nextChapter.id}章 {nextChapter.title}</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>
        </section>

        {/* Right Persistent Large Canvas Area */}
        <section className="flex flex-1 min-w-0 flex-col min-h-[420px] lg:min-h-[calc(100vh-100px)] lg:max-h-[calc(100vh-100px)]">
          {canvas}
        </section>
      </main>
    </div>
  )
}
