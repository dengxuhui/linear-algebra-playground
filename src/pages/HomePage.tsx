import React from 'react'
import { ArrowRight, CheckCircle2, Compass, Github, RotateCcw, Sparkles, Trophy } from 'lucide-react'
import { CHAPTERS, STAGES } from '../chapters/registry'
import { useProgress } from '../store/progress'

interface HomePageProps {
  onNavigate: (route: string) => void
}

export const HomePage: React.FC<HomePageProps> = ({ onNavigate }) => {
  const { countChapterCompleted, totalCompleted, resetAllProgress } = useProgress()
  const totalLevels = CHAPTERS.length * 3
  const pct = Math.round((totalCompleted / totalLevels) * 100)

  return (
    <div className="min-h-screen bg-paper-dots text-[#1F1D1A]">
      {/* Top Bar */}
      <nav className="border-b border-[#E6DFD3] bg-[#FFFDF9]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <img src="./favicon.svg" alt="logo" className="h-8 w-8 rounded-lg shadow-xs" />
            <div>
              <span className="text-sm font-extrabold tracking-tight">Linear Algebra Playground</span>
              <span className="ml-2 hidden sm:inline-block rounded-full bg-[#F3EFE7] px-2 py-0.5 text-[11px] font-semibold text-[#57534E]">
                中文开源互动学习平台
              </span>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-[#E6DFD3] bg-[#FFFDF9] px-3 py-1 text-xs font-bold text-[#57534E]">
              <Trophy className="h-3.5 w-3.5 text-[#D97706]" />
              <span>
                已通关 {totalCompleted} / {totalLevels}
              </span>
            </div>
            <a
              href="https://github.com/dengxuhui/linear-algebra-playground"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#E6DFD3] bg-[#FFFDF9] px-3 py-1.5 text-xs font-bold text-[#57534E] transition hover:border-[#CFC5B4] hover:text-[#1F1D1A]"
            >
              <Github className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">GitHub</span>
            </a>
          </div>
        </div>
      </nav>

      {/* Hero Section */}
      <header className="mx-auto max-w-6xl px-5 pt-10 pb-8 sm:pt-14 sm:pb-10">
        <div className="rounded-3xl border border-[#E6DFD3] bg-[#FFFDF9] p-6 sm:p-10 shadow-[0_10px_40px_rgba(31,29,26,0.06)]">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
            <div className="max-w-2xl">
              <div className="mb-3 inline-flex items-center gap-1.5 rounded-full border border-[#F5D0C5] bg-[#FEF2F0] px-3 py-1 text-xs font-bold text-[#E85D4A]">
                <Sparkles className="h-3.5 w-3.5" />
                <span>少背公式 · 亲手拖动空间</span>
              </div>
              <h1 className="text-3xl font-black tracking-tight text-[#1F1D1A] sm:text-4xl lg:text-[42px] lg:leading-[1.18]">
                用<span className="text-[#E85D4A]">直觉</span>与
                <span className="text-[#2563EB]">互动闯关</span>
                <br />
                重新学懂线性代数
              </h1>
              <p className="mt-3.5 text-sm sm:text-base leading-relaxed text-[#57534E]">
                覆盖完整大学线性代数 4 大阶段 12 章核心内容——亲手拖动向量、执行消元、看穿子空间、拟合最小二乘、探索二次型等高线与实时图片压缩，用 36 道小关卡巩固直觉。
              </p>

              <div className="mt-6 flex flex-wrap items-center gap-3">
                <button
                  onClick={() => onNavigate('/chapter/1')}
                  className="inline-flex items-center gap-2 rounded-2xl bg-[#1F1D1A] px-5 py-3 text-sm font-bold text-[#FFFDF9] shadow-sm transition hover:bg-[#34302B] active:scale-[0.99] cursor-pointer"
                >
                  <Compass className="h-4 w-4" />
                  <span>从第 1 章开始</span>
                  <ArrowRight className="h-4 w-4" />
                </button>
                <button
                  onClick={() => onNavigate('/chapter/2')}
                  className="inline-flex items-center gap-2 rounded-2xl border border-[#E6DFD3] bg-[#FAF8F4] px-4 py-3 text-sm font-bold text-[#1F1D1A] transition hover:border-[#CFC5B4] hover:bg-[#F3EFE7] cursor-pointer"
                >
                  <span>直接体验：变形弹性网格</span>
                </button>
              </div>
            </div>

            {/* Overall Progress Card */}
            <div className="w-full lg:w-72 shrink-0 rounded-2xl border border-[#EAE2D6] bg-[#FAF7F0] p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-extrabold uppercase tracking-wider text-[#8B857C]">
                  我的通关地图
                </span>
                <span className="font-mono text-lg font-black text-[#1F1D1A]">{pct}%</span>
              </div>
              <div className="mt-2.5 h-2.5 w-full overflow-hidden rounded-full bg-[#E6DFD3]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#E85D4A] via-[#D97706] to-[#16A34A] transition-all duration-500"
                  style={{ width: `${pct}%` }}
                />
              </div>
              <div className="mt-4 grid grid-cols-3 gap-2 text-center">
                <div className="rounded-xl bg-[#FFFDF9] p-2.5 border border-[#EAE2D6]">
                  <div className="font-mono text-lg font-black text-[#2563EB]">{CHAPTERS.length}</div>
                  <div className="text-[11px] font-semibold text-[#8B857C]">互动章节</div>
                </div>
                <div className="rounded-xl bg-[#FFFDF9] p-2.5 border border-[#EAE2D6]">
                  <div className="font-mono text-lg font-black text-[#16A34A]">{totalCompleted}</div>
                  <div className="text-[11px] font-semibold text-[#8B857C]">已获徽章</div>
                </div>
                <div className="rounded-xl bg-[#FFFDF9] p-2.5 border border-[#EAE2D6]">
                  <div className="font-mono text-lg font-black text-[#D97706]">{totalLevels}</div>
                  <div className="text-[11px] font-semibold text-[#8B857C]">动手关卡</div>
                </div>
              </div>
              {totalCompleted > 0 && (
                <button
                  onClick={() => {
                    if (window.confirm('确定要清空所有本地通关记录吗？')) {
                      resetAllProgress()
                    }
                  }}
                  className="mt-3 flex w-full items-center justify-center gap-1 rounded-xl py-1.5 text-[11px] font-semibold text-[#8B857C] hover:bg-[#EFEAE0] hover:text-[#57534E] cursor-pointer"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>重置本地进度</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </header>

      {/* 4 Stages × 3 Chapters = 12 Chapters Grid */}
      <main className="mx-auto max-w-6xl px-5 pb-16">
        <div className="mb-6 flex items-end justify-between">
          <div>
            <h2 className="text-xl font-extrabold text-[#1F1D1A]">完整大学线性代数 · 12 章路线图</h2>
            <p className="mt-0.5 text-xs text-[#8B857C]">4 个阶段循序渐进，所有章节均可自由跳转，支持鼠标与触屏拖拽</p>
          </div>
        </div>

        <div className="space-y-9">
          {STAGES.map((stage) => {
            const stageChapters = CHAPTERS.filter((c) => c.stageId === stage.id)
            const stageDone = stageChapters.reduce((sum, c) => sum + countChapterCompleted(c.id), 0)
            const stageTotal = stageChapters.length * 3
            return (
              <section key={stage.id}>
                <div className="mb-3.5 flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <h3 className="text-base font-extrabold text-[#1F1D1A]">{stage.title}</h3>
                    <p className="text-xs text-[#8B857C]">{stage.subtitle}</p>
                  </div>
                  <span className="rounded-full border border-[#E6DFD3] bg-[#FFFDF9] px-2.5 py-0.5 font-mono text-[11px] font-bold text-[#57534E]">
                    {stageDone} / {stageTotal} 关
                  </span>
                </div>

                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  {stageChapters.map((ch) => {
                    const done = countChapterCompleted(ch.id)
                    const allDone = done === 3
                    return (
                      <button
                        key={ch.id}
                        onClick={() => onNavigate(`/chapter/${ch.id}`)}
                        className="group flex flex-col justify-between rounded-2xl border border-[#E6DFD3] bg-[#FFFDF9] p-5 text-left shadow-[0_4px_20px_rgba(31,29,26,0.04)] transition duration-200 hover:-translate-y-0.5 hover:border-[#CFC5B4] hover:shadow-[0_10px_28px_rgba(31,29,26,0.08)] cursor-pointer"
                      >
                        <div>
                          <div className="flex items-start justify-between gap-2">
                            <div className="flex items-center gap-2.5">
                              <span
                                className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-sm font-black text-white shadow-xs"
                                style={{ backgroundColor: ch.accent }}
                              >
                                {String(ch.id).padStart(2, '0')}
                              </span>
                              <div>
                                <h4 className="text-base font-extrabold text-[#1F1D1A] group-hover:text-[#2563EB] transition">
                                  {ch.title}
                                </h4>
                                <p className="text-[11px] font-medium text-[#8B857C]">{ch.englishTitle}</p>
                              </div>
                            </div>
                            {allDone && <CheckCircle2 className="h-5 w-5 shrink-0 text-[#16A34A]" />}
                          </div>

                          <div
                            className="mt-3 inline-flex items-center rounded-lg px-2.5 py-0.5 text-xs font-bold"
                            style={{ backgroundColor: ch.accentBg, color: ch.accent }}
                          >
                            {ch.tagline}
                          </div>

                          <p className="mt-2 text-xs leading-relaxed text-[#57534E]">{ch.shortDesc}</p>
                        </div>

                        <div className="mt-4 pt-3.5 border-t border-[#F0EAE0] flex items-center justify-between">
                          <div className="flex items-center gap-1.5">
                            {[0, 1, 2].map((i) => (
                              <span
                                key={i}
                                className="h-2 w-5 rounded-full transition"
                                style={{
                                  backgroundColor: i < done ? '#16A34A' : '#E6DFD3',
                                }}
                              />
                            ))}
                            <span className="ml-1 font-mono text-[11px] font-bold text-[#8B857C]">
                              {done}/3 关
                            </span>
                          </div>
                          <span className="inline-flex items-center gap-1 text-xs font-bold text-[#1F1D1A] group-hover:translate-x-0.5 transition">
                            <span>进入</span>
                            <ArrowRight className="h-3.5 w-3.5" />
                          </span>
                        </div>
                      </button>
                    )
                  })}
                </div>
              </section>
            )
          })}
        </div>

        <footer className="mt-12 text-center text-xs text-[#8B857C]">
          Linear Algebra Playground · MIT 开源协议 · 纯前端零后端，所有进度与图片计算均在本地浏览器完成
        </footer>
      </main>
    </div>
  )
}
