import { useState } from 'react'
import { Spinner, CheckCircle, XCircle } from '@phosphor-icons/react'
import { motion, AnimatePresence } from 'motion/react'
import { useResearch } from './hooks/useResearch'
import { compileLatex } from './api'
import type { ResearchResult } from './types'

function App() {
  const [topic, setTopic] = useState('')
  const [maxBudget, setMaxBudget] = useState(0.5)
  const [maxRevisions, setMaxRevisions] = useState(3)
  const { state, run, reset } = useResearch()
  const [showConfig, setShowConfig] = useState(false)

  const handleSubmit = () => {
    if (!topic.trim()) return
    run({ topic: topic.trim(), max_budget: maxBudget, max_revisions: maxRevisions })
  }

  const isRunning = ['planning', 'searching', 'writing', 'reviewing'].includes(state.stage)

  return (
    <div className="min-h-dvh flex flex-col">
      <header className="border-b border-zinc-800/60">
        <div className="max-w-4xl mx-auto px-6 py-5 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-xl" role="img" aria-label="test tube">🧪</span>
            <div>
              <h1 className="text-[15px] font-medium tracking-tight">Research System</h1>
              <p className="text-[11px] text-zinc-500 tracking-wide">Multi-agent paper pipeline</p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-[11px] text-zinc-600">
            <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-500/70" />
            API connected
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-4xl mx-auto w-full px-6 py-10">
        <div className="space-y-10">
          {/* Input section */}
          <section>
            <div className="space-y-4">
              <div>
                <label htmlFor="topic" className="text-[13px] font-medium text-zinc-300">
                  Research topic
                </label>
                <textarea
                  id="topic"
                  value={topic}
                  onChange={(e) => setTopic(e.target.value)}
                  placeholder="e.g. LoRA fine-tuning for large language models"
                  rows={2}
                  disabled={isRunning}
                  className="mt-2 w-full bg-zinc-900/80 border border-zinc-800 rounded-xl px-4 py-3 text-[14px] text-zinc-100 placeholder:text-zinc-600 resize-none outline-none transition-colors duration-150 focus:border-zinc-600 disabled:opacity-40"
                  onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) handleSubmit() }}
                />
              </div>

              <div className="flex items-center justify-between">
                <button
                  onClick={() => setShowConfig(!showConfig)}
                  className="text-[12px] text-zinc-500 hover:text-zinc-300 transition-colors"
                >
                  {showConfig ? 'Hide' : 'Show'} configuration
                </button>

                <div className="flex items-center gap-3">
                  <button
                    onClick={reset}
                    disabled={!isRunning && state.stage === 'idle'}
                    className="px-4 py-2 text-[13px] text-zinc-400 hover:text-zinc-200 transition-colors disabled:opacity-0"
                  >
                    {state.stage !== 'idle' ? 'Reset' : ''}
                  </button>

                  <button
                    onClick={handleSubmit}
                    disabled={!topic.trim() || isRunning}
                    className="px-5 py-2 bg-emerald-600 hover:bg-emerald-500 disabled:bg-zinc-800 disabled:text-zinc-600 text-[13px] font-medium text-white rounded-lg transition-all duration-150 active:scale-[0.97] disabled:active:scale-100"
                  >
                    {isRunning ? (
                      <span className="flex items-center gap-2">
                        <Spinner className="animate-spin" size={14} />
                        Running...
                      </span>
                    ) : state.stage === 'done' ? (
                      'Run again'
                    ) : (
                      'Run Research'
                    )}
                  </button>
                </div>
              </div>

              <AnimatePresence>
                {showConfig && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.2, ease: [0.16, 1, 0.3, 1] }}
                    className="overflow-hidden"
                  >
                    <div className="pt-3 flex gap-6">
                      <label className="flex items-center gap-3 text-[13px] text-zinc-400">
                        Budget ($)
                        <input
                          type="number"
                          min={0.01}
                          max={5}
                          step={0.25}
                          value={maxBudget}
                          onChange={(e) => setMaxBudget(Number(e.target.value))}
                          disabled={isRunning}
                          className="w-20 bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-1.5 text-[13px] text-zinc-200 outline-none focus:border-zinc-600 disabled:opacity-40"
                        />
                      </label>
                      <label className="flex items-center gap-3 text-[13px] text-zinc-400">
                        Max revisions
                        <input
                          type="number"
                          min={0}
                          max={10}
                          step={1}
                          value={maxRevisions}
                          onChange={(e) => setMaxRevisions(Number(e.target.value))}
                          disabled={isRunning}
                          className="w-16 bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-1.5 text-[13px] text-zinc-200 outline-none focus:border-zinc-600 disabled:opacity-40"
                        />
                      </label>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </section>

          {/* Pipeline progress */}
          {isRunning && <PipelineProgress state={state} />}

          {/* Results */}
          {state.stage === 'done' && state.result && (
            <ResultsSection result={state.result} />
          )}

          {/* Error */}
          {state.stage === 'error' && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              className="bg-red-950/30 border border-red-900/40 rounded-xl p-5"
            >
              <div className="flex items-start gap-3">
                <XCircle size={20} className="text-red-400 mt-0.5 shrink-0" />
                <div>
                  <p className="text-[14px] font-medium text-red-300">Pipeline failed</p>
                  <p className="text-[13px] text-red-400/80 mt-1">{state.error}</p>
                </div>
              </div>
            </motion.div>
          )}

          {/* Idle state */}
          {state.stage === 'idle' && (
            <div className="text-center py-16">
              <div className="inline-flex items-center justify-center w-12 h-12 rounded-xl bg-zinc-900 border border-zinc-800 mb-4">
                <span className="text-xl">🧪</span>
              </div>
              <p className="text-[14px] text-zinc-500 max-w-sm mx-auto leading-relaxed">
                Enter a research topic above. The system searches ArXiv, OpenAlex, and Exa, writes a LaTeX paper, and reviews it.
              </p>
            </div>
          )}
        </div>
      </main>

      <footer className="border-t border-zinc-800/60 py-4">
        <p className="text-[11px] text-zinc-700 text-center">Multi-agent research pipeline &middot; Mistral &middot; LangGraph</p>
      </footer>
    </div>
  )
}

function PipelineProgress({ state }: { state: ReturnType<typeof useResearch>['state'] }) {
  const steps = [
    { key: 'planning', label: 'Planning', detail: 'Generating search queries' },
    { key: 'searching', label: 'Searching', detail: 'Querying ArXiv, OpenAlex, Exa' },
    { key: 'writing', label: 'Writing', detail: 'Composing LaTeX paper' },
    { key: 'reviewing', label: 'Reviewing', detail: 'Fact-checking and scoring' },
  ] as const

  const stageOrder = ['planning', 'searching', 'writing', 'reviewing'] as const
  const currentIdx = stageOrder.indexOf(state.stage as typeof stageOrder[number])

  return (
    <motion.section
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="bg-zinc-900/50 border border-zinc-800/60 rounded-xl p-5"
    >
      <div className="space-y-0">
        {steps.map((step, idx) => {
          const isActive = state.stage === step.key
          const isPast = currentIdx > idx || (state.stage === 'done' && idx < steps.length - 1)

          return (
            <div key={step.key} className="flex items-center gap-4 py-2.5">
              <div className="relative shrink-0">
                {isPast ? (
                  <CheckCircle size={18} className="text-emerald-500" weight="fill" />
                ) : isActive ? (
                  <Spinner size={18} className="text-zinc-300 animate-spin" />
                ) : (
                  <div className="w-[18px] h-[18px] rounded-full border-2 border-zinc-700" />
                )}
                {idx < steps.length - 1 && (
                  <div className={`absolute top-5 left-[8.5px] w-[2px] h-6 ${isPast ? 'bg-emerald-500/50' : 'bg-zinc-800'}`} />
                )}
              </div>
              <div className="flex-1 min-w-0">
                <p className={`text-[14px] ${isActive ? 'text-zinc-100 font-medium' : isPast ? 'text-zinc-400' : 'text-zinc-600'}`}>
                  {step.label}
                </p>
                {isActive && (
                  <motion.p
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    className="text-[12px] text-zinc-500 mt-0.5"
                  >
                    {state.statusMessage || step.detail}
                  </motion.p>
                )}
              </div>
              {isActive && (
                <span className="text-[11px] text-zinc-500 animate-pulse">In progress</span>
              )}
            </div>
          )
        })}
      </div>
    </motion.section>
  )
}

function ResultsSection({ result }: { result: ResearchResult }) {
  const [showLatex, setShowLatex] = useState(false)
  const [compiling, setCompiling] = useState(false)
  const [compileError, setCompileError] = useState<string | null>(null)

  const score = result.review_score
  const scoreColor = score >= 80 ? 'text-emerald-400' : score >= 50 ? 'text-amber-400' : 'text-red-400'

  const handleDownloadLatex = () => {
    const blob = new Blob([result.latex_content], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'paper.tex'
    a.click()
    URL.revokeObjectURL(url)
  }

  const handleCompile = async () => {
    setCompiling(true)
    setCompileError(null)
    try {
      const blob = await compileLatex(result.latex_content)
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'paper.pdf'
      a.click()
      URL.revokeObjectURL(url)
    } catch (err) {
      setCompileError((err as Error).message)
    } finally {
      setCompiling(false)
    }
  }

  return (
    <motion.section
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      {/* Score + status bar */}
      <div className="bg-zinc-900/50 border border-zinc-800/60 rounded-xl p-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-6">
            <div>
              <p className="text-[11px] text-zinc-500 uppercase tracking-wider font-medium">Score</p>
              <p className={`text-3xl font-semibold tracking-tight mt-0.5 ${scoreColor}`}>{score}<span className="text-[16px] text-zinc-600 font-normal">/100</span></p>
            </div>
            <div className="w-px h-10 bg-zinc-800" />
            <div>
              <p className="text-[11px] text-zinc-500 uppercase tracking-wider font-medium">Status</p>
              <p className="text-[15px] font-medium text-zinc-200 mt-0.5 capitalize">{result.status}</p>
            </div>
            <div className="w-px h-10 bg-zinc-800" />
            <div>
              <p className="text-[11px] text-zinc-500 uppercase tracking-wider font-medium">Sources</p>
              <p className="text-[15px] font-medium text-zinc-200 mt-0.5">{result.sources.length}</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={handleDownloadLatex}
              className="px-4 py-2 text-[13px] font-medium bg-zinc-800 hover:bg-zinc-700 text-zinc-200 rounded-lg transition-all duration-150 active:scale-[0.97]"
            >
              Download .tex
            </button>
            <button
              onClick={handleCompile}
              disabled={compiling}
              className="px-4 py-2 text-[13px] font-medium bg-emerald-600 hover:bg-emerald-500 disabled:bg-zinc-800 text-white rounded-lg transition-all duration-150 active:scale-[0.97] disabled:active:scale-100"
            >
              {compiling ? 'Compiling...' : 'Compile PDF'}
            </button>
          </div>
        </div>
        {compileError && (
          <p className="mt-3 text-[12px] text-red-400">{compileError}</p>
        )}
      </div>

      {/* Feedback */}
      {result.review_feedback && (
        <div className="bg-zinc-900/30 border border-zinc-800/40 rounded-xl p-5">
          <p className="text-[11px] text-zinc-500 uppercase tracking-wider font-medium mb-2">Review Feedback</p>
          <p className="text-[14px] text-zinc-300 leading-relaxed">{result.review_feedback}</p>
        </div>
      )}

      {/* LaTeX */}
      {result.latex_content && (
        <div className="bg-zinc-900/50 border border-zinc-800/60 rounded-xl overflow-hidden">
          <button
            onClick={() => setShowLatex(!showLatex)}
            className="w-full flex items-center justify-between px-5 py-3 text-[13px] font-medium text-zinc-300 hover:text-zinc-100 transition-colors"
          >
            <span>Generated LaTeX</span>
            <span className="text-[11px] text-zinc-500">{showLatex ? 'Hide' : 'Show'} ({result.latex_content.length.toLocaleString()} chars)</span>
          </button>
          <AnimatePresence>
            {showLatex && (
              <motion.div
                initial={{ height: 0 }}
                animate={{ height: 'auto' }}
                exit={{ height: 0 }}
                transition={{ duration: 0.2, ease: [0.16, 1, 0.3, 1] }}
                className="overflow-hidden"
              >
                <pre className="p-5 pt-0 font-mono text-[12px] leading-relaxed text-zinc-400 overflow-x-auto">
                  <code>{result.latex_content}</code>
                </pre>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      )}

      {/* Sources */}
      {result.sources.length > 0 && (
        <div className="bg-zinc-900/50 border border-zinc-800/60 rounded-xl p-5">
          <p className="text-[11px] text-zinc-500 uppercase tracking-wider font-medium mb-3">Sources ({result.sources.length})</p>
          <div className="space-y-2">
            {result.sources.map((src, idx) => (
              <SourceItem key={idx} source={src} index={idx} />
            ))}
          </div>
        </div>
      )}

      {/* Errors */}
      {result.errors.length > 0 && (
        <div className="bg-red-950/20 border border-red-900/30 rounded-xl p-5">
          <p className="text-[11px] text-red-400 uppercase tracking-wider font-medium mb-2">Errors</p>
          <ul className="space-y-1">
            {result.errors.map((err, idx) => (
              <li key={idx} className="text-[13px] text-red-300/80">{err}</li>
            ))}
          </ul>
        </div>
      )}
    </motion.section>
  )
}

function SourceItem({ source, index }: { source: ResearchResult['sources'][number]; index: number }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="border border-zinc-800/50 rounded-lg">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-4 py-2.5 text-left"
      >
        <div className="flex items-center gap-3 min-w-0">
          <span className="text-[11px] text-zinc-600 font-mono w-5 shrink-0">{index + 1}</span>
          <span className="text-[13px] text-zinc-300 truncate">{source.title}</span>
        </div>
        <span className="text-[11px] text-zinc-600 shrink-0 ml-3">{open ? '−' : '+'}</span>
      </button>
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.15, ease: [0.16, 1, 0.3, 1] }}
            className="overflow-hidden"
          >
            <div className="px-4 pb-3 pt-0 space-y-1.5 border-t border-zinc-800/30">
              <p className="text-[12px] text-zinc-500"><span className="text-zinc-600">Authors:</span> {source.authors.join(', ')}</p>
              <p className="text-[12px] text-zinc-500"><span className="text-zinc-600">Key:</span> <code className="text-zinc-400 font-mono">{source.citation_key}</code> &middot; {source.source_type}</p>
              {source.url && (
                <a href={source.url} target="_blank" rel="noopener noreferrer" className="text-[12px] text-emerald-600 hover:text-emerald-500 transition-colors block truncate">
                  {source.url}
                </a>
              )}
              {source.content_snippet && (
                <p className="text-[12px] text-zinc-600 leading-relaxed mt-1">{source.content_snippet.slice(0, 300)}</p>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export default App
