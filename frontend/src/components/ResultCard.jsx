import React from 'react'
import { ShieldCheck, ShieldAlert, TrendingUp, TrendingDown } from 'lucide-react'

export default function ResultCard({ result }) {
  if (!result) return null

  const isReal = result.prediction === 'REAL'
  const realPct = (result.real_probability * 100).toFixed(1)
  const fakePct = (result.deepfake_probability * 100).toFixed(1)
  const confidence = (result.confidence * 100).toFixed(1)

  return (
    <div className={`relative rounded-2xl overflow-hidden border animate-slide-up
      ${isReal
        ? 'border-cyan-500/40 shadow-cyan-glow'
        : 'border-rose-500/40 shadow-rose-glow'
      }`}>
      {/* Background gradient */}
      <div className={`absolute inset-0 opacity-10 ${
        isReal
          ? 'bg-gradient-to-br from-cyan-500 via-teal-600 to-indigo-700'
          : 'bg-gradient-to-br from-rose-500 via-pink-600 to-orange-700'
      }`} />

      {/* Corner decoration */}
      <div className={`absolute -top-12 -right-12 w-48 h-48 rounded-full opacity-15 blur-3xl ${
        isReal ? 'bg-cyan-400' : 'bg-rose-400'
      }`} />

      <div className="relative p-6 sm:p-8 bg-white dark:bg-transparent rounded-2xl">
        {/* Header */}
        <div className="flex items-center justify-between mb-6">
          <p className="text-xs font-mono text-slate-500 uppercase tracking-widest">
            Analysis Result
          </p>
        </div>

        <div className="flex flex-col gap-6 sm:flex-row sm:items-start sm:justify-between">
          {/* Main verdict */}
          <div className="flex items-center gap-5 flex-1">
            <div className={`p-4 rounded-2xl ${isReal ? 'bg-cyan-500/15' : 'bg-rose-500/15'}`}>
              {isReal
                ? <ShieldCheck className="w-12 h-12 text-cyan-500 dark:text-cyan-400" strokeWidth={1.5} />
                : <ShieldAlert className="w-12 h-12 text-rose-500 dark:text-rose-400" strokeWidth={1.5} />
              }
            </div>
            <div>
              <p className={`text-5xl sm:text-6xl font-black tracking-tight leading-none ${
                isReal ? 'text-cyan-600 dark:text-cyan-400' : 'text-rose-600 dark:text-rose-400'
              }`}>
                {result.prediction}
              </p>
              <p className="text-sm text-slate-500 dark:text-slate-400 mt-2">
                {isReal
                  ? 'This video appears to be authentic'
                  : 'This video shows signs of manipulation'
                }
              </p>
            </div>
          </div>

          {/* Circular probability badge */}
          <div className="flex justify-end sm:mt-1">
            <div className="relative flex h-28 w-28 items-center justify-center rounded-full bg-slate-200/80 dark:bg-slate-700/70 p-2 shadow-inner">
              <div
                className="flex h-full w-full items-center justify-center rounded-full"
                style={{
                  background: `conic-gradient(${isReal ? '#06b6d4' : '#f43f5e'} ${isReal ? realPct : fakePct}%, rgba(148, 163, 184, 0.28) 0)`,
                }}
              >
                <div className="flex h-[68%] w-[68%] flex-col items-center justify-center rounded-full bg-white dark:bg-slate-900 text-center shadow-sm">
                  <span className={`text-sxl font-black leading-none ${isReal ? 'text-cyan-600 dark:text-cyan-400' : 'text-rose-600 dark:text-rose-400'}`}>
                    {isReal ? realPct : fakePct}%
                  </span>
                  <span className="mt-1 text-[9px] font-mono uppercase tracking-[0.18em] text-slate-500 dark:text-slate-400">
                    {isReal ? 'Real' : 'Fake'}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Probability bars */}
        <div className="space-y-4 mt-8">
          {/* Real probability */}
          <div>
            <div className="flex justify-between items-center mb-1.5">
              <span className="flex items-center gap-1.5 text-sm text-slate-700 dark:text-slate-300 font-medium">
                <TrendingDown className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400" />
                Real Probability
              </span>
              <span className="text-sm font-bold text-cyan-600 dark:text-cyan-400 mono">{realPct}%</span>
            </div>
            <div className="h-2.5 bg-slate-200 dark:bg-slate-700/60 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-cyan-600 to-cyan-400 rounded-full transition-all duration-1000 ease-out"
                style={{ width: `${realPct}%` }}
              />
            </div>
          </div>

          {/* Deepfake probability */}
          <div>
            <div className="flex justify-between items-center mb-1.5">
              <span className="flex items-center gap-1.5 text-sm text-slate-700 dark:text-slate-300 font-medium">
                <TrendingUp className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400" />
                Deepfake Probability
              </span>
              <span className="text-sm font-bold text-rose-600 dark:text-rose-400 mono">{fakePct}%</span>
            </div>
            <div className="h-2.5 bg-slate-200 dark:bg-slate-700/60 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-rose-600 to-rose-400 rounded-full transition-all duration-1000 ease-out"
                style={{ width: `${fakePct}%` }}
              />
            </div>
          </div>
        </div>

        {/* Bottom note */}
        <p className="mt-5 text-xs text-slate-500 text-center">
          Result based on frame-level analysis using EfficientNet-B4 + Transformer Encoder
        </p>
      </div>
    </div>
  )
}
