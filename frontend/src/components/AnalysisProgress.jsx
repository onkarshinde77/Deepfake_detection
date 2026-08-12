import React from 'react'
import {
  Upload, Layers, User, Cpu, Zap, Target, Check, Loader2
} from 'lucide-react'
import { PIPELINE_STAGES } from '../hooks/useAnalysis'

const STAGE_ICONS = [Upload, Layers, User, Cpu, Zap, Target]

function StageItem({ stage, icon: Icon, index, currentStage, isLast }) {
  const isDone = index < currentStage || (currentStage === PIPELINE_STAGES.length - 1 && index <= currentStage)
  const isActive = index === currentStage && currentStage < PIPELINE_STAGES.length - 1
  // If we're past prediction (done state), all are done
  const allDone = currentStage >= PIPELINE_STAGES.length - 1

  const done = index < currentStage || (allDone)
  const active = index === currentStage && !allDone

  return (
    <div className="flex flex-col items-center flex-1 min-w-0 relative">
      {/* Connector line (before this stage) */}
      {index > 0 && (
        <div className="absolute top-5 right-1/2 left-[-50%] h-0.5 z-0 hidden sm:block">
          <div className={`h-full transition-all duration-700 ${
            done ? 'bg-gradient-to-r from-cyan-500 to-indigo-500' : 'bg-slate-200 dark:bg-slate-700'
          }`} />
        </div>
      )}

      {/* Circle */}
      <div className={`relative z-10 w-10 h-10 rounded-full flex items-center justify-center border-2 transition-all duration-500 flex-shrink-0
        ${done
          ? 'bg-gradient-to-br from-cyan-500 to-indigo-600 border-cyan-400 shadow-cyan-glow'
          : active
            ? 'bg-white dark:bg-slate-800 border-cyan-500 dark:border-cyan-400'
            : 'bg-slate-100 dark:bg-slate-800/60 border-slate-200 dark:border-slate-700'
        }`}>
        {done
          ? <Check className="w-4 h-4 text-white" />
          : active
            ? <Loader2 className="w-4 h-4 text-cyan-500 dark:text-cyan-400 animate-spin" />
            : <Icon className="w-4 h-4 text-slate-400 dark:text-slate-600" />
        }
        {/* Pulse ring for active */}
        {active && (
          <span className="absolute inset-0 rounded-full border-2 border-cyan-500 dark:border-cyan-400 animate-ping opacity-40" />
        )}
      </div>

      {/* Label */}
      <div className="mt-2 text-center px-1">
        <p className={`text-xs font-semibold transition-colors duration-300 ${
          done ? 'text-cyan-600 dark:text-cyan-400' : active ? 'text-slate-900 dark:text-white' : 'text-slate-500 dark:text-slate-600'
        }`}>
          {stage.label}
        </p>
        {active && (
          <p className="text-[10px] text-slate-500 mt-0.5 hidden sm:block">{stage.desc}</p>
        )}
      </div>
    </div>
  )
}

export default function AnalysisProgress({ currentStage, status }) {
  if (!['uploading', 'extracting', 'detecting', 'efficientnet', 'transformer', 'predicting', 'done'].includes(status)) {
    return null
  }

  const effectiveStage = status === 'done' ? PIPELINE_STAGES.length : currentStage

  return (
    <div className="glass-card rounded-2xl p-6 animate-slide-up">
      <div className="flex items-center justify-between mb-6">
        <h2 className="text-sm font-semibold text-slate-800 dark:text-slate-300 tracking-wide uppercase">
          Analysis Pipeline
        </h2>
        {status !== 'done' && (
          <span className="flex items-center gap-1.5 text-xs font-mono text-cyan-600 dark:text-cyan-400 px-2.5 py-1 rounded-full bg-cyan-400/10 border border-cyan-400/20">
            <Loader2 className="w-3 h-3 animate-spin" />
            Processing…
          </span>
        )}
        {status === 'done' && (
          <span className="flex items-center gap-1.5 text-xs font-mono text-green-600 dark:text-green-400 px-2.5 py-1 rounded-full bg-green-400/10 border border-green-400/20">
            <Check className="w-3 h-3" />
            Complete
          </span>
        )}
      </div>

      <div className="flex items-start justify-between gap-0">
        {PIPELINE_STAGES.map((stage, idx) => (
          <StageItem
            key={stage.id}
            stage={stage}
            icon={STAGE_ICONS[idx]}
            index={idx}
            currentStage={effectiveStage}
            isLast={idx === PIPELINE_STAGES.length - 1}
          />
        ))}
      </div>

      {/* Progress bar */}
      <div className="mt-5 h-1 bg-slate-200 dark:bg-slate-700 rounded-full overflow-hidden">
        <div
          className="h-full bg-gradient-to-r from-cyan-500 to-indigo-500 rounded-full transition-all duration-700 ease-in-out relative"
          style={{ width: `${(effectiveStage / PIPELINE_STAGES.length) * 100}%` }}
        >
          <div className="absolute inset-0 shimmer" />
        </div>
      </div>
      <div className="flex justify-between mt-1.5 text-[10px] font-mono text-slate-500 dark:text-slate-600">
        <span>0%</span>
        <span>{Math.round((effectiveStage / PIPELINE_STAGES.length) * 100)}%</span>
        <span>100%</span>
      </div>
    </div>
  )
}
