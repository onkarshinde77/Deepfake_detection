import React from 'react'
import { Layers, Users, Clock } from 'lucide-react'

function StatCard({ icon: Icon, label, value, unit, color }) {
  return (
    <div className={`glass-card rounded-xl p-5 flex flex-col gap-3 border transition-all hover:-translate-y-0.5 duration-200 ${
      color === 'cyan' ? 'border-cyan-500/20 hover:border-cyan-500/40' :
      color === 'indigo' ? 'border-indigo-500/20 hover:border-indigo-500/40' :
      'border-amber-500/20 hover:border-amber-500/40'
    } bg-white dark:bg-slate-800/60`}>
      <div className={`w-9 h-9 rounded-lg flex items-center justify-center ${
        color === 'cyan' ? 'bg-cyan-500/10 dark:bg-cyan-500/15' :
        color === 'indigo' ? 'bg-indigo-500/10 dark:bg-indigo-500/15' :
        'bg-amber-500/10 dark:bg-amber-500/15'
      }`}>
        <Icon className={`w-4.5 h-4.5 ${
          color === 'cyan' ? 'text-cyan-600 dark:text-cyan-400' :
          color === 'indigo' ? 'text-indigo-600 dark:text-indigo-400' :
          'text-amber-600 dark:text-amber-400'
        }`} />
      </div>
      <div>
        <p className={`text-2xl font-black stat-number ${
          color === 'cyan' ? 'text-cyan-600 dark:text-cyan-400' :
          color === 'indigo' ? 'text-indigo-600 dark:text-indigo-400' :
          'text-amber-600 dark:text-amber-400'
        }`}>
          {value}
          {unit && <span className="text-sm font-medium ml-1 text-slate-500 dark:text-slate-500">{unit}</span>}
        </p>
        <p className="text-xs text-slate-600 dark:text-slate-500 mt-0.5">{label}</p>
      </div>
    </div>
  )
}

export default function SummaryStats({ result }) {
  if (!result) return null

  const processingTime = result.processing_time_seconds != null
    ? result.processing_time_seconds.toFixed(1)
    : '—'

  return (
    <div className="animate-slide-up">
      <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-300 uppercase tracking-wide mb-3">
        Analysis Summary
      </h3>
      <div className="grid grid-cols-3 gap-3">
        <StatCard
          icon={Layers}
          label="Frames Analyzed"
          value={result.frames_analyzed ?? '—'}
          color="cyan"
        />
        <StatCard
          icon={Users}
          label="Faces Detected"
          value={result.faces_detected ?? '—'}
          color="indigo"
        />
        <StatCard
          icon={Clock}
          label="Processing Time"
          value={processingTime}
          unit="s"
          color="amber"
        />
      </div>
    </div>
  )
}
