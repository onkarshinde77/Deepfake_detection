import React from 'react'
import { Cpu, Eye, Layers, Square, Binary } from 'lucide-react'

const MODEL_SPECS = [
  {
    icon: Cpu,
    label: 'Backbone',
    value: 'EfficientNet-B4',
    sub: 'ImageNet pretrained',
    color: 'cyan',
  },
  {
    icon: Eye,
    label: 'Sequence Model',
    value: 'Transformer Encoder',
    sub: 'Multi-head self-attention',
    color: 'indigo',
  },
  {
    icon: Eye,
    label: 'Face Detector',
    value: 'InsightFace',
    sub: 'ONNX Runtime backend',
    color: 'violet',
  },
  {
    icon: Layers,
    label: 'Frame Sampling',
    value: '32 frames',
    sub: 'Uniform temporal sampling',
    color: 'blue',
  },
  {
    icon: Square,
    label: 'Input Resolution',
    value: '380 × 380',
    sub: 'Face crop input size',
    color: 'teal',
  },
  {
    icon: Binary,
    label: 'Task',
    value: 'Binary Classification',
    sub: 'REAL vs DEEPFAKE',
    color: 'rose',
  },
]

const colorMap = {
  cyan:   { icon: 'text-cyan-600 dark:text-cyan-400',   bg: 'bg-cyan-500/10',   border: 'border-cyan-500/20' },
  indigo: { icon: 'text-indigo-600 dark:text-indigo-400', bg: 'bg-indigo-500/10', border: 'border-indigo-500/20' },
  violet: { icon: 'text-violet-600 dark:text-violet-400', bg: 'bg-violet-500/10', border: 'border-violet-500/20' },
  blue:   { icon: 'text-blue-600 dark:text-blue-400',   bg: 'bg-blue-500/10',   border: 'border-blue-500/20' },
  teal:   { icon: 'text-teal-600 dark:text-teal-400',   bg: 'bg-teal-500/10',   border: 'border-teal-500/20' },
  rose:   { icon: 'text-rose-600 dark:text-rose-400',   bg: 'bg-rose-500/10',   border: 'border-rose-500/20' },
}

export default function ModelInfo() {
  return (
    <div className="glass-card rounded-2xl p-6 bg-white dark:bg-slate-800/60 shadow-sm dark:shadow-none">
      <div className="flex items-center justify-between mb-5">
        <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-300 uppercase tracking-wide">
          Model Information
        </h3>
        <span className="text-[10px] font-mono text-slate-500 dark:text-slate-600 px-2 py-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
          v1.0.0
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {MODEL_SPECS.map(({ icon: Icon, label, value, sub, color }) => {
          const c = colorMap[color]
          return (
            <div
              key={label}
              className={`flex items-center gap-3 p-3 rounded-xl border ${c.bg} ${c.border}`}
            >
              <div className={`p-2 rounded-lg bg-white dark:bg-slate-800/80 flex-shrink-0 ${c.icon}`}>
                <Icon className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <p className={`text-sm font-semibold truncate ${c.icon}`}>{value}</p>
                <p className="text-xs text-slate-600 dark:text-slate-500 truncate">{label} · {sub}</p>
              </div>
            </div>
          )
        })}
      </div>

      <div className="mt-4 px-3 py-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/50 flex items-center gap-2">
        <div className="w-1.5 h-1.5 rounded-full bg-green-500 dark:bg-green-400 flex-shrink-0 animate-pulse" />
        <p className="text-xs text-slate-600 dark:text-slate-500">
          Model weights loaded · Running on server GPU/CPU
        </p>
      </div>
    </div>
  )
}
