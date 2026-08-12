import React from 'react'
import {
  RadialBarChart,
  RadialBar,
  PolarAngleAxis,
  ResponsiveContainer,
  Cell,
} from 'recharts'

export default function ProbabilityChart({ result }) {
  if (!result) return null

  const isReal = result.prediction === 'REAL'
  const realPct = parseFloat((result.real_probability * 100).toFixed(1))
  const fakePct = parseFloat((result.deepfake_probability * 100).toFixed(1))

  const chartData = [
    { name: 'Deepfake', value: fakePct, fill: '#f43f5e' },
    { name: 'Real', value: realPct, fill: '#06b6d4' },
  ]

  return (
    <div className="glass-card rounded-2xl p-6 animate-slide-up">
      <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-300 uppercase tracking-wide mb-4">
        Probability Distribution
      </h3>

      <div className="flex items-center gap-6">
        {/* Donut chart */}
        <div className="relative w-36 h-36 flex-shrink-0">
          <ResponsiveContainer width="100%" height="100%">
            <RadialBarChart
              cx="50%"
              cy="50%"
              innerRadius="60%"
              outerRadius="90%"
              barSize={10}
              data={chartData}
              startAngle={90}
              endAngle={-270}
            >
              <PolarAngleAxis type="number" domain={[0, 100]} angleAxisId={0} tick={false} />
              <RadialBar
                background={{ fill: 'rgba(148, 163, 184, 0.2)' }} // Slate-400 with 20% opacity for better cross-theme support
                dataKey="value"
                angleAxisId={0}
                cornerRadius={5}
              >
                {chartData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.fill} />
                ))}
              </RadialBar>
            </RadialBarChart>
          </ResponsiveContainer>
          {/* Center label */}
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className={`text-xl font-black ${isReal ? 'text-cyan-600 dark:text-cyan-400' : 'text-rose-600 dark:text-rose-400'}`}>
              {isReal ? realPct : fakePct}%
            </span>
            <span className="text-[9px] font-mono text-slate-500 uppercase tracking-wider">
              {isReal ? 'Real' : 'Fake'}
            </span>
          </div>
        </div>

        {/* Legend */}
        <div className="flex flex-col gap-4 flex-1">
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-sm text-slate-700 dark:text-slate-300">
                <span className="w-3 h-3 rounded-full bg-cyan-500 flex-shrink-0" />
                Authentic
              </span>
              <span className="text-sm font-bold text-cyan-600 dark:text-cyan-400 mono">{realPct}%</span>
            </div>
            <div className="h-1.5 bg-slate-200 dark:bg-slate-700 rounded-full overflow-hidden">
              <div
                className="h-full bg-cyan-500 rounded-full transition-all duration-1000"
                style={{ width: `${realPct}%` }}
              />
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-sm text-slate-700 dark:text-slate-300">
                <span className="w-3 h-3 rounded-full bg-rose-500 flex-shrink-0" />
                Deepfake
              </span>
              <span className="text-sm font-bold text-rose-600 dark:text-rose-400 mono">{fakePct}%</span>
            </div>
            <div className="h-1.5 bg-slate-200 dark:bg-slate-700 rounded-full overflow-hidden">
              <div
                className="h-full bg-rose-500 rounded-full transition-all duration-1000"
                style={{ width: `${fakePct}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Threshold note */}
      <div className="mt-4 flex items-center gap-2 px-3 py-2 rounded-lg bg-slate-100 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/50">
        <div className="w-1 h-8 rounded-full bg-gradient-to-b from-cyan-500 to-rose-500" />
        <p className="text-xs text-slate-600 dark:text-slate-500">
          Decision threshold at <span className="text-slate-800 dark:text-slate-400 font-semibold">50%</span>.
          Values above 50% deepfake probability are classified as <span className="text-rose-600 dark:text-rose-400 font-semibold">DEEPFAKE</span>.
        </p>
      </div>
    </div>
  )
}
