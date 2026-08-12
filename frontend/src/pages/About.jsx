import React from 'react'
import ModelInfo from '../components/ModelInfo'

export default function About() {
  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-10 animate-fade-in space-y-8">
      <div>
        <h2 className="text-3xl sm:text-4xl font-black tracking-tight text-slate-900 dark:text-white mb-4">
          About <span className="gradient-text">DeepScan</span>
        </h2>
        <p className="text-slate-600 dark:text-slate-400 text-base sm:text-lg">
          DeepScan is an AI forensic tool designed to detect deepfakes using a powerful combination of 
          EfficientNet-B4 for spatial feature extraction and a Transformer Encoder for temporal consistency analysis.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Tips Section */}
        <div className="glass-card rounded-2xl p-6 space-y-4 bg-white dark:bg-slate-800/60 shadow-card border border-slate-200 dark:border-slate-700">
          <h3 className="text-lg font-bold text-slate-900 dark:text-white">
            Tips for Best Results
          </h3>
          <ul className="space-y-3">
            {[
              'Use videos ≥ 3 seconds with visible faces',
              'Higher resolution gives better detection',
              'MP4 with H.264 encoding recommended',
              'Single-speaker videos work best',
              'Ensure good lighting and minimal occlusion'
            ].map((tip) => (
              <li key={tip} className="flex items-start gap-3 text-sm text-slate-600 dark:text-slate-400">
                <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-cyan-500 flex-shrink-0" />
                {tip}
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Model Info Component */}
      <ModelInfo />
    </div>
  )
}
