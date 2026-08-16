import React, { useState } from 'react'
import { Star, AlertTriangle, ImageOff, ChevronDown, ChevronUp } from 'lucide-react'

function FrameThumbnail({ frame, index }) {
  const attentionWeight = Number(frame.attention_weight ?? frame.score ?? 0)
  const weightPercent = (attentionWeight * 100).toFixed(0)
  const isInfluential = frame.is_influential
  const isHighRisk = attentionWeight > 0.7

  return (
    <div className={`relative rounded-xl overflow-hidden group transition-transform hover:-translate-y-1 duration-200 ${
      isInfluential ? 'frame-influential' : 'border border-slate-200 dark:border-slate-700'
    }`}>
      {/* Thumbnail */}
      {frame.thumbnail ? (
        <img
          src={frame.thumbnail.startsWith('data:') ? frame.thumbnail : `data:image/jpeg;base64,${frame.thumbnail}`}
          alt={`Frame ${frame.frame_index}`}
          className="w-full aspect-video object-cover bg-slate-100 dark:bg-slate-900"
          loading="lazy"
        />
      ) : (
        <div className="w-full aspect-video bg-slate-100 dark:bg-slate-800 flex items-center justify-center">
          <ImageOff className="w-6 h-6 text-slate-400 dark:text-slate-600" />
        </div>
      )}

      {/* Score overlay */}
      <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity">
        <div className="absolute bottom-0 inset-x-0 p-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-white">
              #{frame.frame_index}
            </span>
            <span className={`text-xs font-bold mono ${isHighRisk ? 'text-rose-400' : 'text-cyan-400'}`}>
              {weightPercent}%
            </span>
          </div>
          {frame.timestamp != null && (
            <p className="text-[10px] text-slate-300 dark:text-slate-400 mt-0.5">
              {frame.timestamp.toFixed(2)}s
            </p>
          )}
        </div>
      </div>

      {/* Influential badge */}
      {isInfluential && (
        <div className="absolute top-1.5 right-1.5">
          <div className="w-5 h-5 rounded-full bg-amber-400 flex items-center justify-center shadow-lg">
            <Star className="w-3 h-3 text-amber-900 fill-amber-900" />
          </div>
        </div>
      )}

      {/* High risk warning */}
      {isHighRisk && !isInfluential && (
        <div className="absolute top-1.5 left-1.5">
          <div className="w-5 h-5 rounded-full bg-rose-500/90 dark:bg-rose-500/80 flex items-center justify-center">
            <AlertTriangle className="w-2.5 h-2.5 text-white" />
          </div>
        </div>
      )}

      {/* Score bar at bottom */}
      <div className="absolute bottom-0 inset-x-0 h-1">
        <div
          className={`h-full ${isHighRisk ? 'bg-rose-500' : 'bg-cyan-500'}`}
          style={{ width: `${weightPercent}%` }}
        />
      </div>
    </div>
  )
}

export default function FrameGallery({ result }) {
  const [showAll, setShowAll] = useState(true)
  if (!result?.frame_scores?.length) return null

  const frames = result.frame_scores
  const INITIAL_COUNT = 8
  const displayedFrames = showAll ? frames : frames.slice(0, INITIAL_COUNT)
  const influentialCount = frames.filter((f) => f.is_influential).length

  return (
    <div className="glass-card rounded-2xl p-6 animate-slide-up">
      <div className="flex items-center justify-between mb-5">
        <div>
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-300 uppercase tracking-wide">
            Frame-Level Analysis
          </h3>
          <p className="text-xs text-slate-600 dark:text-slate-500 mt-0.5">
            {frames.length} frames analyzed · {influentialCount} most influential
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-500">
            <span className="w-4 h-4 rounded-full bg-amber-400/20 border border-amber-400/50 flex items-center justify-center">
              <Star className="w-2.5 h-2.5 text-amber-500 dark:text-amber-400 fill-amber-500 dark:fill-amber-400" />
            </span>
            Most influential
          </span>
          <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-500">
            <span className="w-4 h-4 rounded-full bg-rose-500/20 flex items-center justify-center">
              <AlertTriangle className="w-2.5 h-2.5 text-rose-500 dark:text-rose-400" />
            </span>
            High risk
          </span>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
        {displayedFrames.map((frame, idx) => (
          <FrameThumbnail key={`${frame.frame_index}-${idx}`} frame={frame} index={idx} />
        ))}
      </div>

      {frames.length > INITIAL_COUNT && (
        <button
          onClick={() => setShowAll((p) => !p)}
          className="mt-4 w-full flex items-center justify-center gap-2 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 text-sm text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800/50 transition-all"
        >
          {showAll ? (
            <><ChevronUp className="w-4 h-4" /> Show fewer frames</>
          ) : (
            <><ChevronDown className="w-4 h-4" /> Show all {frames.length} frames</>
          )}
        </button>
      )}
    </div>
  )
}
