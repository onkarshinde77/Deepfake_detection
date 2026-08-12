import React, { useEffect, useRef, useState } from 'react'
import { Film, FileVideo, Clock, HardDrive, X, Play, Pause } from 'lucide-react'

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 ** 3)).toFixed(2)} GB`
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  return `${(bytes / 1024).toFixed(1)} KB`
}

function formatDuration(secs) {
  if (!secs || isNaN(secs)) return '—'
  const m = Math.floor(secs / 60)
  const s = Math.floor(secs % 60)
  return `${m}:${String(s).padStart(2, '0')}`
}

export default function VideoPreview({ file, videoUrl, onReset, isAnalyzing }) {
  const videoRef = useRef(null)
  const [duration, setDuration] = useState(null)
  const [isPlaying, setIsPlaying] = useState(false)

  useEffect(() => {
    const v = videoRef.current
    if (!v) return
    const onMeta = () => setDuration(v.duration)
    v.addEventListener('loadedmetadata', onMeta)
    return () => v.removeEventListener('loadedmetadata', onMeta)
  }, [videoUrl])

  const togglePlay = () => {
    const v = videoRef.current
    if (!v) return
    if (v.paused) { v.play(); setIsPlaying(true) }
    else { v.pause(); setIsPlaying(false) }
  }

  if (!file || !videoUrl) return null

  return (
    <div className="glass-card rounded-2xl overflow-hidden animate-slide-up">
      {/* Video area */}
      <div className="relative bg-black aspect-video group cursor-pointer" onClick={togglePlay}>
        <video
          ref={videoRef}
          src={videoUrl}
          className="w-full h-full object-contain"
          onEnded={() => setIsPlaying(false)}
          preload="metadata"
        />
        {/* Play overlay */}
        <div className={`absolute inset-0 flex items-center justify-center transition-opacity duration-200
          ${isPlaying ? 'opacity-0 group-hover:opacity-100' : 'opacity-100'}`}>
          <div className="w-14 h-14 rounded-full bg-black/60 backdrop-blur flex items-center justify-center border border-white/20 hover:bg-black/80 transition-colors">
            {isPlaying
              ? <Pause className="w-6 h-6 text-white" />
              : <Play className="w-6 h-6 text-white ml-1" />
            }
          </div>
        </div>
      </div>

      {/* Metadata bar */}
      <div className="px-5 py-4 bg-white dark:bg-transparent">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="p-2 rounded-lg bg-indigo-500/10 dark:bg-indigo-500/15 border border-indigo-500/20 flex-shrink-0">
              <FileVideo className="w-4 h-4 text-indigo-600 dark:text-indigo-400" />
            </div>
            <div className="min-w-0">
              <p className="text-sm font-semibold text-slate-900 dark:text-slate-200 truncate" title={file.name}>
                {file.name}
              </p>
              <div className="flex items-center gap-3 mt-1 flex-wrap">
                <span className="flex items-center gap-1 text-xs text-slate-500">
                  <HardDrive className="w-3 h-3" /> {formatBytes(file.size)}
                </span>
                <span className="flex items-center gap-1 text-xs text-slate-500">
                  <Clock className="w-3 h-3" /> {formatDuration(duration)}
                </span>
                <span className="flex items-center gap-1 text-xs text-slate-500">
                  <Film className="w-3 h-3" /> {file.type || 'video'}
                </span>
              </div>
            </div>
          </div>

          {!isAnalyzing && (
            <button
              onClick={onReset}
              className="p-1.5 rounded-lg text-slate-500 hover:text-rose-500 dark:hover:text-rose-400 hover:bg-rose-500/10 transition-colors flex-shrink-0"
              aria-label="Remove video"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
