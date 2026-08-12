import React, { useRef, useState, useCallback } from 'react'
import { Upload, Film, AlertCircle, X } from 'lucide-react'

const ACCEPTED_TYPES = ['video/mp4', 'video/avi', 'video/quicktime', 'video/x-matroska', 'video/webm', 'video/x-msvideo']
const MAX_SIZE_MB = 500
const MAX_SIZE_BYTES = MAX_SIZE_MB * 1024 * 1024

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function UploadZone({ onFileSelect, hasFile, onReset, isAnalyzing }) {
  const inputRef = useRef(null)
  const [isDragging, setIsDragging] = useState(false)
  const [validationError, setValidationError] = useState(null)

  const validateAndSelect = useCallback((file) => {
    setValidationError(null)
    if (!file) return
    if (!ACCEPTED_TYPES.includes(file.type) && !file.name.match(/\.(mp4|avi|mov|mkv|webm)$/i)) {
      setValidationError('Unsupported format. Please upload MP4, AVI, MOV, MKV, or WebM.')
      return
    }
    if (file.size > MAX_SIZE_BYTES) {
      setValidationError(`File too large. Maximum size is ${MAX_SIZE_MB} MB.`)
      return
    }
    onFileSelect(file)
  }, [onFileSelect])

  const onDragOver = useCallback((e) => {
    e.preventDefault()
    if (!isAnalyzing) setIsDragging(true)
  }, [isAnalyzing])

  const onDragLeave = useCallback(() => setIsDragging(false), [])

  const onDrop = useCallback((e) => {
    e.preventDefault()
    setIsDragging(false)
    if (isAnalyzing) return
    const file = e.dataTransfer.files[0]
    validateAndSelect(file)
  }, [validateAndSelect, isAnalyzing])

  const onInputChange = useCallback((e) => {
    validateAndSelect(e.target.files[0])
    e.target.value = ''
  }, [validateAndSelect])

  if (hasFile) return null

  return (
    <div className="w-full">
      <div
        className={`upload-zone relative flex flex-col items-center justify-center gap-5 rounded-2xl border-2 border-dashed p-12 cursor-pointer transition-all
          ${isDragging
            ? 'drag-over border-cyan-500 bg-cyan-500/5'
            : 'border-slate-300 dark:border-slate-700 hover:border-slate-400 dark:hover:border-slate-600 hover:bg-slate-100 dark:hover:bg-slate-800/30'
          }
          ${isAnalyzing ? 'pointer-events-none opacity-50' : ''}
        `}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
        onClick={() => !isAnalyzing && inputRef.current?.click()}
        role="button"
        tabIndex={0}
        aria-label="Upload video for analysis"
        onKeyDown={(e) => e.key === 'Enter' && !isAnalyzing && inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,video/avi,video/quicktime,video/x-matroska,video/webm,.mp4,.avi,.mov,.mkv,.webm"
          className="hidden"
          onChange={onInputChange}
          aria-hidden="true"
        />

        {/* Animated icon */}
        <div className={`relative p-5 rounded-2xl bg-slate-100 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700 transition-transform ${isDragging ? 'scale-110' : ''}`}>
          {isDragging
            ? <Film className="w-10 h-10 text-cyan-500 dark:text-cyan-400" />
            : <Upload className="w-10 h-10 text-slate-500 dark:text-slate-400" />
          }
          {isDragging && (
            <span className="absolute inset-0 rounded-2xl border-2 border-cyan-400 animate-ping opacity-30" />
          )}
        </div>

        <div className="text-center space-y-2">
          <p className="text-base font-semibold text-slate-800 dark:text-slate-200">
            {isDragging ? 'Release to upload' : 'Drop your video here'}
          </p>
          <p className="text-sm text-slate-600 dark:text-slate-500">
            or <span className="text-cyan-600 dark:text-cyan-400 underline underline-offset-2 cursor-pointer">click to browse</span>
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-600 font-mono">
            MP4 · AVI · MOV · MKV · WebM &nbsp;|&nbsp; max {MAX_SIZE_MB} MB
          </p>
        </div>

        {/* Background decoration */}
        <div className="absolute inset-0 rounded-2xl overflow-hidden pointer-events-none">
          <div className="absolute -top-20 -right-20 w-48 h-48 bg-cyan-500/5 rounded-full blur-3xl" />
          <div className="absolute -bottom-20 -left-20 w-48 h-48 bg-indigo-500/5 rounded-full blur-3xl" />
        </div>
      </div>

      {validationError && (
        <div className="mt-3 flex items-center gap-2 px-4 py-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-600 dark:text-rose-400 text-sm animate-fade-in">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>{validationError}</span>
          <button
            className="ml-auto text-rose-400/60 hover:text-rose-400 transition-colors"
            onClick={(e) => { e.stopPropagation(); setValidationError(null) }}
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  )
}
