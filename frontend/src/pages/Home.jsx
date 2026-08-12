import React from 'react'
import { Scan, AlertCircle, RefreshCw, Sparkles } from 'lucide-react'
import UploadZone from '../components/UploadZone'
import VideoPreview from '../components/VideoPreview'
import AnalysisProgress from '../components/AnalysisProgress'
import ResultCard from '../components/ResultCard'
import ProbabilityChart from '../components/ProbabilityChart'
import FrameGallery from '../components/FrameGallery'
import SummaryStats from '../components/SummaryStats'
import DownloadReport from '../components/DownloadReport'
import { useAnalysis } from '../hooks/useAnalysis'

export default function Home() {
  const {
    status, currentStage, result, error,
    file, videoUrl, isAnalyzing,
    selectFile, analyze, reset,
  } = useAnalysis()

  const canAnalyze = !!file && !isAnalyzing && status !== 'done'
  const hasResult = status === 'done' && !!result

  return (
    <div className="animate-fade-in">
      {/* Hero text */}
      {status === 'idle' && !file && (
        <div className="text-center mb-10">
          <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-indigo-500/10 border border-indigo-500/20 mb-4">
            <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
            <span className="text-xs font-mono text-indigo-400 tracking-wide">
              EfficientNet-B4 · Transformer · InsightFace
            </span>
          </div>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-black tracking-tight text-slate-900 dark:text-white">
            Detect Deepfakes with{' '}
            <span className="gradient-text">AI Precision</span>
          </h2>
          <p className="mt-3 text-slate-600 dark:text-slate-400 text-base sm:text-lg max-w-xl mx-auto">
            Upload a video and our forensic AI will analyze it frame-by-frame
            to detect manipulation with high accuracy.
          </p>
        </div>
      )}

      {/* Main layout: Upload/Preview + Sidebar */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ── Left column (2/3 or full if no sidebar elements) ── */}
        <div className="lg:col-span-2 space-y-6">
          {/* Upload zone (hidden once file selected) */}
          <UploadZone
            onFileSelect={selectFile}
            hasFile={!!file}
            onReset={reset}
            isAnalyzing={isAnalyzing}
          />

          {/* Video preview */}
          {file && (
            <VideoPreview
              file={file}
              videoUrl={videoUrl}
              onReset={reset}
              isAnalyzing={isAnalyzing}
            />
          )}

          {/* Analyze button */}
          {file && !hasResult && (
            <button
              id="analyze-video-btn"
              onClick={analyze}
              disabled={!canAnalyze}
              className={`w-full flex items-center justify-center gap-3 py-4 px-6 rounded-2xl font-bold text-base transition-all duration-300
                ${canAnalyze
                  ? 'bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-white shadow-cyan-glow hover:shadow-lg active:scale-[0.98] cursor-pointer'
                  : 'bg-slate-200 dark:bg-slate-800 text-slate-400 dark:text-slate-600 cursor-not-allowed'
                }`}
              aria-label="Analyze video for deepfakes"
            >
              {isAnalyzing ? (
                <>
                  <RefreshCw className="w-5 h-5 animate-spin" />
                  Analyzing…
                </>
              ) : (
                <>
                  <Scan className="w-5 h-5" />
                  Analyze Video
                </>
              )}
            </button>
          )}

          {/* Pipeline progress */}
          <AnalysisProgress currentStage={currentStage} status={status} />

          {/* Error state */}
          {status === 'error' && error && (
            <div className="flex items-start gap-3 px-5 py-4 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-rose-500 dark:text-rose-400 animate-fade-in">
              <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5" />
              <div>
                <p className="text-sm font-semibold">Analysis Failed</p>
                <p className="text-sm text-rose-500/80 dark:text-rose-400/80 mt-1">{error}</p>
                <button
                  onClick={reset}
                  className="mt-3 text-xs text-rose-600 dark:text-rose-300 underline underline-offset-2 hover:text-rose-500 dark:hover:text-rose-200 transition-colors"
                >
                  Try again with a different video
                </button>
              </div>
            </div>
          )}

          {/* Result card */}
          {hasResult && <ResultCard result={result} />}

          {/* Probability chart */}
          {hasResult && <ProbabilityChart result={result} />}

          {/* Frame gallery */}
          {hasResult && <FrameGallery result={result} />}

          {/* Analyze another */}
          {hasResult && (
            <button
              onClick={reset}
              className="w-full flex items-center justify-center gap-2 py-3 px-6 rounded-2xl border border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800/50 transition-all text-sm font-medium"
            >
              <RefreshCw className="w-4 h-4" />
              Analyze Another Video
            </button>
          )}
        </div>

        {/* ── Right column (1/3) — always visible sidebar ── */}
        <div className="space-y-6">
          {/* Analysis summary stats */}
          {hasResult && <SummaryStats result={result} />}

          {/* Download report */}
          {hasResult && <DownloadReport result={result} file={file} />}
        </div>
      </div>
    </div>
  )
}
