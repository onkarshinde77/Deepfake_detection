import React, { useState, useEffect } from 'react'
import { Scan, AlertCircle, RefreshCw, Sparkles } from 'lucide-react'
import Header from './components/Header'
import UploadZone from './components/UploadZone'
import VideoPreview from './components/VideoPreview'
import AnalysisProgress from './components/AnalysisProgress'
import ResultCard from './components/ResultCard'
import ProbabilityChart from './components/ProbabilityChart'
import FrameGallery from './components/FrameGallery'
import SummaryStats from './components/SummaryStats'
import ModelInfo from './components/ModelInfo'
import DownloadReport from './components/DownloadReport'
import { useAnalysis } from './hooks/useAnalysis'

export default function App() {
  const [isDark, setIsDark] = useState(true)
  const {
    status, currentStage, result, error,
    file, videoUrl, isAnalyzing,
    selectFile, analyze, reset,
  } = useAnalysis()

  // Apply dark/light class to <html>
  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark)
  }, [isDark])

  const canAnalyze = !!file && !isAnalyzing && status !== 'done'
  const hasResult  = status === 'done' && !!result

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 selection:bg-cyan-500/30">
      {/* Background grid */}
      <div className="fixed inset-0 bg-grid opacity-30 pointer-events-none" />
      {/* Ambient glow blobs */}
      <div className="fixed top-0 left-1/4 w-96 h-96 bg-cyan-600/8 rounded-full blur-3xl pointer-events-none" />
      <div className="fixed bottom-0 right-1/4 w-96 h-96 bg-indigo-600/8 rounded-full blur-3xl pointer-events-none" />

      <Header isDark={isDark} onThemeToggle={() => setIsDark((p) => !p)} />

      <main className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 pb-20">
        {/* Hero text */}
        {status === 'idle' && !file && (
          <div className="text-center mb-10 animate-fade-in">
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-indigo-500/10 border border-indigo-500/20 mb-4">
              <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
              <span className="text-xs font-mono text-indigo-400 tracking-wide">
                EfficientNet-B4 · Transformer · InsightFace
              </span>
            </div>
            <h2 className="text-3xl sm:text-4xl lg:text-5xl font-black tracking-tight text-white">
              Detect Deepfakes with{' '}
              <span className="gradient-text">AI Precision</span>
            </h2>
            <p className="mt-3 text-slate-400 text-base sm:text-lg max-w-xl mx-auto">
              Upload a video and our forensic AI will analyze it frame-by-frame
              to detect manipulation with high accuracy.
            </p>
          </div>
        )}

        {/* Main layout: Upload/Preview + Sidebar */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* ── Left column (2/3) ── */}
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
                    : 'bg-slate-800 text-slate-600 cursor-not-allowed'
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
              <div className="flex items-start gap-3 px-5 py-4 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-rose-400 animate-fade-in">
                <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5" />
                <div>
                  <p className="text-sm font-semibold">Analysis Failed</p>
                  <p className="text-sm text-rose-400/80 mt-1">{error}</p>
                  <button
                    onClick={reset}
                    className="mt-3 text-xs text-rose-300 underline underline-offset-2 hover:text-rose-200 transition-colors"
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
                className="w-full flex items-center justify-center gap-2 py-3 px-6 rounded-2xl border border-slate-700 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 transition-all text-sm font-medium"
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

            {/* Model info */}
            <ModelInfo />

            {/* Usage tips */}
            {!file && (
              <div className="glass-card rounded-2xl p-5 space-y-3">
                <h4 className="text-xs font-semibold text-slate-400 uppercase tracking-widest">
                  Tips for best results
                </h4>
                {[
                  'Use videos ≥ 3 seconds with visible faces',
                  'Higher resolution gives better detection',
                  'MP4 with H.264 encoding recommended',
                  'Single-speaker videos work best',
                ].map((tip) => (
                  <div key={tip} className="flex items-start gap-2 text-xs text-slate-500">
                    <span className="mt-0.5 w-1.5 h-1.5 rounded-full bg-cyan-500 flex-shrink-0" />
                    {tip}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800 py-6 text-center">
        <p className="text-xs text-slate-600 font-mono">
          DeepScan · EfficientNet-B4 + Transformer · For research and educational use only
        </p>
      </footer>
    </div>
  )
}
