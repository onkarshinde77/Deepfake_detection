import React from 'react'
import { Download, FileJson, Check } from 'lucide-react'
import { useState } from 'react'

function buildReport(result, file) {
  return {
    report_version: '1.0.0',
    generated_at: new Date().toISOString(),
    tool: 'DeepScan — AI Deepfake Detection',
    input: {
      filename: file?.name,
      size_bytes: file?.size,
      type: file?.type,
    },
    result: {
      prediction: result.prediction,
      confidence: result.confidence,
      real_probability: result.real_probability,
      deepfake_probability: result.deepfake_probability,
    },
    analysis_summary: {
      frames_analyzed: result.frames_analyzed,
      faces_detected: result.faces_detected,
      processing_time_seconds: result.processing_time_seconds,
    },
    model_info: {
      backbone: 'EfficientNet-B4',
      sequence_model: 'Transformer Encoder',
      face_detector: 'InsightFace',
      frame_sampling: 32,
      input_resolution: '380x380',
      task: 'Binary Classification (REAL/DEEPFAKE)',
    },
    frame_scores: result.frame_scores?.map((f) => ({
      frame_index: f.frame_index,
      timestamp: f.timestamp,
      deepfake_score: f.score,
      real_score: f.real_score,
      attention_weight: f.attention_weight,
      is_influential: f.is_influential,
    })) ?? [],
  }
}

export default function DownloadReport({ result, file }) {
  const [downloaded, setDownloaded] = useState(false)

  if (!result) return null

  const handleDownload = () => {
    const report = buildReport(result, file)
    const json = JSON.stringify(report, null, 2)
    const blob = new Blob([json], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `deepscan_report_${Date.now()}.json`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
    setDownloaded(true)
    setTimeout(() => setDownloaded(false), 3000)
  }

  return (
    <button
      id="download-report-btn"
      onClick={handleDownload}
      className={`w-full flex items-center justify-center gap-3 py-4 px-6 rounded-2xl border font-semibold text-sm transition-all duration-300
        ${downloaded
          ? 'bg-green-100 dark:bg-green-500/20 border-green-500/40 text-green-700 dark:text-green-400'
          : 'bg-white dark:bg-slate-800/60 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-700/60 hover:border-cyan-500/40 hover:text-cyan-600 dark:hover:text-cyan-300 active:scale-[0.98]'
        }`}
      aria-label="Download Analysis Report as JSON"
    >
      {downloaded ? (
        <>
          <Check className="w-5 h-5" />
          Report Downloaded!
        </>
      ) : (
        <>
          <Download className="w-5 h-5" />
          Download Analysis Report
          <FileJson className="w-4 h-4 text-slate-400 dark:text-slate-500" />
        </>
      )}
    </button>
  )
}
