import { useState, useCallback } from 'react'
import { analyzeVideo } from '../api/analyzeApi'

/**
 * Pipeline stages shown in the UI stepper.
 * Each stage has an id, label, and a brief description.
 */
export const PIPELINE_STAGES = [
  { id: 'uploading',    label: 'Upload',          desc: 'Transferring video to server' },
  { id: 'extracting',   label: 'Frame Extraction', desc: 'Sampling 32 key frames' },
  { id: 'detecting',    label: 'Face Detection',   desc: 'InsightFace locating faces' },
  { id: 'efficientnet', label: 'EfficientNet-B4',  desc: 'Deep feature extraction' },
  { id: 'transformer',  label: 'Transformer',      desc: 'Temporal attention encoding' },
  { id: 'predicting',   label: 'Prediction',       desc: 'Binary classification output' },
]

const STAGE_IDS = PIPELINE_STAGES.map((s) => s.id)

/**
 * State machine states:
 *   idle → uploading → extracting → detecting → efficientnet → transformer → predicting → done
 *   any state → error
 */
export function useAnalysis() {
  const [status, setStatus] = useState('idle')         // see states above
  const [currentStage, setCurrentStage] = useState(-1) // index into PIPELINE_STAGES
  const [result, setResult] = useState(null)           // AnalysisResult from API
  const [error, setError] = useState(null)             // Error message string
  const [file, setFile] = useState(null)               // Selected video File
  const [videoUrl, setVideoUrl] = useState(null)       // Object URL for preview

  const selectFile = useCallback((selectedFile) => {
    if (videoUrl) URL.revokeObjectURL(videoUrl)
    const url = URL.createObjectURL(selectedFile)
    setFile(selectedFile)
    setVideoUrl(url)
    setStatus('idle')
    setCurrentStage(-1)
    setResult(null)
    setError(null)
  }, [videoUrl])

  /**
   * Simulate stage progression while waiting for the single API response.
   * If the backend later supports streaming/SSE, replace this with real events.
   */
  const simulateStages = useCallback(() => {
    const stageDurations = [800, 1200, 1500, 3000, 2500, 800]
    let elapsed = 0
    PIPELINE_STAGES.forEach((_, idx) => {
      elapsed += stageDurations[idx]
      setTimeout(() => {
        setCurrentStage(idx)
        setStatus(STAGE_IDS[idx])
      }, elapsed)
    })
    return elapsed
  }, [])

  const analyze = useCallback(async () => {
    if (!file) return
    setError(null)
    setResult(null)
    setStatus('uploading')
    setCurrentStage(0)

    // Start stage simulation
    const totalSimTime = simulateStages()

    try {
      const data = await analyzeVideo(file, (stage) => {
        const idx = STAGE_IDS.indexOf(stage)
        if (idx >= 0) setCurrentStage(idx)
      })

      // Wait until at least the simulated stages finish so UX feels complete
      const remaining = Math.max(0, totalSimTime - /* approx request time */ 500)
      await new Promise((r) => setTimeout(r, remaining + 400))

      setResult(data)
      setStatus('done')
      setCurrentStage(PIPELINE_STAGES.length - 1)
    } catch (err) {
      setError(
        err?.response?.data?.detail
          || err?.response?.data?.message
          || err?.message
          || 'An unexpected error occurred. Please try again.',
      )
      setStatus('error')
    }
  }, [file, simulateStages])

  const reset = useCallback(() => {
    if (videoUrl) URL.revokeObjectURL(videoUrl)
    setStatus('idle')
    setCurrentStage(-1)
    setResult(null)
    setError(null)
    setFile(null)
    setVideoUrl(null)
  }, [videoUrl])

  const isAnalyzing = !['idle', 'done', 'error'].includes(status)

  return {
    status,
    currentStage,
    result,
    error,
    file,
    videoUrl,
    isAnalyzing,
    selectFile,
    analyze,
    reset,
  }
}
