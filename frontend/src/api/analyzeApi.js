import axios from 'axios'

const BASE_URL = '/api'

/**
 * Upload a video file and get deepfake analysis result.
 *
 * @param {File} file - The video file to analyze
 * @param {(stage: string) => void} onStage - Callback called when the server reports a pipeline stage
 * @returns {Promise<AnalysisResult>}
 *
 * AnalysisResult shape (matches backend response):
 * {
 *   prediction: 'REAL' | 'DEEPFAKE',
 *   real_probability: number,       // 0-1
 *   deepfake_probability: number,   // 0-1
 *   confidence: number,             // 0-1
 *   frames_analyzed: number,
 *   faces_detected: number,
 *   processing_time_seconds: number,
 *   frame_scores: Array<{
 *     frame_index: number,
 *     timestamp: number,
 *     score: number,               // 0-1, deepfake score for this frame
 *     attention_weight: number,    // 0-1, raw temporal attention weight
 *     thumbnail: string,           // base64 JPEG or URL
 *     is_influential: boolean,
 *   }>,
 * }
 */
export async function analyzeVideo(file, onStage) {
  const formData = new FormData()
  formData.append('video', file)

  // Use SSE-like approach: server streams stage updates via chunked response
  // or fall back to a simple POST if the backend responds in one shot.
  const response = await axios.post(`${BASE_URL}/analyze`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 300_000, // 5 minutes
    onUploadProgress: (progressEvent) => {
      if (progressEvent.total) {
        const pct = Math.round((progressEvent.loaded * 100) / progressEvent.total)
        if (pct < 100 && onStage) {
          onStage('uploading')
        }
      }
    },
  })

  return response.data
}

/**
 * Health check — verify backend is reachable.
 */
export async function healthCheck() {
  try {
    const response = await axios.get(`${BASE_URL}/health`, { timeout: 5000 })
    return response.data
  } catch {
    return null
  }
}
