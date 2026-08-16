import axios from 'axios'
const BASE_URL = '/api'

export async function analyzeVideo(file, onStage) {
  const formData = new FormData()
  formData.append('video', file)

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
  console.log('analyzeVideo response:', response.data);
  return response.data
}

export async function healthCheck() {
  try {
    const response = await axios.get(`${BASE_URL}/health`, { timeout: 5000 })
    return response.data
  } catch {
    return null
  }
}
