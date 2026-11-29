import axios, { AxiosError } from 'axios'

const baseURL = import.meta.env.VITE_API_BASE_URL || '/api/v1'

export const api = axios.create({
  baseURL,
  timeout: 15000,
  headers: { 'Content-Type': 'application/json' },
  withCredentials: true,
})

api.interceptors.response.use(undefined, error => {
  const isAuthRequest = String(error.config?.url || '').includes('/auth/')
  if (error.response?.status === 401 && !isAuthRequest) {
    window.dispatchEvent(new Event('auth:unauthorized'))
  }
  return Promise.reject(error)
})

export function apiError(error: unknown): string {
  if (error instanceof AxiosError) {
    if (error.code === 'ECONNABORTED') return 'The request timed out.'
    if (!error.response) return 'Backend is unreachable. Start FastAPI on port 8000.'
    const data = error.response.data as {
      detail?: unknown
      error?: string
    }
    if (typeof data?.detail === 'string') return data.detail
    if (Array.isArray(data?.detail)) {
      const messages = data.detail.map((item: unknown) => {
        if (typeof item !== 'object' || item === null) return ''
        const detail = item as { loc?: unknown; msg?: unknown }
        const location = Array.isArray(detail.loc)
          ? detail.loc.filter((part): part is string => typeof part === 'string').slice(-1)[0]
          : undefined
        if (typeof detail.msg !== 'string') return ''
        return location ? `${location}: ${detail.msg}` : detail.msg
      }).filter(Boolean)
      return messages.length ? messages.join(' ') : 'Please correct the form values.'
    }
    if (data?.error) return data.error
  }
  return 'An unexpected API error occurred.'
}
