import { createContext, ReactNode, useContext, useEffect, useState } from 'react'
import { api } from '../services/api'

export interface AuthUser {
  id: number
  full_name: string
  email: string
  username: string
  created_at: string
}

interface AuthContextValue {
  user: AuthUser | null
  loading: boolean
  initialError: string
  clearInitialError: () => void
  login: (identifier: string, password: string) => Promise<void>
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null)
  const [loading, setLoading] = useState(true)
  const [initialError, setInitialError] = useState('')

  useEffect(() => {
    let active = true
    const handleUnauthorized = () => setUser(null)
    window.addEventListener('auth:unauthorized', handleUnauthorized)

    api.get<AuthUser>('/auth/me')
      .then(({ data }) => {
        if (active) setUser(data)
      })
      .catch(error => {
        if (!active) return
        if (error.response?.status !== 401) {
          setInitialError('Could not verify your session. Check that the backend is running.')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
      window.removeEventListener('auth:unauthorized', handleUnauthorized)
    }
  }, [])

  const login = async (identifier: string, password: string) => {
    const { data } = await api.post<AuthUser>('/auth/login', { identifier, password })
    setInitialError('')
    setUser(data)
  }

  const logout = async () => {
    await api.post('/auth/logout')
    setUser(null)
  }

  const clearInitialError = () => setInitialError('')

  return (
    <AuthContext.Provider value={{ user, loading, initialError, clearInitialError, login, logout }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const context = useContext(AuthContext)
  if (!context) throw new Error('useAuth must be used within AuthProvider.')
  return context
}
