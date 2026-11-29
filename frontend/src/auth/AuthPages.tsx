import { FormEvent, ReactNode, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { api, apiError } from '../services/api'
import { useAuth } from './AuthContext'

function AuthBrand() {
  return (
    <div className="auth-brand">
      <div className="brand-mark">ML</div>
      <div><strong>Credit Monitor</strong><span>Model degradation</span></div>
    </div>
  )
}

function AuthLayout({ children }: { children: ReactNode }) {
  return (
    <main className="auth-page">
      <div className="auth-layout">
        <aside className="auth-visual" aria-label="ML model monitoring overview">
          <img
            src="/ml-monitoring-poster.svg"
            alt="See model health with greater clarity. Performance trends, drift signals, and model status together in one monitoring view."
          />
        </aside>
        {children}
      </div>
    </main>
  )
}

function PasswordInput({
  id,
  label,
  value,
  onChange,
  autoComplete,
}: {
  id: string
  label: string
  value: string
  onChange: (value: string) => void
  autoComplete: string
}) {
  const [visible, setVisible] = useState(false)
  return (
    <label className="auth-field" htmlFor={id}>
      <span>{label}</span>
      <div className="password-input">
        <input
          id={id}
          name={id}
          type={visible ? 'text' : 'password'}
          value={value}
          onChange={event => onChange(event.target.value)}
          autoComplete={autoComplete}
          required
        />
        <button
          type="button"
          className="password-toggle"
          aria-label={visible ? 'Hide password' : 'Show password'}
          aria-pressed={visible}
          onClick={() => setVisible(current => !current)}
        >
          {visible ? 'Hide' : 'Show'}
        </button>
      </div>
    </label>
  )
}

export function LoginPage() {
  const { login, initialError } = useAuth()
  const location = useLocation()
  const navigate = useNavigate()
  const state = location.state as {
    from?: { pathname?: string }
    message?: string
  } | null
  const [identifier, setIdentifier] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setError('')
    setLoading(true)
    try {
      await login(identifier, password)
      navigate(state?.from?.pathname || '/', { replace: true })
    } catch (requestError) {
      setError(apiError(requestError))
    } finally {
      setLoading(false)
    }
  }

  return (
    <AuthLayout>
      <section className="auth-card" aria-labelledby="login-title">
        <AuthBrand />
        <div className="auth-heading">
          <p className="eyebrow">Welcome back</p>
          <h1 id="login-title">Sign in to your account</h1>
          <p>Access your model performance dashboard.</p>
        </div>
        {state?.message && <div className="auth-notice" role="status">{state.message}</div>}
        {(error || initialError) && (
          <div className="auth-error" role="alert">{error || initialError}</div>
        )}
        <form className="auth-form" onSubmit={submit}>
          <label className="auth-field" htmlFor="identifier">
            <span>Email or username</span>
            <input
              id="identifier"
              name="identifier"
              type="text"
              value={identifier}
              onChange={event => setIdentifier(event.target.value)}
              autoComplete="username"
              required
            />
          </label>
          <PasswordInput
            id="login-password"
            label="Password"
            value={password}
            onChange={setPassword}
            autoComplete="current-password"
          />
          <button className="primary-button auth-submit" disabled={loading} type="submit">
            {loading ? <><span className="spinner small" />Signing in...</> : 'Login'}
          </button>
        </form>
        <p className="auth-switch">Don't have an account? <Link to="/signup">Sign up</Link></p>
      </section>
    </AuthLayout>
  )
}

export function SignupPage() {
  const { clearInitialError } = useAuth()
  const navigate = useNavigate()
  const [fullName, setFullName] = useState('')
  const [email, setEmail] = useState('')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [confirmation, setConfirmation] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setError('')
    if (password.length < 12) {
      setError('Password must be at least 12 characters.')
      return
    }
    if (password !== confirmation) {
      setError('Passwords do not match.')
      return
    }

    setLoading(true)
    try {
      await api.post('/auth/register', {
        full_name: fullName,
        email,
        username,
        password,
      })
      clearInitialError()
      navigate('/login', {
        replace: true,
        state: { message: 'Your account was created. Sign in to continue.' },
      })
    } catch (requestError) {
      setError(apiError(requestError))
    } finally {
      setLoading(false)
    }
  }

  return (
    <AuthLayout>
      <section className="auth-card signup-card" aria-labelledby="signup-title">
        <AuthBrand />
        <div className="auth-heading">
          <p className="eyebrow">Create an account</p>
          <h1 id="signup-title">Sign up for ML Monitor</h1>
          <p>Use your account to access model monitoring tools.</p>
        </div>
        {error && <div className="auth-error" role="alert">{error}</div>}
        <form className="auth-form" onSubmit={submit}>
          <label className="auth-field" htmlFor="full-name">
            <span>Full name</span>
            <input
              id="full-name"
              name="full_name"
              type="text"
              value={fullName}
              onChange={event => setFullName(event.target.value)}
              autoComplete="name"
              maxLength={120}
              required
            />
          </label>
          <label className="auth-field" htmlFor="signup-email">
            <span>Email</span>
            <input
              id="signup-email"
              name="email"
              type="email"
              value={email}
              onChange={event => setEmail(event.target.value)}
              autoComplete="email"
              maxLength={320}
              required
            />
          </label>
          <label className="auth-field" htmlFor="signup-username">
            <span>Username</span>
            <input
              id="signup-username"
              name="username"
              type="text"
              value={username}
              onChange={event => setUsername(event.target.value)}
              autoComplete="username"
              minLength={3}
              maxLength={32}
              pattern="[A-Za-z0-9][A-Za-z0-9_-]{2,31}"
              title="Use 3-32 letters, numbers, underscores, or hyphens."
              required
            />
          </label>
          <PasswordInput
            id="signup-password"
            label="Password (at least 12 characters)"
            value={password}
            onChange={setPassword}
            autoComplete="new-password"
          />
          <PasswordInput
            id="confirm-password"
            label="Confirm password"
            value={confirmation}
            onChange={setConfirmation}
            autoComplete="new-password"
          />
          <button className="primary-button auth-submit" disabled={loading} type="submit">
            {loading ? <><span className="spinner small" />Creating account...</> : 'Register'}
          </button>
        </form>
        <p className="auth-switch">Already registered? <Link to="/login">Log in</Link></p>
      </section>
    </AuthLayout>
  )
}
