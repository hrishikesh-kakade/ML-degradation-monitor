import { FormEvent, useEffect, useMemo, useState } from 'react'
import { NavLink, Navigate, Outlet, Route, Routes, useLocation } from 'react-router-dom'
import {
  Activity, AlertTriangle, BarChart3, BellRing, BrainCircuit, ChevronDown,
  LayoutDashboard, Menu, Moon, RefreshCw, Sun, Table2, X,
} from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api, apiError } from './services/api'
import { useAuth } from './auth/AuthContext'
import { LoginPage, SignupPage } from './auth/AuthPages'
import { AlertResponse, JsonRow, PredictionRequest, PredictionResponse, ReportResponse } from './types'

const navItems = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/predictions', label: 'Predictions', icon: BrainCircuit },
  { to: '/model', label: 'Model Performance', icon: BarChart3 },
  { to: '/monitoring', label: 'Monitoring', icon: Activity },
  { to: '/drift', label: 'Data Drift', icon: Table2 },
  { to: '/alerts', label: 'Degradation Alerts', icon: BellRing },
]

function Loading({ message = 'Loading live data...' }: { message?: string }) {
  return <div className="loading"><span className="spinner" />{message}</div>
}

function ErrorState({ message, retry }: { message: string; retry?: () => void }) {
  return <div className="error-state"><AlertTriangle size={20} /><span>{message}</span>{retry && <button onClick={retry}><RefreshCw size={15} />Retry</button>}</div>
}

function EmptyState({ message }: { message: string }) {
  return <div className="empty-state"><Table2 size={24} /><span>{message}</span></div>
}

function MetricCard({ label, value, tone = 'blue' }: { label: string; value: string; tone?: 'blue'|'green'|'amber'|'red' }) {
  return <div className="metric-card"><div className={`metric-icon ${tone}`}><Activity size={18} /></div><div><p>{label}</p><strong>{value}</strong></div></div>
}

function StatusBadge({ status }: { status: unknown }) {
  const value = String(status ?? 'Unavailable')
  const normalized = value.toLowerCase()
  const tone = ['stable', 'ready', 'ok', 'healthy', 'no drift', 'good'].some(v => normalized.includes(v)) ? 'green'
    : ['warning', 'watch', 'degraded', 'standard'].some(v => normalized.includes(v)) ? 'amber' : 'red'
  return <span className={`badge ${tone}`}><span />{value}</span>
}

function TrendChart({ data, keys, title }: { data: JsonRow[]; keys: string[]; title: string }) {
  if (!data.length) return <EmptyState message="No trend data is available." />
  const colors = ['#2563eb', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']
  return <div className="chart-card"><div className="card-heading"><h3>{title}</h3></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={data}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey={Object.keys(data[0]).find(k => /month|date/i.test(k)) || Object.keys(data[0])[0]} /><YAxis domain={[0, 'auto']} /><Tooltip /><Legend />{keys.map((key, i) => <Line key={key} type="monotone" dataKey={key} stroke={colors[i % colors.length]} strokeWidth={2} dot={{ r: 3 }} />)}</LineChart></ResponsiveContainer></div></div>
}

function BarCard({ data, keys, title }: { data: JsonRow[]; keys: string[]; title: string }) {
  if (!data.length) return <EmptyState message="No chart data is available." />
  const colors = ['#2563eb', '#10b981', '#f59e0b', '#ef4444']
  const xKey = Object.keys(data[0]).find(k => /month|feature|date/i.test(k)) || Object.keys(data[0])[0]
  return <div className="chart-card"><div className="card-heading"><h3>{title}</h3></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey={xKey} /><YAxis /><Tooltip /><Legend />{keys.map((key, i) => <Bar key={key} dataKey={key} fill={colors[i % colors.length]} />)}</BarChart></ResponsiveContainer></div></div>
}

function DataTable({ rows, limit }: { rows: JsonRow[]; limit?: number }) {
  const [sortKey, setSortKey] = useState('')
  const [ascending, setAscending] = useState(true)
  const columns = rows.length ? Object.keys(rows[0]) : []
  const sorted = useMemo(() => {
    if (!sortKey) return rows
    return [...rows].sort((a, b) => {
      const av = a[sortKey], bv = b[sortKey]
      if (typeof av === 'number' && typeof bv === 'number') return ascending ? av - bv : bv - av
      return ascending ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av))
    })
  }, [rows, sortKey, ascending])
  if (!rows.length) return <EmptyState message="No records are available." />
  return <div className="table-wrap"><table><thead><tr>{columns.map(c => <th key={c} onClick={() => { if (sortKey === c) setAscending(v => !v); else { setSortKey(c); setAscending(true) } }}><span>{c.replace(/_/g, ' ')}<ChevronDown size={12} /></span></th>)}</tr></thead><tbody>{sorted.slice(0, limit).map((row, i) => <tr key={i}>{columns.map(c => <td key={c}>{typeof row[c] === 'number' ? Number(row[c]).toFixed(4).replace(/\.?0+$/, '') : String(row[c] ?? '—')}</td>)}</tr>)}</tbody></table></div>
}

function useAsync<T>(loader: () => Promise<T>) {
  const [data, setData] = useState<T>()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const reload = () => {
    setLoading(true); setError('')
    loader().then(setData).catch(e => setError(apiError(e))).finally(() => setLoading(false))
  }
  useEffect(() => { reload() }, [])
  return { data, loading, error, reload }
}

const pct = (v: unknown) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : 'Unavailable')
const num = (v: unknown) => (typeof v === 'number' ? v.toFixed(3) : 'Unavailable')
const countOf = (counts: Record<string, number>, name: string) =>
  Object.entries(counts).find(([k]) => k.toLowerCase() === name)?.[1] ?? 0

function Dashboard() {
  const metrics = useAsync(async () => (await api.get<{available:boolean;metrics:Record<string,number>}>('/models/metrics')).data)
  const health = useAsync(async () => (await api.get('/models/health')).data)
  const apiHealth = useAsync(async () => (await api.get('/health')).data)
  const predictionHealth = useAsync(async () => (await api.get('/predictions/health')).data)
  const performance = useAsync(async () => (await api.get<ReportResponse>('/monitoring/performance')).data)
  const drift = useAsync(async () => (await api.get<ReportResponse>('/drift')).data)
  const alerts = useAsync(async () => (await api.get<AlertResponse>('/alerts')).data)
  const all = [metrics, health, apiHealth, predictionHealth, performance, drift, alerts]
  if (all.some(v => v.loading)) return <Loading />
  const firstError = all.find(v => v.error)?.error
  if (firstError) return <ErrorState message={firstError} retry={() => all.forEach(v => v.reload())} />
  const m = metrics.data?.metrics || {}
  const perf = performance.data
  const counts = alerts.data?.summary_counts || {}
  const monitored = perf?.data?.reduce((n, r) => n + (typeof r.n === 'number' ? r.n : 0), 0)
  return <><div className="page-heading"><div><p className="eyebrow">Overview</p><h1>Credit model monitoring dashboard</h1></div><StatusBadge status={health.data?.status} /></div>
    <div className="metrics-grid">
      <MetricCard label="Baseline accuracy" value={pct(m.accuracy)} />
      <MetricCard label="Baseline macro-F1" value={pct(m.macro_f1)} tone="green" />
      <MetricCard label="Balanced accuracy" value={pct(m.balanced_accuracy)} tone="amber" />
      <MetricCard label="ROC-AUC (OvR)" value={pct(m.roc_auc)} tone="red" />
      <MetricCard label="Monitored records" value={monitored ? monitored.toLocaleString() : 'Unavailable'} tone="green" />
      <MetricCard label="Critical / Warning months" value={`${countOf(counts, 'critical')} / ${countOf(counts, 'warning')}`} tone="red" />
    </div>
    <div className="summary-grid"><div className="chart-card"><div className="card-heading"><h3>Monthly performance trends</h3></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={perf?.data || []}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="month" /><YAxis domain={[0.5, 1]} /><Tooltip /><Legend /><Line type="monotone" dataKey="accuracy" stroke="#2563eb" /><Line type="monotone" dataKey="macro_f1" stroke="#10b981" /><Line type="monotone" dataKey="roc_auc" stroke="#8b5cf6" /></LineChart></ResponsiveContainer></div></div>
      <div className="chart-card"><div className="card-heading"><h3>System status</h3></div><div className="alert-summary"><div><span>Backend API</span><StatusBadge status={apiHealth.data?.status} /></div><div><span>SQLite database</span><StatusBadge status={apiHealth.data?.database} /></div><div><span>Model service</span><StatusBadge status={health.data?.status} /></div><div><span>Prediction service</span><StatusBadge status={predictionHealth.data?.status} /></div><div><span>Stable / Watch</span><strong><span className="green-text">{countOf(counts, 'stable')}</span> / <span className="amber-text">{countOf(counts, 'watch')}</span></strong></div><div><span>Drift report</span><strong>{drift.data?.available ? `${drift.data.row_count} months` : 'Unavailable'}</strong></div></div></div></div>
    <img
      src="/ml-monitoring-poster.svg"
      alt="Illustration of model performance monitoring, data drift signals, and connected AI nodes"
      loading="lazy"
      decoding="async"
      style={{ display: 'block', width: 'min(100%, 640px)', height: 'auto', margin: '18px auto 0', borderRadius: '12px' }}
    />
  </>
}

const initialApplicant: PredictionRequest = {
  Age: 34, Annual_Income: 52000, Monthly_Inhand_Salary: 4000, Num_Bank_Accounts: 5, Num_Credit_Card: 5,
  Interest_Rate: 14, Num_of_Loan: 3, Delay_from_due_date: 15, Num_of_Delayed_Payment: 12,
  Changed_Credit_Limit: 10, Num_Credit_Inquiries: 5, Outstanding_Debt: 900, Credit_Utilization_Ratio: 32,
  Credit_History_Age_Months: 220, Total_EMI_per_month: 60, Amount_invested_monthly: 80, Monthly_Balance: 300,
  Type_of_Loan: 'Auto Loan, Personal Loan, and Home Equity Loan', Occupation: 'Engineer', Credit_Mix: 'Standard',
  Payment_of_Min_Amount: 'Yes', Payment_Behaviour: 'High_spent_Medium_value_payments',
}

const categoricalOptions: Record<string, string[]> = {
  Occupation: ['Accountant', 'Architect', 'Developer', 'Doctor', 'Engineer', 'Entrepreneur', 'Journalist', 'Lawyer', 'Manager', 'Mechanic', 'Media_Manager', 'Musician', 'Scientist', 'Teacher', 'Writer', 'Unknown'],
  Credit_Mix: ['Bad', 'Standard', 'Good', 'Unknown'],
  Payment_of_Min_Amount: ['Yes', 'No', 'NM'],
  Payment_Behaviour: ['Low_spent_Small_value_payments', 'Low_spent_Medium_value_payments', 'Low_spent_Large_value_payments', 'High_spent_Small_value_payments', 'High_spent_Medium_value_payments', 'High_spent_Large_value_payments', 'Unknown'],
}
const decimalKeys = new Set(['Annual_Income', 'Monthly_Inhand_Salary', 'Changed_Credit_Limit', 'Outstanding_Debt', 'Credit_Utilization_Ratio', 'Total_EMI_per_month', 'Amount_invested_monthly', 'Monthly_Balance'])

function Predictions() {
  const [form, setForm] = useState<PredictionRequest>(initialApplicant)
  const [result, setResult] = useState<PredictionResponse>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const history = useAsync(async () => (await api.get<ReportResponse>('/predictions/history')).data)
  const submit = async (event: FormEvent) => {
    event.preventDefault(); setLoading(true); setError(''); setResult(undefined)
    try { setResult((await api.post<PredictionResponse>('/predictions', form)).data); history.reload() }
    catch (e) { setError(apiError(e)) }
    finally { setLoading(false) }
  }
  const set = (key: keyof PredictionRequest, value: string) =>
    setForm(v => ({ ...v, [key]: typeof initialApplicant[key] === 'number' ? Number(value) : value }))
  return <><div className="page-heading"><div><p className="eyebrow">Inference</p><h1>Credit score prediction</h1></div></div>
    <div className="prediction-layout"><form className="form-card" onSubmit={submit}><h3>Customer details</h3>
      <div className="form-grid">{(Object.keys(form) as (keyof PredictionRequest)[]).map(key => <label key={key}><span>{key.replace(/_/g, ' ')}</span>
        {categoricalOptions[key]
          ? <select value={String(form[key])} onChange={e => set(key, e.target.value)}>{categoricalOptions[key].map(o => <option key={o} value={o}>{o}</option>)}</select>
          : typeof initialApplicant[key] === 'number'
            ? <input required type="number" step={decimalKeys.has(key) ? '0.01' : '1'} value={Number(form[key])} onChange={e => set(key, e.target.value)} />
            : <input type="text" value={String(form[key])} onChange={e => set(key, e.target.value)} />}
      </label>)}</div>
      <button className="primary-button" disabled={loading} type="submit">{loading ? <><span className="spinner small" />Predicting...</> : 'Predict credit score'}</button>
      {error && <ErrorState message={error} />}</form>
      <aside className="result-card"><h3>Prediction result</h3>{loading ? <Loading /> : result ? <>
        <div className={`prediction-result ${result.predicted_label === 'Poor' ? 'danger' : 'safe'}`}><span>{result.predicted_label}</span><strong>{(result.confidence * 100).toFixed(1)}%</strong></div>
        {Object.entries(result.probabilities).map(([label, p]) => <div key={label}><p>{label}</p><div className="probability-bar"><span style={{ width: `${p * 100}%` }} /></div><strong>{(p * 100).toFixed(1)}%</strong></div>)}
        <p>Model {result.model_version ?? 'n/a'}</p></> : <EmptyState message="Submit the customer form to receive a live prediction." />}</aside></div>
    <div className="chart-card"><div className="card-heading"><h3>Your recent predictions</h3><span>stored in SQLite</span></div>
      {history.loading ? <Loading /> : history.error ? <ErrorState message={history.error} retry={history.reload} /> : history.data?.data.length ? <DataTable rows={history.data.data} limit={15} /> : <EmptyState message="No predictions yet." />}</div></>
}

function ModelPerformance() {
  const models = useAsync(async () => (await api.get('/models')).data)
  const health = useAsync(async () => (await api.get('/models/health')).data)
  const metrics = useAsync(async () => (await api.get<{available:boolean;metrics:Record<string,number>;message?:string}>('/models/metrics')).data)
  const comparison = useAsync(async () => (await api.get<ReportResponse>('/models/comparison')).data)
  if (models.loading || health.loading || metrics.loading || comparison.loading) return <Loading />
  const error = models.error || health.error || metrics.error || comparison.error
  if (error) return <ErrorState message={error} retry={() => { models.reload(); health.reload(); metrics.reload(); comparison.reload() }} />
  const m = metrics.data?.metrics || {}
  return <><div className="page-heading"><div><p className="eyebrow">Baseline model</p><h1>Model performance</h1></div><StatusBadge status={health.data?.status} /></div>
    <div className="metrics-grid">{[['accuracy', 'Accuracy'], ['macro_f1', 'Macro-F1'], ['balanced_accuracy', 'Balanced accuracy'], ['roc_auc', 'ROC-AUC (OvR)'], ['recall_Poor', 'Recall: Poor'], ['recall_Good', 'Recall: Good']].map(([key, label]) => <MetricCard key={key} label={label} value={pct(m[key])} />)}</div>
    <div className="info-grid"><div className="chart-card"><div className="card-heading"><h3>Model information</h3></div>{models.data?.models?.length ? <DataTable rows={models.data.models} /> : <EmptyState message="No model artifacts are available." />}</div>
      <div className="chart-card"><div className="card-heading"><h3>Artifact health</h3></div><div className="health-list">{health.data && Object.entries(health.data).filter(([k]) => k !== 'status').map(([k, v]) => <div key={k}><span>{k.replace(/_/g, ' ')}</span><StatusBadge status={v ? 'ready' : 'unavailable'} /></div>)}</div></div></div>
    <div className="chart-card"><div className="card-heading"><h3>Candidate comparison (validation month)</h3></div>{comparison.data?.available ? <DataTable rows={comparison.data.data} /> : <EmptyState message={comparison.data?.message || 'No comparison report.'} />}</div></>
}

function Monitoring() {
  const performance = useAsync(async () => (await api.get<ReportResponse>('/monitoring/performance')).data)
  const drift = useAsync(async () => (await api.get<ReportResponse>('/monitoring/drift')).data)
  const predDrift = useAsync(async () => (await api.get<ReportResponse>('/monitoring/prediction-drift')).data)
  const quality = useAsync(async () => (await api.get<ReportResponse>('/monitoring/quality')).data)
  const retrain = useAsync(async () => (await api.get<ReportResponse>('/monitoring/retrain-simulation')).data)
  const all = [performance, drift, predDrift, quality, retrain]
  if (all.some(v => v.loading)) return <Loading />
  const error = all.find(v => v.error)?.error
  if (error) return <ErrorState message={error} retry={() => all.forEach(v => v.reload())} />
  const rows = performance.data?.data || []
  return <><div className="page-heading"><div><p className="eyebrow">Operations</p><h1>Performance monitoring</h1></div></div>
    {rows.length ? <><TrendChart data={rows} keys={['accuracy', 'macro_f1', 'balanced_accuracy', 'roc_auc']} title="Monthly metric trends" /><div className="chart-card"><div className="card-heading"><h3>Monthly performance table</h3><span>{rows.length} months</span></div><DataTable rows={rows} /></div></> : <EmptyState message={performance.data?.message || 'No monthly performance report is available.'} />}
    <div className="chart-card"><div className="card-heading"><h3>Static vs retrained model</h3></div>{retrain.data?.data.length ? <><BarCard data={retrain.data.data} keys={['static_macro_f1', 'retrained_macro_f1']} title="Macro-F1 if the model were retrained on all earlier months" /><DataTable rows={retrain.data.data} /></> : <EmptyState message={retrain.data?.message || 'No retraining simulation.'} />}</div>
    <div className="chart-card"><div className="card-heading"><h3>Monthly drift summary</h3></div>{drift.data?.available ? <DataTable rows={drift.data.data} /> : <EmptyState message={drift.data?.message || 'Drift report unavailable.'} />}</div>
    <div className="chart-card"><div className="card-heading"><h3>Prediction and label drift</h3></div>{predDrift.data?.available ? <DataTable rows={predDrift.data.data} /> : <EmptyState message={predDrift.data?.message || 'Report unavailable.'} />}</div>
    <div className="chart-card"><div className="card-heading"><h3>Data quality (junk / unseen rate above 1%)</h3></div>{quality.data?.data.length ? <DataTable rows={quality.data.data} limit={40} /> : <EmptyState message="No data-quality issues above 1%." />}</div></>
}

function DataDrift() {
  const numerical = useAsync(async () => (await api.get<ReportResponse>('/drift/numerical')).data)
  const categorical = useAsync(async () => (await api.get<ReportResponse>('/drift/categorical')).data)
  if (numerical.loading || categorical.loading) return <Loading />
  const error = numerical.error || categorical.error
  if (error) return <ErrorState message={error} retry={() => { numerical.reload(); categorical.reload() }} />
  const numRows = numerical.data?.data || []
  const catRows = categorical.data?.data || []
  const all = [...numRows, ...catRows]
  const driftCount = all.filter(r => r.drifted === true).length
  const rawCount = all.filter(r => r.raw_significant === true).length
  return <><div className="page-heading"><div><p className="eyebrow">Distribution analysis</p><h1>Data drift</h1></div><StatusBadge status={driftCount ? 'Drift detected' : 'No drift'} /></div>
    <div className="notice">Monitoring months (May-Aug) vs the training reference. With tens of thousands of rows nearly every feature is statistically significant, so a feature only counts as drifted when it is FDR-significant and PSI is at least 0.10. Drift alone does not prove model failure; read it together with the performance alerts.</div>
    <div className="metrics-grid"><MetricCard label="Numerical features" value={String(numRows.length)} /><MetricCard label="Categorical features" value={String(catRows.length)} tone="green" /><MetricCard label="Raw p-value significant" value={String(rawCount)} tone="amber" /><MetricCard label="Drifted (PSI-gated)" value={String(driftCount)} tone="red" /></div>
    <div className="chart-card"><div className="card-heading"><h3>Numerical feature drift</h3></div>{numRows.length ? <><BarCard data={numRows.slice(0, 12)} keys={['psi']} title="Top numerical features by PSI" /><DataTable rows={numRows} /></> : <EmptyState message={numerical.data?.message || 'No numerical drift report.'} />}</div>
    <div className="chart-card"><div className="card-heading"><h3>Categorical feature drift</h3></div>{catRows.length ? <><BarCard data={catRows} keys={['psi']} title="Categorical features by PSI" /><DataTable rows={catRows} /></> : <EmptyState message={categorical.data?.message || 'No categorical drift report.'} />}</div></>
}

function Alerts() {
  const alerts = useAsync(async () => (await api.get<AlertResponse>('/alerts')).data)
  const events = useAsync(async () => (await api.get<ReportResponse>('/monitoring/events')).data)
  if (alerts.loading || events.loading) return <Loading />
  const error = alerts.error || events.error
  if (error) return <ErrorState message={error} retry={() => { alerts.reload(); events.reload() }} />
  const data = alerts.data?.data || []
  const counts = alerts.data?.summary_counts || {}
  const baseline = alerts.data?.baseline_comparison
  return <><div className="page-heading"><div><p className="eyebrow">Degradation</p><h1>Degradation alerts</h1></div></div>
    <div className="metrics-grid"><MetricCard label="Stable months" value={String(countOf(counts, 'stable'))} tone="green" /><MetricCard label="Watch months" value={String(countOf(counts, 'watch'))} tone="amber" /><MetricCard label="Warning months" value={String(countOf(counts, 'warning'))} tone="amber" /><MetricCard label="Critical months" value={String(countOf(counts, 'critical'))} tone="red" /><MetricCard label="Baseline macro-F1" value={pct(baseline?.macro_f1)} /><MetricCard label="Baseline ROC-AUC" value={pct(baseline?.roc_auc)} tone="green" /></div>
    {data.length > 0 && <TrendChart data={data} keys={['macro_f1', 'f1_ci_low', 'f1_ci_high', 'roc_auc']} title="Monthly macro-F1 (with 95% CI) and ROC-AUC" />}
    <div className="chart-card"><div className="card-heading"><h3>Alert history</h3></div>{data.length ? <DataTable rows={data} /> : <EmptyState message={alerts.data?.message || 'No degradation alert history is available.'} />}</div>
    <div className="chart-card"><div className="card-heading"><h3>Batch evaluations logged in SQLite</h3><span>POST /api/v1/monitoring/evaluate</span></div>{events.data?.data.length ? <DataTable rows={events.data.data.map(e => ({ id: e.id, created_at: e.created_at, status: e.status, rows: (e.payload as JsonRow)?.rows, delta_f1: (e.payload as JsonRow)?.delta_f1 }))} /> : <EmptyState message="No batch evaluations have been submitted yet." />}</div></>
}

function RequireAuth() {
  const { user } = useAuth()
  const location = useLocation()
  return user
    ? <Outlet />
    : <Navigate to="/login" replace state={{ from: location }} />
}

function DashboardLayout({ dark, setDark }: { dark: boolean; setDark: (value: (current: boolean) => boolean) => void }) {
  const { user, logout } = useAuth()
  const [menuOpen, setMenuOpen] = useState(false)
  const [logoutLoading, setLogoutLoading] = useState(false)
  const [logoutError, setLogoutError] = useState('')

  const handleLogout = async () => {
    setLogoutLoading(true)
    setLogoutError('')
    try {
      await logout()
    } catch (error) {
      setLogoutError(apiError(error))
    } finally {
      setLogoutLoading(false)
    }
  }

  return <div className="app-shell"><aside className={menuOpen ? 'sidebar open' : 'sidebar'}><div className="brand"><div className="brand-mark"><BrainCircuit size={22}/></div><div><strong>Credit Monitor</strong><span>Model degradation</span></div><button className="icon-button close-menu" onClick={()=>setMenuOpen(false)}><X size={18}/></button></div><nav>{navItems.map(({to,label,icon:Icon})=><NavLink key={to} to={to} end={to==='/'} onClick={()=>setMenuOpen(false)}><Icon size={18}/><span>{label}</span></NavLink>)}</nav><div className="sidebar-footer"><span>Backend</span><StatusBadge status="API: 8000" /></div></aside>{menuOpen && <button className="backdrop" aria-label="Close navigation" onClick={()=>setMenuOpen(false)}/>}<main><header><button className="icon-button menu-button" onClick={()=>setMenuOpen(true)}><Menu size={20}/></button><div className="header-status"><span className="live-dot"/>Live monitoring</div><span className="user-name">{user?.full_name}</span><button className="icon-button" onClick={()=>setDark(v=>!v)} aria-label="Toggle theme">{dark?<Sun size={18}/>:<Moon size={18}/>}</button><button className="logout-button" onClick={handleLogout} disabled={logoutLoading}>{logoutLoading ? 'Signing out...' : 'Log out'}</button></header>{logoutError && <div className="auth-error logout-error" role="alert">{logoutError}</div>}<div className="content"><Outlet /></div></main></div>
}

function App() {
  const [dark, setDark] = useState(() => localStorage.getItem('theme') === 'dark')
  const { loading, user } = useAuth()
  useEffect(() => { document.documentElement.dataset.theme = dark ? 'dark' : 'light'; localStorage.setItem('theme', dark ? 'dark' : 'light') }, [dark])
  if (loading) return <Loading message="Checking your session..." />
  return <Routes>
    <Route path="/login" element={user ? <Navigate to="/" replace /> : <LoginPage />} />
    <Route path="/signup" element={user ? <Navigate to="/" replace /> : <SignupPage />} />
    <Route element={<RequireAuth />}>
      <Route element={<DashboardLayout dark={dark} setDark={setDark} />}>
        <Route index element={<Dashboard />} />
        <Route path="predictions" element={<Predictions />} />
        <Route path="model" element={<ModelPerformance />} />
        <Route path="monitoring" element={<Monitoring />} />
        <Route path="drift" element={<DataDrift />} />
        <Route path="alerts" element={<Alerts />} />
      </Route>
    </Route>
    <Route path="*" element={<Navigate to="/" replace />} />
  </Routes>
}

export default App
