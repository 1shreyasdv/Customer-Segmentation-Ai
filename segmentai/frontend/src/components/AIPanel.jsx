import { useEffect, useRef, useState } from 'react'
import axios from 'axios'

const errText = (e) => e?.response?.data?.detail || e?.message || 'Something went wrong'
const pretty = (s) => String(s).replace(/_/g, ' ')

const label = { fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: 4 }

function Spinner({ text }) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 12, color: 'var(--text-secondary)', fontSize: '0.85rem', padding: '18px 0' }}>
      <div className="ml-spinner" style={{ width: 22, height: 22, margin: 0 }}>
        <div className="ml-spinner-ring" /><div className="ml-spinner-ring" /><div className="ml-spinner-ring" />
      </div>
      {text}
    </div>
  )
}

function ErrorLine({ text }) {
  return text ? <div style={{ color: 'var(--accent-red)', fontSize: '0.8rem', marginTop: 10 }}>{text}</div> : null
}

// ─── Insights ─────────────────────────────────────────────────────────────────
function InsightsCard({ result }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const generate = async (refresh = false) => {
    setLoading(true); setError('')
    try {
      const r = await axios.post(`/ai/insights/${result.upload_id}?refresh=${refresh}`)
      setData(r.data)
    } catch (e) { setError(errText(e)) } finally { setLoading(false) }
  }

  const segById = Object.fromEntries((result.segments || []).map(s => [s.id, s]))

  return (
    <div className="card">
      <div className="section-header">
        <div className="section-title"><div className="title-icon">✦</div> AI Business Insights</div>
        <div style={{ display: 'flex', gap: 8 }}>
          {data && <button className="btn btn-secondary btn-sm" disabled={loading} onClick={() => generate(true)}>↻ Regenerate</button>}
          {!data && <button className="btn btn-primary btn-sm" disabled={loading} onClick={() => generate(false)}>✦ Generate insights</button>}
        </div>
      </div>

      {!data && !loading && !error && (
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', maxWidth: 640 }}>
          The AI analyst reads the statistics of each segment (never the raw customer rows) and writes a plain-language
          summary, a persona, marketing tactics, a KPI and a risk for every segment.
        </p>
      )}
      {loading && <Spinner text="Analysing segment statistics…" />}
      <ErrorLine text={error} />

      {data && !loading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <div style={{ background: 'linear-gradient(135deg, rgba(124,58,237,0.12), rgba(6,182,212,0.06))', border: '1px solid rgba(124,58,237,0.25)', borderRadius: 'var(--radius-lg)', padding: '18px 22px' }}>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 8, flexWrap: 'wrap' }}>
              <div style={label}>Executive summary</div>
              <span className={`badge ${data.source === 'claude' ? 'badge-green' : 'badge-amber'}`}>
                {data.source === 'claude' ? `Claude · ${data.model}` : 'Rule-based'}
              </span>
              {data.cached && <span className="badge badge-violet">cached</span>}
            </div>
            <p style={{ lineHeight: 1.65, fontSize: '0.9rem' }}>{data.executive_summary}</p>
            {data.note && <div style={{ color: 'var(--accent-amber)', fontSize: '0.75rem', marginTop: 8 }}>{data.note}</div>}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 16 }}>
            {data.segments.map(s => {
              const seg = segById[s.id] || {}
              return (
                <div key={s.id} style={{ background: 'var(--bg-surface)', border: '1px solid var(--border)', borderLeft: `3px solid ${seg.color || 'var(--accent-violet)'}`, borderRadius: 12, padding: '16px 18px' }}>
                  <div style={{ fontWeight: 700, marginBottom: 2 }}>{seg.icon} {seg.name}</div>
                  <div style={{ color: seg.color, fontSize: '0.82rem', fontWeight: 600, marginBottom: 8 }}>{s.headline}</div>
                  <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', lineHeight: 1.55, marginBottom: 10 }}>{s.persona}</p>
                  <div style={label}>Tactics</div>
                  <ul style={{ margin: '0 0 10px 18px', fontSize: '0.8rem', lineHeight: 1.6 }}>
                    {s.tactics.map((t, i) => <li key={i}>{t}</li>)}
                  </ul>
                  <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', display: 'grid', gap: 3 }}>
                    <div><b style={{ color: 'var(--text-primary)' }}>Channel:</b> {s.channel}</div>
                    <div><b style={{ color: 'var(--text-primary)' }}>KPI:</b> {s.kpi}</div>
                    <div><b style={{ color: 'var(--accent-amber)' }}>Risk:</b> {s.risk}</div>
                  </div>
                </div>
              )
            })}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 16 }}>
            <div>
              <div style={label}>Quick wins this week</div>
              <ul style={{ margin: '4px 0 0 18px', fontSize: '0.83rem', lineHeight: 1.7 }}>{data.quick_wins.map((q, i) => <li key={i}>{q}</li>)}</ul>
            </div>
            <div>
              <div style={label}>Caveats</div>
              <ul style={{ margin: '4px 0 0 18px', fontSize: '0.8rem', lineHeight: 1.7, color: 'var(--text-secondary)' }}>{data.caveats.map((q, i) => <li key={i}>{q}</li>)}</ul>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

// ─── Predict a new customer ───────────────────────────────────────────────────
function PredictCard({ result }) {
  const features = result.features_used || []
  const stats = result.feature_stats || {}
  const [values, setValues] = useState({})
  const [out, setOut] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const run = async () => {
    setLoading(true); setError('')
    const body = {}
    features.forEach(f => { if (values[f] !== undefined && values[f] !== '') body[f] = Number(values[f]) })
    try {
      const r = await axios.post('/ai/predict', { upload_id: result.upload_id, values: body })
      setOut(r.data)
    } catch (e) { setError(errText(e)) } finally { setLoading(false) }
  }

  return (
    <div className="card">
      <div className="section-header">
        <div className="section-title"><div className="title-icon">◎</div> Predict a New Customer</div>
      </div>
      {!features.length ? (
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
          This analysis was created before predictions were available. Re-upload the CSV to enable this feature.
        </p>
      ) : (
        <>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', marginBottom: 14 }}>
            Enter a customer's values. The model scales them and assigns the nearest segment centroid. Blank fields use the dataset average.
          </p>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 12 }}>
            {features.map(f => (
              <div className="input-group" key={f}>
                <label className="input-label" style={{ fontSize: '0.68rem' }}>{pretty(f)}</label>
                <input className="input" type="number" value={values[f] ?? ''}
                  placeholder={stats[f] ? `avg ${stats[f].mean}` : ''}
                  title={stats[f] ? `range ${stats[f].min} to ${stats[f].max}` : ''}
                  onChange={e => setValues(v => ({ ...v, [f]: e.target.value }))} />
              </div>
            ))}
          </div>
          <button className="btn btn-primary btn-sm" style={{ marginTop: 16 }} disabled={loading} onClick={run}>
            {loading ? 'Predicting…' : 'Predict segment'}
          </button>
          <ErrorLine text={error} />
          {out && (
            <div style={{ marginTop: 18 }}>
              <div style={{ border: `1px solid ${out.segment.color}`, background: 'var(--bg-surface)', borderRadius: 12, padding: '14px 16px' }}>
                <div style={label}>Predicted segment</div>
                <div style={{ fontSize: '1.15rem', fontWeight: 700, color: out.segment.color }}>{out.segment.icon} {out.segment.name}</div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', margin: '6px 0' }}>{out.segment.strategy}</div>
              </div>
              <div style={{ marginTop: 12, display: 'grid', gap: 6 }}>
                {out.ranking.map(r => (
                  <div key={r.segment_id} style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: '0.76rem' }}>
                    <div style={{ width: 150, color: 'var(--text-secondary)' }}>{r.name}</div>
                    <div style={{ flex: 1, height: 6, background: 'var(--border)', borderRadius: 3, overflow: 'hidden' }}>
                      <div style={{ width: `${r.confidence * 100}%`, height: '100%', background: r.color }} />
                    </div>
                    <div style={{ width: 42, textAlign: 'right', fontFamily: 'var(--font-mono)' }}>{(r.confidence * 100).toFixed(0)}%</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}

// ─── Chat ─────────────────────────────────────────────────────────────────────
const SUGGESTIONS = [
  'Which segment should we prioritise?',
  'How do we win back the lowest-engagement customers?',
  'Write a campaign idea for the largest segment.',
]

function ChatCard({ result }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const endRef = useRef(null)

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }) }, [messages, loading])

  const send = async (text) => {
    const message = (text ?? input).trim()
    if (!message || loading) return
    const history = messages.map(m => ({ role: m.role, content: m.content }))
    setMessages(m => [...m, { role: 'user', content: message }])
    setInput(''); setLoading(true)
    try {
      const r = await axios.post('/ai/chat', { upload_id: result.upload_id, message, history })
      setMessages(m => [...m, { role: 'assistant', content: r.data.answer, source: r.data.source }])
    } catch (e) {
      setMessages(m => [...m, { role: 'assistant', content: errText(e), source: 'error' }])
    } finally { setLoading(false) }
  }

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column' }}>
      <div className="section-header">
        <div className="section-title"><div className="title-icon">💬</div> Ask the AI Analyst</div>
      </div>
      <div style={{ flex: 1, minHeight: 220, maxHeight: 340, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 10, paddingRight: 4 }}>
        {messages.length === 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {SUGGESTIONS.map(s => (
              <button key={s} className="btn btn-ghost btn-sm" style={{ textAlign: 'left' }} onClick={() => send(s)}>{s}</button>
            ))}
          </div>
        )}
        {messages.map((m, i) => (
          <div key={i} style={{
            alignSelf: m.role === 'user' ? 'flex-end' : 'flex-start', maxWidth: '88%', whiteSpace: 'pre-wrap',
            background: m.role === 'user' ? 'var(--accent-violet)' : 'var(--bg-surface)',
            border: m.role === 'user' ? 'none' : '1px solid var(--border)',
            color: m.source === 'error' ? 'var(--accent-red)' : 'var(--text-primary)',
            borderRadius: 12, padding: '9px 13px', fontSize: '0.83rem', lineHeight: 1.55,
          }}>{m.content}</div>
        ))}
        {loading && <Spinner text="Thinking…" />}
        <div ref={endRef} />
      </div>
      <div style={{ display: 'flex', gap: 8, marginTop: 14 }}>
        <input className="input" style={{ flex: 1 }} placeholder="Ask about your segments…" value={input}
          maxLength={1000} onChange={e => setInput(e.target.value)} onKeyDown={e => e.key === 'Enter' && send()} />
        <button className="btn btn-primary btn-sm" disabled={loading || !input.trim()} onClick={() => send()}>Send</button>
      </div>
    </div>
  )
}

// ─── Panel ────────────────────────────────────────────────────────────────────
export default function AIPanel({ result }) {
  const [status, setStatus] = useState(null)
  useEffect(() => {
    axios.get('/ai/status').then(r => setStatus(r.data)).catch(() => setStatus({ claude_enabled: false }))
  }, [])

  if (!result) return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', minHeight: 400, gap: 14 }}>
      <div style={{ fontSize: '4rem', opacity: 0.25 }}>✦</div>
      <h3 style={{ color: 'var(--text-secondary)', fontWeight: 500 }}>No analysis to explain yet</h3>
      <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>Upload a CSV first, then come back for AI insights.</p>
    </div>
  )

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <span className={`badge ${status?.claude_enabled ? 'badge-green' : 'badge-amber'}`}>
          {status?.claude_enabled ? `● Claude connected (${status.model})` : '● Offline mode: rule-based answers'}
        </span>
        <span style={{ color: 'var(--text-muted)', fontSize: '0.75rem' }}>
          Analysis: {result.filename} · only aggregated statistics are sent to the model
        </span>
      </div>
      <InsightsCard key={`i${result.upload_id}`} result={result} />
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))', gap: 20, alignItems: 'start' }}>
        <PredictCard key={`p${result.upload_id}`} result={result} />
        <ChatCard key={`c${result.upload_id}`} result={result} />
      </div>
    </div>
  )
}
