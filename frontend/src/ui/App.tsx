import React, { useMemo, useState } from 'react'

type PredictResponse = {
  predicted_class: string
  probabilities: Record<string, number>
}

// Base URL for the backend API. By default, reuse the current hostname so
// localhost and 127.0.0.1 both work during development.
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  `${window.location.protocol}//${window.location.hostname}:8000`

// Display probability values as a percentage string.
function formatPct(x: number) {
  return `${(x * 100).toFixed(2)}%`
}

export function App() {
  // Selected image file to send to the backend.
  const [file, setFile] = useState<File | null>(null)
  // Local preview URL for the selected image.
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  // Loading indicator while a prediction request is in progress.
  const [busy, setBusy] = useState(false)
  // Error text shown to the user.
  const [error, setError] = useState<string | null>(null)
  // Stored prediction result from the backend.
  const [result, setResult] = useState<PredictResponse | null>(null)

  // Sort probabilities from highest to lowest for display.
  const probsSorted = useMemo(() => {
    if (!result) return []
    return Object.entries(result.probabilities).sort((a, b) => b[1] - a[1])
  }, [result])

  function onPickFile(next: File | null) {
    setError(null)
    setResult(null)
    setFile(next)

    // Revoke previous preview URL to avoid memory leaks.
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl(next ? URL.createObjectURL(next) : null)
  }

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError(null)
    setResult(null)

    if (!file) {
      setError('Please choose an image first.')
      return
    }

    setBusy(true)
    try {
      const fd = new FormData()
      fd.append('file', file)

      const res = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        body: fd,
      })

      const data = (await res.json()) as unknown
      if (!res.ok) {
        const detail =
          typeof data === 'object' && data && 'detail' in data ? (data as any).detail : 'Request failed'
        throw new Error(detail)
      }

      // Store the backend prediction result if the request succeeds.
      setResult(data as PredictResponse)
    } catch (err: any) {
      setError(err?.message ?? String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page">
      <header className="header">
        <div>
          <div className="title">Trash Classifier</div>
          <div className="subtitle">Upload an image and get the predicted class.</div>
        </div>
        <div className="badge">React + FastAPI</div>
      </header>

      <main className="grid">
        <section className="card">
          <h2>Image</h2>
          <form onSubmit={onSubmit} className="stack">
            <input
              type="file"
              accept="image/*"
              onChange={(e) => onPickFile(e.target.files?.[0] ?? null)}
              disabled={busy}
            />

            {previewUrl ? (
              <div className="previewWrap">
                <img className="preview" src={previewUrl} alt="Selected" />
              </div>
            ) : (
              <div className="hint">Choose a JPG/PNG/WebP image.</div>
            )}

            <button type="submit" disabled={busy || !file} className="btn">
              {busy ? 'Predicting…' : 'Predict'}
            </button>
          </form>
        </section>

        <section className="card">
          <h2>Result</h2>
          {!result && !error && <div className="hint">Your prediction will appear here.</div>}

          {error && <div className="error">{error}</div>}

          {result && (
            <div className="stack">
              <div className="resultRow">
                <div>
                  <div className="k">Predicted class</div>
                  <div className="v">{result.predicted_class}</div>
                </div>
              </div>

              <div className="k">All probabilities</div>
              <div className="table">
                {probsSorted.map(([label, p]) => (
                  <div className="row" key={label}>
                    <div className="label">{label}</div>
                    <div className="bar">
                      <div className="barFill" style={{ width: `${Math.max(0, Math.min(1, p)) * 100}%` }} />
                    </div>
                    <div className="pct">{formatPct(p)}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        API: <code>{API_BASE_URL}</code>
      </footer>
    </div>
  )
}
