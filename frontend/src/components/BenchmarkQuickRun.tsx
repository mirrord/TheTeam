import { useEffect, useState } from 'react'
import { Database, Download, Eye, Loader2, Play } from 'lucide-react'

interface Props {
  onRun: (config: Record<string, unknown>, options: { dry_run: boolean }) => void
  disabled: boolean
  starting: boolean
}

interface Dataset {
  name: string
  source: string
  revision: string
  license: string
  count: number
  installed: boolean
}

interface Catalog {
  datasets: Dataset[]
  suites: Record<string, string[]>
}

const endpoint = '/api/v1/eval/datasets'
const defaultModels = { llamacpp: 'Qwen3.8-27B-UD-Q3_K_XL', ollama: 'qwen3.8:latest' }
const executionFields = [
  ['sample_size', 'Samples per task'],
  ['seed', 'Seed'],
  ['rounds', 'Rounds'],
  ['timeout', 'Timeout (seconds)'],
] as const
const inputClass = 'mt-1 w-full rounded-md border border-gray-600 bg-gray-800 px-3 py-2 text-sm text-gray-100 focus:border-primary-400 focus:outline-none focus:ring-1 focus:ring-primary-400'
const buttonClass = 'inline-flex items-center gap-1.5 rounded-md border border-gray-600 px-3 py-1.5 text-xs font-medium text-primary-300 hover:bg-gray-700 disabled:opacity-60'

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await (options ? fetch(url, options) : fetch(url))
  const data = await response.json()
  if (!response.ok || data.error) throw new Error(data.error || `Request failed (${response.status})`)
  return data
}

function DatasetRow({ dataset, onInstall }: { dataset: Dataset; onInstall: (updated: Dataset) => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [rows, setRows] = useState<Record<string, unknown>[] | null>(null)
  const { name, installed } = dataset
  const action = !installed ? 'Install' : rows ? 'Hide preview' : 'Preview'

  async function handleAction() {
    if (rows) {
      setRows(null)
      return
    }
    const url = `${endpoint}/${encodeURIComponent(name)}`
    setBusy(true)
    setError('')
    try {
      if (installed) {
        const data = await request<{ rows: Record<string, unknown>[] }>(`${url}/preview?limit=3`)
        setRows(data.rows)
      } else {
        const data = await request<{ dataset: Dataset }>(`${url}/install`, { method: 'POST' })
        onInstall(data.dataset)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : `${action} failed`)
    } finally {
      setBusy(false)
    }
  }

  const Icon = busy ? Loader2 : installed ? Eye : Download
  return (
    <li className="space-y-2 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-medium text-gray-100">{name}</span>
            <span className={`rounded-full px-2 py-0.5 text-xs ${installed ? 'bg-emerald-950 text-emerald-300' : 'bg-gray-700 text-gray-300'}`}>
              {installed ? 'Installed' : 'Not installed'}
            </span>
          </div>
          <p className="mt-1 break-words text-xs text-gray-400">
            {dataset.count.toLocaleString()} rows · {dataset.source} · {dataset.license} ·{' '}
            <span className="font-mono" title={dataset.revision}>rev {dataset.revision.slice(0, 8)}</span>
          </p>
        </div>
        <button type="button" className={buttonClass} onClick={handleAction} disabled={busy}
          aria-label={`${action} ${name}`} aria-expanded={installed ? Boolean(rows) : undefined}>
          <Icon className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} />
          {busy ? (installed ? 'Loading…' : 'Installing…') : action}
        </button>
      </div>
      {error && <p role="alert" className="break-words text-xs text-red-400">{error}</p>}
      {rows && (rows.length ? (
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words rounded-md bg-gray-950 p-3 text-xs text-gray-300">
          {JSON.stringify(rows, null, 2)}
        </pre>
      ) : <p className="text-xs text-gray-400">No rows available to preview.</p>)}
    </li>
  )
}

function validBaseUrl(value: string) {
  try {
    return /^https?:\/\//i.test(value) && Boolean(new URL(value).hostname)
  } catch {
    return false
  }
}

export default function BenchmarkQuickRun({ onRun, disabled, starting }: Props) {
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [loadError, setLoadError] = useState('')
  const [retry, setRetry] = useState(0)
  const [provider, setProvider] = useState<keyof typeof defaultModels>('llamacpp')
  const [models, setModels] = useState(defaultModels)
  const [baseUrl, setBaseUrl] = useState('http://127.0.0.1:8080')
  const [suite, setSuite] = useState('smoke')
  const [settings, setSettings] = useState({ sample_size: '3', seed: '42', rounds: '1', timeout: '300' })
  const [offline, setOffline] = useState(true)
  const [dryRun, setDryRun] = useState(false)

  useEffect(() => {
    let active = true
    setLoadError('')
    request<Catalog>(endpoint).then(data => {
      if (!active) return
      setSuite(data.suites.smoke ? 'smoke' : Object.keys(data.suites)[0] ?? '')
      setCatalog(data)
    }).catch(err => {
      if (active) setLoadError(err instanceof Error ? err.message : 'Could not load datasets.')
    })
    return () => { active = false }
  }, [retry])

  function updateDataset(updated: Dataset) {
    setCatalog(current => current && {
      ...current,
      datasets: current.datasets.map(dataset => dataset.name === updated.name ? updated : dataset),
    })
  }

  const model = models[provider].trim()
  const tasks = catalog?.suites[suite] ?? []
  // Built-in tasks are available locally and have no dataset entry.
  const missing = catalog?.datasets.filter(d => tasks.includes(d.name) && !d.installed) ?? []
  const sampleSize = Number(settings.sample_size)
  const seed = Number(settings.seed)
  const rounds = Number(settings.rounds)
  const timeout = Number(settings.timeout)

  function validationError() {
    if (!model) return 'Enter a model name.'
    if (provider === 'llamacpp' && !validBaseUrl(baseUrl.trim())) return 'Enter an HTTP or HTTPS base URL.'
    if (!Number.isSafeInteger(sampleSize) || sampleSize < 1) return 'Samples per task must be a positive integer.'
    if (!settings.seed || !Number.isSafeInteger(seed)) return 'Seed must be an integer.'
    if (!Number.isSafeInteger(rounds) || rounds < 1) return 'Rounds must be a positive integer.'
    if (!Number.isFinite(timeout) || timeout <= 0) return 'Timeout must be a positive number of seconds.'
    if (catalog && !tasks.length) return 'No suites with tasks available.'
    if (offline && missing.length) return `Install ${missing.map(d => d.name).join(', ')} below or turn off offline mode.`
  }

  const error = validationError()
  const canRun = catalog && !disabled && !starting && !error

  return (
    <div className="space-y-5 text-sm text-gray-300">
      <form noValidate className="space-y-4" onSubmit={event => {
        event.preventDefault()
        if (!canRun) return
        onRun({
          name: `quick-${suite}`,
          subjects: {
            [model]: {
              type: 'agent', model, provider, temperature: 0,
              ...(provider === 'llamacpp' && { base_url: baseUrl.trim() }),
            },
          },
          suite,
          execution: { sample_size: sampleSize, seed, rounds, timeout },
          offline,
        }, { dry_run: dryRun })
      }}>
        <div className="grid gap-3 sm:grid-cols-3">
          <label>
            Provider
            <select className={inputClass} value={provider}
              onChange={e => setProvider(e.target.value as keyof typeof defaultModels)}>
              <option value="llamacpp">llama.cpp</option>
              <option value="ollama">Ollama</option>
            </select>
          </label>
          <label className="sm:col-span-2">
            Model
            <input className={inputClass} value={models[provider]}
              onChange={e => setModels({ ...models, [provider]: e.target.value })} />
          </label>
          {provider === 'llamacpp' && (
            <label className="sm:col-span-3">
              Base URL
              <input type="url" className={inputClass} value={baseUrl} onChange={e => setBaseUrl(e.target.value)} />
            </label>
          )}
        </div>
        <div className="grid items-end gap-3 sm:grid-cols-3">
          <label>
            Suite
            <select className={inputClass} value={suite} disabled={!catalog || !suite} onChange={e => setSuite(e.target.value)}>
              {Object.keys(catalog?.suites ?? {}).map(name => <option key={name} value={name}>{name}</option>)}
            </select>
          </label>
          {tasks.length > 0 && (
            <p className="pb-2 text-xs text-gray-400 sm:col-span-2">Tasks: {tasks.join(', ')}</p>
          )}
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {executionFields.map(([key, label]) => (
            <label key={key} className="flex flex-col justify-end">
              {label}
              <input type="number" className={inputClass} value={settings[key]}
                min={key === 'seed' ? undefined : key === 'timeout' ? 0 : 1}
                step={key === 'timeout' ? 'any' : 1}
                onChange={e => setSettings({ ...settings, [key]: e.target.value })} />
            </label>
          ))}
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-2">
          <label className="flex cursor-pointer items-center gap-2">
            <input className="accent-primary-500" type="checkbox" checked={offline} onChange={e => setOffline(e.target.checked)} />
            Offline datasets (no downloads during run)
          </label>
          <label className="flex cursor-pointer items-center gap-2">
            <input className="accent-primary-500" type="checkbox" checked={dryRun} onChange={e => setDryRun(e.target.checked)} />
            Dry run (don’t save results)
          </label>
        </div>
        {error && <p className="text-sm text-amber-300" role="alert">{error}</p>}
        <button type="submit" disabled={!canRun}
          className="flex items-center gap-2 rounded-lg bg-primary-600 px-5 py-2.5 font-medium text-white transition-colors hover:bg-primary-500 disabled:cursor-not-allowed disabled:opacity-50">
          {starting ? <><Loader2 className="h-4 w-4 animate-spin" /> Starting…</> : <><Play className="h-4 w-4" /> Run Benchmark</>}
        </button>
      </form>
      <section className="rounded-lg border border-gray-700 bg-gray-800/40 px-4">
        <h3 className="flex items-center gap-2 border-b border-gray-700 py-3 font-medium text-gray-100">
          <Database className="h-4 w-4 text-primary-400" />
          Datasets
          {catalog && (
            <span className="ml-auto text-xs font-normal text-gray-400">
              {catalog.datasets.filter(d => d.installed).length} of {catalog.datasets.length} installed
            </span>
          )}
        </h3>
        {loadError ? (
          <div role="alert" className="flex items-center justify-between gap-2 py-3 text-red-400">
            {loadError}
            <button type="button" className={buttonClass} onClick={() => setRetry(retry + 1)}>Retry</button>
          </div>
        ) : !catalog ? (
          <p role="status" className="py-3 text-gray-400">Loading suites and datasets…</p>
        ) : catalog.datasets.length === 0 ? (
          <p className="py-3 text-gray-400">No datasets available to install.</p>
        ) : (
          <ul className="divide-y divide-gray-700">
            {catalog.datasets.map(dataset => <DatasetRow key={dataset.name} dataset={dataset} onInstall={updateDataset} />)}
          </ul>
        )}
      </section>
    </div>
  )
}
