import { lazy, Suspense } from 'react'
import { useOutletContext, useParams } from 'react-router-dom'
import { useStore } from 'zustand'
import type { AppCatalog } from '../components/AppShell'
import { AppEntry, AppRun, AppRunStore, appKey, isActive, runPath } from '../store/appRuns'

const AppMarkdown = lazy(() => import('../components/AppMarkdown'))

const forms = {
  coding: { label: 'Task', button: 'Run task', output: 'Execution output' },
  story: { label: 'Premise', button: 'Write story', output: 'Story draft' },
  research: { label: 'Research question', button: 'Research', output: 'Report and sources' },
  image: { label: 'Image prompt', button: 'Generate image', output: 'Generated image' },
  generic: { label: 'Input', button: 'Run', output: 'Output' },
}

function RunResult({ app, run }: { app: AppEntry; run: AppRun }) {
  if (!run.text && !run.image) return null
  const title = forms[app.page].output
  const imageUrl = `${runPath(run.id)}/image`
  return (
    <section aria-label={title} className="space-y-3 rounded-lg border border-gray-700 p-4">
      <h2 className="font-semibold">{title}</h2>
      {run.image ? (
        <>
          <img src={imageUrl} alt="Generated from the submitted prompt" className="max-w-full rounded" />
          <a href={imageUrl} download="generated.png" className="inline-block text-primary-400 underline">
            Download PNG
          </a>
        </>
      ) : app.page === 'generic' || run.status !== 'completed' ? (
        <pre className="whitespace-pre-wrap break-words">{run.text}</pre>
      ) : (
        <Suspense fallback={<p>Formatting output...</p>}>
          <AppMarkdown text={run.text} />
        </Suspense>
      )}
    </section>
  )
}

function RunPage({ app, store }: { app: AppEntry; store: AppRunStore }) {
  const key = appKey(app)
  const entry = useStore(store, state => state.entries[key])
  const { run, error, busy, draft = { prompt: '', constraints: '' } } = entry ?? {}
  const { update, submit, respond } = store.getState()
  const active = isActive(entry)
  const form = forms[app.page]
  const inputClass = 'mt-1 block w-full rounded border border-gray-600 bg-gray-900 p-2'
  const cancelling = run?.status === 'cancelling'

  return (
    <main className="h-full overflow-y-auto p-6">
      <div className="mx-auto max-w-4xl space-y-5">
        <h1 className="text-2xl font-bold">{app.label}</h1>
        <form className="space-y-4 rounded-lg border border-gray-700 bg-gray-800 p-4"
          onSubmit={event => { event.preventDefault(); void submit(app) }}>
          <label className="block">
            {form.label}
            <textarea required value={draft.prompt} className={inputClass} rows={5}
              onChange={event => update(key, { draft: { ...draft, prompt: event.target.value } })} />
          </label>
          {app.page === 'story' && (
            <label className="block">
              Constraints
              <textarea value={draft.constraints} className={inputClass} rows={2}
                onChange={event => update(key, { draft: { ...draft, constraints: event.target.value } })} />
            </label>
          )}
          <button type="submit" disabled={!draft.prompt.trim() || busy || active}
            className="rounded bg-primary-600 px-4 py-2 text-white disabled:opacity-50">
            {app.kind === 'flowchart' ? 'Run flowchart' : form.button}
          </button>
          {run && active && (
            <button type="button" disabled={busy || cancelling} onClick={() => void respond(app, 'cancel')}
              className="ml-3 rounded bg-gray-700 px-4 py-2 disabled:opacity-50">
              Cancel run
            </button>
          )}
        </form>
        {active && <p role="status">{cancelling ? 'Stopping after the current step...' : run?.progress ?? 'Restoring run...'}</p>}
        {run?.status === 'cancelled' && <p role="status">Cancelled</p>}
        {(error || run?.error) && <p role="alert" className="whitespace-pre-wrap text-red-300">{error || run?.error}</p>}
        {run && <RunResult app={app} run={run} />}
      </div>
    </main>
  )
}

export default function PromotedApp() {
  const { id } = useParams()
  const { apps, error, store } = useOutletContext<AppCatalog>()
  if (error) return null
  if (!apps) return <p role="status" className="p-6">Loading apps...</p>
  const app = apps.find(entry => entry.id === id)
  if (!app) return <p role="alert" className="p-6">App not found: {id}</p>
  return <RunPage app={app} store={store} />
}
