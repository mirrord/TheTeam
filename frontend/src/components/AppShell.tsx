import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { useStore } from 'zustand'
import {
  appKey, AppEntry, AppRun, AppRunStore, assertAppResponse, createAppStore, isActive, runPath,
} from '../store/appRuns'
import { ConfirmationDialog } from './ToolConfirmationModal'
import { useConfirmStore } from '../store/confirmStore'

export type AppCatalog = {
  apps: AppEntry[] | null
  error: string | null
  store: AppRunStore
}

function AppTab({ app, store }: { app: AppEntry; store: AppRunStore }) {
  const key = appKey(app)
  const entry = useStore(store, state => state.entries[key])
  const { runId, run, busy, error } = entry ?? {}
  const { respond, update } = store.getState()
  const active = isActive(entry)
  const chatPending = useConfirmStore(state => state.pendingConfirmation)
  useEffect(() => {
    if (!active || !runId || busy) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: ReturnType<typeof setTimeout>
    async function refresh(id: string) {
      try {
        const response = await fetch(runPath(id), { signal, cache: 'no-store' })
        if (signal.aborted) return
        if (response.status === 404) {
          update(key, { runId: undefined, run: undefined, error: 'This run expired or the server restarted.' })
          return
        }
        await assertAppResponse(response)
        const result: AppRun = await response.json()
        if (result.id !== id || result.app_id !== app.id) throw new Error('Unexpected app run')
        if (!signal.aborted) update(key, { run: result, error: undefined })
      } catch (failure) {
        if (signal.aborted) return
        update(key, { error: `Unable to refresh run: ${failure}. Retrying...` })
        timer = setTimeout(() => refresh(id), 2500)
      }
    }
    timer = setTimeout(() => refresh(runId), run ? 700 : 0)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [active, app.id, busy, key, run, runId, update])

  return (
    <>
      <NavLink to={`/apps/${app.id}`} end className={({ isActive }) => tabClass(isActive)}>
        {app.label}
        {active && <span aria-hidden className="ml-2 inline-block h-2 w-2 rounded-full bg-amber-300" />}
      </NavLink>
      {run?.confirmation && !chatPending && (
        <ConfirmationDialog label={app.label} command={run.confirmation.command}
          respond={approved => void respond(app, 'confirm', approved)} disabled={busy} error={error} />
      )}
    </>
  )
}

const tabClass = (active: boolean) =>
  `shrink-0 rounded px-3 py-2 text-sm ${active ? 'bg-primary-600 text-white' : 'text-gray-300 hover:bg-gray-700'}`

export default function AppShell() {
  const [store] = useState(createAppStore)
  const [catalog, setCatalog] = useState<AppCatalog>({ apps: null, error: null, store })
  const [warnings, setWarnings] = useState<string[]>([])
  const { pathname } = useLocation()
  const inDevelopment = !pathname.startsWith('/apps/')

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      try {
        const response = await fetch('/api/v1/apps/', { signal: controller.signal })
        await assertAppResponse(response)
        const { apps, errors }: { apps: AppEntry[]; errors?: string[] } = await response.json()
        if (!Array.isArray(apps)) throw new Error('Invalid app catalog')
        if (controller.signal.aborted) return
        setWarnings(errors ?? [])
        setCatalog({ apps, error: null, store })
      } catch (error) {
        if (!controller.signal.aborted) {
          setCatalog({ apps: null, error: String(error), store })
        }
      }
    }
    void load()
    return () => controller.abort()
  }, [store])

  return (
    <div className="flex h-screen flex-col bg-gray-900 text-gray-100">
      <nav aria-label="Apps" className="flex shrink-0 gap-2 overflow-x-auto border-b border-gray-700 bg-gray-800 p-2">
        <Link to="/flowcharts" aria-current={inDevelopment ? 'page' : undefined}
          className={tabClass(inDevelopment)}>
          Development
        </Link>
        {catalog.apps?.map(app => <AppTab key={app.id} store={store} app={app} />)}
      </nav>
      {catalog.error && <p role="alert" className="bg-gray-800 px-4 py-2 text-red-300">App catalog: {catalog.error}</p>}
      {warnings.length > 0 && <p role="alert" className="px-4 py-2 text-amber-300">{warnings.join(' · ')}</p>}
      <div className="min-h-0 flex-1">
        <Outlet context={catalog} />
      </div>
    </div>
  )
}
