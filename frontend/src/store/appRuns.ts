import { createStore } from 'zustand'
import { createJSONStorage, persist } from 'zustand/middleware'

export type AppEntry = {
  id: string
  label: string
  kind: 'agent' | 'flowchart' | 'tool'
  target: string
  page: 'generic' | 'coding' | 'story' | 'research' | 'image'
  agent?: string
}

export type AppRun = {
  id: string
  app_id: string
  status: 'running' | 'waiting' | 'cancelling' | 'cancelled' | 'completed' | 'failed'
  progress: string
  text: string
  error: string | null
  image: boolean
  confirmation: { request_id: string; command: string } | null
}

type Draft = { prompt: string; constraints: string }
type AppState = {
  draft?: Draft
  runId?: string
  run?: AppRun
  busy?: boolean
  error?: string
}

type AppStore = {
  entries: Record<string, AppState>
  update: (key: string, patch: Partial<AppState>) => void
  submit: (app: AppEntry) => Promise<void>
  respond: (app: AppEntry, action: 'cancel' | 'confirm', approved?: boolean) => Promise<void>
}

export function appKey(app: AppEntry) {
  return [app.id, app.kind, app.target, app.page, app.agent].join(':')
}

export function isActive(entry?: AppState) {
  return Boolean(entry?.runId && (!entry.run || ['running', 'waiting', 'cancelling'].includes(entry.run.status)))
}

export async function assertAppResponse(response: Response) {
  if (!response.ok) {
    const body = response.headers.get('content-type')?.includes('application/json')
      ? await response.json() : null
    throw new Error(body?.error ?? `Request failed (${response.status})`)
  }
}

export function runPath(id: string) {
  return `/api/v1/apps/runs/${encodeURIComponent(id)}`
}

async function post(url: string, data: object): Promise<AppRun> {
  const response = await fetch(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
  })
  await assertAppResponse(response)
  return response.json()
}

export function createAppStore() {
  return createStore<AppStore>()(persist((set, get) => ({
    entries: {},
    update: (key, patch) => set(state => ({
      entries: { ...state.entries, [key]: { ...state.entries[key], ...patch } },
    })),
    submit: async app => {
      const key = appKey(app)
      const { entries, update } = get()
      const entry = entries[key]
      const prompt = entry?.draft?.prompt.trim()
      if (!prompt || entry.busy || isActive(entry)) return
      update(key, { busy: true, run: undefined, runId: undefined, error: undefined })
      try {
        const payload = app.page === 'story' ? { prompt, constraints: entry.draft?.constraints } : { prompt }
        const run = await post(`/api/v1/apps/${app.id}/run`, payload)
        update(key, { busy: false, run, runId: run.id })
      } catch (error) {
        update(key, { busy: false, error: String(error) })
      }
    },
    respond: async (app, action, approved) => {
      const key = appKey(app)
      const { entries, update } = get()
      const { run, busy } = entries[key]
      if (!run || busy) return
      update(key, { busy: true, error: undefined })
      try {
        const data = action === 'confirm' ? { request_id: run.confirmation?.request_id, approved } : {}
        const result = await post(`${runPath(run.id)}/${action}`, data)
        update(key, { busy: false, run: result })
      } catch (error) {
        update(key, { busy: false, error: String(error) })
      }
    },
  }), {
    name: 'theteam-apps',
    storage: createJSONStorage(() => sessionStorage),
    // Restore the handle, never stale approvals, output or a pending POST.
    partialize: state => ({
      entries: Object.fromEntries(Object.entries(state.entries).map(
        ([key, { draft, runId }]) => [key, { draft, runId }],
      )),
    }),
  }))
}

export type AppRunStore = ReturnType<typeof createAppStore>
