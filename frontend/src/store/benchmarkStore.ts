/**
 * Benchmark store — manages eval configs, past run listings, and live
 * benchmark execution state for the Benchmarks tab.
 */

import { create } from 'zustand'

// ---------------------------------------------------------------------------
// Interfaces
// ---------------------------------------------------------------------------

export interface BenchmarkConfig {
  name: string
  path: string
  subject_count: number
  task_count: number
  subject_names: string[]
  task_names: string[]
}

interface BenchmarkDefinition extends Record<string, unknown> {
  name?: string
  subjects?: Record<string, unknown>
  tasks?: Record<string, unknown>
  suite?: string | string[]
  execution?: { rounds?: number }
}

export interface BenchmarkRunSummary {
  name: string
  path: string
  config_name: string
  generated_at: string
  case_count: number
  subject_names: string[]
}

export interface ProgressEvent {
  run_id: string
  round_num: number
  subject: string
  task: string
  case_id: string
  status: 'ok' | 'error'
  score: number | null
  passed: boolean | null
  completed: number
  total: number
}

export interface CaseDetail {
  subject_name: string
  dataset?: string
  case_id: string
  round_num: number
  task_type: string
  output: string
  score: number | null
  passed: boolean | null
  error: string | null
  issue_count: number
}

export interface DatasetStats {
  case_count: number
  unique_cases: number
  mean_score: number
  pass_rate: number
  format_compliance: number | null
  error_count: number
  timeout_count: number
  latency_ms_median: number | null
  latency_ms_p95: number | null
}

export interface ClassRow {
  subject?: string
  accuracy_mean?: number
  macro_accuracy?: number
  latency_ms_avg?: number
  cost_usd?: number
  stability_std_dev?: number
  security?: number | 'n/a'
  case_count?: number
  error_count?: number
}

export type BenchmarkIssue = { analyzer: string; code: string; message: string; severity: string }

export interface RunReport {
  config_name?: string
  generated_at?: string
  class_report?: Record<string, ClassRow>
  per_subject_stats?: Record<string, Record<string, number | null>>
  per_dataset_stats?: Record<string, Record<string, DatasetStats>>
  issues_by_subject?: Record<string, BenchmarkIssue[]>
}

export interface RunDetail {
  report: RunReport
  cases_by_subject: Record<string, CaseDetail[]>
}

export interface ActiveRun {
  run_id: string
  run_dir?: string | null
  config_name: string
  status: 'starting' | 'running' | 'completed' | 'stopped' | 'failed'
  started_at?: string
  total_cases: number
  completed_cases: number
  progress_log: ProgressEvent[]
  report?: RunReport
  error?: string
}

// ---------------------------------------------------------------------------
// State shape
// ---------------------------------------------------------------------------

interface BenchmarkState {
  /** Available eval config files. */
  configs: BenchmarkConfig[]
  /** Full parsed YAML for the currently selected config (for the editor). */
  selectedConfig: BenchmarkDefinition | null
  /** Metadata list of past/completed benchmark runs. */
  runs: BenchmarkRunSummary[]
  /** Detailed results for a run selected from the history list. */
  selectedRunDetail: RunDetail | null
  selectedRunPath: string | null
  /** Live state for the benchmark currently being executed. */
  activeRun: ActiveRun | null
  loading: boolean
  error: string | null

  // ----- REST actions -------------------------------------------------------

  /** Fetch the list of available eval configs. */
  fetchConfigs: () => Promise<void>
  /** Load a specific config's full YAML by name or path. */
  getConfig: (name: string) => Promise<void>
  /** Fetch the list of past benchmark run directories. */
  fetchRuns: () => Promise<void>
  /** Load the full report + case details for a past run. */
  getRunDetail: (runDir: string) => Promise<void>
  startRun: (config: Record<string, unknown>, options: Record<string, unknown>) => Promise<boolean>
  refreshActiveRun: (runId: string) => Promise<void>
  /** Send stop signal via REST (fallback when SocketIO not connected). */
  stopRunHttp: (runId: string) => Promise<void>

  // ----- SocketIO event handlers --------------------------------------------

  /** Called when server confirms the run_id (just after start_benchmark emit). */
  handleBenchmarkRunId: (data: { run_id: string }) => void
  /** Called when the background thread emits benchmark_started. */
  handleBenchmarkStarted: (data: {
    run_id: string
    config_name: string
    started_at: string
    total_cases: number
  }) => void
  /** Called for each completed case during the run. */
  handleBenchmarkProgress: (data: ProgressEvent) => void
  /** Called when the run finishes successfully. */
  handleBenchmarkComplete: (data: {
    run_id: string
    run_dir?: string | null
    report: RunReport
    case_count: number
  }) => void
  /** Called when the run encounters an error or is stopped. */
  handleBenchmarkError: (data: { run_id: string; error: string }) => void

  // ----- UI helpers ---------------------------------------------------------

  clearActiveRun: () => void
  clearSelectedRunDetail: () => void
  clearSelectedConfig: () => void
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

export const useBenchmarkStore = create<BenchmarkState>((set, get) => ({
  configs: [],
  selectedConfig: null,
  runs: [],
  selectedRunDetail: null,
  selectedRunPath: null,
  activeRun: null,
  loading: false,
  error: null,

  // -------------------------------------------------------------------------
  // REST actions
  // -------------------------------------------------------------------------

  fetchConfigs: async () => {
    set({ loading: true, error: null })
    try {
      const resp = await fetch('/api/v1/eval/configs')
      if (!resp.ok) throw new Error('Failed to fetch eval configs')
      const data = await resp.json()
      set({ configs: data.configs, loading: false })
    } catch (err) {
      set({ error: message(err), loading: false })
    }
  },

  getConfig: async (name: string) => {
    set({ loading: true, error: null, selectedConfig: null })
    try {
      const resp = await fetch(`/api/v1/eval/configs/${encodeURIComponent(name)}`)
      if (!resp.ok) throw new Error(`Config "${name}" not found`)
      const data = await resp.json()
      set({ selectedConfig: data.config, loading: false })
    } catch (err) {
      set({ error: message(err), loading: false })
    }
  },

  fetchRuns: async () => {
    set({ loading: true, error: null })
    try {
      const resp = await fetch('/api/v1/eval/runs')
      if (!resp.ok) throw new Error('Failed to fetch benchmark runs')
      const data = await resp.json()
      set({ runs: data.runs, loading: false })
    } catch (err) {
      set({ error: message(err), loading: false })
    }
  },

  getRunDetail: async (runDir: string) => {
    set({ loading: true, error: null, selectedRunPath: runDir, selectedRunDetail: null })
    try {
      const resp = await fetch(
        `/api/v1/eval/runs/detail?run_dir=${encodeURIComponent(runDir)}`
      )
      if (!resp.ok) throw new Error(`Run not found: ${runDir}`)
      const data: RunDetail = await resp.json()
      if (get().selectedRunPath !== runDir) return
      set({ selectedRunDetail: data, loading: false })
    } catch (err) {
      if (get().selectedRunPath !== runDir) return
      set({ error: message(err), loading: false })
    }
  },

  startRun: async (config, options) => {
    if (isRunning(get().activeRun)) {
      set({ error: 'A benchmark is already running.' })
      return false
    }
    set({ error: null })
    try {
      const response = await fetch('/api/v1/eval/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config, options }),
      })
      const data = await response.json()
      if (!response.ok || !data.run_id) throw new Error(data.error ?? 'Failed to start benchmark')
      get().handleBenchmarkRunId(data)
      return true
    } catch (err) {
      set({ error: message(err) })
      return false
    }
  },

  refreshActiveRun: async (runId) => {
    try {
      const response = await fetch(`/api/v1/eval/runs/active/${encodeURIComponent(runId)}`)
      const { run, error } = await response.json()
      if (response.status === 404) {
        get().handleBenchmarkError({ run_id: runId, error: error ?? 'Run not found' })
        return
      }
      if (!response.ok || run?.id !== runId) throw new Error(error ?? 'Failed to refresh benchmark')
      const current = get().activeRun
      if (current?.run_id !== runId || !isRunning(current)) return
      set({
        activeRun: {
          ...current,
          config_name: run.config_name,
          started_at: run.started_at,
          status: run.status,
          completed_cases: Math.max(current.completed_cases, run.completed),
          total_cases: run.total,
          run_dir: run.run_dir,
          report: run.report,
          error: run.error,
        },
      })
    } catch (err) {
      if (get().activeRun?.run_id === runId) {
        set({ error: message(err) })
      }
    }
  },

  stopRunHttp: async (runId: string) => {
    try {
      const resp = await fetch(`/api/v1/eval/runs/active/${runId}`, {
        method: 'DELETE',
      })
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}))
        throw new Error(body.error ?? 'Failed to stop run')
      }
    } catch (err) {
      set({ error: message(err) })
    }
  },

  // -------------------------------------------------------------------------
  // SocketIO event handlers
  // -------------------------------------------------------------------------

  handleBenchmarkRunId: ({ run_id }) => {
    // Server acknowledged the start — optimistically create the active run record.
    if (!isRunning(get().activeRun)) {
      set({
        activeRun: {
          run_id,
          config_name: '',
          status: 'starting',
          total_cases: 0,
          completed_cases: 0,
          progress_log: [],
        },
      })
    }
  },

  handleBenchmarkStarted: ({ run_id, config_name, started_at, total_cases }) => {
    set((state) => ({
      activeRun: {
        ...(state.activeRun ?? {
          run_id,
          progress_log: [],
          completed_cases: 0,
        }),
        run_id,
        config_name,
        status: 'running',
        started_at,
        total_cases,
      },
    }))
  },

  handleBenchmarkProgress: (event: ProgressEvent) => {
    set((state) => {
      if (!state.activeRun || !isRunning(state.activeRun) || state.activeRun.run_id !== event.run_id)
        return state
      return {
        activeRun: {
          ...state.activeRun,
          status: 'running',
          completed_cases: Math.max(event.completed, state.activeRun.completed_cases),
          total_cases: event.total || state.activeRun.total_cases,
          progress_log: [...state.activeRun.progress_log.slice(-199), event],
        },
      }
    })
  },

  handleBenchmarkComplete: ({ run_id, run_dir, report, case_count }) => {
    set((state) => {
      if (!state.activeRun || state.activeRun.run_id !== run_id) return state
      return {
        activeRun: {
          ...state.activeRun,
          status: 'completed',
          run_dir,
          completed_cases: case_count,
          total_cases: case_count,
          report,
        },
      }
    })
  },

  handleBenchmarkError: ({ run_id, error }) => {
    set((state) => {
      if (!state.activeRun || state.activeRun.run_id !== run_id || !isRunning(state.activeRun)) return state
      const isStopped = error.toLowerCase().includes('stopped')
      return {
        activeRun: {
          ...state.activeRun,
          status: isStopped ? 'stopped' : 'failed',
          error,
        },
      }
    })
  },

  // -------------------------------------------------------------------------
  // UI helpers
  // -------------------------------------------------------------------------

  clearActiveRun: () => set({ activeRun: null }),
  clearSelectedRunDetail: () => set({ selectedRunDetail: null, selectedRunPath: null }),
  clearSelectedConfig: () => set({ selectedConfig: null }),
}))

export function isRunning(run: ActiveRun | null): boolean {
  return run?.status === 'starting' || run?.status === 'running'
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
