import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Benchmarks from '../../pages/Benchmarks'
import { useBenchmarkStore } from '../../store/benchmarkStore'

beforeEach(() => {
  useBenchmarkStore.setState(useBenchmarkStore.getInitialState())
})

afterEach(() => vi.restoreAllMocks())

it('opens the requested history entry and displays scores and fractions at their correct scales', async () => {
  const user = userEvent.setup()
  const saved = { name: 'old', config_name: 'Saved experiment', path: 'results/old', case_count: 10 }
  useBenchmarkStore.setState({ activeRun: {
    run_id: 'recent', config_name: 'Recent', status: 'completed', report: { config_name: 'Recent' },
    total_cases: 1, completed_cases: 1, progress_log: [],
  } })
  vi.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(Response.json({ runs: [saved] }))
    .mockResolvedValueOnce(Response.json({
      report: {
        config_name: saved.config_name,
        class_report: { qwen: { subject: 'qwen', accuracy_mean: 75, macro_accuracy: 65, case_count: 10 } },
        per_subject_stats: { qwen: { pass_rate: 0.6, ci_lower: 45, ci_upper: 90 } },
        per_dataset_stats: { qwen: { mmlu: {
          case_count: 10, unique_cases: 5, mean_score: 80, pass_rate: 0.7, format_compliance: 0.9,
          error_count: 1, timeout_count: 0, latency_ms_median: 125, latency_ms_p95: 190,
        } } },
      },
      cases_by_subject: {},
    }))
  render(<Benchmarks />)
  await user.click(await screen.findByRole('button', { name: /Saved experiment/ }))
  expect(await screen.findByRole('heading', { name: 'Saved experiment' })).toBeInTheDocument()
  expect(screen.getByRole('cell', { name: '75.0%' })).toBeInTheDocument()
  expect(screen.getByRole('cell', { name: '65.0%' })).toBeInTheDocument()
  const dataset = within(screen.getByRole('row', { name: /mmlu/ }))
  expect(dataset.getByText('80.0%')).toBeInTheDocument()
  expect(dataset.getByText('70.0%')).toBeInTheDocument()
  expect(dataset.getByText('90.0%')).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: /qwen/ }))
  expect(screen.getByText('60.0%')).toBeInTheDocument()
  expect(screen.getByText(/95% CI: \[45\.0%, 90\.0%\]/)).toBeInTheDocument()
})
