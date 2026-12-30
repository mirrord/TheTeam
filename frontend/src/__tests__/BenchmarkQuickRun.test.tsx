import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import BenchmarkQuickRun from '../components/BenchmarkQuickRun'

const dataset = {
  name: 'mmlu', source: 'cais/mmlu', revision: 'abc123', license: 'mit', count: 14042, installed: false,
}
const catalog = {
  datasets: [dataset, { ...dataset, name: 'gsm8k', source: 'openai/gsm8k', installed: true }],
  suites: { reasoning: ['mmlu', 'gsm8k'], smoke: ['linguistic_basic'], mmlu: ['mmlu'], gsm8k: ['gsm8k'] },
}
const endpoint = '/api/v1/eval/datasets'

function setup(response = Response.json(catalog)) {
  const fetchMock = vi.fn().mockResolvedValueOnce(response)
  vi.stubGlobal('fetch', fetchMock)
  const props = { onRun: vi.fn(), disabled: false, starting: false }
  const view = render(<BenchmarkQuickRun {...props} />)
  return { ...view, props, fetchMock }
}

function change(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
}

function submit() {
  return screen.getByRole('button', { name: 'Run Benchmark' })
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('BenchmarkQuickRun', () => {
  it('runs the built-in smoke suite offline with the llama.cpp defaults', async () => {
    const { props, fetchMock } = setup()
    expect(submit()).toBeDisabled()
    await screen.findByRole('option', { name: 'smoke' })
    expect(fetchMock.mock.calls[0][0]).toBe(endpoint)
    fireEvent.click(submit())
    const model = 'Qwen3.8-27B-UD-Q3_K_XL'
    expect(props.onRun).toHaveBeenCalledWith({
      name: expect.any(String),
      subjects: { [model]: { type: 'agent', model, provider: 'llamacpp', base_url: 'http://127.0.0.1:8080', temperature: 0 } },
      suite: 'smoke',
      execution: { sample_size: 3, seed: 42, rounds: 1, timeout: 300 },
      offline: true,
    }, { dry_run: false })
  })

  it('sends edited Ollama and execution settings without a llama.cpp URL', async () => {
    const { props } = setup()
    await screen.findByRole('option', { name: 'reasoning' })
    change('Provider', 'ollama')
    expect(screen.getByLabelText('Model')).toHaveValue('qwen3.8:latest')
    expect(screen.queryByLabelText('Base URL')).not.toBeInTheDocument()
    change('Model', ' my-model:latest ')
    change('Suite', 'reasoning')
    change('Samples per task', '11')
    change('Seed', '0')
    change('Rounds', '2')
    change('Timeout (seconds)', '0.5')
    fireEvent.click(screen.getByLabelText(/Dry run/))
    expect(submit()).toBeDisabled()
    fireEvent.click(screen.getByLabelText(/Offline/))
    fireEvent.click(submit())
    expect(props.onRun).toHaveBeenCalledWith({
      name: expect.any(String),
      subjects: { 'my-model:latest': { type: 'agent', model: 'my-model:latest', provider: 'ollama', temperature: 0 } },
      suite: 'reasoning',
      execution: { sample_size: 11, seed: 0, rounds: 2, timeout: 0.5 },
      offline: false,
    }, { dry_run: true })
  })

  it('blocks only missing datasets for the selected suite, then enables offline runs after install', async () => {
    const { fetchMock } = setup()
    await screen.findByRole('option', { name: 'mmlu' })
    change('Suite', 'gsm8k')
    expect(submit()).toBeEnabled()
    change('Suite', 'reasoning')
    expect(screen.getByRole('alert')).toHaveTextContent('mmlu')
    expect(screen.getByRole('alert')).not.toHaveTextContent('gsm8k')
    expect(submit()).toBeDisabled()
    expect(screen.getByText(/cais\/mmlu/)).toBeInTheDocument()
    fetchMock.mockResolvedValueOnce(Response.json({ error: 'Download failed' }, { status: 503 }))
      .mockResolvedValueOnce(Response.json({ dataset: { ...dataset, installed: true } }))
      .mockResolvedValueOnce(Response.json({ rows: [{ question: 'First question', options: ['one', 'two'] }] }))
    const install = screen.getByRole('button', { name: 'Install mmlu' })
    fireEvent.click(install)
    expect(install).toBeDisabled()
    expect(await screen.findByText('Download failed')).toBeInTheDocument()
    expect(submit()).toBeDisabled()
    fireEvent.click(install)
    const preview = await screen.findByRole('button', { name: 'Preview mmlu' })
    expect(fetchMock).toHaveBeenLastCalledWith(`${endpoint}/mmlu/install`, expect.objectContaining({ method: 'POST' }))
    expect(submit()).toBeEnabled()
    fireEvent.click(preview)
    expect(await screen.findByText(/First question/)).toHaveTextContent('two')
    expect(fetchMock).toHaveBeenLastCalledWith(`${endpoint}/mmlu/preview?limit=3`)
    fireEvent.click(screen.getByRole('button', { name: 'Hide preview mmlu' }))
    expect(screen.queryByText(/First question/)).not.toBeInTheDocument()
  })

  it('reports preview errors and empty cached rows without blocking unrelated suites', async () => {
    const { fetchMock } = setup()
    fetchMock.mockResolvedValueOnce(Response.json({ error: 'Missing cache' }, { status: 404 }))
      .mockResolvedValueOnce(Response.json({ rows: [] }))
    const preview = await screen.findByRole('button', { name: 'Preview gsm8k' })
    fireEvent.click(preview)
    expect(await screen.findByText('Missing cache')).toBeInTheDocument()
    fireEvent.click(preview)
    expect(await screen.findByText(/No rows/)).toBeInTheDocument()
    expect(submit()).toBeEnabled()
  })

  it('allows retry after a catalog failure and handles an empty catalog', async () => {
    const { fetchMock } = setup(Response.json({ error: 'Catalog unavailable' }, { status: 500 }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Catalog unavailable')
    expect(submit()).toBeDisabled()
    fetchMock.mockResolvedValueOnce(Response.json({ suites: {}, datasets: [] }))
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByText(/No suites/)).toBeInTheDocument()
    expect(screen.getByText(/No datasets/)).toBeInTheDocument()
    expect(submit()).toBeDisabled()
  })

  it('guards submission for invalid inputs, disabled and pending starts', async () => {
    const { props, rerender } = setup()
    await screen.findByRole('option', { name: 'smoke' })
    for (const [label, invalid, valid] of [
      ['Model', '   ', 'custom'], ['Base URL', 'file:///models', 'http://localhost:8081'],
      ['Samples per task', '0', '2'], ['Rounds', '1.5', '1'], ['Seed', '', '3'], ['Timeout (seconds)', '-1', '10'],
    ]) {
      change(label, invalid)
      expect(screen.getByRole('alert')).toBeInTheDocument()
      expect(submit()).toBeDisabled()
      change(label, valid)
      expect(submit()).toBeEnabled()
    }
    rerender(<BenchmarkQuickRun {...props} disabled />)
    expect(submit()).toBeDisabled()
    rerender(<BenchmarkQuickRun {...props} starting />)
    expect(screen.getByRole('button', { name: /Starting/ })).toBeDisabled()
    expect(props.onRun).not.toHaveBeenCalled()
  })
})
