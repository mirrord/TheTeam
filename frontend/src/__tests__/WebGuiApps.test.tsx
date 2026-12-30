import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import AppShell from '../components/AppShell'
import PromotedApp from '../pages/PromotedApp'

const apps = [
  { id: 'story', label: 'Story Writer', kind: 'tool', target: 'craft-write', page: 'story' },
  { id: 'review', label: 'Review', kind: 'flowchart', target: 'review', page: 'generic' },
  { id: 'coding', label: 'Coding Harness', kind: 'agent', target: 'code_harness', page: 'coding' },
  { id: 'image', label: 'Image Generator', kind: 'tool', target: 'prompt2image', page: 'image' },
]

function renderShell(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Routes>
        <Route element={<AppShell />}>
          <Route path="/flowcharts" element={<p>Development workspace</p>} />
          <Route path="/apps/:id" element={<PromotedApp />} />
        </Route>
      </Routes>
    </MemoryRouter>,
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
  sessionStorage.clear()
})

function job(app_id: string, text: string, status = 'completed') {
  return { id: 'run-id', app_id, text, status, progress: 'Working', confirmation: null }
}

describe('WebGUI apps', () => {
  it('keeps Development active on existing URLs and opens the dedicated story page', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json(job('story', '# Once upon a tide.\n\n[bad](javascript:alert)')))
    vi.stubGlobal('fetch', fetchMock)
    renderShell('/flowcharts')
    const nav = screen.getByRole('navigation', { name: 'Apps' })
    expect(within(nav).getByRole('link', { name: 'Development' }))
      .toHaveAttribute('aria-current', 'page')
    expect(screen.getByText('Development workspace')).toBeInTheDocument()

    fireEvent.click(await within(nav).findByRole('link', { name: 'Story Writer' }))
    fireEvent.change(screen.getByLabelText('Premise'), { target: { value: 'A tidepool' } })
    fireEvent.change(screen.getByLabelText('Constraints'), { target: { value: 'One scene' } })
    fireEvent.click(screen.getByRole('button', { name: 'Write story' }))

    expect(await screen.findByRole('heading', { name: 'Once upon a tide.' })).toBeInTheDocument()
    expect(screen.getByText('bad')).not.toHaveAttribute('href')
    expect(fetchMock).toHaveBeenLastCalledWith('/api/v1/apps/story/run', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ prompt: 'A tidepool', constraints: 'One scene' }),
    }))
  })

  it('runs a promoted flowchart with the submitted input and displays its result', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ apps, errors: ['Invalid app: broken'] }))
      .mockResolvedValueOnce(Response.json(job('review', 'Reviewed')))
    vi.stubGlobal('fetch', fetchMock)
    renderShell('/apps/review')
    fireEvent.change(await screen.findByLabelText('Input'), { target: { value: 'Draft' } })
    fireEvent.click(screen.getByRole('button', { name: 'Run flowchart' }))

    expect(await screen.findByText(/Reviewed/)).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Invalid app: broken')
    expect(fetchMock).toHaveBeenNthCalledWith(2, '/api/v1/apps/review/run',
      expect.objectContaining({ body: JSON.stringify({ prompt: 'Draft' }) }))
  })

  it('restores pending approvals on reload without restarting, even from Development', async () => {
    const pending = {
      ...job('coding', '', 'waiting'),
      confirmation: { request_id: 'approval-1', command: 'Inspect the docs' },
    }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json(job('coding', '', 'running')))
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json(pending))
      .mockResolvedValueOnce(Response.json(job('coding', 'Updated docs.')))
    vi.stubGlobal('fetch', fetchMock)

    const first = renderShell('/apps/coding')
    fireEvent.change(await screen.findByLabelText('Task'), { target: { value: 'Update the docs' } })
    fireEvent.click(screen.getByRole('button', { name: 'Run task' }))
    await screen.findByText('Working')
    first.unmount()
    renderShell('/flowcharts')
    expect(await screen.findByText('Inspect the docs')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Allow' }))
    await waitFor(() => expect(screen.queryByText('Inspect the docs')).not.toBeInTheDocument())
    expect(fetchMock).toHaveBeenLastCalledWith('/api/v1/apps/runs/run-id/confirm', expect.objectContaining({
      body: JSON.stringify({ request_id: 'approval-1', approved: true }),
    }))
    fireEvent.click(screen.getByRole('link', { name: /Coding Harness/ }))
    expect(screen.getByLabelText('Task')).toHaveValue('Update the docs')
    expect(await screen.findByText('Updated docs.')).toBeInTheDocument()
    expect(fetchMock.mock.calls.filter(([url]) => url.endsWith('/coding/run'))).toHaveLength(1)
  })

  it('does not cancel a running job on navigation, only on explicit cancellation', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json(job('story', '', 'running')))
      .mockResolvedValueOnce(Response.json(job('story', '', 'cancelled')))
    vi.stubGlobal('fetch', fetchMock)
    renderShell('/apps/story')
    fireEvent.change(await screen.findByLabelText('Premise'), { target: { value: 'Clouds' } })
    fireEvent.click(screen.getByRole('button', { name: 'Write story' }))
    await screen.findByText('Working')
    fireEvent.click(screen.getByRole('link', { name: 'Development' }))
    fireEvent.click(screen.getByRole('link', { name: /Story Writer/ }))
    expect(screen.getByLabelText('Premise')).toHaveValue('Clouds')
    expect(fetchMock).toHaveBeenCalledTimes(2)
    fireEvent.click(screen.getByRole('button', { name: 'Cancel run' }))
    expect(await screen.findByText('Cancelled')).toBeInTheDocument()
    expect(fetchMock).toHaveBeenLastCalledWith('/api/v1/apps/runs/run-id/cancel',
      expect.objectContaining({ method: 'POST' }))
  })

  it('recovers a finished run and reports expiration without resubmitting', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json(job('review', 'Done')))
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json(job('review', 'Recovered output')))
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json({ error: 'Not found' }, { status: 404 }))
    vi.stubGlobal('fetch', fetchMock)
    const first = renderShell('/apps/review')
    fireEvent.change(await screen.findByLabelText('Input'), { target: { value: 'Draft' } })
    fireEvent.click(screen.getByRole('button', { name: 'Run flowchart' }))
    await screen.findByText('Done')
    first.unmount()
    const second = renderShell('/apps/review')
    expect(await screen.findByText('Recovered output')).toBeInTheDocument()
    second.unmount()
    renderShell('/apps/review')
    expect(await screen.findByRole('alert')).toHaveTextContent(/expired/)
    expect(screen.getByRole('button', { name: 'Run flowchart' })).toBeEnabled()
    expect(fetchMock.mock.calls.filter(([, options]) => options.method === 'POST')).toHaveLength(1)
  })

  it('previews the returned PNG and offers the same image for download', async () => {
    vi.stubGlobal('fetch', vi.fn()
      .mockResolvedValueOnce(Response.json({ apps }))
      .mockResolvedValueOnce(Response.json({ ...job('image', ''), image: true })))

    renderShell('/apps/image')
    fireEvent.change(await screen.findByLabelText('Image prompt'), { target: { value: 'A blue square' } })
    fireEvent.click(screen.getByRole('button', { name: 'Generate image' }))

    expect(await screen.findByRole('img')).toHaveAttribute('src', '/api/v1/apps/runs/run-id/image')
    expect(screen.getByRole('link', { name: 'Download PNG' }))
      .toHaveAttribute('href', '/api/v1/apps/runs/run-id/image')
  })
})
