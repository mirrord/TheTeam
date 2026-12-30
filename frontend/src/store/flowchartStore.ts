/**
 * Flowchart store for managing flowcharts and executions.
 */

import { create } from 'zustand'
import { Node, Edge, OnNodesChange, OnEdgesChange, applyNodeChanges, applyEdgeChanges } from 'reactflow'
import { edgeType, inputHandle, loadGraph, outputHandle, placeMeasuredNodes, Route } from './flowchartGraph'

export interface Flowchart {
  id: string
  name: string
  description?: string
  node_count: number
  source: 'file' | 'runtime'
  path?: string
}

export interface FlowchartConfig {
  id?: string
  name: string
  description?: string
  nodes: Record<string, any>
  edges?: Route[]
  start_node?: string
  save_to_file?: boolean
}

export interface ExecutionStatus {
  id: string
  flowchart_id: string
  status: 'starting' | 'running' | 'completed' | 'failed' | 'stopped'
  started_at: string
  completed_at?: string
  current_node?: string
  outputs: Record<string, any>
  error?: string
}

interface FlowchartState {
  flowcharts: Flowchart[]
  currentFlowchart: FlowchartConfig | null
  currentExecution: ExecutionStatus | null
  loading: boolean
  error: string | null

  // ReactFlow state
  nodes: Node[]
  edges: Edge[]

  // Actions
  fetchFlowcharts: () => Promise<void>
  getFlowchart: (id: string) => Promise<void>
  createFlowchart: (config: FlowchartConfig) => Promise<string>
  updateFlowchart: (id: string, config: FlowchartConfig) => Promise<void>
  deleteFlowchart: (id: string) => Promise<void>
  importFromYaml: (yaml: string, name?: string) => Promise<string>
  exportToYaml: (id: string) => Promise<string>
  validateFlowchart: (id: string) => Promise<any>
  executeFlowchart: (id: string, context: any) => Promise<string>
  stopExecution: (executionId: string) => Promise<void>
  subscribeToExecution: (executionId: string) => void
  
  setNodes: (nodes: Node[]) => void
  setEdges: (edges: Edge[]) => void
  onNodesChange: OnNodesChange
  onEdgesChange: OnEdgesChange
  setCurrentFlowchart: (flowchart: FlowchartConfig | null) => void
  updateNodeData: (nodeId: string, data: any) => void
  updateEdgeData: (edgeId: string, data: any) => void
}

export const useFlowchartStore = create<FlowchartState>((set, get) => ({
  flowcharts: [],
  currentFlowchart: null,
  currentExecution: null,
  loading: false,
  error: null,
  nodes: [],
  edges: [],

  fetchFlowcharts: async () => {
    set({ loading: true, error: null })
    try {
      const response = await fetch('/api/v1/flowcharts/')
      if (!response.ok) throw new Error('Failed to fetch flowcharts')
      const data = await response.json()
      set({ flowcharts: data.flowcharts, loading: false })
    } catch (error: any) {
      set({ error: error.message, loading: false })
    }
  },

  getFlowchart: async (id: string) => {
    set({ loading: true, error: null })
    try {
      const response = await fetch(`/api/v1/flowcharts/${id}`)
      if (!response.ok) throw new Error('Failed to fetch flowchart')
      const data = await response.json()
      const config = data.flowchart.config
      set({ currentFlowchart: config, loading: false, ...loadGraph(config) })
    } catch (error: any) {
      set({ error: error.message, loading: false })
    }
  },

  createFlowchart: async (config: FlowchartConfig) => {
    set({ loading: true, error: null })
    try {
      const response = await fetch('/api/v1/flowcharts/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      })
      if (!response.ok) throw new Error('Failed to create flowchart')
      const data = await response.json()
      await get().fetchFlowcharts()
      set({ loading: false })
      return data.flowchart_id
    } catch (error: any) {
      set({ error: error.message, loading: false })
      throw error
    }
  },

  updateFlowchart: async (id: string, config: FlowchartConfig) => {
    set({ loading: true, error: null })
    try {
      const response = await fetch(`/api/v1/flowcharts/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      })
      if (!response.ok) throw new Error('Failed to update flowchart')
      await get().fetchFlowcharts()
      set({ loading: false })
    } catch (error: any) {
      set({ error: error.message, loading: false })
      throw error
    }
  },

  deleteFlowchart: async (id: string) => {
    set({ loading: true, error: null })
    try {
      const response = await fetch(`/api/v1/flowcharts/${id}`, {
        method: 'DELETE',
      })
      if (!response.ok) throw new Error('Failed to delete flowchart')
      await get().fetchFlowcharts()
      set({ loading: false })
    } catch (error: any) {
      set({ error: error.message, loading: false })
      throw error
    }
  },

  importFromYaml: async (yaml: string, name?: string) => {
    set({ loading: true, error: null })
    try {
      const response = await fetch('/api/v1/flowcharts/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ yaml, name }),
      })
      if (!response.ok) throw new Error('Failed to import flowchart')
      const data = await response.json()
      await get().fetchFlowcharts()
      set({ loading: false })
      return data.flowchart_id
    } catch (error: any) {
      set({ error: error.message, loading: false })
      throw error
    }
  },

  exportToYaml: async (id: string) => {
    set({ loading: true, error: null })
    try {
      const response = await fetch(`/api/v1/flowcharts/${id}/export`)
      if (!response.ok) throw new Error('Failed to export flowchart')
      const data = await response.json()
      set({ loading: false })
      return data.yaml
    } catch (error: any) {
      set({ error: error.message, loading: false })
      throw error
    }
  },

  validateFlowchart: async (id: string) => {
    try {
      const response = await fetch(`/api/v1/flowcharts/${id}/validate`, {
        method: 'POST',
      })
      if (!response.ok) throw new Error('Failed to validate flowchart')
      const data = await response.json()
      return data
    } catch (error: any) {
      set({ error: error.message })
      throw error
    }
  },

  executeFlowchart: async (id: string, context: any) => {
    set({ loading: true, error: null })
    try {
      const response = await fetch(`/api/v1/flowcharts/${id}/execute`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ context }),
      })
      if (!response.ok) throw new Error('Failed to execute flowchart')
      const data = await response.json()
      set({ loading: false })
      return data.execution_id
    } catch (error: any) {
      set({ error: error.message, loading: false })
      throw error
    }
  },

  stopExecution: async (_executionId: string) => {
    try {
      // This will be handled via WebSocket
      // Future: implement stop execution via socket
    } catch (error: any) {
      set({ error: error.message })
      throw error
    }
  },

  subscribeToExecution: (_executionId: string) => {
    // This will be handled via WebSocket in the component
  },

  setNodes: (nodes: Node[]) => set({ nodes }),
  setEdges: (edges: Edge[]) => set({ edges }),
  onNodesChange: changes => set(state => ({
    nodes: placeMeasuredNodes(applyNodeChanges(changes, state.nodes)),
  })),
  onEdgesChange: changes => set(state => ({ edges: applyEdgeChanges(changes, state.edges) })),
  setCurrentFlowchart: (flowchart: FlowchartConfig | null) => set({ currentFlowchart: flowchart }),
  
  updateNodeData: (nodeId: string, data: any) => {
    set((state) => ({
      nodes: state.nodes.map((node) =>
        node.id === nodeId ? { ...node, data: { ...node.data, ...data } } : node
      ),
    }))
  },
  
  updateEdgeData: (edgeId: string, data: any) => {
    set((state) => ({
      edges: state.edges.map(edge => {
        if (edge.id !== edgeId) return edge
        const merged = { ...edge.data, ...data }
        if (data.condition) merged.type = edgeType(data.condition.type)
        const source = state.nodes.find(node => node.id === edge.source)
        return {
          ...edge,
          sourceHandle: outputHandle(source?.data.type, merged.output_key),
          targetHandle: inputHandle(merged.input_key),
          data: merged,
        }
      }),
    }))
  },
}))
