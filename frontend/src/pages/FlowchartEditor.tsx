import { useEffect, useState, useCallback, useMemo } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import ReactFlow, {
  Background,
  Controls,
  MiniMap,
  Connection,
  useReactFlow,
} from 'reactflow'
import 'reactflow/dist/style.css'
import { useFlowchartStore } from '../store/flowchartStore'
import { connectedEdge, serializeGraph } from '../store/flowchartGraph'
import { useSocketStore } from '../store/socketStore'
import { Play, Save, Download, Upload, Trash2, Plus, CheckCircle, XCircle } from 'lucide-react'
import { nodeTypes } from '../components/nodes'
import { NodeMenu } from '../components/NodeMenu'
import { CustomEdge } from '../components/CustomEdge'

const edgeTypes = {
  custom: CustomEdge,
}

export default function FlowchartEditor() {
  const { id } = useParams()
  const navigate = useNavigate()
  const {
    flowcharts,
    currentFlowchart,
    fetchFlowcharts,
    getFlowchart,
    updateFlowchart,
    deleteFlowchart,
    importFromYaml,
    exportToYaml,
    executeFlowchart,
    nodes, edges, setNodes, setEdges, onNodesChange, onEdgesChange,
    setCurrentFlowchart,
    updateEdgeData,
    loading, error,
  } = useFlowchartStore()
  
  const { emit, on, off } = useSocketStore()
  const { fitView } = useReactFlow()
  
  const displayNodes = useMemo(() => {
    const outgoing = new Set(edges.map(edge => edge.source))
    return nodes.map(node => {
      const isEndNode = !node.data.isStartNode && !outgoing.has(node.id)
      const color = node.data.isStartNode ? '#22c55e' : isEndNode ? '#ef4444' : undefined
      return {
        ...node,
        type: node.type && Object.prototype.hasOwnProperty.call(nodeTypes, node.type) ? node.type : 'custom',
        data: { ...node.data, isEndNode },
        style: { ...node.style, boxShadow: color && `0 0 10px ${color}` },
      }
    })
  }, [nodes, edges])
  const displayEdges = useMemo(() => edges.map(edge => ({
    ...edge, data: { ...edge.data, onEdgeDataChange: updateEdgeData },
  })), [edges, updateEdgeData])
  const [selectedFlowchart, setSelectedFlowchart] = useState<string | null>(id || null)
  const [executionId, setExecutionId] = useState<string | null>(null)
  const [executionStatus, setExecutionStatus] = useState<any>(null)
  
  useEffect(() => {
    fetchFlowcharts()
  }, [fetchFlowcharts])
  
  useEffect(() => {
    setCurrentFlowchart(null)
    setNodes([])
    setEdges([])
    if (id && id !== 'new') {
      setSelectedFlowchart(id)
      getFlowchart(id)
    } else {
      setSelectedFlowchart(null)
    }
  }, [id, getFlowchart, setCurrentFlowchart, setNodes, setEdges])

  const ready = nodes.length > 0 && nodes.every(n => n.width && n.height && !n.data.autoLayout)
  useEffect(() => {
    if (!ready) return
    const frame = requestAnimationFrame(() => fitView({ padding: 0.2, duration: 200 }))
    return () => cancelAnimationFrame(frame)
  }, [ready, fitView])
  
  // WebSocket handlers for execution updates
  useEffect(() => {
    const handleExecutionUpdate = (data: any) => {
      if (data.execution_id === executionId) {
        setExecutionStatus(data)
      }
    }
    
    const handleNodeExecution = (data: any) => {
      if (data.execution_id === executionId) {
        // Highlight current node
        setNodes(
          useFlowchartStore.getState().nodes.map((node) => ({
            ...node,
            style: {
              ...node.style,
              border: node.id === data.node_id ? '2px solid #0ea5e9' : undefined,
            },
          }))
        )
      }
    }
    
    const handleExecutionComplete = (data: any) => {
      if (data.execution_id === executionId) {
        setExecutionStatus({ ...data, status: 'completed' })
        // Clear node highlights
        setNodes(
          useFlowchartStore.getState().nodes.map((node) => ({
            ...node,
            style: { ...node.style, border: undefined },
          }))
        )
      }
    }
    
    on('execution_update', handleExecutionUpdate)
    on('node_execution', handleNodeExecution)
    on('execution_complete', handleExecutionComplete)
    
    return () => {
      off('execution_update', handleExecutionUpdate)
      off('node_execution', handleNodeExecution)
      off('execution_complete', handleExecutionComplete)
    }
  }, [executionId, on, off, setNodes])
  
  const onConnect = useCallback(
    (connection: Connection) => {
      if (!connection.source || !connection.target) return
      
      setEdges([...edges, connectedEdge(connection)])
    },
    [edges, setEdges]
  )

  const handleAddNode = useCallback((type: string, data: any) => {
    const newNode = {
      id: `${type}-${Date.now()}`,
      type,
      position: { x: 0, y: 0 },
      data: { ...data, autoLayout: true },
    }
    setNodes([...nodes, newNode])
  }, [nodes, setNodes])
  
  const handleSave = async () => {
    if (!selectedFlowchart || !currentFlowchart) return
    
    const config = serializeGraph(currentFlowchart, nodes, edges)
    await updateFlowchart(selectedFlowchart, config)
  }
  
  const handleExport = async () => {
    if (!selectedFlowchart) return
    const yamlData = await exportToYaml(selectedFlowchart)
    
    // Download file
    const blob = new Blob([yamlData], { type: 'text/yaml' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${selectedFlowchart}.yaml`
    a.click()
    URL.revokeObjectURL(url)
  }
  
  const handleImport = () => {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = '.yaml,.yml'
    input.onchange = async (e: any) => {
      const file = e.target.files[0]
      if (file) {
        const text = await file.text()
        const flowchartId = await importFromYaml(text, file.name.replace(/\.ya?ml$/, ''))
        navigate(`/flowcharts/${flowchartId}`)
      }
    }
    input.click()
  }
  
  const handleExecute = async () => {
    if (!selectedFlowchart) return
    const execId = await executeFlowchart(selectedFlowchart, {})
    setExecutionId(execId)
    emit('subscribe_execution', { execution_id: execId })
  }
  
  const handleDelete = async () => {
    if (!selectedFlowchart) return
    if (confirm('Are you sure you want to delete this flowchart?')) {
      await deleteFlowchart(selectedFlowchart)
      navigate('/flowcharts')
    }
  }
  
  return (
    <div className="flex h-full">
      {/* Flowchart list sidebar */}
      <div className="w-64 bg-gray-800 border-r border-gray-700 flex flex-col">
        <div className="p-4 border-b border-gray-700">
          <h2 className="text-lg font-semibold">Flowcharts</h2>
          <button
            onClick={() => navigate('/flowcharts/new')}
            className="mt-2 w-full flex items-center justify-center gap-2 px-3 py-2 bg-primary-600 hover:bg-primary-700 rounded-lg text-sm"
          >
            <Plus className="w-4 h-4" />
            New Flowchart
          </button>
        </div>
        
        <div className="flex-1 overflow-y-auto p-2">
          {flowcharts.map((fc) => (
            <button
              key={fc.id}
              onClick={() => navigate(`/flowcharts/${fc.id}`)}
              className={`w-full text-left px-3 py-2 rounded-lg mb-1 transition-colors ${
                selectedFlowchart === fc.id
                  ? 'bg-primary-600 text-white'
                  : 'text-gray-300 hover:bg-gray-700'
              }`}
            >
              <div className="font-medium">{fc.name}</div>
              <div className="text-xs text-gray-400">{fc.node_count} nodes</div>
            </button>
          ))}
        </div>
      </div>
      
      {/* Main editor */}
      <div className="flex-1 flex flex-col">
        {/* Toolbar */}
        <div className="bg-gray-800 border-b border-gray-700 p-3 flex items-center gap-2">
          <button
            onClick={handleSave}
            disabled={!selectedFlowchart || loading}
            className="flex items-center gap-2 px-3 py-2 bg-green-600 hover:bg-green-700 disabled:bg-gray-600 disabled:cursor-not-allowed rounded-lg text-sm"
          >
            <Save className="w-4 h-4" />
            Save
          </button>
          
          <button
            onClick={handleExecute}
            disabled={!selectedFlowchart || loading || executionStatus?.status === 'running'}
            className="flex items-center gap-2 px-3 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-600 disabled:cursor-not-allowed rounded-lg text-sm"
          >
            <Play className="w-4 h-4" />
            Execute
          </button>
          
          <div className="flex-1" />
          
          <button
            onClick={handleImport}
            className="flex items-center gap-2 px-3 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg text-sm"
          >
            <Upload className="w-4 h-4" />
            Import
          </button>
          
          <button
            onClick={handleExport}
            disabled={!selectedFlowchart}
            className="flex items-center gap-2 px-3 py-2 bg-gray-700 hover:bg-gray-600 disabled:bg-gray-800 disabled:cursor-not-allowed rounded-lg text-sm"
          >
            <Download className="w-4 h-4" />
            Export
          </button>
          
          <button
            onClick={handleDelete}
            disabled={!selectedFlowchart}
            className="flex items-center gap-2 px-3 py-2 bg-red-600 hover:bg-red-700 disabled:bg-gray-600 disabled:cursor-not-allowed rounded-lg text-sm"
          >
            <Trash2 className="w-4 h-4" />
            Delete
          </button>
          
          {executionStatus && (
            <div className="flex items-center gap-2 px-3 py-2 bg-gray-700 rounded-lg text-sm">
              {executionStatus.status === 'completed' ? (
                <CheckCircle className="w-4 h-4 text-green-400" />
              ) : executionStatus.status === 'failed' ? (
                <XCircle className="w-4 h-4 text-red-400" />
              ) : (
                <div className="w-4 h-4 border-2 border-blue-400 border-t-transparent rounded-full animate-spin" />
              )}
              <span className="capitalize">{executionStatus.status}</span>
            </div>
          )}
        </div>
        
        {error && <div role="alert" className="p-2 text-sm text-red-300">{error}</div>}
        {/* ReactFlow canvas with Node Menu */}
        <div className="flex-1 flex bg-gray-900">
          {/* Node Palette */}
          <NodeMenu onAddNode={handleAddNode} />
          
          {/* Canvas */}
          <div className="flex-1">
            {selectedFlowchart || id === 'new' ? (
              <ReactFlow
                key={selectedFlowchart || 'new-flowchart'}
                nodes={displayNodes}
                edges={displayEdges}
                onNodesChange={onNodesChange}
                onEdgesChange={onEdgesChange}
                onConnect={onConnect}
                nodeTypes={nodeTypes}
                edgeTypes={edgeTypes}
                defaultEdgeOptions={{
                  type: 'custom',
                  animated: true,
                }}
                connectionLineStyle={{ stroke: '#64748b', strokeWidth: 2 }}
                className="bg-gray-900"
              >
                <Background color="#374151" gap={16} />
                <Controls />
                <MiniMap />
              </ReactFlow>
            ) : (
              <div className="flex items-center justify-center h-full text-gray-400">
                <div className="text-center">
                  <p className="text-lg mb-2">No flowchart selected</p>
                  <p className="text-sm">Create a new flowchart or select one from the list</p>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
