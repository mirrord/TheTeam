import { useLayoutEffect } from 'react'
import { Handle, Position, useEdges, useNodeId, useReactFlow, useUpdateNodeInternals } from 'reactflow'
import { inputHandle, outputHandle, portKeys, PortData } from '../../store/flowchartGraph'

export function NodePorts({ data }: { data: PortData }) {
  const id = useNodeId()
  const edges = useEdges<{ input_key?: string; output_key?: string }>()
  const { setNodes } = useReactFlow()
  const updateInternals = useUpdateNodeInternals()
  const { inputs, outputs, variables } = portKeys(data)
  const connected = new Set<string>()
  for (const edge of edges) {
    if (edge.target === id) {
      const key = edge.data?.input_key ?? 'default'
      connected.add(key)
      if (!inputs.includes(key)) inputs.push(key)
    }
    if (edge.source === id) {
      const key = edge.data?.output_key ?? 'default'
      if (!outputs.includes(key)) outputs.push(key)
    }
  }
  const rows = [...new Set([...inputs, ...variables])]
  const geometry = JSON.stringify([rows, inputs, outputs])
  useLayoutEffect(() => {
    if (id) updateInternals(id)
  }, [id, geometry, updateInternals])

  function changeValue(key: string, value: string) {
    setNodes(nodes => nodes.map(node => {
      if (node.id !== id) return node
      const values = { ...node.data.static_inputs, [key]: value }
      if (!value) delete values[key]
      return { ...node, data: { ...node.data, static_inputs: values } }
    }))
  }

  const prompt = data.type === 'prompt' || data.type === 'agentprompt'
  return (
    <div className="-mx-4 mt-2 text-xs">
      {rows.map(key => {
        const wired = connected.has(key)
        const isPort = inputs.includes(key)
        const editable = prompt && (variables.includes(key) || key !== 'default' || data.static_inputs?.[key] !== undefined)
        return (
          <div key={key} className="relative flex items-center gap-2 min-h-10 px-4">
            {isPort && (
              <Handle type="target" position={Position.Left} id={inputHandle(key)}
                className="node-port" title={`Input: ${key}`} />
            )}
            <span className="pointer-events-none text-blue-300 font-mono truncate max-w-[140px]" title={key}>
              {key}
            </span>
            {wired ? (
              <span className="pointer-events-none text-gray-400">Connected</span>
            ) : editable && (
              <input
                type="text"
                aria-label={`Static value for ${key}`}
                placeholder="static value"
                value={data.static_inputs?.[key] ?? ''}
                onChange={e => changeValue(key, e.target.value)}
                className="nodrag nopan flex-1 w-24 min-w-0 bg-gray-700 border border-gray-600 rounded px-1.5 py-1 text-gray-200 focus:border-blue-500"
              />
            )}
          </div>
        )
      })}
      {outputs.map(key => (
        <div key={key} className="relative flex items-center justify-end min-h-10 px-4">
          <span className="pointer-events-none text-emerald-300 font-mono truncate max-w-[200px]">
            {key === 'default' ? outputHandle(data.type) : key}
          </span>
          <Handle type="source" position={Position.Right} id={outputHandle(data.type, key)}
            className="node-port" title={`Output: ${key}`} />
        </div>
      ))}
    </div>
  )
}
