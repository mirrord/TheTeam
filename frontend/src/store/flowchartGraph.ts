import type { Connection, Edge, Node } from 'reactflow'
import type { FlowchartConfig } from './flowchartStore'

export interface Route {
  from: string
  to: string
  input_key?: string
  output_key?: string
  priority?: number
  condition?: { type: string; [key: string]: unknown }
}

export interface PortData {
  type: string
  inputs?: string[]
  outputs?: string[]
  prompt?: string
  static_inputs?: Record<string, string>
}

export function inputHandle(key = 'default') {
  return key === 'default' ? 'input' : `in:${key}`
}

export function outputHandle(type: string, key = 'default') {
  if (key !== 'default') return `out:${key}`
  return type === 'prompt' || type === 'agentprompt' ? 'response' : 'output'
}

export function portKeys(data: PortData) {
  const prompt = data.type === 'prompt' || data.type === 'agentprompt'
  const variables = prompt
    ? [...new Set(Array.from((data.prompt ?? '').matchAll(/(?<!\{)\{(\w+)(?=[}.[!:])/g), m => m[1]))]
    : []
  const sourceOnly = data.type === 'chatinput' || data.type === 'fileinput'
  const inputs = sourceOnly ? [] : data.inputs ?? ['default', ...variables]
  return {
    inputs: [...new Set(inputs)],
    outputs: [...new Set(data.outputs ?? ['default'])],
    variables,
  }
}

export function edgeType(condition?: string) {
  switch (condition) {
    case 'RegexCondition':
    case 'ContextCondition':
    case 'CustomCondition': return 'conditional'
    case 'CountCondition':
    case 'LoopCondition': return 'loop'
    case 'ErrorCondition': return 'error'
    case 'SuccessCondition': return 'success'
    default: return 'default'
  }
}

export function connectedEdge(connection: Connection): Edge {
  const { source, target, sourceHandle, targetHandle } = connection
  if (!source || !target) throw new Error('A connection needs both endpoints')
  return {
    id: `${source}-${target}-${Date.now()}`,
    source, target, sourceHandle, targetHandle,
    type: 'custom',
    animated: true,
    data: {
      type: 'default',
      output_key: sourceHandle?.startsWith('out:') ? sourceHandle.slice(4) : 'default',
      input_key: targetHandle?.startsWith('in:') ? targetHandle.slice(3) : 'default',
    },
  }
}

function routes(config: FlowchartConfig): Route[] {
  if (config.edges) return config.edges
  return Object.entries(config.nodes).flatMap(([from, node]) => {
    const targets: string[] = Array.isArray(node.next) ? node.next : node.next ? [node.next] : []
    return targets.map(to => ({ from, to }))
  })
}

export function loadGraph(config: FlowchartConfig) {
  const edges: Edge[] = []
  for (const [index, route] of routes(config).entries()) {
    const { from, to, ...data } = route
    if (to === 'END' || !config.nodes[from] || !config.nodes[to]) continue
    edges.push({
      id: `edge-${from}-${to}-${index}`,
      source: from,
      target: to,
      sourceHandle: outputHandle(config.nodes[from].type ?? 'prompt', data.output_key),
      targetHandle: inputHandle(data.input_key),
      type: 'custom',
      animated: true,
      data: { ...data, type: edgeType(data.condition?.type) },
    })
  }
  const outgoing = new Set(edges.map(edge => edge.source))
  const nodes: Node[] = Object.entries(config.nodes).map(([id, node]) => {
    const { position, ...data } = node
    delete data.next
    const type = data.type ?? 'prompt'
    const isStartNode = id === config.start_node
    const isEndNode = !isStartNode && !outgoing.has(id)
    return {
      id, type,
      position: position ?? { x: 0, y: 0 },
      data: { ...data, type, label: data.label ?? id, isStartNode, isEndNode, autoLayout: !position || data.autoLayout === true },
    }
  })
  return { nodes, edges }
}

export function serializeGraph(config: FlowchartConfig, nodes: Node[], edges: Edge[]): FlowchartConfig {
  const saved: Route[] = edges.map(({ source, target, data }) => {
    const route = { ...data }
    delete route.type
    return { ...route, from: source, to: target }
  })
  const nodeConfigs = Object.fromEntries(nodes.map(node => {
    const data = { ...node.data }
    delete data.isStartNode
    delete data.isEndNode
    delete data.autoLayout
    delete data.onEdit
    return [node.id, { ...data, position: node.position }]
  }))
  // END is a control-flow sentinel, not a draggable node.
  saved.push(...routes(config).filter(e => e.to === 'END' && nodeConfigs[e.from]))
  return { ...config, nodes: nodeConfigs, edges: saved }
}

export function placeMeasuredNodes(nodes: Node[]): Node[] {
  if (!nodes.some(n => n.data.autoLayout) || nodes.some(n => !n.width || !n.height)) return nodes
  const placed = nodes.filter(n => !n.data.autoLayout)
  const gap = 100
  const column = Math.max(...nodes.map(n => n.width!)) + gap
  const row = Math.max(...nodes.map(n => n.height!)) + gap
  let slot = 0
  return nodes.map(node => {
    if (!node.data.autoLayout) return node
    let x: number, y: number
    do {
      x = 100 + (slot % 3) * column
      y = 100 + Math.floor(slot++ / 3) * row
    } while (placed.some(n =>
      x < n.position.x + n.width! + gap && x + node.width! + gap > n.position.x &&
      y < n.position.y + n.height! + gap && y + node.height! + gap > n.position.y
    ))
    const result = { ...node, position: { x, y }, data: { ...node.data, autoLayout: false } }
    placed.push(result)
    return result
  })
}
