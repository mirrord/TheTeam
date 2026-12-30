# TheTeam

TheTeam is a local-first LLM agent coordination and development suite. It includes:
- **pithos**: An agentic LLM interaction framework for managing models, contexts, and flowchart-driven workflows
- **TheTeam**: Modern web interface for agent coordination, drag-and-drop flowchart interaction, and real-time workflow execution
- **Talos**: Local-first AI assistant with shell, voice (wake-word speech-to-speech), and Telegram bot interfaces — all powered by pithos

[![PyPI - Version](https://img.shields.io/pypi/v/theteam.svg)](https://pypi.org/project/theteam)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/theteam.svg)](https://pypi.org/project/theteam)

-----

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Features](#features)
- [Testing](#testing)
- [CLI Commands](#cli-commands)
- [Talos](#talos)
- [License](#license)

## Installation

### From Source (Development)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mirrord/theteam.git
   cd theteam
   ```

2. **Create and activate virtual environment:**
   
   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   
   **Linux/macOS:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install the package:**
   ```bash
   pip install -e .
   ```

4. **Install test dependencies (optional):**
   ```bash
   pip install -e ".[test]"
   ```

5. **Install Talos interfaces (optional):**

   Talos provides shell, voice, and Telegram bot interfaces built on pithos.
   The voice interface requires heavy ML dependencies (`torch`, `whisper`, `kokoro-onnx`):

   ```bash
   pip install -e ".[talos]"    # all Talos interfaces (voice, telegram, shell)
   ```

   See [docs/TALOS.md](docs/TALOS.md) for a full breakdown of what each interface needs.

6. **Install optional LLM backends (optional):**

   The default install talks to a running [Ollama](https://ollama.ai) server.
   You can also stream from a running [llama.cpp](https://github.com/ggml-org/llama.cpp)
   server (`llama-server`) with **no extra packages** — just point
   `LlamacppAgent` at its `base_url`:

   ```python
   from pithos.agent.llamacpp_agent import LlamacppAgent

   agent = LlamacppAgent(default_model="qwen3", base_url="http://127.0.0.1:8080")
   for tok in agent.stream("Hello"):
       print(tok, end="")
   ```

   Two additional in-process backends are available behind extras:

   ```bash
   pip install -e ".[llamacpp]"    # In-process GGUF inference via llama-cpp-python
   pip install -e ".[exllamav2]"   # Quantized GPU inference via ExLlamaV2
   ```

   Each backend's class is imported from its own submodule:

   ```python
   from pithos.agent import OllamaAgent                       # default
   from pithos.agent.llamacpp_agent import LlamacppAgent       # server mode, or extras: [llamacpp]
   from pithos.agent.exl_agent import EXLAgent                 # extras: [exllamav2]
   ```

   `LlamacppAgent` in server mode needs no extra packages. In-process
   mode (and `EXLAgent`) raise `ImportError` with installation guidance
   when their backend package is missing. See
   [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#llamacppagent-server-mode)
   for server-mode options (reasoning models, sampling params, API keys).

### From PyPI (Coming Soon)

```bash
pip install theteam
```

## Quick Start

### Interactive Demo

Run the interactive demo to chat with an LLM agent:

```bash
pithos-demo
```

This provides a simple interface to:
- Chat with a default model (glm-4.7-flash:latest)
- Select from registered agent configurations
- Use flowcharts to guide agent reasoning

### Chat with an Agent

```bash
pithos-agent chat glm-4.7-flash:latest
```

Or use a registered agent config:

```bash
pithos-agent chat llama-structured-reflect
```

With a flowchart:

```bash
pithos-agent chat glm-4.7-flash:latest --flowchart simple_reflect
```

## Features

### pithos Framework

- **Agent Management**: Create, configure, and manage LLM agents
- **Context Management**: Multiple contexts per agent with copy/share capabilities
- **Chain-of-Thought Reasoning**: Attach inference flowcharts to agents for structured reasoning (e.g., Generate → Reflect → Refine) on every response
- **Flowchart Execution**: Guide agent reasoning through configurable flowcharts
- **Message-Based Routing**: Advanced data flow with explicit message passing between nodes
- **Tool Calling**: Enable agents to execute CLI commands dynamically
- **Web Research Tool**: Subagent-driven web crawler (`web-research`) restricted to a configurable domain whitelist, with deduplicated excerpt storage and a cited summary report
- **News Research Tool**: Recent-news collector (`research-news`) that derives search terms with a small model, scrapes recent (configurable age) articles from whitelisted domains/RSS feeds into the knowledge base, and summarises + relevance-judges each article via a subagent
- **Craft Analysis Tool**: Creative-writing craft analyzer (`craft-notes`) that ingests a story (text, file, or directory of files) and produces prescriptive how-to notes across characterization, scene construction, themes, prose style, dialogue, and plot structure, persisted to the knowledge base
- **Craft Writing Tool**: Subagent-driven story writer (`craft-write`) that retrieves craft notes from the knowledge base and drives a 3-stage outline → per-section draft → revision pipeline to write a short story from freeform direction
- **Coding Harness Tool**: Subagent-driven coding harness (`code`) — a single coding agent that plans, edits files, runs tests, and self-corrects in a tight query → act → observe loop, confined to a workspace root (reuses the CLI safety checks and root-jailed file-edit/git actions). See [docs/CODING_HARNESS.md](docs/CODING_HARNESS.md)
- **Text-to-Image Tool**: Generate images from text prompts with a local model (`prompt2image`). Pluggable backends: Automatic1111/Forge HTTP API, ComfyUI node-graph API, or in-process Hugging Face `diffusers`
- **Conditions**: Define conditional logic for flowchart branching
- **Configuration**: YAML-based configuration for agents, flowcharts, and conditions
- **Serialization**: Save and load agent states, contexts, and flowcharts
- **Memory System**: Vector database for persistent knowledge storage and retrieval
- **Conversation History**: Persistent per-agent conversation logging with full-text and semantic (RAG) search
- **Automatic Context Compaction**: Summarise and archive old messages when history grows too large, keeping the context window manageable
- **Automatic Memory Recall**: Surface relevant past memories via RAG before each response, without manual retrieval calls
- **Structured Logging**: Runtime diagnostics via Python's `logging` module throughout all library modules

### Talos

Talos is a local-first AI assistant built on pithos. It provides three ready-to-use interfaces, all sharing the same configurable agent.

- **Shell Interface**: Interactive stdin/stdout chat with no extra dependencies
- **Voice Interface**: Always-on wake-word assistant — Whisper STT detects the wake word, pithos generates the reply, Kokoro-ONNX TTS speaks it
- **Telegram Bot**: Per-user persistent contexts on a shared pithos agent
- **Setup Wizard**: Guided first-run wizard creates `~/.talos/config.yaml` interactively
- **Rich Configuration**: YAML-based config for agent, voice, and Telegram settings with sensible defaults

See [docs/TALOS.md](docs/TALOS.md) for full documentation.

### Conversation History

pithos persists every message exchanged between an agent and users, enabling later retrieval by **full-text search** (SQLite FTS5, always available) or **semantic/RAG search** (ChromaDB, when installed). Messages can be annotated with arbitrary string tags for filtered retrieval.

```python
from pithos import OllamaAgent

agent = OllamaAgent("glm-4.7-flash")
agent.enable_history("./data/conversations")

response = agent.send("Fix the authentication error")
agent.tag_current_message(["important", "bug-fix"])

# Later: search across stored history
results = agent.search_history("authentication error", tags=["important"])
for r in results:
    print(f"[{r.match_type}] {r.message.role}: {r.message.content}")
```

**Features:**
- SQLite FTS5 full-text search (no extra dependencies)
- Optional ChromaDB semantic/vector search (falls back gracefully when unavailable)
- Tag messages for filtered retrieval (`important`, `bug-fix`, etc.)
- Search within current session or across all sessions for an agent
- Configurable persist directory; sessions identified by UUID

### Memory System

pithos includes a vector database-based memory system for building persistent knowledge bases organized by categories. Agents can store and retrieve information across conversations, enabling them to build domain knowledge over time.

**Features:**
- Vector database using ChromaDB for semantic search
- Organize knowledge into categories (like individual RAG databases)
- Store and retrieve with relevance scoring
- Persistent local storage
- Export/import for backup and migration
- Metadata filtering for precise queries
- **Automatic context compaction**: summarise old messages into an archived note when the history threshold is reached
- **Automatic memory recall**: retrieve relevant stored knowledge via RAG and inject it before each agent response

**Quick Start:**

```python
from pithos import OllamaAgent, ConfigManager

# Create agent and enable memory
config_manager = ConfigManager()
agent = OllamaAgent("glm-4.7-flash")
agent.enable_memory(config_manager)

# Agent can now use memory operations
agent.send("Remember that Python was created by Guido van Rossum")
# Agent: {"name": "memory", "arguments": {"operation": "store", "category": "facts", "content": "Python was created by Guido van Rossum"}}

agent.send("Who created Python?")
# Agent: {"name": "memory", "arguments": {"operation": "retrieve", "category": "facts", "query": "Python creator"}}
# System provides stored knowledge
# Agent responds with the answer
```

**Automatic Context Compaction:**

```python
from pithos.agent.compaction import CompactionConfig

agent.enable_compaction(CompactionConfig(
    threshold=20,  # compact when history reaches 20 messages
    keep_last=6,   # preserve the 6 most-recent messages
))
# Old messages are automatically summarised and replaced
```

**Automatic Memory Recall:**

```python
from pithos.agent.recall import RecallConfig

agent.enable_memory(config_manager)
agent.enable_recall(RecallConfig(
    sources=["memory", "history"],
    n_results=5,
))
# Relevant memories are injected before every response, automatically
```

**CLI Usage:**

```bash
# Store knowledge
pithos-memory store facts "Python is a high-level language"

# Retrieve knowledge
pithos-memory retrieve facts "What is Python?"

# List categories
pithos-memory list

# Get category info
pithos-memory info facts

# Export/import for backup
pithos-memory export facts backup.json
pithos-memory import backup.json
```

**Memory Operations** (unified JSON tool-call format):
- `{"name": "memory", "arguments": {"operation": "store", "category": "...", "content": "..."}}` - Store knowledge
- `{"name": "memory", "arguments": {"operation": "retrieve", "category": "...", "query": "..."}}` - Search for relevant knowledge

**Use Cases:**
- Build domain knowledge bases
- Remember user preferences and context
- Cache frequently accessed information
- Create searchable code snippet libraries
- Store conversation history semantically

**See:** [Memory Tool Guide](docs/MEMORY.md) for detailed documentation, including the [Automatic Context Compaction](docs/MEMORY.md#automatic-context-compaction) and [Automatic Memory Recall](docs/MEMORY.md#automatic-memory-recall) sections.

### Database Management

pithos includes comprehensive database management tools for storing, searching, and managing flowcharts, conversation history, and knowledge bases.

**Features:**
- **Flowchart Database**: Persistent storage for flowcharts with metadata (tags, notes, descriptions)
- **Universal Search**: Search across all databases (memory, history, flowcharts) simultaneously
- **Exact Text Search**: Find specific text in any database
- **Semantic Search**: ChromaDB-powered semantic search across all data
- **Database Clearing**: Clear individual or all databases with confirmation
- **Import/Export**: YAML import/export for flowcharts
- **Tag Management**: Organize flowcharts with flexible tagging system
- **Notes & Metadata**: Add freetext notes and rich metadata to flowcharts

**Quick Start:**

```python
from pithos.database_manager import DatabaseManager
from pithos.flowchart_store import FlowchartStore

# Initialize database manager
db_manager = DatabaseManager()

# Search across all databases
results = db_manager.search_all("authentication", semantic=True)
for db_name, db_results in results.items():
    print(f"{db_name}: {len(db_results)} results")

# Store flowchart with metadata
flowchart_store = FlowchartStore()
flowchart_id = flowchart_store.store_flowchart(
    name="Auth Flow",
    config={"nodes": {...}, "edges": [...]},
    description="User authentication workflow",
    notes="Updated for OAuth2 support",
    tags=["auth", "production", "v2.0"]
)

# Search flowcharts
results = flowchart_store.search("authentication", semantic=True)
for result in results:
    print(f"{result.flowchart.name}: {result.relevance_score:.2f}")

# Clear databases (with confirmation)
db_manager.clear_all(confirm=True)
```

**CLI Usage:**

```bash
# Database management
pithos-database info                         # Show database info
pithos-database search "authentication"       # Search all databases
pithos-database search "keyword" --exact      # Exact text search
pithos-database clear all --confirm           # Clear all databases

# Flowchart management
pithos-flowcharts list                        # List all flowcharts
pithos-flowcharts list --tags production      # Filter by tags
pithos-flowcharts search "user login"         # Search flowcharts
pithos-flowcharts import config.yaml          # Import from YAML
pithos-flowcharts export fc_123 output.yaml   # Export to YAML
pithos-flowcharts add-tags fc_123 "tag1,tag2" # Add tags
pithos-flowcharts notes fc_123 "New notes"    # Update notes
```

**Web API:**

```bash
# Universal search
POST /api/database/search
{"query": "authentication", "semantic": true}

# Flowchart operations
GET  /api/database/flowcharts
POST /api/database/flowcharts
GET  /api/database/flowcharts/{id}
PUT  /api/database/flowcharts/{id}
DELETE /api/database/flowcharts/{id}
POST /api/database/flowcharts/search

# Clear databases
POST /api/database/clear/{database}
{"confirm": true}
```

**See:** [Database Management Guide](docs/DATABASE.md) for detailed documentation.

### Message-Based Routing

pithos uses **message-based routing** as the default execution model. Nodes communicate by passing explicit messages, enabling sophisticated data flow patterns.

**Features:**
- Nodes produce messages as output instead of modifying shared state
- Messages routed separately along edges to target nodes
- Nodes wait for all required inputs before executing
- Support for merge/join patterns with multiple inputs
- Explicit data dependencies and provenance tracking

**Quick Start:**

```python
from pithos import Flowchart, ConfigManager, AlwaysCondition

config_manager = ConfigManager()
flow = Flowchart(config_manager)

# Add nodes with explicit inputs/outputs
flow.add_node("start", type="prompt", 
              prompt="Start: {default}",
              inputs=["default"], 
              outputs=["default"])

flow.add_node("process", type="prompt",
              prompt="Process {input1} and {input2}",
              inputs=["input1", "input2"],  # Requires both inputs
              outputs=["result"])

# Add edges with message routing
flow.add_edge("start", "process", AlwaysCondition,
              output_key="default", input_key="input1")

# Run flowchart (message-based routing is the default)
result = flow.run_message_based(initial_data="Hello")
print(f"Steps: {result['steps']}, Messages: {len(result['messages'])}")
```
```

**Patterns:**
- **Linear Pipeline**: Sequential processing with explicit data flow
- **Merge/Join**: Multiple inputs converging to single node
- **Conditional Branching**: Route messages based on content
- **Fan-out**: Single source to multiple targets

**See:** [Message Routing Guide](docs/MESSAGE_ROUTING.md) for detailed documentation.

### Input and Output Nodes

pithos flowcharts now support dedicated **Input and Output nodes** for handling data flow into and out of flowcharts. Every flowchart requires at least one input node and one output node.

**Features:**
- **ChatInputNode**: Interactive user input via chat interface (default)
- **ChatOutputNode**: Display results to users via chat (default)
- **FileInputNode**: Read data from files with dynamic paths
- **FileOutputNode**: Write results to files (write or append mode)
- **Automatic insertion**: Missing I/O nodes are added automatically
- **Template support**: Use `{placeholders}` in paths and formatting

**Quick Start:**

```python
from pithos import Flowchart, ConfigManager

config_manager = ConfigManager()

# Flowchart with explicit I/O nodes
flowchart_data = {
    "nodes": {
        "file_in": {
            "type": "fileinput",
            "file_path": "data/input.txt",
            "save_to": "content"
        },
        "analyze": {
            "type": "prompt",
            "prompt": "Analyze: {content}"
        },
        "file_out": {
            "type": "fileoutput",
            "file_path": "data/output.txt",
            "source": "current_input"
        }
    },
    "edges": [
        {"from": "file_in", "to": "analyze"},
        {"from": "analyze", "to": "file_out"}
    ],
    "start_node": "file_in"
}

flowchart = Flowchart.from_dict(flowchart_data, config_manager)
```

**Automatic I/O Insertion:**

If you don't specify I/O nodes, they're added automatically:

```yaml
# Simple flowchart without explicit I/O
nodes:
  process:
    type: prompt
    prompt: "Process: {current_input}"
```

Becomes:

```yaml
# With automatic I/O nodes
nodes:
  __auto_chat_input__:
    type: chatinput
  process:
    type: prompt
    prompt: "Process: {current_input}"
  __auto_chat_output__:
    type: chatoutput
```

**See:** [Flowchart Guide](docs/FLOWCHARTS.md) for detailed I/O node documentation.

### Tool Calling

pithos agents can execute command-line tools to interact with the system. Tools are discovered from the system PATH and filtered via configuration.

**Features:**
- Dynamic CLI tool discovery from system PATH
- Configurable include/exclude lists for security
- Automatic description extraction from `--help` output
- Timeout and output size limits
- Integration with agent conversations and flowcharts

**Quick Start:**

```python
from pithos import OllamaAgent, ConfigManager

# Create agent and enable tools
config_manager = ConfigManager()
agent = OllamaAgent("glm-4.7-flash")
agent.enable_tools(config_manager)

# Agent can now use tools in responses
response = agent.send("What version of Python is installed?")
# Agent responds with a JSON tool call:
#   {"name": "run", "arguments": {"command": "python --version"}}
# Tool executes automatically and result is added to conversation
```

**CLI Usage:**

```bash
# List available tools
pithos-tools list

# Show tool details
pithos-tools show python

# Test tool execution
pithos-tools test python --version

# Refresh tool cache
pithos-tools refresh
```

**Configuration:**

Tools are configured in `configs/tools/tool_config.yaml`:

```yaml
# Tool filtering mode: 'include', 'exclude', or 'all'
mode: include

# List of allowed tools
include:
  - python
  - git
  - curl
  
# List of forbidden tools
exclude:
  - rm
  - del
  - shutdown

# Manual tool descriptions
descriptions:
  python: "Python interpreter for running scripts"
  git: "Version control system"
```

**Flowchart Integration:**

Use `ToolCallNode` in flowcharts for explicit tool execution:

```yaml
nodes:
  CheckPython:
    type: toolcall
    command: "python --version"
    save_to: "python_version"
    error_handling: "continue"
  
  AnalyzeVersion:
    type: prompt
    prompt: "Python version: {python_version[stdout]}"
```

**Security:**
- Only whitelisted tools can be executed
- Configurable timeouts prevent hanging (individual tools can opt out via `no_timeout` in `tool_config.yaml`)
- Output size limits prevent memory exhaustion
- Command injection protection via subprocess

### Core Components

- **OllamaAgent**: Local LLM agent using Ollama
- **Flowchart**: Graph-based workflow execution engine
- **FlowNode**: Customizable nodes for prompts and custom logic
- **Conditions**: Configurable conditions (Always, Count, Regex, Custom)
- **ConfigManager**: Centralized configuration management

## Testing

All tests use pytest and are located in the `tests/` directory.

### Run All Tests

```bash
pytest
```

### Run Tests with Coverage

```bash
pytest --cov=pithos --cov-report=html
```

### Run Specific Test Module

```bash
pytest tests/test_agent.py -v
```

### Test Statistics

- **748 tests** covering all core modules
- All tests passing
- Comprehensive coverage of:
  - Agent context management (copy vs share)
  - Flowchart execution and branching
  - Configuration loading/saving
  - Conversation history storage and search
  - Edge cases and error handling

## CLI Commands

### pithos-demo

Interactive demo for exploring pithos capabilities.

```bash
pithos-demo
```

### pithos-agent

Agent management and interactive chat.

```bash
# Chat with an agent
pithos-agent chat <agent_config>

# Register an agent configuration
pithos-agent register <config_file> --name <name>
```

### pithos-config

List and manage configurations.

```bash
pithos-config
```

Displays:
- Registered namespaces
- Registered agents
- Registered conditions
- Registered flowcharts

### pithos-conditions

Condition management CLI.

```bash
# Register a condition
pithos-conditions register <config_file> --name <name>

# Show a condition
pithos-conditions show <condition_name>

# Test a condition
pithos-conditions test <condition_name> <test_string>
```

### pithos-tools

Tool calling management CLI.

```bash
# List available tools
pithos-tools list

# Show tool details
pithos-tools show <tool_name>

# Test tool execution
pithos-tools test <tool_name> <args>

# Refresh tool cache
pithos-tools refresh
```

### pithos-research

Subagent-driven web research CLI. Requires the optional `web` extra: `pip install -e ".[web]"`.

```bash
# Ask a question; results constrained to the configured domain whitelist
pithos-research "What are the major changes in HTTP/3?"

# Override whitelisted domains for this run
pithos-research "Difference between SSE and WebSockets" \
    --domains developer.mozilla.org --domains en.wikipedia.org

# Seed the crawl with specific URLs
pithos-research "Trafilatura extraction pipeline" \
    --seed-url https://github.com/adbar/trafilatura

# Machine-readable JSON output (summary + sources + stats)
pithos-research "Python GIL removal status" --json
```

See [docs/WEB_RESEARCH.md](docs/WEB_RESEARCH.md) for architecture, configuration,
and the in-flowchart `webresearch` node.

### pithos-research-news

Recent-news research CLI. Requires the optional `web` extra: `pip install -e ".[web]"`.

```bash
# Collect recent articles relevant to a topic from the configured whitelist
pithos-research-news "recent advances in cache quantization"

# Restrict the age window and domains for this run
pithos-research-news "new transformer architectures" \
    --recency-days 7 --domains arxiv.org

# Override the RSS/Atom feeds used for discovery
pithos-research-news "open-source LLM releases" \
    --feed https://huggingface.co/blog/feed.xml

# Machine-readable JSON output (terms + relevant articles + stats)
pithos-research-news "diffusion model efficiency" --json
```

A small model derives technical search terms, a scraper downloads recent
articles (RSS/Atom feeds first, search fallback otherwise) into the knowledge
base, and a subagent summarises and relevance-judges each one. Relevant
articles are collected into a Markdown document under `data/research/news/`.
See [docs/NEWS_RESEARCH.md](docs/NEWS_RESEARCH.md) for architecture,
configuration, and the in-flowchart `researchnews` node.

### pithos-craft-notes

Creative-writing craft analysis CLI. No optional dependencies required.

```bash
# Analyze a single story file
pithos-craft-notes story.txt

# Analyze a directory of story files, limited to specific dimensions
pithos-craft-notes --roots ./data/research/stories --dimension dialogue

# Analyze raw text directly
pithos-craft-notes --text "Once upon a time, a knight faced a dragon."

# Machine-readable JSON output (notes by dimension + stats)
pithos-craft-notes story.txt --json
```

A subagent analyzes the story across six craft dimensions (characterization,
scene construction, themes, prose style and voice, dialogue, plot structure
and pacing) and produces prescriptive how-to notes grounded in short evidence
quotes, persisted to the knowledge base and collected into a Markdown document
under `data/research/craft/`. See [docs/CRAFT_ANALYSIS.md](docs/CRAFT_ANALYSIS.md)
for architecture, configuration, and the in-flowchart `craftnotes` node.

### pithos-craft-write

Subagent-driven story-writing CLI. No optional dependencies required.

```bash
# Write a story from a direction
pithos-craft-write "a heist gone wrong, melancholy tone"

# Guide genre/tone and give an explicit title
pithos-craft-write --title "The Last Job" --genre thriller --tone tense "a heist gone wrong"

# Restrict retrieved notes to one previously analyzed story
pithos-craft-write --source-title "Some Analyzed Story" --json "a quiet reunion"

# Skip the revision pass and target a shorter story
pithos-craft-write --no-revise --words 800 "a quiet reunion"
```

A subagent retrieves craft notes previously produced by `pithos-craft-notes`
from the knowledge base and drives a 3-stage pipeline (outline → per-section
draft → optional revision) to write a short story guided by them. The
finished story is persisted to the knowledge base and collected into a
Markdown document under `data/research/stories/`. See
[docs/CRAFT_WRITING.md](docs/CRAFT_WRITING.md) for architecture,
configuration, and the in-flowchart `craftwrite` node.

### pithos-code

Run a coding task through the agentic harness: a single coding agent that
plans, edits files, runs tests, and self-corrects in a workspace-jailed loop.
No optional dependencies required.

```bash
# Run a task in the current directory
pithos-code "fix the failing test in tests/test_foo.py"

# Confine the agent to a specific workspace root
pithos-code --root ./myrepo "add a --verbose flag to the CLI"

# Cap the number of agent steps and emit JSON
pithos-code --json --steps 20 "refactor utils.py into smaller modules"
```

The agent emits `run` / `edit` / `submit` JSON tool calls each step; the harness
executes them against a workspace-jailed tool registry (CLI safety checks +
root-confined file-edit/git actions) and feeds truncated observations back
until the agent submits or a limit is reached. A run trajectory is written to
`data/coding/`. See [docs/CODING_HARNESS.md](docs/CODING_HARNESS.md) for
architecture, configuration, and safety details.

### pithos-prompt2image

Generate an image from a text prompt with a local model. Requires at least one
backend: `pip install -e ".[web]"` (http/comfyui) or `pip install -e ".[image]"`
(diffusers).

```bash
# Basic generation (uses backend/settings from prompt2image_config.yaml)
pithos-prompt2image "a red fox in a snowy forest"

# Override backend and steps for this run
pithos-prompt2image --backend comfyui --steps 20 "a glowing crystal cave"

# Custom output directory and fixed seed
pithos-prompt2image --output-dir /tmp/imgs --seed 42 "a futuristic cityscape"
```

See [docs/TEXT2IMAGE.md](docs/TEXT2IMAGE.md) for backends, configuration, and usage.

### pithos-memory

Memory system management CLI for vector database knowledge storage.

```bash
# Store knowledge in a category
pithos-memory store <category> <content>

# Retrieve relevant knowledge
pithos-memory retrieve <category> <query> [--limit N]

# List all categories
pithos-memory list

# Get category information
pithos-memory info <category>

# Delete a specific entry
pithos-memory delete <category> <entry_id>

# Export category to JSON
pithos-memory export <category> <output_file>

# Import category from JSON
pithos-memory import <input_file> [--category <name>]
```

**Examples:**
```bash
# Store a fact
pithos-memory store python "Python uses significant whitespace"

# Search for information
pithos-memory retrieve python "What is Python's syntax?"

# Backup a category
pithos-memory export python python_knowledge.json
```

**See [MEMORY.md](docs/MEMORY.md) for detailed documentation.**

### pithos-database

Unified database management CLI for all pithos databases.

```bash
# Show database information
pithos-database info

# Clear specific database (requires --confirm)
pithos-database clear memory --confirm
pithos-database clear history --confirm
pithos-database clear flowcharts --confirm

# Clear all databases (requires --confirm)
pithos-database clear all --confirm

# Search across all databases
pithos-database search "authentication"

# Exact text search
pithos-database search "specific_keyword" --exact

# Limit results
pithos-database search "machine learning" --limit 20
```

**See [DATABASE.md](docs/DATABASE.md) for detailed documentation.**

### pithos-flowcharts

Flowchart database management CLI for persistent flowchart storage.

```bash
# Import flowchart from YAML
pithos-flowcharts import config.yaml

# Import with specific ID
pithos-flowcharts import config.yaml --id custom_id

# Export flowchart to YAML
pithos-flowcharts export fc_123 output.yaml

# List flowcharts
pithos-flowcharts list
pithos-flowcharts list --tags production,critical
pithos-flowcharts list --limit 10

# Get flowchart details
pithos-flowcharts get fc_123

# Search flowcharts
pithos-flowcharts search "authentication"
pithos-flowcharts search "user login" --exact
pithos-flowcharts search "payment" --tags production --limit 5

# Manage tags
pithos-flowcharts tags                           # List all tags
pithos-flowcharts add-tags fc_123 "new,another"  # Add tags

# Update notes
pithos-flowcharts notes fc_123 "Updated implementation notes"

# Delete flowchart
pithos-flowcharts delete fc_123

# Clear all flowcharts (requires --confirm)
pithos-flowcharts clear --confirm
```

**Examples:**
```bash
# Import a flowchart with metadata
pithos-flowcharts import auth_flow.yaml --id auth_v1

# Search for authentication-related flowcharts in production
pithos-flowcharts search "auth" --tags production

# Export flowchart for backup
pithos-flowcharts export auth_v1 backups/auth_flow_backup.yaml

# Update flowchart notes
pithos-flowcharts notes auth_v1 "Added OAuth2 support on 2024-03-26"
```

**See [DATABASE.md](docs/DATABASE.md) for detailed documentation.**

### pithos-eval

Evaluate agents, teams and flowcharts on built-in, local or downloaded
datasets. Runs isolate conversations by default and produce per-dataset
JSON and CSV results as well as an overall C.L.A.S.S. report.

```bash
# Show available task suites
pithos-eval list-suites

# List YAML configs under configs/eval/
pithos-eval list-configs

# Run three built-in cases on Qwen3.8-27B served by llama.cpp on port 8080
pithos-eval run --config configs/eval/example.yaml

# Check instruction following, simulated tool choices, and multi-turn recall
pithos-eval run --model Qwen3.8-27B-UD-Q3_K_XL --base-url http://127.0.0.1:8080 --suite capabilities --offline

# Optional: download and standardize public test splits once
python -m pip install -e ".[eval]"
pithos-eval datasets install mmlu arc-challenge gsm8k
pithos-eval run --model Qwen3.8-27B-UD-Q3_K_XL --provider llamacpp --base-url http://127.0.0.1:8080 --suite reasoning --sample-size 5 --seed 42 --offline

# Regenerate reports from the run directory printed by the CLI
pithos-eval report --run-dir "<run-directory>"
```

In the WebGUI, use **Development → Benchmarks → New Benchmark → Quick Run**
to choose a model, install and preview datasets, run seeded samples and
export per-dataset results. See the [evaluation guide](docs/EVALUATION.md#webgui).

Built-in datasets ship under `src/pithos/eval/datasets/builtins/`:
`linguistic_basic` (multi-choice), `tool_use_basic`,
`memory_recall_basic`, `self_reflection_basic`.

**See [docs/EVALUATION.md](docs/EVALUATION.md) for full documentation.**

### talos

Local-first AI assistant with shell, voice, and Telegram interfaces.

```bash
# First run — launches the setup wizard then starts the shell
talos shell

# Wake-word voice assistant (speech-to-speech)
talos voice

# Telegram bot
talos telegram

# Re-run the setup wizard
talos --reconfigure

# Run wizard only (no interface started)
talos config

# Test microphone input
talos mic-test

# Stream every flowchart's node activity to a trace file
talos --trace-flowcharts shell
```

Requires `pip install -e ".[talos]"` for the voice and Telegram interfaces.

**See [docs/TALOS.md](docs/TALOS.md) for full documentation.**

## Talos

Talos is a local-first AI assistant built on pithos. Run `talos shell` for an instant interactive chat, `talos voice` for a wake-word speech-to-speech assistant, or `talos telegram` to host a Telegram bot. All three interfaces share a single `~/.talos/config.yaml` created by the guided setup wizard on first run.

**Quick start:**

```bash
pip install -e ".[talos]"   # installs voice + telegram deps
talos shell                 # wizard runs if config doesn't exist yet
```

**Interfaces:**

| Command | Description |
|---------|-------------|
| `talos shell` | Interactive terminal chat (no extra deps) |
| `talos voice` | Always-on wake-word assistant (Whisper STT + Kokoro TTS) |
| `talos telegram` | Telegram bot with per-user persistent contexts |

**See [docs/TALOS.md](docs/TALOS.md) for full documentation.**

## Configuration

Configurations are stored as YAML files in the `configs/` directory:

```
configs/
  agents/          # Agent configurations
  flowcharts/      # Flowchart definitions
  conditions/      # Custom conditions (optional)
```

### Example Agent Config

```yaml
# configs/agents/my-agent.yaml
model: glm-4.7-flash:latest
system_prompt: "You are a helpful assistant."
```

### Example Flowchart Config

```yaml
# configs/flowcharts/simple.yaml
start_node: prompt1
nodes:
  prompt1:
    type: prompt
    prompt: "What is your question?"
    extraction:
      answer: ".*"
  prompt2:
    type: prompt
    prompt: "Follow-up: {answer}"
edges:
  - from: prompt1
    to: prompt2
    condition:
      type: always
```

## Web Interface (TheTeam)

TheTeam provides a modern web interface for managing agents, creating flowcharts visually, and interacting with LLMs in real-time.

The **Development** tab contains the existing workspace. **Coding Harness**,
**Story Writer**, **Web Researcher**, and **Image Generator** have dedicated
run pages. Switch tabs or refresh to reconnect to a run while the server
is running. See [WebGUI apps](docs/WEB_INTERFACE.md#webgui-apps) for run
controls, approvals, and how to promote another agent or flowchart.

### Features

- **Visual Flowchart Editor**: Connect named input and output ports, set static prompt defaults, and save routing changes in the [ReactFlow editor](docs/WEB_INTERFACE.md#flowchart-editor).
  - Create and edit workflows visually with modern node styling
  - 5 edge types with color coding (default, conditional, loop, error, success)
  - Real-time execution visualization with node highlighting
  - Import/export YAML configurations
  - Live node output inspection
  - Edit buttons on nodes (visible on hover)
  - Variable name display on hover next to connection points
  - Interactive edge type switching by clicking edge labels

- **Chat Interface**: Real-time conversations with agents
  - Multiple conversation management
  - Dynamic agent switching mid-conversation
  - Base Model mode for direct model access without agent configuration
  - Persistent conversation history
  - WebSocket-based real-time streaming responses

- **Agent Configuration**: Comprehensive agent management
  - Create and edit agents with full parameter control in the UI
  - Configure all generation parameters (temperature, max tokens, top k, top p, repeat penalty)
  - Multi-select tool assignment interface
  - Chain-of-thought flowchart selection
  - Tool auto-loop and iteration settings
  - Memory system enable/disable
  - Test agents with sample prompts
  - Save configurations persistently to file or runtime

- **Robust Networking**: Production-ready WebSocket implementation
  - Automatic reconnection with exponential backoff
  - Connection health monitoring with ping/pong
  - Seamless error recovery
  - Real-time state synchronization

### Starting the Web Server

TheTeam provides multiple ways to start the web interface:

#### Option 1: WebGUI Mode (Recommended for Development)

Start both backend and frontend with a single command:

```bash
theteam webgui
```

This will:
- ✅ Start the backend server at `http://localhost:5000`
- ✅ Start the frontend dev server at `http://localhost:3000` (with hot-reload)
- ✅ Display live status updates for both processes (refreshes every 5 seconds)
- ✅ Handle Ctrl+C gracefully to shut down both processes

The status display automatically refreshes in place, showing only the current status to keep your terminal clean.

**Debug Mode:** Enable verbose error output and detailed process information:

```bash
theteam webgui --debug
```

In debug mode, you'll see:
- Command line arguments for both processes
- Process IDs (PIDs)
- Full tracebacks for any errors
- All output from both backend and frontend (not just important messages)
- Exit codes and remaining output when processes fail
- Status updates will accumulate (not refresh in place) for easier debugging

**Note:** Press Ctrl+C once to initiate graceful shutdown, or twice to force stop.

#### Option 2: Backend Server Only

Run just the backend server (requires frontend to be built):

```bash
# Start with default settings
theteam server

# Or with custom settings
theteam server --host 127.0.0.1 --port 5000 --debug
```

#### Option 3: Legacy Command (Backward Compatible)

```bash
# Start the server with old syntax
theteam --host 127.0.0.1 --port 5000
```

Then open `http://localhost:5000` in your browser.

### Development Mode (Manual Control)

For granular control during development:

```bash
# Terminal 1: Start backend
theteam server --debug

# Terminal 2: Start frontend dev server
cd frontend
npm install
npm run dev
```

The frontend dev server runs on `http://localhost:3000` with hot-reload enabled.

### Building the Frontend

```bash
cd frontend
npm install
npm run build
```

This builds the optimized static files into `src/theteam/static/` which are served by the Flask backend.

**See [frontend/README.md](frontend/README.md) for detailed frontend documentation.**

## Development

### Project Structure

```
src/
  pithos/              # LLM agent framework
    agent/               # Agent class and core LLM interaction logic
    team/                # AgentTeam multi-agent coordination
    tools/               # Structured tool calling system
    conditions.py        # Flowchart edge condition evaluation
    config_manager.py    # YAML config loading with env-var support
    context.py           # Agent context/conversation management
    flowchart.py         # Flowchart execution engine
    flownode.py          # FlowNode types
    message.py           # Message and MessageRouter
    validation.py        # Flowchart/node config validation
  theteam/               # Web interface
    server.py            # Flask application & WebSocket server
    api/                 # REST API blueprints
    services/            # Business logic layer
    static/              # Built frontend assets
  talos/                 # Local-first AI assistant
    config.py            # TalosConfig dataclasses, wizard, build_agent helper
    tts.py               # Kokoro-ONNX text-to-speech wrapper
    utils.py             # clean_agent_response helper
    interfaces/
      shell.py           # Interactive stdin/stdout chat
      voice.py           # Wake-word speech-to-speech
      telegram.py        # Telegram bot (per-user contexts)
tests/                   # Comprehensive test suite
configs/                 # YAML configurations (agents, flowcharts, eval, tools)
frontend/                # React web interface
  src/                   # Frontend source code
    components/          # UI components
    pages/               # Main pages
    store/               # State management
```

### Running Tests

Before running tests, ensure the virtual environment is activated:

```bash
# Windows
.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

Then run pytest:

```bash
pytest -v
```

## License

`theteam` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
