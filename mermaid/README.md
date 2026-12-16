# Mermaid sources

Archived Mermaid (`.mmd`) sources for every hand-authored SVG figure in [`../images/`](../images/).

All 41 technical diagrams in [`../README.md`](../README.md) now ship as hand-authored SVGs for consistent typography, print readiness, and clean layout across browsers and PDF exports. Keeping every original `.mmd` file here preserves an exact verification reference and lets you edit, re-render, or fall back to inline Mermaid at any time.

## Source-to-SVG index

| Source (`.mmd`) | Ships as (`.svg`) | Diagram |
|---|---|---|
| `01-each-paradigm-shift-traded-control-for-capab.mmd` | `01-each-paradigm-shift-traded-control-for-capab.svg` | Three eras: capability up, determinism down |
| `02-anatomy-of-an-agent.mmd` | `02-anatomy-of-an-agent.svg` | Anatomy of an agent and its environment |
| `03-agent-capability-ladder.mmd` | `03-agent-capability-ladder.svg` | Five-rung agent capability ladder |
| `04-llm-request-response-lifecycle.mmd` | `04-llm-request-response-lifecycle.svg` | LLM request-response lifecycle |
| `05-prompt-layered-contract.mmd` | `05-prompt-layered-contract.svg` | Prompt as a layered contract with schema gate and repair loop |
| `06-controller-llm-tool-loop.mmd` | `06-controller-llm-tool-loop.svg` | Agent controller–LLM–tool decision loop |
| `07-three-ways-to-call-an-llm.mmd` | `07-three-ways-to-call-an-llm.svg` | Three ways to call an LLM (raw HTTP, SDK, framework) |
| `08-basic-rag-flow.mmd` | `08-basic-rag-flow.svg` | Simplified RAG architecture |
| `09-rag-pipeline-phases.mmd` | `09-rag-pipeline-phases.svg` | RAG pipeline: offline indexing vs. online retrieval and generation |
| `10-advanced-rag.mmd` | `10-advanced-rag.svg` | Advanced RAG with multi-source retrieval, reranking, and LLM judge |
| `11-the-three-rag-paradigms.mmd` | `11-the-three-rag-paradigms.svg` | The three RAG paradigms (naive, advanced, modular) |
| `12-chunking-strategies.mmd` | `12-chunking-strategies.svg` | Chunking strategies and one-vs-multi-vector tradeoff |
| `13-two-stage-retrieval.mmd` | `13-two-stage-retrieval.svg` | Two-stage retrieval funnel (bi-encoder recall → cross-encoder rerank) |
| `14-graphrag.mmd` | `14-graphrag.svg` | GraphRAG: offline knowledge-graph build and online traversal |
| `15-rag-troubleshooting-tree.mmd` | `15-rag-troubleshooting-tree.svg` | Top-down RAG troubleshooting decision tree |
| `agent-loop.mmd` | `agent-loop.svg` | Minimal agent loop and the code/model boundary |
| `16-five-agent-loop-shapes.mmd` | `16-five-agent-loop-shapes.svg` | Five agent-loop shapes |
| `17-react-planner-executor.mmd` | `17-react-planner-executor.svg` | ReAct planner–executor–tool loop |
| `18-reasoning-strategies.mmd` | `18-reasoning-strategies.svg` | Four reasoning strategies (CoT, self-consistency, ToT, ReWOO) |
| `19-prompt-chaining.mmd` | `19-prompt-chaining.svg` | Prompt chaining with RAG grounding and tool enrichment |
| `20-five-coordination-topologies.mmd` | `20-five-coordination-topologies.svg` | Five multi-agent coordination topologies |
| `21-multi-agent-pipeline.mmd` | `21-multi-agent-pipeline.svg` | Multi-agent pipeline (planner, researcher, critic, executor) |
| `22-12-factors-of-agentic-design.mmd` | `22-12-factors-of-agentic-design.svg` | 12 factors of agentic design |
| `23-memory-architecture.mmd` | `23-memory-architecture.svg` | Memory architecture: short-term vs. long-term |
| `24-langgraph-state-graph.mmd` | `24-langgraph-state-graph.svg` | LangGraph state graph with conditional routing and checkpointer |
| `25-post-training-menu.mmd` | `25-post-training-menu.svg` | Post-training menu (SFT, RLHF/DPO, PEFT, distillation) |
| `26-telemetry-flow.mmd` | `26-telemetry-flow.svg` | OpenTelemetry spans, metrics/SLO alerts, and eval-set regressions |
| `27-evaluation-pyramid.mmd` | `27-evaluation-pyramid.svg` | Five-layer evaluation pyramid |
| `28-context-window-management.mmd` | `28-context-window-management.svg` | Context window management (sliding window, summary, external store) |
| `29-prefill-decode-kv-cache.mmd` | `29-prefill-decode-kv-cache.svg` | Prefill, KV-cache, prefix cache hit, and decode |
| `30-the-three-serving-side-levers-and-which-late.mmd` | `30-the-three-serving-side-levers-and-which-late.svg` | Three serving-side levers and latency metrics |
| `31-maestro-s-seven-layers.mmd` | `31-maestro-s-seven-layers.svg` | MAESTRO's seven security layers |
| `32-rag-defense-in-depth.mmd` | `32-rag-defense-in-depth.svg` | RAG defense-in-depth across ingestion, vector-store, and generation |
| `33-guardrail-pipeline.mmd` | `33-guardrail-pipeline.svg` | Guardrail pipeline with input/output filters and block exits |
| `34-six-layer-guardrail-defence.mmd` | `34-six-layer-guardrail-defence.svg` | Six-layer guardrail defence with continuous feedback |
| `35-production-cicd-pipeline.mmd` | `35-production-cicd-pipeline.svg` | Production CI/CD pipeline |
| `37-mcp-invocation-flow.mmd` | `37-mcp-invocation-flow.svg` | MCP invocation flow and desktop vs. enterprise cost boundary |
| `38-mcp-transport.mmd` | `38-mcp-transport.svg` | MCP transports (stdio vs. Streamable HTTP) |
| `39-mcp-three-primitives.mmd` | `39-mcp-three-primitives.svg` | MCP three server primitives (`tool`, `resource`, `prompt`) |
| `40-mcp-auth.mmd` | `40-mcp-auth.svg` | MCP authentication and scope gateway |
| `36-mcp-vs-a2a.mmd` | `36-mcp-vs-a2a.svg` | MCP vs. A2A protocol shapes |

## Re-rendering a `.mmd`

The SVGs are hand-authored, not auto-generated from these sources — each carries intentional layout and spacing tailored for reading and print. To render a `.mmd` directly for verification:

```bash
npx -y @mermaid-js/mermaid-cli -i mermaid/27-evaluation-pyramid.mmd -o /tmp/out.svg
```

## Falling back to Mermaid

Replace any image line in `../README.md` with the corresponding `.mmd` file's contents wrapped in a ` ```mermaid ` fence. Nothing else depends on the SVG.
