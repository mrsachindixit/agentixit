# Module 03 · LangChain Agents & LangGraph

Companion code for [Foundation of Agentic AI](../../README.md#foundation-of-agentic-ai) and [Agentic Execution and Patterns](../../README.md#agentic-execution-and-patterns).

The framework takes over orchestration. You declare agents, graphs, and memory — the framework runs the loop.

The concepts are explained in the book. This folder is runnable code only.

| File | What it teaches |
|---|---|
| [3.1_tool_call.py](3.1_tool_call.py) | LangChain `@tool` decorator and `.invoke()` — the declarative equivalent of `1.3` |
| [3.2_agent_simple.py](3.2_agent_simple.py) | `create_react_agent` — hand the LLM a toolset and let the ReAct loop run |
| [3.3_memory_checkpoint_langchain.py](3.3_memory_checkpoint_langchain.py) | Persist conversation state with `MemorySaver` checkpoints |
| [3.4_multi_agent.py](3.4_multi_agent.py) | Two agents collaborating: one plans, one executes |
| [3.5_lg_basic.py](3.5_lg_basic.py) | First LangGraph: nodes, edges, and `StateGraph` — graphs replace imperative loops |
| [3.6_agent_middleware_langchain.py](3.6_agent_middleware_langchain.py) | Intercept agent steps with middleware: logging, auth, rate-limit |
| [3.7_multi_tool_call.py](3.7_multi_tool_call.py) | LLM makes multiple tool calls in a single turn |
| [3.8_agent_multi_tool.py](3.8_agent_multi_tool.py) | Agent with a full tool registry; LangChain resolves calls automatically |
| [3.9_agent_tools_seq_basic.py](3.9_agent_tools_seq_basic.py) | Force sequential tool execution — output of one feeds into the next |
| [3.10_memory_checkpoint_langchain_1.py](3.10_memory_checkpoint_langchain_1.py) | Persistent memory across sessions using thread IDs |
| [3.11_multi_agent.py](3.11_multi_agent.py) | Supervisor pattern: one agent routes tasks to specialist sub-agents |
| [3.12_rag_langchain.py](3.12_rag_langchain.py) | Full RAG pipeline using LangChain retriever + chat chain |
| [3.13_agent_tools_with_tool_seq.py](3.13_agent_tools_with_tool_seq.py) | Tools that themselves trigger further tool calls (tool chaining) |
| [3.14_multi_tool_orchestration.py](3.14_multi_tool_orchestration.py) | Parallel and conditional tool fan-out in a single agent run |
| [3.15_langgraph_coordinator.py](3.15_langgraph_coordinator.py) | LangGraph coordinator node that routes to worker subgraphs |
| [3.16_lg_pause_resume_hitl.py](3.16_lg_pause_resume_hitl.py) | LangGraph `interrupt`: pause mid-graph for human approval, then resume |
| [3.17_lg_functional_api.py](3.17_lg_functional_api.py) | The same graph written twice — StateGraph vs the functional `@task` API |
| [3.18_deep_agents.py](3.18_deep_agents.py) | Deep agent with a durable plan file it can re-read across steps |
| [3.19_agentic_rag.py](3.19_agentic_rag.py) | RAG where the agent decides whether and what to retrieve |
| [3.20_advanced_rag_query_rewrite_rerank.py](3.20_advanced_rag_query_rewrite_rerank.py) | Advanced RAG: query rewrite, rerank (heuristic), and grounded answer synthesis |
| [3.21_rag_cross_encoder_rerank.py](3.21_rag_cross_encoder_rerank.py) | Two-stage retrieval: bi-encoder for recall + real cross-encoder for precision |
| [3.22_rag_hyde_multiquery.py](3.22_rag_hyde_multiquery.py) | Query rewriting techniques: HyDE, multi-query expansion, decomposition, step-back |
| [3.23_mixture_of_agents.py](3.23_mixture_of_agents.py) | Mixture-of-Agents: parallel proposers + aggregator synthesises a robust answer |
| [3.24_multi_agent_deadlock_safety.py](3.24_multi_agent_deadlock_safety.py) | Hop limits, cycle detection, watchdog — prevent multi-agent runaway |
| [3.25_critic_refiner_loop.py](3.25_critic_refiner_loop.py) | Critic-refiner **loop** with rubric scores and an iteration budget (vs. one-shot review in `3.4`) |
| [3.26_handoff_envelope_validation.py](3.26_handoff_envelope_validation.py) | Validating inter-agent handoff envelopes before acting on them |

---

Previous: [Module 02 · LangChain Primitives](../module02_basics/) · Next: [Module 04 · Production — Performance & Reliability](../module04_production/)

[All modules](../README.md#-learning-path) · [Setup](../../docs/setup.md) · [The book](../../README.md)
