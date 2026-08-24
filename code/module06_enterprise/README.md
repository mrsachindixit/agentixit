# Module 06 · Enterprise Integrations

Companion code for [Enterprise Suites and Protocols](../../README.md#enterprise-suites-and-protocols) — see [MCP (Model Context Protocol)](../../README.md#mcp-model-context-protocol) and [A2A and Other Enterprise Concerns](../../README.md#a2a-and-other-enterprise-concerns).

Deploy and integrate agents using enterprise protocols such as MCP and A2A. Each protocol appears twice: once written by hand so the wire format is visible, then again with the SDK.

The concepts are explained in the book. This folder is runnable code only.

| File | What it teaches |
|---|---|
| [6.1_mcp_server.py](6.1_mcp_server.py) | Build an MCP server from scratch using FastAPI — understand the envelope protocol |
| [6.2_mcp_client.py](6.2_mcp_client.py) | HTTP client that calls the `6.1` server's tools and reads its resources |
| [6.3_mcp_sdk_server.py](6.3_mcp_sdk_server.py) | Same server rebuilt with the official `mcp` SDK: `@mcp.tool`, `@mcp.resource`, `@mcp.prompt`, and a real LLM call via `Context` |
| [6.4_mcp_sdk_client.py](6.4_mcp_sdk_client.py) | Async `ClientSession` that invokes tools, reads resources, and fetches prompts from `6.3` |
| [6.4_mcp_sdk_client_langchain_adapter.py](6.4_mcp_sdk_client_langchain_adapter.py) | Reaching an MCP server through the LangChain MCP adapter |
| [6.5_a2a_demo.py](6.5_a2a_demo.py) | Agent-to-Agent in one file: two Ollama-backed agents passing messages to each other |
| [6.6_a2a_server.py](6.6_a2a_server.py) | A2A server — registers agents, routes messages, maintains inboxes |
| [6.7_a2a_client.py](6.7_a2a_client.py) | A2A client — registers, sends messages, polls inbox |

Server files start a listener; run the matching server before its client.

---

Previous: [Module 05 · Production — Security & Safety](../module05_security/) · Next: [Module 07 · Evaluation & Testing](../module07_evaluation/)

[All modules](../README.md#-learning-path) · [Setup](../../docs/setup.md) · [The book](../../README.md)
