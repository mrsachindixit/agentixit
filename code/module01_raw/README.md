# Module 01 · Raw LLM Interactions

Companion code for [Basics of LLMs, Prompts and Tool Calls](../../README.md#basics-of-llms-prompts-and-tool-calls) and [Foundation of Agentic AI](../../README.md#foundation-of-agentic-ai).

Start here. No frameworks — just Python + Ollama. You learn what an LLM actually does at the API level.

The concepts are explained in the book. This folder is runnable code only.

| File | What it teaches |
|---|---|
| [1.1_hello_llm.py](1.1_hello_llm.py) | Your first LLM call — send a prompt, read a response |
| [1.2_chat_io.py](1.2_chat_io.py) | Interactive chat loop with streaming and turn history |
| [1.3_tool_single.py](1.3_tool_single.py) | Give the LLM one tool and let it decide when to use it |
| [1.4_memory_sim.py](1.4_memory_sim.py) | Simulate short-term memory by managing the message list yourself |
| [1.5_code_gen.py](1.5_code_gen.py) | Prompt the LLM to write Python, then execute the output safely |
| [1.6_regex_bot.py](1.6_regex_bot.py) | Deterministic response routing via regex — no LLM for intent |
| [1.7_nlp_bot.py](1.7_nlp_bot.py) | Lightweight NLP intent detection as a fallback before the LLM |
| [1.8_tools_multi.py](1.8_tools_multi.py) | Multiple tools in one agent loop — LLM picks which to call |
| [1.9_db_agent_sqlite.py](1.9_db_agent_sqlite.py) | Full agent that translates natural language to SQL and executes it |
| [1.10_rag_basic/](1.10_rag_basic/) | Retrieval-Augmented Generation from scratch: embed, store, retrieve, answer |
| [1.10_rag_basic/build_index.py](1.10_rag_basic/build_index.py) | Build embeddings and persist the local vector index for the RAG flow |
| [1.10_rag_basic/query.py](1.10_rag_basic/query.py) | Query the local RAG index and synthesize grounded answers |
| [1.11_ota_loop_from_scratch.py](1.11_ota_loop_from_scratch.py) | The bare Observe-Think-Act loop every agent reduces to — no framework |
| [1.12_ralph_loop.py](1.12_ralph_loop.py) | The Ralph Wiggum loop: dumbest agent that still works, terminated by real tests |
| [1.13_rag_hybrid_bm25.py](1.13_rag_hybrid_bm25.py) | Hybrid retrieval: BM25 + dense + Reciprocal Rank Fusion + metadata filter |
| [1.14_tool_failure_recovery.py](1.14_tool_failure_recovery.py) | Five tool failure modes and their recovery paths, including idempotent replay |

---

Next: [Module 02 · LangChain Primitives](../module02_basics/)

[All modules](../README.md#-learning-path) · [Setup](../../docs/setup.md) · [The book](../../README.md)
