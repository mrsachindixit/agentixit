# Module 02 · LangChain Primitives

Companion code for [Basics of LLMs, Prompts and Tool Calls](../../README.md#basics-of-llms-prompts-and-tool-calls).

Introduce LangChain's chat model objects. Same concepts as Module 01 but now using the framework's building blocks — notice how the pattern maps 1:1.

The concepts are explained in the book. This folder is runnable code only.

| File | What it teaches |
|---|---|
| [2.1_chat_obj_llm.py](2.1_chat_obj_llm.py) | `ChatOllama` object replaces raw `requests` — same call, cleaner interface |
| [2.2_image_analysis.py](2.2_image_analysis.py) | Multi-modal input: pass an image to a vision-capable LLM |
| [2.3_chat_obj_tool_single.py](2.3_chat_obj_tool_single.py) | `model.bind_tools([...])` — single tool, same loop as `1.3` but framework-native |
| [2.4_chat_obj_tool_multi.py](2.4_chat_obj_tool_multi.py) | Multiple tools bound to the model; LangChain handles the dispatch loop |
| [2.5_reasoning_models.py](2.5_reasoning_models.py) | Standard model vs reasoning model on the same puzzle, side by side |
| [2.6_responses_api.py](2.6_responses_api.py) | Stateless Chat Completions vs the stateful Responses API |
| [2.7_cot_fewshot_self_consistency.py](2.7_cot_fewshot_self_consistency.py) | Zero-shot CoT, few-shot CoT, and self-consistency voting on the same problem |
| [2.8_structured_output_response.py](2.8_structured_output_response.py) | Enforce a Pydantic schema on the LLM **response** — three approaches, including retry-on-format-error |

---

Previous: [Module 01 · Raw LLM Interactions](../module01_raw/) · Next: [Module 03 · LangChain Agents & LangGraph](../module03_langchain/)

[All modules](../README.md#-learning-path) · [Setup](../../docs/setup.md) · [The book](../../README.md)
