# Module 08 · Framework Integrations

Companion code for [DSPy, Embabel, and LlamaIndex](../../README.md#dspy-embabel-and-llamaindex).

Compare framework-specific patterns across Python, Java, and JavaScript runtimes. The point is not the framework — it is seeing the same agent idea expressed three ways.

The concepts are explained in the book. This folder is runnable code only.

| File | What it teaches |
|---|---|
| [8.1_llamaindex_rag.py](8.1_llamaindex_rag.py) | LlamaIndex RAG with Ollama embeddings — compare with `1.10` and `3.12` |
| [8.2_dspy_optimized_agent.py](8.2_dspy_optimized_agent.py) | DSPy: declare signatures and let `BootstrapFewShot` optimise prompts automatically |
| [8.3_embabel_goal_agent.java](8.3_embabel_goal_agent.java) | Embabel (Java/Spring): `@Action` + `@Goal` — declarative planning, framework picks execution order |
| [EmbabelDemoApplication.java](EmbabelDemoApplication.java) | Spring Boot entrypoint for running the Embabel demo application |
| [8.4_langchain_js_tool_call.mjs](8.4_langchain_js_tool_call.mjs) | LangChain in JavaScript — same tool-call pattern as `3.1`, different runtime |

The Java and JavaScript files need their own toolchains; the Python files run under the same virtualenv as every other module.

---

Previous: [Module 07 · Evaluation & Testing](../module07_evaluation/)

[All modules](../README.md#-learning-path) · [Capstones](../README.md#-capstone-assignments) · [The book](../../README.md)
