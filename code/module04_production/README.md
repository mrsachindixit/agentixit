# Module 04 · Production — Performance & Reliability

Companion code for [Production Aspects](../../README.md#production-aspects), in particular [Latency](../../README.md#latency), [Cost and Resources Utilization](../../README.md#cost-and-resources-utilization) and [Context Window Limits](../../README.md#context-window-limits).

Your agent works in a notebook — now make it fast, cheap, observable, and resilient. Each file adds one production dimension.

The concepts are explained in the book. This folder is runnable code only.

| File | Category | What it teaches |
|---|---|---|
| [4.1_prompt_structure_and_params.py](4.1_prompt_structure_and_params.py) | Prompting | System/user prompt structuring and LLM parameter tuning for performance |
| [4.2_prompt_perf_basics.py](4.2_prompt_perf_basics.py) | Prompting | Prompt focus, role design, and memory cleanup effects on latency/tokens |
| [4.3_output_format_perf_impact.py](4.3_output_format_perf_impact.py) | Prompting | Output formatting impact on latency, size, and parseability |
| [4.4_prompt_caching_anthropic.py](4.4_prompt_caching_anthropic.py) | Prompting | Prompt caching with cache-on/cache-off comparison and usage metrics |
| [4.5_context_compaction.py](4.5_context_compaction.py) | Context & Cost | Summarize old history and keep recent turns to shrink context window |
| [4.6_token_budget_controls.py](4.6_token_budget_controls.py) | Context & Cost | Input budget policy with deterministic truncation and output reserve |
| [4.7_request_dedup_coalescing.py](4.7_request_dedup_coalescing.py) | Context & Cost | Coalesce identical in-flight requests to avoid duplicate model work |
| [4.8_cost_attribution_tenant.py](4.8_cost_attribution_tenant.py) | Context & Cost | Per-tenant / per-feature cost attribution and chargeback aggregation |
| [4.9_parallel_tools_timeout.py](4.9_parallel_tools_timeout.py) | Latency & Resilience | Parallel tool fan-out with timeout and partial-result handling |
| [4.10_timeout_fallback_ladder.py](4.10_timeout_fallback_ladder.py) | Latency & Resilience | Timeout + fallback + degraded response strategy |
| [4.11_multi_llm_performance_routing.py](4.11_multi_llm_performance_routing.py) | Latency & Resilience | Complexity-based routing: fast vs deep model selection and latency comparison |
| [4.12_streaming_events_langgraph.py](4.12_streaming_events_langgraph.py) | Latency & Resilience | LangGraph state-event streaming, token streaming, and cancellation |
| [4.13_monitoring_basic.py](4.13_monitoring_basic.py) | Observability | Structured logging of every LLM call: latency, tokens, outcome |
| [4.14_monitoring_opentelemetry.py](4.14_monitoring_opentelemetry.py) | Observability | OpenTelemetry traces and spans — agent calls become distributed traces |

---

Previous: [Module 03 · LangChain Agents & LangGraph](../module03_langchain/) · Next: [Module 05 · Production — Security & Safety](../module05_security/)

[All modules](../README.md#-learning-path) · [Setup](../../docs/setup.md) · [The book](../../README.md)
