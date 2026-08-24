# Module 07 · Evaluation & Testing for LLM/Agent Systems

Companion code for [Agent Benchmarks and Evaluation](../../README.md#agent-benchmarks-and-evaluation) and [Hallucinations and Factfulness](../../README.md#hallucinations-and-factfulness).

Learn how to measure quality, safety, cost, and regressions in LLM and agent workflows.

The concepts are explained in the book. This folder is runnable code only.

| File | What it teaches |
|---|---|
| [7.0_eval_metrics_basics.py](7.0_eval_metrics_basics.py) | Core eval metrics: exact match, groundedness proxy, latency/cost signals |
| [7.1_eval_golden_dataset.py](7.1_eval_golden_dataset.py) | Golden dataset with clean, dirty, bias, and edge cases — must-include/must-not-include scoring |
| [7.2_eval_prompt_regression.py](7.2_eval_prompt_regression.py) | Prompt regression checks and format drift detection |
| [7.3_eval_llm_judge_rubric.py](7.3_eval_llm_judge_rubric.py) | Rubric-based judging pattern (relevance/correctness/clarity) |
| [7.4_eval_agent_trajectory.py](7.4_eval_agent_trajectory.py) | Agent path evaluation: tool choice, step budget, success |
| [7.5_eval_safety_attacks.py](7.5_eval_safety_attacks.py) | Safety evals for attack blocking behavior |
| [7.6_eval_rag_groundedness.py](7.6_eval_rag_groundedness.py) | Groundedness checks using retrieved-context overlap |
| [7.7_eval_cost_latency_tradeoff.py](7.7_eval_cost_latency_tradeoff.py) | Two trade-offs side by side: accuracy-per-second (latency) and accuracy-per-cost |
| [7.8_eval_ci_gate.py](7.8_eval_ci_gate.py) | Release gating with thresholds for quality/safety/latency |
| [7.9_eval_report_card.py](7.9_eval_report_card.py) | Consolidated eval report and action-oriented summary |
| [7.10_eval_planning_quality.py](7.10_eval_planning_quality.py) | Planning eval: step coverage, dependency validity, and order quality |
| [7.11_eval_replanning_recovery.py](7.11_eval_replanning_recovery.py) | Replanning eval: failure recovery via retry/fallback/degraded modes |
| [7.12_eval_multi_agent_handoff.py](7.12_eval_multi_agent_handoff.py) | Multi-agent eval: delegation correctness, loop control, and termination |
| [7.13_eval_multi_llm_jury.py](7.13_eval_multi_llm_jury.py) | Multi-LLM eval panel: dual-judge scoring with agreement/disagreement signal |
| [7.14_eval_advanced_rag.py](7.14_eval_advanced_rag.py) | Advanced RAG eval: baseline vs improved grounding outcomes |
| [7.15_eval_factfulness.py](7.15_eval_factfulness.py) | Factfulness eval: supported-claim ratio under context constraints |
| [7.16_eval_react_multi_agent.py](7.16_eval_react_multi_agent.py) | ReAct discipline eval in a multi-agent run: reason-before-act, valid delegation, termination |
| [7_eval_thinking_trace.py](7_eval_thinking_trace.py) | Evaluate visible thinking traces for structure, consistency, and policy-safe reasoning summaries |

---

Previous: [Module 06 · Enterprise Integrations](../module06_enterprise/) · Next: [Module 08 · Framework Integrations](../module08_frameworks/)

[All modules](../README.md#-learning-path) · [Setup](../../docs/setup.md) · [The book](../../README.md)
