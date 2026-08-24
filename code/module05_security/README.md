# Module 05 · Production — Security & Safety

Companion code for [Safety and Guardrails](../../README.md#safety-and-guardrails) and [12 Factors of Agentic Design](../../README.md#12-factors-of-agentic-design).

The other half of going to production: defend against attacks, lock down tools, protect data, and check your readiness.

The concepts are explained in the book. This folder is runnable code only.

| File | Category | What it teaches |
|---|---|---|
| [5.1_security_attacks_diy.py](5.1_security_attacks_diy.py) | Attacks | DIY attack lab: fire injection / exfiltration / SQL+tool-abuse at a live agent and watch the guard |
| [5.2_security_basic.py](5.2_security_basic.py) | Defences | Input validation and prompt injection defence without a library |
| [5.3_multi_llm_security_crosscheck.py](5.3_multi_llm_security_crosscheck.py) | Defences | Two-model safety pattern: generator model + guard/reviewer model |
| [5.4_tool_auth_basic.py](5.4_tool_auth_basic.py) | Authorization | Basic tool authorization via scopes (allow/deny behavior) |
| [5.5_mcp_tool_auth_basic.py](5.5_mcp_tool_auth_basic.py) | Authorization | MCP-style tool authorization pattern with scope checks |
| [5.6_pii_basic.py](5.6_pii_basic.py) | Data Protection | Detect and redact PII with regex before data reaches the LLM |
| [5.7_pii_presidio.py](5.7_pii_presidio.py) | Data Protection | Production PII detection with Microsoft Presidio NER |
| [5.8_pii_langchain.py](5.8_pii_langchain.py) | Data Protection | Presidio wired into a LangChain chain as a preprocessing step |
| [5.9_bias_guardrails.py](5.9_bias_guardrails.py) | Safety & Policy | Detect biased or harmful outputs and block or flag the response |
| [5.10_agentic_12_factors.py](5.10_agentic_12_factors.py) | Reliability | The 12 factors of a production agent — theory + a quick self-check |

---

Previous: [Module 04 · Production — Performance & Reliability](../module04_production/) · Next: [Module 06 · Enterprise Integrations](../module06_enterprise/)

[All modules](../README.md#-learning-path) · [Setup](../../docs/setup.md) · [The book](../../README.md)
