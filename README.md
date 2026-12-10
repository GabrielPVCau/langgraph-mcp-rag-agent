[🇺🇸 English](README.md) · [🇧🇷 Português](README.pt-BR.md)

# LangGraph + MCP + RBAC-Filtered RAG Agent

[![CI](https://github.com/GabrielPVCau/langgraph-mcp-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/GabrielPVCau/langgraph-mcp-rag-agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C.svg)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-6E56CF.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-grade, stateful AI agent built with **LangGraph**, **Model Context Protocol (MCP)**, and **RBAC-prefiltered RAG** over **SQLite** and a deterministic vector store — featuring parameterized SQL, prompt-injection isolation, and bounded `max_retries=1` grounding loop guards.

---

## Architecture (`StateGraph`)

```mermaid
flowchart TD
    Start(["START"]) --> Classify["classify_intent<br/>(Intent Router & Injection Guard)"]

    Classify -->|"blocked"| EndNode(["END"])
    Classify -->|"sql_projects"| MCP["call_mcp_tool<br/>(MCP: list_projects_by_rep<br/>Parameterized SQL + Tenant Check)"]
    Classify -->|"rag_policy"| RAG["retrieve_rag<br/>(RBAC Metadata Pre-Filter:<br/>allowed_roles BEFORE Scoring)"]
    Classify -->|"hybrid"| RAG

    RAG -->|"hybrid (needs SQL)"| MCP
    RAG -->|"rag_policy"| Synth["synthesize_answer<br/>(Grounded Context Assembly)"]
    MCP --> Synth

    Synth --> Ground["check_grounding<br/>(Loop Guard: max_retries = 1)"]
    Ground -->|"grounded = True"| EndNode
    Ground -->|"retry_count <= max_retries"| RAG
    Ground -->|"retry_count > max_retries"| EndNode
```

---

## Engineering Trade-Offs

### Why LangGraph + MCP?
- **Deterministic Control Flow (`LangGraph`)**: Instead of an unconstrained ReAct loop where an LLM can spiral on empty tool results or hallucinate retries, `StateGraph` models routing, tool invocation, synthesis, and grounding verification as explicit nodes with a hard `max_retries=1` loop guard.
- **Decoupled Tooling (`MCP`)**: Wrapping SQLite queries behind an MCP tool layer (`FastMCP` + in-process `MCPToolRegistry`) decouples the agent's reasoning graph from database mechanics. Tools enforce **strictly parameterized SQL (`?` placeholders)** and **caller identity checks** (`caller_id` vs. requested `rep_id`), preventing both SQL injection and cross-tenant data leakage.

### RBAC Pre-Filtering vs. Prompt Filtering
| Approach | Security Boundary | Failure Mode |
| --- | --- | --- |
| **Prompt Filtering (Naive)** | Post-retrieval LLM instruction (*"ignore confidential docs if user is sales_rep"*) | Vulnerable to prompt injection; confidential chunks still enter the context window and attention heads. |
| **RBAC Metadata Pre-Filtering (This Repo)** | **Pre-scoring** metadata filter (`user_role in chunk.allowed_roles` / Qdrant `FieldCondition`) | Unauthorized chunks **never** enter similarity ranking or the LLM context window — zero chance of leakage via prompt injection. |

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/GabrielPVCau/langgraph-mcp-rag-agent.git
cd langgraph-mcp-rag-agent

# 2. Install package with dev dependencies
pip install -e ".[dev]"

# 3. Run linter and test suite
ruff check .
pytest -v
```

### Programmatic Usage

```python
from langgraph_mcp_rag import init_database, run_agent

db_path = init_database("obras.db")

# Sales rep querying their own projects (MCP SQL)
res = run_agent(
    "Quais são os meus projetos e comissões?",
    user_id="v1",
    user_role="sales_rep",
    db_path=db_path,
    policy_path="data/politicas.md",
)
print(res["answer"])
```

---

## Project Structure

```text
langgraph-mcp-rag-agent/
├── .github/
│   ├── workflows/ci.yml        # Ruff + Pytest CI (Python 3.11 & 3.12)
│   └── dependabot.yml          # Weekly pip & GitHub Actions updates
├── data/
│   └── politicas.md            # Commercial & commission policies with <!-- roles: ... --> tags
├── src/langgraph_mcp_rag/
│   ├── __init__.py
│   ├── agent_graph.py          # LangGraph StateGraph + loop guard (max_retries=1)
│   ├── db.py                   # SQLite seed & parameterized query helpers
│   ├── mcp_server.py           # FastMCP server + in-process MCPToolRegistry
│   └── vector_store.py         # Markdown chunker + RBAC-prefiltered TF-cosine & Qdrant adapter
├── tests/
│   └── test_agent_graph.py     # SQLi, RBAC, prompt-injection, loop-guard, and E2E tests
├── CONTRIBUTING.md
├── LICENSE
├── SECURITY.md
├── pyproject.toml
├── README.md
└── README.pt-BR.md
```

---

## Sample Test Output

```text
$ pytest -v
============================= test session starts =============================
collected 5 items

tests/test_agent_graph.py::test_sql_parameterization_blocks_injection PASSED [ 20%]
tests/test_agent_graph.py::test_rbac_metadata_prefiltering PASSED        [ 40%]
tests/test_agent_graph.py::test_prompt_injection_and_cross_rep_isolation PASSED [ 60%]
tests/test_agent_graph.py::test_loop_guard_max_retries_on_empty_sql_result PASSED [ 80%]
tests/test_agent_graph.py::test_end_to_end_sql_rag_and_hybrid_execution PASSED [100%]

============================== 5 passed in 0.34s ==============================
```
