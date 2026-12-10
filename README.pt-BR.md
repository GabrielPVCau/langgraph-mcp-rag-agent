[🇺🇸 English](README.md) · [🇧🇷 Português](README.pt-BR.md)

# Agente LangGraph + MCP + RAG com Filtro RBAC

[![CI](https://github.com/GabrielPVCau/langgraph-mcp-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/GabrielPVCau/langgraph-mcp-rag-agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C.svg)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-6E56CF.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Agente de IA stateful construído com **LangGraph**, **Model Context Protocol (MCP)** e **RAG com pré-filtragem RBAC** sobre **SQLite** e vector store determinístico — com SQL parametrizado, isolamento contra prompt injection e guarda de loop `max_retries=1` na verificação de grounding.

---

## Arquitetura (`StateGraph`)

```mermaid
flowchart TD
    Start(["START"]) --> Classify["classify_intent<br/>(Roteador de Intenção & Guarda de Injection)"]

    Classify -->|"blocked"| EndNode(["END"])
    Classify -->|"sql_projects"| MCP["call_mcp_tool<br/>(MCP: list_projects_by_rep<br/>SQL Parametrizado + Isolamento por Tenant)"]
    Classify -->|"rag_policy"| RAG["retrieve_rag<br/>(Pré-Filtro RBAC por Metadados:<br/>allowed_roles ANTES do Score)"]
    Classify -->|"hybrid"| RAG

    RAG -->|"hybrid (precisa de SQL)"| MCP
    RAG -->|"rag_policy"| Synth["synthesize_answer<br/>(Montagem de Resposta Fundamentada)"]
    MCP --> Synth

    Synth --> Ground["check_grounding<br/>(Guarda de Loop: max_retries = 1)"]
    Ground -->|"grounded = True"| EndNode
    Ground -->|"retry_count <= max_retries"| RAG
    Ground -->|"retry_count > max_retries"| EndNode
```

---

## Decisões de Engenharia

### Por que LangGraph + MCP?
- **Fluxo de Controle Determinístico (`LangGraph`)**: Em vez de um loop ReAct sem limites em que o LLM pode entrar em ciclos infinitos diante de resultados vazios, o `StateGraph` modela roteamento, chamada de ferramentas, síntese e verificação de grounding como nós explícitos com trava rígida `max_retries=1`.
- **Ferramentas Desacopladas (`MCP`)**: Expor consultas SQLite via camada MCP (`FastMCP` + `MCPToolRegistry` em processo) separa o grafo de raciocínio da mecânica de banco de dados. As ferramentas aplicam **SQL estritamente parametrizado (`?`)** e **validação de identidade do chamador** (`caller_id` vs. `rep_id` solicitado), bloqueando SQL injection e vazamento entre representantes.

### Pré-Filtragem RBAC vs. Filtragem por Prompt
| Abordagem | Fronteira de Segurança | Modo de Falha |
| --- | --- | --- |
| **Filtragem por Prompt (Ingênua)** | Instrução pós-busca no prompt (*"ignore documentos confidenciais se o usuário for sales_rep"*) | Vulnerável a prompt injection; chunks confidenciais ainda entram na janela de contexto do modelo. |
| **Pré-Filtragem RBAC por Metadados (Este Repo)** | Filtro **antes do ranqueamento** (`user_role in chunk.allowed_roles` / `FieldCondition` no Qdrant) | Chunks não autorizados **nunca** entram no cálculo de similaridade nem no contexto — risco zero de vazamento via prompt injection. |

---

## Início Rápido

```bash
# 1. Clone o repositório
git clone https://github.com/GabrielPVCau/langgraph-mcp-rag-agent.git
cd langgraph-mcp-rag-agent

# 2. Instale o pacote com dependências de desenvolvimento
pip install -e ".[dev]"

# 3. Execute o linter e a suíte de testes
ruff check .
pytest -v
```

### Uso Programático

```python
from langgraph_mcp_rag import init_database, run_agent

db_path = init_database("obras.db")

# Representante consultando seus próprios projetos (MCP SQL)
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

## Estrutura do Projeto

```text
langgraph-mcp-rag-agent/
├── .github/
│   ├── workflows/ci.yml        # CI com Ruff + Pytest (Python 3.11 e 3.12)
│   └── dependabot.yml          # Atualizações semanais de pip e GitHub Actions
├── data/
│   └── politicas.md            # Políticas comerciais com tags <!-- roles: ... -->
├── src/langgraph_mcp_rag/
│   ├── __init__.py
│   ├── agent_graph.py          # LangGraph StateGraph + guarda de loop (max_retries=1)
│   ├── db.py                   # Seed SQLite e consultas parametrizadas
│   ├── mcp_server.py           # Servidor FastMCP + MCPToolRegistry em processo
│   └── vector_store.py         # Chunker Markdown + TF-cosseno com RBAC e adaptador Qdrant
├── tests/
│   └── test_agent_graph.py     # Testes de SQLi, RBAC, prompt injection, loop guard e E2E
├── CONTRIBUTING.md
├── LICENSE
├── SECURITY.md
├── pyproject.toml
├── README.md
└── README.pt-BR.md
```

---

## Exemplo de Saída dos Testes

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
