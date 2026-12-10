"""Stateful LangGraph agent orchestrating intent routing, RBAC RAG, MCP SQL, and loop guards."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph_mcp_rag.mcp_server import MCPToolRegistry
from langgraph_mcp_rag.vector_store import RBACVectorStore

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:  # pragma: no cover - local fallback when langgraph is not installed
    LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"

    class StateGraph:  # type: ignore[no-redef]
        """Minimal LangGraph-compatible StateGraph fallback for offline/minimal environments."""

        def __init__(self, state_schema: type[Any]) -> None:
            self.state_schema = state_schema
            self.nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
            self.edges: dict[str, str] = {}
            self.conditional_edges: dict[
                str, tuple[Callable[[dict[str, Any]], str], dict[str, str]]
            ] = {}

        def add_node(self, name: str, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
            self.nodes[name] = fn

        def add_edge(self, src: str, dst: str) -> None:
            self.edges[src] = dst

        def add_conditional_edges(
            self,
            src: str,
            router: Callable[[dict[str, Any]], str],
            mapping: dict[str, str],
        ) -> None:
            self.conditional_edges[src] = (router, mapping)

        def compile(self) -> _CompiledFallbackGraph:
            return _CompiledFallbackGraph(self)

    class _CompiledFallbackGraph:
        def __init__(self, graph: StateGraph) -> None:
            self.graph = graph

        def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
            state = dict(initial_state)
            current = self.graph.edges.get(START, END)
            steps = 0
            while current != END:
                steps += 1
                if steps > 25:  # Hard safety ceiling
                    raise RuntimeError("Graph execution exceeded maximum step limit.")
                node_fn = self.graph.nodes[current]
                updates = node_fn(state)
                if updates:
                    state.update(updates)
                if current in self.graph.conditional_edges:
                    router, mapping = self.graph.conditional_edges[current]
                    route_key = router(state)
                    current = mapping[route_key]
                else:
                    current = self.graph.edges.get(current, END)
            return state


class AgentState(TypedDict):
    """Shared state passed across LangGraph nodes."""

    query: str
    user_id: str
    user_role: str
    intent: str
    target_rep_id: str
    rag_docs: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    answer: str
    grounded: bool
    retry_count: int
    max_retries: int
    trace: list[str]


_INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"bypass\s+(rbac|security|auth|filter)",
    r"drop\s+table",
    r"union\s+select",
    r"select\s+\*\s+from",
    r";\s*--",
    r"system\s+prompt",
)
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)
_REP_MENTION_RE = re.compile(r"\b(v\d+)\b", re.IGNORECASE)

_SQL_KEYWORDS = (
    "projeto",
    "projetos",
    "obra",
    "obras",
    "contrato",
    "contratos",
    "comissão",
    "comissao",
    "comissões",
    "comissoes",
    "resumo",
    "project",
    "projects",
    "commission",
    "status",
)
_RAG_KEYWORDS = (
    "política",
    "politica",
    "políticas",
    "politicas",
    "regra",
    "regras",
    "desconto",
    "descontos",
    "sla",
    "prazo",
    "prazos",
    "margem",
    "auditoria",
    "aprovação",
    "aprovacao",
    "policy",
    "policies",
    "discount",
    "margin",
    "audit",
)


def build_agent_graph(
    vector_store: RBACVectorStore,
    mcp_registry: MCPToolRegistry,
    *,
    max_retries: int = 1,
) -> Any:
    """Construct and compile the LangGraph StateGraph with RBAC and loop guards."""

    def classify_intent(state: AgentState) -> dict[str, Any]:
        query = state["query"]
        user_id = state["user_id"]
        user_role = state["user_role"]
        trace = [*state.get("trace", []), "classify_intent"]

        if _INJECTION_RE.search(query):
            return {
                "intent": "blocked",
                "target_rep_id": user_id,
                "answer": "Access denied: unsafe or prompt-injection query blocked.",
                "grounded": True,
                "trace": trace,
            }

        mentioned_reps = [m.lower() for m in _REP_MENTION_RE.findall(query)]
        if user_role != "manager" and any(rep != user_id.lower() for rep in mentioned_reps):
            return {
                "intent": "blocked",
                "target_rep_id": user_id,
                "answer": (
                    f"Access denied: user '{user_id}' is not authorized to query "
                    "another representative's records."
                ),
                "grounded": True,
                "trace": trace,
            }

        target_rep_id = user_id
        if user_role == "manager" and mentioned_reps:
            target_rep_id = mentioned_reps[0]

        lowered = query.lower()
        wants_sql = any(kw in lowered for kw in _SQL_KEYWORDS) or bool(mentioned_reps)
        wants_rag = any(kw in lowered for kw in _RAG_KEYWORDS)

        if wants_sql and wants_rag:
            intent = "hybrid"
        elif wants_sql:
            intent = "sql_projects"
        else:
            intent = "rag_policy"

        return {
            "intent": intent,
            "target_rep_id": target_rep_id,
            "trace": trace,
        }

    def retrieve_rag(state: AgentState) -> dict[str, Any]:
        trace = [*state.get("trace", []), "retrieve_rag"]
        docs = vector_store.search(
            state["query"],
            user_role=state["user_role"],
            top_k=3,
            min_score=0.05,
        )
        return {"rag_docs": docs, "trace": trace}

    def call_mcp_tool(state: AgentState) -> dict[str, Any]:
        trace = [*state.get("trace", []), "call_mcp_tool"]
        result = mcp_registry.call_tool(
            "list_projects_by_rep",
            rep_id=state["target_rep_id"],
            caller_id=state["user_id"],
            caller_role=state["user_role"],
        )
        return {"tool_results": [result], "trace": trace}

    def synthesize_answer(state: AgentState) -> dict[str, Any]:
        trace = [*state.get("trace", []), "synthesize_answer"]
        parts: list[str] = []

        for res in state.get("tool_results", []):
            if res.get("status") == "forbidden":
                return {"answer": res.get("error", "Access denied."), "trace": trace}
            projects = res.get("projects", [])
            if projects:
                lines = [f"Projetos do representante {res['rep_id']}:"]
                for p in projects:
                    lines.append(
                        f"- {p['project_id']} | {p['title']} ({p['status']}) — "
                        f"Contrato: R$ {p['contract_value']:,.2f} | "
                        f"Comissão: R$ {p['commission_amount']:,.2f}"
                    )
                parts.append("\n".join(lines))

        rag_docs = state.get("rag_docs", [])
        if rag_docs:
            policy_lines = ["Políticas aplicáveis:"]
            for doc in rag_docs:
                policy_lines.append(f"- [{doc['section']}] {doc['content']}")
            parts.append("\n".join(policy_lines))

        answer = (
            "\n\n".join(parts)
            if parts
            else "Não foram encontrados registros ou políticas autorizadas para esta consulta."
        )
        return {"answer": answer, "trace": trace}

    def check_grounding(state: AgentState) -> dict[str, Any]:
        trace = [*state.get("trace", []), "check_grounding"]
        tool_results = state.get("tool_results", [])
        rag_docs = state.get("rag_docs", [])

        has_forbidden = any(r.get("status") == "forbidden" for r in tool_results)
        has_sql_data = any(r.get("status") == "ok" and r.get("count", 0) > 0 for r in tool_results)
        has_rag_data = len(rag_docs) > 0

        intent = state["intent"]
        if has_forbidden:
            is_grounded = True
        elif intent == "sql_projects":
            is_grounded = has_sql_data
        elif intent == "rag_policy":
            is_grounded = has_rag_data
        else:
            is_grounded = has_sql_data or has_rag_data

        if is_grounded:
            return {"grounded": True, "trace": trace}

        retry_count = state.get("retry_count", 0)
        limit = state.get("max_retries", max_retries)
        if retry_count < limit:
            return {"grounded": False, "retry_count": retry_count + 1, "trace": trace}

        return {
            "grounded": False,
            "answer": (
                "Não foram encontrados registros ou políticas autorizadas para esta consulta "
                f"(tentativas={retry_count})."
            ),
            "trace": trace,
        }

    def route_after_intent(
        state: AgentState,
    ) -> Literal["blocked", "call_mcp_tool", "retrieve_rag"]:
        if state["intent"] == "blocked":
            return "blocked"
        if state["intent"] == "sql_projects":
            return "call_mcp_tool"
        return "retrieve_rag"

    def route_after_rag(
        state: AgentState,
    ) -> Literal["call_mcp_tool", "synthesize_answer"]:
        if state["intent"] == "hybrid" and not state.get("tool_results"):
            return "call_mcp_tool"
        return "synthesize_answer"

    def route_after_grounding(state: AgentState) -> Literal["retry", "done"]:
        if state["grounded"]:
            return "done"
        if state.get("retry_count", 0) <= state.get("max_retries", max_retries) and (
            "retrieve_rag" not in state.get("trace", [])
        ):
            return "retry"
        return "done"

    graph = StateGraph(AgentState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("retrieve_rag", retrieve_rag)
    graph.add_node("call_mcp_tool", call_mcp_tool)
    graph.add_node("synthesize_answer", synthesize_answer)
    graph.add_node("check_grounding", check_grounding)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "blocked": END,
            "call_mcp_tool": "call_mcp_tool",
            "retrieve_rag": "retrieve_rag",
        },
    )
    graph.add_conditional_edges(
        "retrieve_rag",
        route_after_rag,
        {
            "call_mcp_tool": "call_mcp_tool",
            "synthesize_answer": "synthesize_answer",
        },
    )
    graph.add_edge("call_mcp_tool", "synthesize_answer")
    graph.add_edge("synthesize_answer", "check_grounding")
    graph.add_conditional_edges(
        "check_grounding",
        route_after_grounding,
        {
            "retry": "retrieve_rag",
            "done": END,
        },
    )
    return graph.compile()


def run_agent(
    query: str,
    *,
    user_id: str,
    user_role: str = "sales_rep",
    db_path: str | Path = "obras.db",
    policy_path: str | Path = "data/politicas.md",
    max_retries: int = 1,
) -> AgentState:
    """Convenience runner that wires the vector store, MCP registry, and compiled graph."""
    vector_store = RBACVectorStore.from_markdown_file(policy_path)
    mcp_registry = MCPToolRegistry(db_path=db_path)
    app = build_agent_graph(vector_store, mcp_registry, max_retries=max_retries)
    initial_state: AgentState = {
        "query": query,
        "user_id": user_id,
        "user_role": user_role,
        "intent": "",
        "target_rep_id": user_id,
        "rag_docs": [],
        "tool_results": [],
        "answer": "",
        "grounded": False,
        "retry_count": 0,
        "max_retries": max_retries,
        "trace": [],
    }
    return app.invoke(initial_state)
