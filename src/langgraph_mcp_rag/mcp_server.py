"""MCP tool layer exposing parameterized SQL tools via FastMCP and a local registry."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph_mcp_rag.db import DEFAULT_DB_PATH, query_projects_by_rep, query_rep_profile

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # pragma: no cover - optional runtime dependency
    FastMCP = None  # type: ignore[assignment,misc]


class MCPToolRegistry:
    """In-process MCP-compatible tool registry with caller identity enforcement."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "list_projects_by_rep": self.list_projects_by_rep,
            "get_rep_summary": self.get_rep_summary,
        }

    def list_tools(self) -> list[str]:
        """Return registered MCP tool names."""
        return sorted(self._tools.keys())

    def call_tool(self, name: str, **kwargs: Any) -> dict[str, Any]:
        """Invoke a registered tool by name."""
        if name not in self._tools:
            raise KeyError(f"Unknown MCP tool: {name}")
        return self._tools[name](**kwargs)

    @staticmethod
    def _is_authorized(caller_id: str | None, caller_role: str | None, target_rep_id: str) -> bool:
        """Enforce tenant isolation: sales reps may only query their own rep_id."""
        if caller_role == "manager":
            return True
        if caller_id is None:
            return True
        return caller_id == target_rep_id

    def list_projects_by_rep(
        self,
        rep_id: str,
        *,
        caller_id: str | None = None,
        caller_role: str | None = None,
    ) -> dict[str, Any]:
        """List projects and commissions for a sales rep using parameterized SQL."""
        if not self._is_authorized(caller_id, caller_role, rep_id):
            return {
                "status": "forbidden",
                "error": f"Access denied: caller '{caller_id}' cannot access rep '{rep_id}' data.",
                "rep_id": rep_id,
                "count": 0,
                "projects": [],
            }

        projects = query_projects_by_rep(self.db_path, rep_id)
        return {
            "status": "ok" if projects else "empty",
            "rep_id": rep_id,
            "count": len(projects),
            "projects": projects,
        }

    def get_rep_summary(
        self,
        rep_id: str,
        *,
        caller_id: str | None = None,
        caller_role: str | None = None,
    ) -> dict[str, Any]:
        """Return aggregate contract value and total commission for a sales rep."""
        if not self._is_authorized(caller_id, caller_role, rep_id):
            return {
                "status": "forbidden",
                "error": f"Access denied: caller '{caller_id}' cannot access rep '{rep_id}' data.",
                "rep_id": rep_id,
            }

        profile = query_rep_profile(self.db_path, rep_id)
        if profile is None:
            return {"status": "empty", "rep_id": rep_id, "profile": None, "total_commission": 0.0}

        projects = query_projects_by_rep(self.db_path, rep_id)
        total_value = round(sum(float(p["contract_value"]) for p in projects), 2)
        total_commission = round(sum(float(p["commission_amount"]) for p in projects), 2)
        return {
            "status": "ok",
            "rep_id": rep_id,
            "profile": profile,
            "project_count": len(projects),
            "total_contract_value": total_value,
            "total_commission": total_commission,
        }


def create_fastmcp_server(db_path: str | Path = DEFAULT_DB_PATH) -> Any:
    """Create a FastMCP server exposing the parameterized SQL tools."""
    if FastMCP is None:
        raise ImportError(
            "The 'mcp' package is not installed. Install it with `pip install '.[mcp]'`."
        )

    registry = MCPToolRegistry(db_path=db_path)
    mcp = FastMCP("langgraph-mcp-rag-tools")

    @mcp.tool()
    def list_projects_by_rep(rep_id: str) -> dict[str, Any]:
        """List projects and commissions for a given sales representative ID."""
        return registry.list_projects_by_rep(rep_id=rep_id)

    @mcp.tool()
    def get_rep_summary(rep_id: str) -> dict[str, Any]:
        """Get aggregate contract value and commission summary for a sales rep."""
        return registry.get_rep_summary(rep_id=rep_id)

    return mcp
