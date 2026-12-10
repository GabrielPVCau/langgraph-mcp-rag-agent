# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Security Architecture

This project enforces defense-in-depth at three layers:
1. **Intent & Injection Guard**: Blocks known prompt-injection and cross-tenant exfiltration patterns before tool/RAG execution.
2. **Metadata RBAC Pre-Filtering**: Filters vector store chunks by `allowed_roles` *before* similarity scoring and context assembly.
3. **Parameterized SQL via MCP**: All SQLite queries use bound `?` parameters and validate caller identity (`caller_id` / `caller_role`).

## Reporting a Vulnerability

If you discover a security issue, please open a private security advisory on GitHub or contact the maintainer directly rather than filing a public issue with exploit details.
