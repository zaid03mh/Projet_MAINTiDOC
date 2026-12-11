"""Client MCP (L3.3) : langchain-mcp-adapters, avec jeton de service et identité de l'utilisateur
transmis en en-têtes. Chaque appel d'outil consomme le budget MCP de la demande."""

from __future__ import annotations

import json

from langchain_mcp_adapters.client import MultiServerMCPClient

from maintidoc.config import get_settings
from maintidoc.llm import Budget


class MCPToolError(Exception):
    pass


def _client(user_id: str) -> MultiServerMCPClient:
    s = get_settings()
    return MultiServerMCPClient({
        "maintenance": {
            "url": s.mcp_url,
            "transport": "streamable_http",
            "headers": {"Authorization": f"Bearer {s.mcp_service_token.get_secret_value()}", "X-MaintiDoc-User": user_id},
        }
    })


def _as_text(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b)) for b in result)
    if isinstance(result, tuple):  # (contenu, artefact) selon les versions de l'adaptateur
        return _as_text(result[0])
    return str(result)


async def call_tool(name: str, args: dict, *, user_id: str, budget: Budget) -> dict:
    budget.use_mcp()
    tools = {t.name: t for t in await _client(user_id).get_tools()}
    if name not in tools:
        raise MCPToolError(f"outil MCP inconnu : {name}")
    raw = _as_text(await tools[name].ainvoke(args))
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MCPToolError(f"réponse MCP illisible : {raw[:200]}") from exc


async def list_tools(user_id: str) -> list[str]:
    return [t.name for t in await _client(user_id).get_tools()]
