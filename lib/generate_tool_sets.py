#!/usr/bin/env python3
"""Generate two distinct, same-size MCP-style tool schema sets (docs vs infra).

Deterministic (no randomness) so the two JSON blobs are reproducible byte-for-byte
across runs. Used as the two "MCP server" tool lists in the cache-boundary demo:
same shape and size, different tool names/descriptions, so a tool-set swap changes
the prompt's early bytes without changing its length much.
"""
import json
from pathlib import Path

N_TOOLS = 60
OUT_DIR = Path(__file__).parent / "tool_sets"


def make_tool(i: int, domain: str) -> dict:
    return {
        "name": f"{domain}_tool_{i}",
        "description": (
            f"Perform operation {i} in the {domain} domain. Accepts structured "
            f"input and returns a structured result object with status, data, "
            f"and an optional error field. Used for {domain} workflows that need "
            f"deterministic, auditable calls."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": f"The {domain} query string for operation {i}"},
                "limit": {"type": "integer", "description": "Max results to return", "default": 10},
                "filters": {"type": "object", "description": "Optional filter map", "additionalProperties": True},
            },
            "required": ["query"],
        },
    }


def build(domain: str) -> dict:
    return {"domain": domain, "tools": [make_tool(i, domain) for i in range(N_TOOLS)]}


def system_prompt_for(domain_tools: dict) -> str:
    return (
        "You are an agent harness that routes tool calls through an MCP gateway. "
        "Available MCP tools:\n" + json.dumps(domain_tools["tools"])
    )


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    docs = build("docs")
    infra = build("infra")
    (OUT_DIR / "docs_tools.json").write_text(json.dumps(docs, indent=2))
    (OUT_DIR / "infra_tools.json").write_text(json.dumps(infra, indent=2))
    (OUT_DIR / "docs_system_prompt.txt").write_text(system_prompt_for(docs))
    (OUT_DIR / "infra_system_prompt.txt").write_text(system_prompt_for(infra))
    print(f"wrote {OUT_DIR}/docs_tools.json ({len(docs['tools'])} tools)")
    print(f"wrote {OUT_DIR}/infra_tools.json ({len(infra['tools'])} tools)")


if __name__ == "__main__":
    main()
