"""
Prove the MCP server works, without needing Claude Code or Cursor.

    uv run python scripts/mcp_healthcheck.py

Reads `.mcp.json` and launches the server exactly the way a real client
would — same command, same transport, same protocol — then runs the calls an
agent would make and prints whether each one behaved. If this passes, any
MCP-compatible client will work; if it fails, it tells you which of the three
moving parts is broken rather than leaving you to guess.

Exit code 0 = everything healthy, 1 = something is wrong.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / ".mcp.json"
SERVER_NAME = "knowledge-engine"

GREEN, RED, DIM, BOLD, OFF = "\033[32m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"
results: list[tuple[str, bool, str]] = []


def check(label: str, passed: bool, detail: str = "") -> bool:
    results.append((label, passed, detail))
    mark = f"{GREEN}PASS{OFF}" if passed else f"{RED}FAIL{OFF}"
    print(f"  [{mark}] {label}")
    if detail:
        for line in detail.splitlines():
            print(f"         {DIM}{line}{OFF}")
    return passed


def head(text: str) -> None:
    print(f"\n{BOLD}{text}{OFF}\n{'-' * 66}")


async def run() -> int:
    from mcp.client import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    head("1. Configuration")

    if not check(f"{CONFIG.name} exists", CONFIG.exists(), str(CONFIG)):
        return 1

    entry = json.loads(CONFIG.read_text(encoding="utf-8"))["mcpServers"][SERVER_NAME]
    command, args = entry["command"], entry["args"]
    resolved = shutil.which(command)

    if not check(
        f"launch command {command!r} is on PATH",
        resolved is not None,
        resolved
        or f"{command!r} not found. A GUI-launched client will fail the same way.\n"
        f"Fix: add the directory containing {command!r} to your PATH, or put an "
        f"absolute path in {CONFIG.name}.",
    ):
        return 1

    print(f"         {DIM}{command} {' '.join(args)}{OFF}")

    head("2. Server handshake")

    params = StdioServerParameters(
        command=command,
        args=args,
        cwd=str(ROOT),
        env={**os.environ, **entry.get("env", {})},
    )

    try:
        async with stdio_client(params) as streams, ClientSession(*streams[:2]) as session:
            init = await session.initialize()
            check(
                "server started and completed the MCP handshake",
                True,
                f"{init.server_info.name} v{init.server_info.version}",
            )
            check(
                "server sends usage instructions to the agent",
                bool(init.instructions),
                f"{len(init.instructions or '')} characters",
            )

            tools = (await session.list_tools()).tools
            names = sorted(t.name for t in tools)
            check("tools are advertised", len(tools) == 7, f"{len(tools)}: {', '.join(names)}")
            check(
                "every tool has a structured output schema",
                all(t.output_schema is not None for t in tools),
                "clients can read the `error` field instead of parsing text",
            )

            head("3. Graph connection")

            status = (await session.call_tool("graph_status", {})).structured_content
            if not check(
                "graph database reachable",
                status.get("connected") is True,
                json.dumps(status.get("error"))
                if status.get("error")
                else f"backend={status['backend']}",
            ):
                print(
                    f"\n  {DIM}Start it with:\n"
                    f"  docker compose -f infra/docker-compose.yml up -d falkordb{OFF}"
                )
                return 1

            populated = status.get("group_ids") or []
            check(
                "graph contains data",
                bool(populated),
                f"{status['episode_count']} episodes across {', '.join(populated)}"
                if populated
                else "no episodes ingested yet — searches will correctly return nothing",
            )

            head("4. Retrieval (the actual product question)")

            question = "can the product detect an obstacle approaching from the side?"
            print(f"  {DIM}asking, with no region filter:{OFF}\n  {BOLD}{question}{OFF}\n")

            found = (
                await session.call_tool("search_facts", {"query": question, "limit": 3})
            ).structured_content

            if found.get("error"):
                err = found["error"]
                hint = (
                    "Set a working LLM_API_KEY in .env — search needs embeddings."
                    if err["code"] == "UPSTREAM_MODEL_ERROR"
                    else ""
                )
                check("cross-region search", False, f"{err['code']}: {err['message']}\n{hint}")
                return 1

            hits = found["results"]
            check("cross-region search returned facts", bool(hits), f"{len(hits)} facts")

            for fact in hits:
                provenance = fact["provenance"][0] if fact["provenance"] else {}
                citation = provenance.get("citation") or "(no provenance on this fact)"
                print(f"         {BOLD}[{fact['group_id']}]{OFF} {fact['fact'][:70]}")
                print(f"           {DIM}{citation}{OFF}")

            regions = {f["group_id"] for f in hits}
            check(
                "answer spans more than one region",
                len(regions) > 1,
                f"regions in result: {', '.join(sorted(regions))}"
                if len(regions) > 1
                else "only one region answered — expected for a small or single-region graph",
            )

            cited = sum(1 for f in hits if f["provenance"] and f["provenance"][0].get("available"))
            check(
                "facts carry usable source citations",
                cited > 0,
                f"{cited}/{len(hits)} traceable to a source document. "
                "Uncited facts were ingested without provenance metadata.",
            )

            head("5. Error handling")

            bad = (
                await session.call_tool("search_facts", {"query": "x", "group_ids": ["ZZZ"]})
            ).structured_content
            check(
                "an invalid region is rejected, not silently empty",
                (bad.get("error") or {}).get("code") == "INVALID_ARGUMENT",
                "an agent that guesses a region code is told so, rather than "
                "reporting 'not documented'",
            )

    except Exception as exc:  # noqa: BLE001 — this script's whole job is to report failures
        check("server session", False, f"{type(exc).__name__}: {exc}")
        return 1

    head("Summary")
    failed = [label for label, passed, _ in results if not passed]
    print(f"  {len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print(f"\n  {RED}Failing:{OFF}")
        for label in failed:
            print(f"    - {label}")
        return 1

    print(
        f"\n  {GREEN}The MCP server is working.{OFF} Any MCP client pointed at "
        f"{CONFIG.name} will get the same results."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
