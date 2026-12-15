"""MCP server (stdio, no dependencies beyond numpy and h5py) over the local scoreboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c22 import scorecard

S = {"type": "string"}
TOOLS = {
    "leaderboard": (scorecard.leaderboard, {},
                    "Held-out validation NMSE of every past run and scored file, best first. Not blind-test scores."),
    "case_scores": (scorecard.case_scores, {"entry": S, "split": S},
                    "Per-case subscores of one leaderboard entry on one split."),
    "write_validation_inputs": (scorecard.write_validation_inputs, {"path": S},
                                "Write the hindcasts a model must forecast from, to score it later."),
    "score_predictions": (scorecard.score_predictions, {"path": S, "name": S},
                          "Score a validation prediction h5 and add it to the leaderboard."),
    "blind_report": (scorecard.blind_report, {"path": S},
                     "Sanity numbers for a blind submission h5. Not accuracy: the truth is withheld."),
}


def handle(method: str, params: dict):
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "c22-scores", "version": "0.1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": n, "description": d,
                           "inputSchema": {"type": "object", "properties": p, "required": list(p)}}
                          for n, (_, p, d) in TOOLS.items()]}
    if method == "tools/call":
        try:
            out = TOOLS[params["name"]][0](**params.get("arguments", {}))
            text, bad = (out if isinstance(out, str) else json.dumps(out, indent=1)), False
        except Exception as exc:  # reported to the client as a tool error
            text, bad = f"{type(exc).__name__}: {exc}", True
        return {"content": [{"type": "text", "text": text}], "isError": bad}
    raise LookupError(method)


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        if "id" not in msg:  # notification
            continue
        try:
            reply = {"result": handle(msg["method"], msg.get("params") or {})}
        except LookupError:
            reply = {"error": {"code": -32601, "message": f"unknown method {msg['method']}"}}
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], **reply}), flush=True)


if __name__ == "__main__":
    main()
