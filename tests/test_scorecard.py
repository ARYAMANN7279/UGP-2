"""End-to-end check of the scoreboard through the MCP stdio server. Needs the training data."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c22 import scorecard
from c22.periodic import periodic_forecast


def call(messages):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "scores_mcp.py")], text=True, capture_output=True,
                         input="".join(json.dumps(m) + "\n" for m in messages), check=True)
    return [json.loads(line) for line in out.stdout.splitlines()]


def tool(i, tool_name, **arguments):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": tool_name, "arguments": arguments}}


with tempfile.TemporaryDirectory() as tmp:
    inputs, preds = f"{tmp}/inputs.h5", f"{tmp}/preds.h5"
    scorecard.write_validation_inputs(inputs)
    mean = scorecard._splits()["near_resonance_f0p25"][2]
    with h5py.File(inputs) as fin, h5py.File(preds, "w") as fout:
        for item, g in fin["near_resonance_f0p25"].items():
            ux, uy = periodic_forecast(g["ux"][:], g["uy"][:], g.attrs["freq"], 0.1, *mean)[:2]
            fout[f"near_resonance_f0p25/{item}/ux"], fout[f"near_resonance_f0p25/{item}/uy"] = ux, uy

    replies = call([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        tool(3, "score_predictions", path=preds, name="periodic_selftest"),
        tool(4, "leaderboard"),
        tool(5, "case_scores", entry="nope", split="freq_interp"),
    ])
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5]
    assert len(replies[1]["result"]["tools"]) == 5
    scored = json.loads(replies[2]["result"]["content"][0]["text"])["splits"]["near_resonance_f0p25"]
    past = json.loads((ROOT / "results/stage3/periodic_baseline.json").read_text())["train_windows"]
    assert scored["scored"] == scored["expected"] == 6
    for item, v in scored["cases"].items():
        assert np.isclose(v["nmse"], past[item]["mean_nmse"], rtol=1e-6), (item, v["nmse"])
    assert replies[4]["result"]["isError"]
    for row in json.loads(replies[3]["result"]["content"][0]["text"]):
        print(f"{row['entry']:28s} " + " ".join(
            f"{k[:10]}={'-' if v is None else format(v, '.3g')}" for k, v in row.items() if k != "entry"))
    (scorecard.ENTRIES / "periodic_selftest.json").unlink()
print("ok")
