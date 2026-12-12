"""Summarize observable Umriss calls in one local Pi trial."""

import json
import re
import sys
from pathlib import Path


def summarize(trial):
    (session,) = (trial / "agent/sessions").rglob("*.jsonl")
    calls = []
    cost = 0.0
    model = None
    for line in session.read_text().splitlines():
        event = json.loads(line)
        if event["type"] == "model_change":
            model = f"{event['provider']}/{event['modelId']}"
        message = event.get("message", {})
        cost += message.get("usage", {}).get("cost", {}).get("total", 0)
        for block in message.get("content", []):
            if block.get("name") == "study_shell" and block["type"] == "toolCall":
                calls.extend(
                    re.findall(
                        r"\bumriss[ \t]+(?:skills\s+show\s+[a-z-]+|[a-z-]+(?:[ \t]+[a-z-]+)?)",
                        block["arguments"]["command"],
                    )
                )
    return {"model": model, "estimated_usd": round(cost, 5), "commands": calls}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
