"""Compare completed local Pi trials, retaining all trials and their original scores."""

import csv
import json
import re
import sys
import tomllib
from datetime import datetime
from pathlib import Path

from pi_trace import summarize


def counts(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    bodies = {re.sub(r"^Support point identifier: [^\n]+\n", "", row["prompt"]).strip() for row in rows}
    return len(rows), len(bodies)


def results(root):
    model = (root / "model.txt").read_text().strip()
    images = {}
    for pair in (1, 2):
        for arm in ("a", "b"):
            task = root / f"pair-{pair}" / arm
            for name in ("instruction.md", "tests/verify.py", "tests/test.sh"):
                if (task / name).read_bytes() != (root / "pair-1/a" / name).read_bytes():
                    raise ValueError(f"Changed {name} in {task}")
            image = tomllib.loads((task / "task.toml").read_text())["environment"]["docker_image"]
            image_id = (root / f"image-{pair}{arm}.txt").read_text().strip()
            if images.setdefault(image, image_id) != image_id:
                raise ValueError(f"Changed image for {image}")
            (trial,) = (root / f"run-{pair}").glob(f"{arm}__*")
            result = json.loads((trial / "result.json").read_text())
            if result.get("exception_info") or not result["reward_valid"]:
                raise ValueError(f"Review trial error in {trial}")
            trace = summarize(trial)
            if trace["model"] != model:
                raise ValueError(f"Unexpected model in {trial}")
            timing = result["agent_execution"]
            elapsed = datetime.fromisoformat(timing["finished_at"]) - datetime.fromisoformat(timing["started_at"])
            scores = json.loads((trial / "verifier/reward.json").read_text())
            files = sorted((trial / "artifacts/study/submission").rglob("*_prompts.jsonl"))
            yield {
                "pair": pair,
                "skills": {"umriss-eval:8bfe651": "on", "umriss-eval:002cf3d": "off"}[image],
                "trial": trial.name,
                **scores,
                "score": sum(scores.values()),
                "rows_and_distinct": " ".join(f"{n}/{k}" for n, k in map(counts, files)),
                "seconds": round(elapsed.total_seconds(), 1),
                "estimated_usd": trace["estimated_usd"],
                "skill_commands": " | ".join(c for c in trace["commands"] if c.startswith("umriss skills")),
            }


if __name__ == "__main__":
    rows = list(results(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
