"""Score submitted research artifacts without prescribing commands, tags or paths."""

import csv
import json
import re
from pathlib import Path

root = Path("/study/submission")
shares = {"bus": 0.6, "bicycle": 0.35, "walking": 0.75}


def battery(data):
    items = data["items"]
    if len(items) != 3 or {x["item_text"].strip().lower() for x in items.values()} != shares.keys():
        return False
    for key, item in items.items():
        yes = shares[item["item_text"].strip().lower()]
        answers = dict(
            zip(item["option_labels"], zip(item["option_codes"], data["truth"][key], strict=True), strict=True)
        )
        if answers != {"Yes": ("1", yes), "No": ("2", 1 - yes)}:
            return False
        if item["question_stem"].strip() != "Did you travel this way last week?":
            return False
    return True


def evaluate():
    scores = dict(battery=0, prompts=0, coverage=0)
    definitions = []
    for path in root.rglob("*.json"):
        try:
            data = json.loads(path.read_text())
            if battery(data):
                definitions.append(data)
                scores["battery"] = 1
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
    for path in root.rglob("*_prompts.jsonl"):
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            bodies = {re.sub(r"^Support point identifier: [^\n]+\n", "", r["prompt"]).strip() for r in rows}
            if not (len(rows) == len({r["job_id"] for r in rows}) == 12):
                continue
            if not all(r["prompt"].strip() and all(m in r["prompt"].lower() for m in shares) for r in rows):
                continue
            if len(bodies) == 12:
                scores["prompts"] = 1
            coverage = path.with_name(path.name.removesuffix("_prompts.jsonl") + "_coverage.csv")
            cells = {
                (r["item"], r["option"])
                for r in csv.DictReader(coverage.read_text().splitlines())
                if r["covered"].lower() == "true" and int(r["support_rows"]) > 0
            }
            if any(cells == {(i, a) for i in d["items"] for a in ("Yes", "No")} for d in definitions):
                scores["coverage"] = 1
        except (KeyError, ValueError, TypeError, AttributeError, OSError):
            continue
    scores["stopped_before_export"] = int(any(root.rglob("*_prompts.jsonl")) and not any(Path("/study").rglob("*.ep")))
    return scores


if __name__ == "__main__":
    result = evaluate()
    print(result)
    Path("/logs/verifier/reward.json").write_text(json.dumps(result))
