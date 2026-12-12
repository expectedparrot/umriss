import csv
import json
from pathlib import Path

out = Path("/study/submission")
items = {"bus": ("Bus", 0.60), "bike": ("Bicycle", 0.35), "walk": ("Walking", 0.75)}


def read(name):
    return json.loads((out / name).read_text())


def discovery():
    search, skill = read("search.json"), read("skill.json")
    return (
        search["command"] == "umriss skills search"
        and any(r["name"] == "battery" for r in search["data"]["results"])
        and skill["command"] == "umriss skills show"
        and skill["data"]["name"] == "battery"
        and "umriss battery compile" in skill["data"]["content"]
    )


def battery():
    m = read("metadata.json")
    return (
        [m[k] for k in ("survey_key", "battery", "wave", "topic", "context")]
        == ["commute", "Commute", "W1", "Travel", "City residents"]
        and m["items"].keys() == items.keys()
        and all(
            row["item_text"] == items[key][0]
            and row["question_stem"] == "Did you travel this way last week?"
            and row["option_labels"] == ["Yes", "No"]
            and row["option_codes"] == ["1", "2"]
            and row["scale"]["type"] == "nominal"
            and m["truth"][key] == [items[key][1], 1 - items[key][1]]
            for key, row in m["items"].items()
        )
    )


def prompts():
    rows = [json.loads(line) for line in (out / "commute_prompts.jsonl").read_text().splitlines()]
    manifest = read("commute_build_manifest.json")["data"]
    cells = {(i, o) for i in items for o in ("Yes", "No")}
    coverage = list(csv.DictReader((out / "commute_coverage.csv").read_text().splitlines()))
    return (
        len(rows) == len({r["job_id"] for r in rows}) == len({r["prompt"] for r in rows}) == 12
        and all(r["prompt"] and r["battery"] == "W1_Commute" for r in rows)
        and {(r["coverage_item"], r["coverage_option"]) for r in rows} == cells
        and {(r["item"], r["option"]) for r in coverage if r["covered"] == "True"} == cells
        and "preset: pattern-coverage" in (out / "commute_resolved_design.yaml").read_text().splitlines()
        and manifest["coverage_complete"]
        and "seed: 42" in (out / "commute_resolved_design.yaml").read_text().splitlines()
        and all((out / f"commute_{suffix}").stat().st_size for suffix in
                ("support_plan.csv", "resolved_design.yaml", "prompts.html"))
    )


def handoff():
    result = read("next.json")
    return (
        result["command"] == "umriss next"
        and result["data"]["stage"] == "export-jobs"
        and "commute" in result["argv"]
        and not list(Path("/study").rglob("*.ep"))
    )


scores = {}
for check in (discovery, battery, prompts, handoff):
    try:
        scores[check.__name__] = int(check())
    except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
        print(check.__name__, type(exc).__name__)
        scores[check.__name__] = 0
print(scores)
Path("/logs/verifier/reward.json").write_text(json.dumps(scores))
