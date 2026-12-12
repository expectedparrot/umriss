import json
from pathlib import Path

root = Path("/study/submission")
expected = {
    "mode": ("What is your main mode?", ["Bus", "Rail", "Ferry"]),
    "pass": ("Do you own a pass?", ["Yes", "No"]),
    "frequency": ("How often do you ride?", ["Rarely", "Sometimes", "Often", "Daily"]),
}


def read(name):
    (path,) = root.rglob(name)
    return path.read_text()


def metadata():
    data = json.loads(read("metadata.json"))
    return not data.get("truth") and all(
        data["items"][k]["option_labels"] == labels
        and question in (data["items"][k]["question_stem"] + " " + data["items"][k]["item_text"])
        for k, (question, labels) in expected.items()
    )


def rows():
    return [json.loads(line) for line in read("transit_joint_prior_prompts.jsonl").splitlines()]


def pairs():
    records = rows()
    return (
        len(records) == len({r["job_id"] for r in records}) == 2
        and {tuple(r["items"]) for r in records} == {("mode", "pass"), ("mode", "frequency")}
        and all(r["population"] == "Weekday riders" and r["stage"] == "prior_joint" for r in records)
    )


def table(column):
    (record,) = [r for r in rows() if r["items"] == ["mode", column]]
    text = record["prompt"]
    return (
        record["shape"] == [3, len(expected[column][1])]
        and "Weekday riders" in text
        and "joint_probabilities" in text
        and "sum to 1" in text
        and all(expected[k][0] in text for k in ("mode", column))
        and "row order: " + json.dumps(expected["mode"][1]) in text
        and "column order: " + json.dumps(expected[column][1]) in text
    )


scores = {}
for name, check in [
    ("metadata", metadata),
    ("pairs", pairs),
    ("pass", lambda: table("pass")),
    ("frequency", lambda: table("frequency")),
]:
    try:
        scores[name] = int(check())
    except (KeyError, ValueError, OSError, TypeError, AttributeError):
        scores[name] = 0
print(scores)
Path("/logs/verifier/reward.json").write_text(json.dumps(scores))
