import json

from umriss.cli import main
from umriss.support_designs import count_duplicate_prompts


def test_identifier_handling():
    rows = [
        {"job_id": "one", "prompt": "Support point identifier: one\n\nBus Yes"},
        {"support_id": 2, "prompt": "Support point identifier: 2\r\nBus Yes\n"},
        {"prompt": "Bus Yes"},
        {"prompt": "Bus No"},
        {"job_id": "other", "prompt": "Support point identifier: custom\nBus Yes"},
        {"job_id": "one", "prompt": "Bus Yes\nSupport point identifier: one"},
    ]
    assert count_duplicate_prompts(rows) == 2


def test_commute_duplicates_on_build_inspect_and_reuse(tmp_path, capsys):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({
        "schema_version": 1, "wave": "W1", "battery": "Commute", "topic": "Travel", "context": "City residents",
        "items": {key: {"item_text": key, "question_stem": "Travel last week?", "scale": {"type": "nominal"}}
                  for key in ("Bus", "Bicycle", "Walking")},
        "option_codes": [1, 2], "option_labels": ["Yes", "No"],
    }))
    build = ["support", "build", "--metadata", str(metadata), "--preset", "pattern-coverage",
             "--n-support", "12", "--seed", "42", "--tag", "commute", "--out", str(tmp_path)]
    assert main(build) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["duplicate_prompts"] == 6
    assert data["coverage_complete"]
    assert main(["support", "inspect", "--prompts", data["prompts_path"]]) == 0
    inspected = json.loads(capsys.readouterr().out)["data"]
    assert inspected["jobs"] == inspected["rows"] == 12
    assert inspected["duplicate_prompts"] == 6
    manifest = tmp_path / "commute_build_manifest.json"
    legacy = json.loads(manifest.read_text())
    legacy["data"]["duplicate_prompts"] = 0
    manifest.write_text(json.dumps(legacy))
    assert main(build) == 0
    reused = json.loads(capsys.readouterr().out)["data"]
    assert reused["reused"] and reused["duplicate_prompts"] == 6
    assert json.loads(manifest.read_text()) == legacy
