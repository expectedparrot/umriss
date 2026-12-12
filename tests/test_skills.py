import json
import re

import pytest

from umriss.cli import main
from umriss.skills import list_skills, search_skills, show_skill


@pytest.mark.parametrize(("query", "expected"), [
    ("I have aggregate survey percentages", "battery"),
    ("validate against held-out questions", "validation"),
    ("my fitted weights are too concentrated", "diagnostics"),
    ("incomplete_results", "edsl-execution"),
    ("history_key", "respondent-twins"),
    ("CALIBRATION", "calibration"),
    ("coding agent setup", "umriss-harness"),
])
def test_task_discovery(query, expected):
    result, = search_skills(query, limit=1, snippets=True)
    assert result["name"] == expected
    snippet = result["snippet"]
    assert snippet["text"] == show_skill(expected)["content"].splitlines()[snippet["line"] - 1]


def test_catalog_and_links(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["skills", "list"]) == 0
    rows = json.loads(capsys.readouterr().out)["data"]["skills"]
    assert rows == list_skills()
    names = [row["name"] for row in rows]
    assert names and names == sorted(set(names))
    for row in rows:
        assert main(row["show_command"].split()[1:]) == 0
        content = json.loads(capsys.readouterr().out)["data"]["content"]
        assert content.startswith("---\nname: " + row["name"] + "\n")
        assert set(re.findall(r"umriss skills show ([\w-]+)", content)) <= set(names)
    assert not list(tmp_path.iterdir())


def test_search_cli(capsys):
    assert main(["skills", "search", "held-out", "questions", "--limit", "1"]) == 0
    result, = json.loads(capsys.readouterr().out)["data"]["results"]
    assert result["show_command"] == "umriss skills show validation"
    assert "snippet" not in result
    assert search_skills("xyzzy") == []


@pytest.mark.parametrize("args", [
    ["show", "../README.md"], ["search", "  "], ["search", "fit", "--limit", "51"], ["search"],
])
def test_errors(args, capsys):
    assert main(["skills", *args]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == f"umriss skills {args[0]}"
    assert payload["status"] == "error"
