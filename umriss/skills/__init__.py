"""Local discovery of version-matched Umriss skills."""

from __future__ import annotations

import re
from importlib.resources import files

import yaml

from ..errors import UmrissError


def _catalog():
    for directory in sorted(files(__package__).iterdir(), key=lambda entry: entry.name):
        if not directory.is_dir() or not directory.joinpath("SKILL.md").is_file():
            continue
        content = directory.joinpath("SKILL.md").read_text(encoding="utf-8")
        _, header, body = content.split("---\n", 2)
        metadata = yaml.safe_load(header)
        name = metadata["name"]
        if name != directory.name or not re.fullmatch(r"[a-z0-9-]+", name):
            raise ValueError(f"Invalid skill name in {directory.name}")
        yield {
            "name": name,
            "description": metadata["description"],
            "show_command": f"umriss skills show {name}",
        }, content, body


def list_skills() -> list[dict]:
    return [row for row, _, _ in _catalog()]


def show_skill(name: str) -> dict:
    for row, content, _ in _catalog():
        if row["name"] == name.casefold():
            return {**row, "content": content}
    raise UmrissError("not_found", f"Unknown skill: {name}", next_steps=["umriss skills list"])


_STOP = set("a an and are do for from have how i in is my of on the to too with".split())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - _STOP


def search_skills(query: str, limit: int = 10, snippets: bool = False) -> list[dict]:
    query = query.strip().casefold()
    if not query or not 1 <= limit <= 50:
        raise UmrissError("invalid_input", "Provide a search term and a limit between 1 and 50.")
    terms = _words(query)
    ranked = []
    for row, content, body in _catalog():
        name, description = row["name"], row["description"]
        fields = {"name": name, "description": description, "content": body}
        hits = {key: terms & _words(value) for key, value in fields.items()}
        coverage = len(set.union(*hits.values()))
        if not coverage:
            continue
        match = max(hits, key=lambda key: len(hits[key]))
        row["match"] = "exact_name" if query == name else match
        if snippets:
            lines = list(enumerate(content.splitlines(), 1))
            start = len(lines) - len(body.splitlines())
            passages = [(i, line) for i, line in lines[start:] if terms & _words(line)]
            number, line = max(passages or lines, key=lambda pair: len(terms & _words(pair[1])))
            row["snippet"] = {"path": f"{name}/SKILL.md", "line": number, "text": line}
        rank = (query != name, -coverage, -len(hits["name"]), -len(hits["description"]), name)
        ranked.append((rank, row))
    return [row for _, row in sorted(ranked)[:limit]]
