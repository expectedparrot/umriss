from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def create_repair_lineage(
    tag: str,
    out_dir: Path,
    base_support: Path,
    design_path: Path,
    plan_path: Path,
    prompts_path: Path,
    progress_path: Path | None = None,
    parent_lineage_path: Path | None = None,
) -> Path:
    path = out_dir / f"{tag}_repair_lineage.json"
    parent_round = 0
    parent_calls = 0
    if parent_lineage_path:
        parent = json.loads(parent_lineage_path.read_text())
        parent_round = int(parent.get("round", 0))
        parent_calls = int(parent.get("calls", {}).get("cumulative_expected_model_calls", 0))
    artifacts = {
        "resolved_design": str(design_path),
        "support_plan": str(plan_path),
        "prompts": str(prompts_path),
        "jobs": str(out_dir / f"{tag}.jobs.ep"),
        "results": str(out_dir / f"{tag}.results.ep"),
        "raw": str(out_dir / f"{tag}_raw.csv"),
        "registration": str(out_dir / f"{tag}_registration.json"),
        "parsed_probabilities": str(out_dir / f"{tag}_probabilities.csv"),
        "parse_diagnostics": str(out_dir / f"{tag}_parse_diagnostics.csv"),
        "validated_probabilities": str(out_dir / f"{tag}_validated_probabilities.csv"),
        "fidelity": str(out_dir / f"{tag}_blueprint_fidelity.csv"),
        "cell_diagnostics": str(out_dir / f"{tag}_blueprint_cell_diagnostics.csv"),
        "retry_job_ids": str(out_dir / f"{tag}_retry_job_ids.csv"),
        "merged_probabilities": str(out_dir / f"{tag}_merged_probabilities.csv"),
        "uniformity": str(out_dir / f"{tag}_support_uniformity.csv"),
        "assessment": str(out_dir / f"{tag}_repair_assessment.json"),
    }
    payload = {
        "schema_version": 1,
        "type": "uniform_support_repair_lineage",
        "tag": tag,
        "round": parent_round + 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "support": str(base_support),
            "lineage": str(parent_lineage_path) if parent_lineage_path else None,
            "progress_decision": str(progress_path) if progress_path else None,
        },
        "artifacts": artifacts,
        "attempts": [],
        "calls": {
            "round_expected_model_calls": 0,
            "parent_expected_model_calls": parent_calls,
            "cumulative_expected_model_calls": parent_calls,
        },
        "assessment": None,
        "validation": None,
        "uniformity": None,
        "state": "prompts_built",
        "finalized_at": None,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def refresh_repair_lineage(path: Path) -> dict[str, Any]:
    lineage = json.loads(path.read_text())
    if lineage.get("type") != "uniform_support_repair_lineage":
        raise ValueError("Not a uniform support repair lineage manifest.")
    run_dir = path.parent
    attempts = []
    seen_jobs: set[str] = set()
    for manifest_path in sorted(run_dir.rglob("*_manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        jobs = manifest.get("jobs")
        calls = manifest.get("model_calls")
        if not jobs or calls is None or str(jobs) in seen_jobs:
            continue
        seen_jobs.add(str(jobs))
        results = manifest.get("results")
        registration_out = manifest.get("registration_out")
        attempt_tag = str(manifest.get("tag") or manifest_path.stem)
        attempts.append(
            {
                "tag": attempt_tag,
                "manifest": str(manifest_path),
                "jobs": str(jobs),
                "results": str(results) if results else None,
                "registration_out": str(registration_out) if registration_out else None,
                "expected_model_calls": int(calls),
                "models": manifest.get("models", []),
                "results_exist": bool(results and Path(results).exists()),
                "registration_exists": bool(
                    registration_out
                    and (Path(registration_out) / f"{attempt_tag}_registration.json").exists()
                ),
            }
        )
    round_calls = sum(attempt["expected_model_calls"] for attempt in attempts)
    parent_calls = int(lineage.get("calls", {}).get("parent_expected_model_calls", 0))
    assessment_path = Path(lineage["artifacts"]["assessment"])
    assessment = json.loads(assessment_path.read_text()) if assessment_path.exists() else None
    fidelity_path = Path(lineage["artifacts"]["fidelity"])
    if fidelity_path.exists():
        fidelity = pd.read_csv(fidelity_path)
        accepted = int(fidelity["accepted"].astype(bool).sum())
        validation = {
            "support_points": len(fidelity),
            "accepted_support_points": accepted,
            "rejected_support_points": len(fidelity) - accepted,
            "fidelity_path": str(fidelity_path),
        }
    else:
        validation = None
    uniformity_path = Path(lineage["artifacts"]["uniformity"])
    if uniformity_path.exists():
        uniformity_frame = pd.read_csv(uniformity_path)
        pass_column = (
            "preflight_passes"
            if "preflight_passes" in uniformity_frame
            else "passes" if "passes" in uniformity_frame else None
        )
        uniformity = {
            "path": str(uniformity_path),
            "passes": (
                bool(uniformity_frame[pass_column].astype(bool).all())
                if pass_column
                else assessment.get("candidate_metrics", {}).get("preflight_passes")
                if assessment
                else None
            ),
            "max_absolute_deviation": float(
                uniformity_frame["max_absolute_deviation"].max()
            ) if "max_absolute_deviation" in uniformity_frame else None,
        }
    else:
        uniformity = None
    lineage["attempts"] = attempts
    lineage["calls"] = {
        "round_expected_model_calls": round_calls,
        "parent_expected_model_calls": parent_calls,
        "cumulative_expected_model_calls": parent_calls + round_calls,
    }
    lineage["assessment"] = (
        {
            "path": str(assessment_path),
            "decision": assessment.get("decision"),
            "classification": assessment.get("classification"),
        }
        if assessment
        else None
    )
    lineage["validation"] = validation
    lineage["uniformity"] = uniformity
    lineage["state"] = "complete" if assessment else "in_progress"
    lineage["finalized_at"] = (
        datetime.now(timezone.utc).isoformat() if assessment else None
    )
    path.write_text(json.dumps(lineage, indent=2, sort_keys=True) + "\n")
    return {**lineage, "path": str(path)}
