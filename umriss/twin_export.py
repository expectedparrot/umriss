from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.errors import MergeError

from .errors import UmrissError
from .jsonlio import write_json


def export_edsl_agents(
    point_paths: list[Path],
    weights_path: Path,
    output_path: Path,
    *,
    persona_trait: str,
    holdout: str | None = None,
    minimum_weight: float = 0.0,
) -> dict[str, Any]:
    if not point_paths:
        raise UmrissError("invalid_input", "At least one --points file is required.")
    if minimum_weight < 0:
        raise UmrissError("invalid_input", "--minimum-weight cannot be negative.")
    if not persona_trait.isidentifier() or persona_trait.startswith("_"):
        raise UmrissError(
            "invalid_input",
            "--persona-trait must be a visible Python-style trait name, such as `gender_attitudes`.",
        )
    required_points = {"job_id", "persona"}
    point_frames: list[pd.DataFrame] = []
    for path in point_paths:
        frame = pd.read_csv(path)
        missing_columns = sorted(required_points.difference(frame.columns))
        if missing_columns:
            raise UmrissError(
                "invalid_input",
                f"Point file is missing columns: {', '.join(missing_columns)}.",
                context={"points_file": str(path)},
            )
        frame = frame.copy()
        frame["job_id"] = frame["job_id"].astype("string").fillna("").str.strip()
        if frame["job_id"].eq("").any():
            raise UmrissError(
                "invalid_input",
                "Point files cannot contain blank job IDs.",
                context={"points_file": str(path)},
            )
        frame["_umriss_points_source"] = str(path)
        point_frames.append(frame)
    points = pd.concat(point_frames, ignore_index=True)
    points["persona"] = points["persona"].fillna("").astype(str).str.strip()
    duplicate_rows = points[points["job_id"].duplicated(keep=False)]
    conflicting_job_ids = [
        str(job_id)
        for job_id, group in duplicate_rows.groupby("job_id", sort=False)
        if group["persona"].nunique(dropna=False) > 1
    ]
    if conflicting_job_ids:
        conflicting = duplicate_rows[duplicate_rows["job_id"].isin(conflicting_job_ids)]
        raise UmrissError(
            "conflicting_points",
            "Composed point files contain duplicate job IDs with different personas.",
            hint="Use globally unique job IDs across base and augmentation banks, or pass a canonical merged points file.",
            context={
                "job_ids": conflicting_job_ids[:20],
                "source_files": sorted(conflicting["_umriss_points_source"].unique().tolist()),
            },
        )
    points = points.drop_duplicates("job_id", keep="first")
    weights = pd.read_csv(weights_path)
    required_weights = {"support_id", "weight"}
    if not required_weights.issubset(weights.columns):
        raise UmrissError("invalid_input", "Weights file must contain support_id and weight.")
    if "job_id" not in weights.columns:
        raise UmrissError(
            "invalid_input",
            "Weights must contain job_id so personas remain identifiable after support banks are merged.",
        )
    weights = weights.copy()
    weights["job_id"] = weights["job_id"].astype("string").fillna("").str.strip()
    if weights["job_id"].eq("").any():
        raise UmrissError("invalid_input", "Weights cannot contain blank job IDs.")
    available_holdouts: list[str] = []
    if "holdout" in weights.columns:
        available_holdouts = [str(value) for value in weights["holdout"].dropna().unique()]
        if holdout is None and len(available_holdouts) > 1:
            raise UmrissError(
                "invalid_input",
                "This file contains multiple leave-one-out weight vectors; select one with --holdout.",
                context={"available_holdouts": available_holdouts},
            )
        selected_holdout = holdout or (available_holdouts[0] if available_holdouts else None)
        if selected_holdout is not None:
            weights = weights[weights["holdout"].astype(str).eq(selected_holdout)].copy()
            if weights.empty:
                raise UmrissError(
                    "invalid_input",
                    f"No weights found for holdout: {selected_holdout}.",
                    context={"available_holdouts": available_holdouts},
                )
    elif holdout is not None:
        raise UmrissError("invalid_input", "--holdout was supplied, but the weights file has no holdout column.")
    else:
        selected_holdout = None
    if weights["support_id"].duplicated().any():
        raise UmrissError("invalid_input", "Selected weights contain duplicate support IDs.")
    try:
        merged = weights.merge(
            points[["job_id", "persona"]],
            on="job_id",
            how="left",
            validate="one_to_one",
        )
    except (MergeError, ValueError) as exc:
        raise UmrissError(
            "invalid_input",
            "Weights and point files cannot be joined one-to-one by job_id.",
            hint="Ensure selected weights and composed point files each contain one row per job_id.",
            context={"exception_type": type(exc).__name__},
        ) from exc
    missing = merged["persona"].isna() | merged["persona"].eq("")
    if missing.any():
        raise UmrissError(
            "invalid_input",
            f"{int(missing.sum())} weighted support rows have no persona.",
            hint="Pass every component *_points.csv file with repeated --points.",
            context={"support_ids": merged.loc[missing, "support_id"].astype(str).head(20).tolist()},
        )
    merged["weight"] = merged["weight"].astype(float)
    merged = merged[merged["weight"].ge(minimum_weight)].copy()
    if merged.empty or merged["weight"].sum() <= 0:
        raise UmrissError("invalid_input", "No positive-mass personas remain after filtering.")
    original_mass = float(merged["weight"].sum())
    merged["weight"] = merged["weight"] / original_mass
    merged = merged.sort_values("weight", ascending=False).reset_index(drop=True)

    try:
        with redirect_stdout(StringIO()):
            from edsl import Agent, AgentList
    except ImportError as exc:
        raise UmrissError("edsl_unavailable", "EDSL is required to export an AgentList.") from exc
    try:
        agents = AgentList(
            [
                Agent(
                    name=f"umriss_{row.support_id}",
                    traits={
                        persona_trait: row.persona,
                        "_weight": float(row.weight),
                        "_umriss_support_id": str(row.support_id),
                        "_umriss_job_id": str(row.job_id),
                    },
                )
                for row in merged.itertuples()
            ]
        )
    except ValueError as exc:
        raise UmrissError(
            "edsl_export_failed",
            "EDSL rejected one or more generated agents.",
            hint="Inspect support IDs, agent names, personas, and weights in the export sidecar inputs.",
            context={"exception_type": type(exc).__name__, "detail": str(exc)[:500]},
        ) from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(agents, "git") or not hasattr(AgentList, "git"):
        raise UmrissError(
            "edsl_outdated",
            "This EDSL installation does not support git-backed AgentList packages.",
        )
    try:
        with redirect_stdout(StringIO()):
            saved = agents.git.save(str(output_path), message="Export weighted umriss digital twins")
            agents_path = Path(saved["path"])
            loaded = AgentList.git.load(str(agents_path))
    except ValueError as exc:
        raise UmrissError(
            "edsl_export_failed",
            "EDSL could not save or reload the generated AgentList package.",
            context={"exception_type": type(exc).__name__, "detail": str(exc)[:500]},
        ) from exc
    if len(loaded) != len(agents):
        raise UmrissError("invalid_output", "Exported AgentList failed round-trip verification.")

    sidecar = merged[["support_id", "job_id", "weight", "persona"]].copy()
    sidecar.insert(0, "agent_name", sidecar["support_id"].map(lambda value: f"umriss_{value}"))
    sidecar_path = output_path.with_name(f"{output_path.stem}_weights.csv")
    sidecar.to_csv(sidecar_path, index=False)
    manifest = {
        "kind": "umriss_edsl_agent_list",
        "agents_path": str(agents_path),
        "weights_path": str(sidecar_path),
        "source_weights": str(weights_path),
        "source_points": [str(path) for path in point_paths],
        "holdout": selected_holdout,
        "agents": len(agents),
        "persona_trait": persona_trait,
        "minimum_weight": minimum_weight,
        "retained_mass_before_renormalization": original_mass,
        "persona_contract": (
            f"Each Agent stores its second-person persona in the visible `{persona_trait}` trait. "
            "Umriss does not set a custom Agent instruction."
        ),
        "weight_contract": (
            "Each Agent stores its normalized coefficient as the hidden `_weight` trait. "
            "EDSL excludes underscore-prefixed traits from prompts but does not automatically perform weighted sampling."
        ),
    }
    manifest_path = output_path.with_name(f"{output_path.stem}_manifest.json")
    write_json(manifest_path, manifest)
    return {**manifest, "manifest_path": str(manifest_path)}
