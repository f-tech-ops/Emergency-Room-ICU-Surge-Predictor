"""Model artifact persistence and metadata registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


def model_artifact_path(artifacts_dir: Path, granularity: str, target_name: str, horizon_hours: int) -> Path:
    return artifacts_dir / "models" / f"{granularity}__{target_name}__h{horizon_hours}.joblib"


def save_model_bundle(
    artifacts_dir: str | Path,
    granularity: str,
    target_name: str,
    horizon_hours: int,
    bundle: dict[str, Any],
) -> Path:
    path = model_artifact_path(Path(artifacts_dir), granularity, target_name, horizon_hours)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(
    artifacts_dir: str | Path,
    granularity: str,
    target_name: str,
    horizon_hours: int,
) -> dict[str, Any]:
    path = model_artifact_path(Path(artifacts_dir), granularity, target_name, horizon_hours)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def save_json(path: str | Path, payload: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return p


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
