from __future__ import annotations

from pathlib import Path

import yaml


def load_templates(path: str | Path = "configs/rh56e2_grasp_templates.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def select_template(probabilities: dict[str, float], templates: dict | None = None) -> str:
    """Pick the highest-probability grasp that has an RH56E2 template."""
    templates = templates or load_templates()
    valid_scores = {
        grasp_type: score
        for grasp_type, score in probabilities.items()
        if grasp_type in templates
    }
    if not valid_scores:
        raise ValueError("No predicted grasp type has a matching RH56E2 template.")
    return max(valid_scores, key=valid_scores.get)
