"""Model training helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import cross_validate


@dataclass
class CVResult:
    model_name: str
    scores: dict[str, float]


def evaluate_with_cv(
    model,
    X,
    y,
    *,
    cv,
    scoring: dict[str, str] | list[str] | str,
    model_name: str = "model",
) -> CVResult:
    """Run cross-validation and return mean scores."""
    result = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False)
    scores = {
        key.replace("test_", ""): float(np.mean(values))
        for key, values in result.items()
        if key.startswith("test_")
    }
    return CVResult(model_name=model_name, scores=scores)
