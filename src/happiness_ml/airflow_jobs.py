"""Call the existing training API from an Airflow scheduled task."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.request import Request, urlopen


def trigger_training(api_base_url: str | None = None) -> dict[str, Any]:
    """Run training through the API so registry promotion guards remain in effect."""
    base_url = api_base_url or os.environ.get("HAPPINESS_API_URL", "http://api:8000")
    request = Request(
        f"{base_url.rstrip('/')}/train",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=600) as response:
        if response.status != 200:
            raise RuntimeError(f"Training API returned HTTP {response.status}")
        result: Any = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("Training API returned a non-object response")
    if not isinstance(result.get("best_model"), str) or not isinstance(result.get("promoted"), bool):
        raise ValueError("Training API response is missing model selection or promotion status")
    if not isinstance(result.get("validation_mae"), (int, float)):
        raise ValueError("Training API response is missing validation MAE")
    return result
