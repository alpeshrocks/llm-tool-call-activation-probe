"""Switch rates per layer and kind of push, from the raw steering rows."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from toolmri.freeze import RESULTS
from toolmri.stats import bootstrap, cluster_samples
from toolmri.steering import steer_path


def summarise(path: Path) -> dict[str, Any]:
    header, *rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    codes = np.array([list(r["codes"]) for r in rows])
    same_start = np.array([r["same_first_token"] for r in rows])
    # Each target tool appears in many rows, so targets are resampled, not rows.
    samples = cluster_samples([r["target"] for r in rows])
    table = {}
    for column, label in enumerate(header["conditions"]):
        hit = (codes[:, column] == "t").astype(np.float64)
        low, high = bootstrap(lambda i, h=hit: float(h[i].mean()), samples)  # type: ignore[misc]
        table[label] = {
            "target": float(hit.mean()),
            "low": low,
            "high": high,
            "kept_source": float((codes[:, column] == "s").mean()),
            "other_offered": float((codes[:, column] == "o").mean()),
            "not_offered": float((codes[:, column] == "x").mean()),
            "target_when_names_start_alike": float(hit[same_start].mean())
            if same_start.any()
            else None,
            "target_when_names_start_differently": float(hit[~same_start].mean()),
        }
    loads = [r["load"] for r in rows]
    return {
        "run": {k: v for k, v in header.items() if k != "conditions"},
        "requests": len(rows),
        "requests_whose_names_start_alike": int(same_start.sum()),
        "load_average_range": [min(loads), max(loads)],
        "conditions": table,
    }


def write_summary(model: str, catalog: str) -> dict[str, Any] | None:
    path = steer_path(model, catalog)
    if not path.exists():
        return None
    summary = summarise(path)
    out = RESULTS / f"steer-{model}-{catalog}.json"
    out.write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
    return summary
