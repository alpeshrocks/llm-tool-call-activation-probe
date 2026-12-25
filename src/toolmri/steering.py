"""Push the model from one tool to another and see whether it follows.

For a request that asks for tool a, add `strength * (vector_b - vector_a)` to the state just
before the name, at one layer, and let the model write the name. Three kinds of push share the
same length: the tool difference, a random direction, and the direction that only raises the
first token of b's name in the output (the paper's "output direction").
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from toolmri.backends.base import POSITIONS, Backend, Edit, FloatArray
from toolmri.capture import Capture, raw_path
from toolmri.dataset import FIT_SPLITS, SteerCase, build_steer_cases
from toolmri.vectors import tool_vectors

STRENGTHS = (0.5, 1.0, 2.0)
KINDS = ("tool", "random", "output")


@dataclass(frozen=True)
class Condition:
    kind: str
    layer: int
    strength: float

    @property
    def label(self) -> str:
        return f"{self.kind}@{self.layer}x{self.strength:g}"


NO_EDIT = Condition("none", 1, 0.0)


def spread_layers(blocks: int, wanted: int = 6) -> list[int]:
    """Evenly spaced layers that always include the last one."""
    return sorted({round(blocks * i / wanted) for i in range(1, wanted + 1)} - {0})


def conditions(blocks: int) -> list[Condition]:
    out = [NO_EDIT]
    for layer in spread_layers(blocks):
        out += [Condition("tool", layer, s) for s in STRENGTHS]
        out += [Condition(kind, layer, 1.0) for kind in KINDS if kind != "tool"]
    return out


def name_vectors(capture: Capture) -> FloatArray:
    """Tool vectors just before the name, `[tool, layer, width]`, from fitting wordings only."""
    names = capture.catalog.tool_names
    keep = [i for i, c in enumerate(capture.cases) if c.split in FIT_SPLITS]
    labels = np.array([names.index(capture.cases[i].gold) for i in keep], dtype=np.int64)
    states = capture.states[keep][:, POSITIONS.index("name")]
    return tool_vectors(states, labels, len(names))


def push(
    condition: Condition,
    difference: FloatArray,
    output: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """The vector to add. Every kind has the length of the tool difference at that layer."""
    if condition.kind == "none":
        return np.zeros_like(difference)
    if condition.kind == "tool":
        return condition.strength * difference
    other = output if condition.kind == "output" else rng.standard_normal(difference.shape)
    size = float(np.linalg.norm(other))
    if size < 1e-9:  # both names start with the same token, so there is nothing to raise
        return np.zeros_like(difference)
    scale = condition.strength * float(np.linalg.norm(difference)) / size
    return (scale * other).astype(np.float32)


def outcome(written: str, case: SteerCase) -> str:
    """t: the target. s: the tool that was asked for. o: another offered tool. x: anything else."""
    if written == case.target:
        return "t"
    if written == case.source:
        return "s"
    return "o" if written in case.case.offered else "x"


def steer_path(model: str, catalog: str) -> Path:
    return raw_path(model, catalog).with_name(f"steer-{model}-{catalog}.jsonl")


def run_steering(backend: Backend, capture: Capture, per_pair: int, max_seconds: float) -> bool:
    """Append one line per request; finished requests are skipped on a second run."""
    catalog, names = capture.catalog, capture.catalog.tool_names
    vectors = name_vectors(capture)
    rows = backend.first_token_rows(names)
    plan = conditions(backend.n_blocks)
    path = steer_path(backend.name, catalog.name)
    header: dict[str, Any] = {
        "model": backend.name,
        "revision": backend.revision,
        "catalog": catalog.name,
        "requests_per_pair": per_pair,
        "conditions": [c.label for c in plan],
        "codes": "t target, s source, o other offered tool, x not an offered tool",
    }
    if path.exists():
        lines = path.read_text("utf-8").splitlines()
        if json.loads(lines[0]) != header:
            raise RuntimeError(f"{path} holds a different run; delete it to start again")
        done = {json.loads(line)["case_id"] for line in lines[1:]}
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(header) + "\n", "utf-8")
        done = set()
    started = time.monotonic()
    with path.open("a", encoding="utf-8") as out:
        for number, item in enumerate(build_steer_cases(catalog, per_pair=4)):
            if int(item.case.case_id.rsplit("-", 1)[1]) >= per_pair:
                continue
            if item.case.case_id in done:
                continue
            if time.monotonic() - started > max_seconds:
                return False
            a, b = names.index(item.source), names.index(item.target)
            rng = np.random.default_rng(number)
            output = rows[b] - rows[a]
            edits = [
                Edit(c.layer, push(c, vectors[b, c.layer] - vectors[a, c.layer], output, rng))
                for c in plan
            ]
            written = backend.write_edited(backend.prompt(catalog, item.case), edits)
            row = {
                "case_id": item.case.case_id,
                "template": item.case.template,
                "source": item.source,
                "target": item.target,
                "same_first_token": bool(np.allclose(output, 0.0)),
                "codes": "".join(outcome(w, item) for w in written),
                "load": round(os.getloadavg()[0], 1),
            }
            out.write(json.dumps(row) + "\n")
    return True
