"""Offline walk-through of the gate.

With the trained GPT and a saved gate on this machine it runs live. Otherwise it replays stored
readings and says so.
"""

import json
from collections.abc import Iterator

from toolmri.analysis import gate_path
from toolmri.backends.base import POSITIONS
from toolmri.backends.gpt import CHECKPOINTS, GPTBackend, runs_folder
from toolmri.dataset import Case, build_cases, load_catalog
from toolmri.freeze import RESULTS
from toolmri.gate import Gate

MODEL, CATALOG = "gpt-full", "home12"


def _stored() -> list[dict[str, object]]:
    path = RESULTS / "readings" / f"{MODEL}-{CATALOG}.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _chosen(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The first stored test request of each outcome."""
    counts: dict[tuple[bool, str], int] = {}
    out = []
    for row in rows:
        key = (row["written"] == row["gold"], str(row["gate"]))
        counts[key] = counts.get(key, 0) + 1
        if counts[key] == 1:
            out.append(row)
    return out


def _lines(case: Case, written: str, action: str, pointed: str) -> Iterator[str]:
    mark = "right" if written == case.gold else f"wrong, should be {case.gold}"
    yield f"request  {case.request}"
    yield f"on offer {', '.join(case.offered)}"
    yield f"written  {written} ({mark})"
    yield f"gate     {action.upper()}, the hidden state points to {pointed}"
    yield ""


def demo() -> Iterator[str]:
    cases = {c.case_id: c for c in build_cases(load_catalog(CATALOG))}
    chosen = _chosen(_stored())
    saved = gate_path(MODEL, CATALOG)
    if not saved.exists() or not (runs_folder() / CHECKPOINTS[MODEL]).exists():
        yield "Replaying stored readings: the trained GPT or its saved gate is not on this machine."
        yield ""
        layer = json.loads((RESULTS / f"{MODEL}-{CATALOG}.json").read_text("utf-8"))["gate"][
            "layer"
        ]
        for row in chosen:
            case, pointed = cases[str(row["case_id"])], row["pointed"]
            assert isinstance(pointed, list)
            yield from _lines(case, str(row["written"]), str(row["gate"]), str(pointed[layer]))
        return
    gate, backend = Gate.load(saved), GPTBackend.load(MODEL)
    yield f"Live run on the 3.4M-parameter GPT. The gate reads layer {gate.layer}."
    yield ""
    catalog = load_catalog(CATALOG)
    for row in chosen:
        case = cases[str(row["case_id"])]
        seen = backend.observe([backend.prompt(catalog, case)], [case.offered])[0]
        state = seen.states[POSITIONS.index("name"), gate.layer]
        verdict = gate.check(state, seen.written, case.offered)
        yield from _lines(case, seen.written, verdict.action, verdict.pointed)
