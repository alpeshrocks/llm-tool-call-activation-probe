"""Build the scan page: one self-contained HTML file made only from the stored results."""

import json
from pathlib import Path
from typing import Any

from toolmri.freeze import ROOT
from toolmri.report import RUNS, TWINS, load_result

OUT = ROOT / "docs" / "scan.html"
GATE_LINES = (
    ("hidden state margin", "Hidden state"),
    ("words of the request", "Words alone"),
    ("own margin, whole names", "Model's own probability"),
    ("same model, request only", "Same model, request only"),
)


def _steering(model: str, catalog: str) -> dict[str, Any] | None:
    s = load_result(model, catalog, "steer-")
    if s is None:
        return None
    pushed = [k for k in s["conditions"] if not k.startswith("none")]
    layers = sorted({int(k.split("@")[1].split("x")[0]) for k in pushed})
    lines = {
        name: [s["conditions"][f"{kind}@{layer}x1"]["target"] for layer in layers]
        for kind, name in (
            ("tool", "Tool difference"),
            ("output", "Output direction"),
            ("random", "Random direction"),
        )
    }
    return {
        "layers": layers,
        "lines": lines,
        "none": s["conditions"]["none@1x0"]["target"],
        "requests": s["requests"],
    }


def _random_twin(catalog: str) -> list[float] | None:
    """Mean reading accuracy per layer of the never-trained copies of the scratch GPT."""
    found = [load_result(m, catalog) for m in TWINS if m.startswith("gpt-random")]
    if catalog != "home12" or any(r is None for r in found):
        return None
    columns = [[x["matches_request"]["share"] for x in r["reading"]["name"]] for r in found if r]
    return [sum(c) / len(c) for c in zip(*columns, strict=True)]


def _run(model: str, catalog: str, title: str) -> dict[str, Any] | None:
    r = load_result(model, catalog)
    if r is None:
        return None
    layers, gate = r["reading"]["name"], r["gate"]
    signals = gate["signals"]
    return {
        "title": f"{title}, {'home tools' if catalog == 'home12' else 'support tools'}",
        "blocks": r["run"]["blocks"],
        "rows": r["model"]["right_tool"]["n"],
        "model_right": r["model"]["right_tool"]["share"],
        "words": r["words"]["words"]["share"],
        "alone": r.get("reading_against_request_only", {}).get("rival"),
        "chance": r["words"]["chance"],
        "state": [x["matches_request"]["share"] for x in layers],
        "shuffled": [x["shuffled_mean"] for x in layers],
        "untrained": _random_twin(catalog) if model == "gpt-full" else None,
        "wrong": [x["on_wrong_calls"] for x in layers],
        "gate_layer": gate["layer"],
        "enough": gate["enough_errors"],
        "blocked": gate["curve_blocked"],
        "caught": {
            label: signals[name]["curve_caught"] for name, label in GATE_LINES if name in signals
        },
        "test_wrong": gate["test_wrong"],
        "test_calls": gate["test_calls"],
        "examples": r["examples"],
        "steering": _steering(model, catalog),
    }


def page_data() -> list[dict[str, Any]]:
    return [run for run in (_run(*spec) for spec in RUNS) if run is not None]


def build(out: Path = OUT) -> Path:
    data = page_data()
    if not data:
        raise FileNotFoundError("no result files to draw; run `toolmri analyse` first")
    # "</" cannot appear inside a script block, or the browser would end it early.
    body = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    template = Path(__file__).with_name("scan_template.html").read_text("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__DATA__", body), "utf-8")
    return out
