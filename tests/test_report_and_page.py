import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from toolmri import analysis, report, scan_page, steer_summary
from toolmri.capture import Capture
from toolmri.dataset import build_steer_cases
from toolmri.steering import conditions


@pytest.fixture(scope="module")
def stored(planted: Capture, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Result files for one planted run, saved under a real run's name."""
    folder = tmp_path_factory.mktemp("results")
    meta = {
        **planted.meta,
        "cases": len(planted.cases),
        "prompt_tokens": 1,
        "load_average_range": [1.0, 2.0],
    }
    plan = conditions(2)
    header = {"model": "gpt-full", "conditions": [c.label for c in plan]}
    rows = [
        {
            "source": s.source,
            "target": s.target,
            "same_first_token": s.source.split("_")[0] == s.target.split("_")[0],
            "codes": "".join("t" if c.kind == "tool" and c.layer == 2 else "s" for c in plan),
            "load": 1.0,
        }
        for s in build_steer_cases(planted.catalog, per_pair=1)
    ]
    path = folder / "steer.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [header, *rows]))
    with pytest.MonkeyPatch.context() as patch:
        for module in (analysis, report, steer_summary):
            patch.setattr(module, "RESULTS", folder)
        patch.setattr(analysis, "CACHE", folder / "cache")
        patch.setattr(steer_summary, "steer_path", lambda *_: path)
        analysis.analyse(replace(planted, model="gpt-full", meta=meta))
        steer_summary.write_summary("gpt-full", "home12")
        yield folder


def test_steering_summary_counts_targets(stored: Path) -> None:
    summary = json.loads((stored / "steer-gpt-full-home12.json").read_text())
    assert summary["requests"] == 132
    assert summary["requests_whose_names_start_alike"] == 2  # set_timer and set_thermostat
    assert summary["conditions"]["tool@2x1"]["target"] == 1.0
    assert summary["conditions"]["tool@1x1"]["target"] == 0.0
    assert summary["conditions"]["none@1x0"]["kept_source"] == 1.0


def test_missing_runs_are_marked_and_readme_text_is_kept(stored: Path, tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{report.BEGIN}\nSTALE TABLE\n{report.END}\nafter\n")
    text = report.write_report(readme).read_text()
    assert "Not yet run." in text
    updated = readme.read_text()
    assert updated.startswith("before\n")
    assert updated.endswith("\nafter\n")
    assert "STALE TABLE" not in updated
    assert report.MISSING in updated


def test_page_is_one_file_with_no_outside_assets(stored: Path, tmp_path: Path) -> None:
    html = scan_page.build(tmp_path / "scan.html").read_text()
    assert not re.search(r"https?://|src=|@import|url\(", html)
    found = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    assert found
    data = json.loads(found.group(1))
    assert [run["title"] for run in data] == ["Scratch GPT, 3.4M, home tools"]
    assert len(data[0]["state"]) == 3
    assert data[0]["examples"]


def test_page_draws_only_the_layers_that_were_pushed(
    stored: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = [
        "none@1x0",
        *[f"{kind}@{n}x1" for n in (4, 8) for kind in ("tool", "random", "output")],
    ]
    summary = {"requests": 1, "conditions": {label: {"target": 0.5} for label in labels}}
    monkeypatch.setattr(scan_page, "load_result", lambda *_: summary)
    drawn = scan_page._steering("any", "home12")
    assert drawn
    assert drawn["layers"] == [4, 8]


def test_number_formats() -> None:
    assert report.pct(0.1234) == "12.3%"
    assert report.pct(float("nan")) == "n/a"
    assert report.signed_span(-0.01, 0.02) == "[-1.0, +2.0]"
    assert np.isfinite(float(report.num(0.5)))
