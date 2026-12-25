import json
from pathlib import Path

import numpy as np
import pytest

from toolmri import capture as capture_module
from toolmri import steering
from toolmri.backends.gpt import GPTBackend
from toolmri.capture import Capture, load_capture, run_capture
from toolmri.dataset import build_steer_cases, load_catalog


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(capture_module, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(capture_module, "RESULTS", tmp_path / "results")
    return tmp_path


def test_a_stopped_capture_continues_and_loads(tiny_gpt: GPTBackend, folders: Path) -> None:
    catalog = load_catalog("home12")
    assert not run_capture(tiny_gpt, catalog, rows=1, max_seconds=0.0)
    with pytest.raises(FileNotFoundError, match="no finished capture"):
        load_capture("tiny", "home12")
    assert run_capture(tiny_gpt, catalog, rows=1, max_seconds=600)
    loaded = load_capture("tiny", "home12")
    assert loaded.states.shape == (len(catalog.templates), 2, 4, 16)
    assert len(loaded.written) == len(loaded.cases)
    with pytest.raises(RuntimeError, match="different run"):
        run_capture(tiny_gpt, catalog, rows=2, max_seconds=1)
    assert run_steering_is_resumable(tiny_gpt, loaded)


def run_steering_is_resumable(backend: GPTBackend, loaded: Capture) -> bool:
    assert not steering.run_steering(backend, loaded, 1, max_seconds=0.3)
    path = steering.steer_path("tiny", "home12")
    first = path.read_text()
    assert steering.run_steering(backend, loaded, 1, max_seconds=600)
    assert path.read_text().startswith(first)
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len({r["case_id"] for r in rows}) == len(rows) == 132
    return all(len(r["codes"]) == len(header["conditions"]) for r in rows)


def test_spread_layers_ends_at_the_last_block() -> None:
    assert steering.spread_layers(6) == [1, 2, 3, 4, 5, 6]
    assert steering.spread_layers(24) == [4, 8, 12, 16, 20, 24]
    assert steering.spread_layers(3)[-1] == 3


def test_all_pushes_have_the_length_of_the_tool_difference() -> None:
    rng = np.random.default_rng(0)
    difference = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    output = np.array([0.0, 0.0, 9.0], dtype=np.float32)
    for kind in steering.KINDS:
        vector = steering.push(steering.Condition(kind, 1, 1.0), difference, output, rng)
        assert np.linalg.norm(vector) == pytest.approx(5.0)
    assert not steering.push(steering.NO_EDIT, difference, output, rng).any()
    same_start = steering.push(steering.Condition("output", 1, 1.0), difference, output * 0, rng)
    assert not same_start.any()


def test_outcome_codes() -> None:
    case = build_steer_cases(load_catalog("home12"))[0]
    other = next(n for n in case.case.offered if n not in (case.source, case.target))
    written = [case.target, case.source, other, "made_up"]
    assert [steering.outcome(w, case) for w in written] == ["t", "s", "o", "x"]


def test_big_push_along_the_output_row_forces_the_first_token(tiny_gpt: GPTBackend) -> None:
    from toolmri.backends.base import Edit

    catalog = load_catalog("home12")
    case = build_steer_cases(catalog)[0].case
    quote = tiny_gpt.first_token_rows(['"'])[0] * 1e6
    written = tiny_gpt.write_edited(
        tiny_gpt.prompt(catalog, case), [Edit(tiny_gpt.n_blocks, quote.astype(np.float32))]
    )
    assert written == [""]
