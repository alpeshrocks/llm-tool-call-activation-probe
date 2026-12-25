import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from toolmri import analysis
from toolmri.capture import Capture
from toolmri.gate import Gate

GATE = Gate(("a", "b", "c"), np.eye(3, dtype=np.float32), layer=2, threshold=0.2)


@pytest.mark.parametrize(
    ("state", "written", "action", "pointed"),
    [
        ([1.0, 0.0, 0.0], "a", "run", "a"),
        ([1.0, 0.0, 0.0], "b", "stop", "a"),
        ([1.0, 0.9, 0.0], "a", "ask", "a"),
        ([1.0, 0.0, 0.0], "zzz", "stop", "a"),
        ([0.5, 0.0, 1.0], "a", "run", "a"),  # c is close but was not on offer
    ],
)
def test_gate_verdicts(state: list[float], written: str, action: str, pointed: str) -> None:
    verdict = GATE.check(np.array(state, dtype=np.float32), written, ("a", "b"))
    assert (verdict.action, verdict.pointed) == (action, pointed)


def test_gate_refuses_a_tool_it_has_no_vector_for() -> None:
    with pytest.raises(ValueError, match="no tool vector"):
        GATE.check(np.zeros(3, dtype=np.float32), "a", ("a", "new"))


def test_gate_survives_saving(tmp_path: Path) -> None:
    GATE.save(tmp_path / "g.npz")
    loaded = Gate.load(tmp_path / "g.npz")
    assert (loaded.tools, loaded.layer, loaded.threshold) == (GATE.tools, 2, 0.2)
    np.testing.assert_array_equal(loaded.vectors, GATE.vectors)


@pytest.fixture(scope="module")
def result(planted: Capture, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    folder = tmp_path_factory.mktemp("out")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(analysis, "RESULTS", folder / "results")
        patch.setattr(analysis, "CACHE", folder / "cache")
        out = analysis.analyse(planted)
        rows = (folder / "results" / "readings" / "planted-home12.jsonl").read_text()
        assert len(rows.splitlines()) == out["rows"]["test"]
        assert json.loads((folder / "results" / "planted-home12.json").read_text())
    return out


def test_layers_are_read_for_what_they_hold(result: dict[str, Any]) -> None:
    noise, request, choice = result["reading"]["name"]
    assert noise["matches_request"]["share"] < 0.5
    assert request["matches_request"]["share"] == 1.0
    assert choice["matches_written"] == 1.0
    wrong = request["on_wrong_calls"]
    assert wrong["right_tool"] == wrong["n"] > 0
    assert choice["on_wrong_calls"]["written_tool"] == wrong["n"]


def test_shuffled_labels_fall_to_chance(result: dict[str, Any]) -> None:
    for layer in result["reading"]["name"]:
        assert abs(layer["shuffled_mean"] - result["words"]["chance"]) < 0.1


def test_gate_picks_the_layer_that_knows_the_request(result: dict[str, Any]) -> None:
    gate = result["gate"]
    assert gate["layer"] == 1
    signal = gate["signals"]["hidden state margin"]
    assert signal["auroc"] == 1.0
    rule = gate["disagreement_rule"]["hidden state"]
    assert (rule["caught_share"], rule["right_blocked"]) == (1.0, 0)
    assert gate["replacing_instead_of_stopping"] == {"fixed": gate["test_wrong"], "broken": 0}


def test_a_signal_that_ignores_the_errors_scores_half(result: dict[str, Any]) -> None:
    # The planted model is equally sure of right and wrong calls.
    signal = result["gate"]["signals"]["own probability of the name"]
    assert signal["auroc"] == pytest.approx(0.5)
    assert signal["difference_interval"][0] > 0.3


def test_a_request_only_reading_that_is_as_good_leaves_no_gain(
    planted: Capture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analysis, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(analysis, "CACHE", tmp_path / "cache")
    free = tmp_path / "free.jsonl"
    test = [i for i, c in enumerate(planted.cases) if c.split == "test"][:3]
    rows = [
        {"case_id": planted.cases[i].case_id, "gold": planted.cases[i].gold, "written_freely": w}
        for i, w in zip(test, [planted.written[test[0]], "", "made_up"], strict=True)
    ]
    free.write_text("\n".join(json.dumps(r) for r in rows))
    # Pooling 1 holds the states that know the request; pooling 0 holds noise.
    alone = planted.states[:, :, :1].copy()
    alone[:, 1, 0] = planted.states[:, 1, 1]
    out = analysis.analyse(planted, alone, free)
    pair = out["reading_against_request_only"]
    assert (pair["pooling"], pair["layer"]) == ("mean over the request", 0)
    assert pair["difference"] == 0.0
    assert abs(out["gate"]["adding_it_to_the_request_only_reading"]["auroc_gain"]) < 0.01
    check = out["free_writing_check"]
    assert (check["requests"], check["wrote_a_call"], check["same_name_as_forced"]) == (3, 2, 1)


def test_a_random_network_is_scored_on_the_same_calls(
    planted: Capture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analysis, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(analysis, "CACHE", tmp_path / "cache")
    noise = np.random.default_rng(5).normal(size=planted.states[:, 1].shape).astype(np.float32)
    twins = {"noise": noise, "copy": planted.states[:, 1]}
    out = analysis.analyse(planted, never_trained=twins)["never_trained"]
    assert [row["network"] for row in out] == ["noise", "copy"]
    assert abs(out[0]["auroc"] - 0.5) < 0.15
    assert out[0]["difference_interval"][0] > 0.2
    assert out[1]["hidden_state_minus_this"] == 0.0


def test_a_model_that_never_names_an_offered_tool_is_reported_not_crashed(
    planted: Capture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analysis, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(analysis, "CACHE", tmp_path / "cache")
    out = analysis.analyse(replace(planted, written=["made_up"] * len(planted.cases)))
    assert out["model"]["not_offered"] == out["rows"]["test"]
    assert out["gate"]["test_calls"] == 0
    assert not out["gate"]["enough_errors"]
    assert out["examples"] == []


def test_threshold_holds_back_at_most_the_budget() -> None:
    values = np.arange(100, dtype=np.float64)
    right = np.ones(100, dtype=bool)
    cut = analysis._threshold(values, right)
    assert (values[right] < cut).mean() <= analysis.BLOCK_BUDGET


def test_first_token_margin_skips_names_with_the_same_start() -> None:
    first = np.array([[-0.1, -0.1, -2.0], [-0.1, -0.1, -np.inf]])
    out = analysis._first_token_margin(first, np.array([0, 0]))
    np.testing.assert_allclose(out, [1.9, 0.0])
