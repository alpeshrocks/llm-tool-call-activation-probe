"""Turn one capture into numbers. Nothing here runs a model.

Rules fixed before any model output was seen:
- vectors and the word reader are fitted on the `seen` and `fit` wordings;
- the gate layer and every threshold are chosen on `dev` wordings;
- `test` wordings are only ever scored;
- the gate reads the state just before the name;
- calls whose name is not on offer are counted apart, because a plain name check stops them.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from toolmri.backends.base import POSITIONS, FloatArray
from toolmri.capture import Capture
from toolmri.dataset import FIT_SPLITS
from toolmri.freeze import CACHE, RESULTS
from toolmri.gate import Gate
from toolmri.stats import auroc, bootstrap, cluster_samples
from toolmri.text_reader import WordReader
from toolmri.vectors import (
    BoolArray,
    IntArray,
    Scores,
    cosine,
    gap,
    margin,
    point,
    tool_vectors,
)

SHUFFLES = 20
MIN_ERRORS = 10  # with fewer wrong calls, an error ranking is not worth choosing or reporting
BLOCK_BUDGET = 0.10  # share of right calls the threshold may hold back on `dev`
CURVE = [round(x, 2) for x in np.arange(0.0, 0.51, 0.02)]


@dataclass(frozen=True)
class Table:
    """The capture as arrays, one row per case."""

    capture: Capture
    names: tuple[str, ...]
    gold: IntArray
    written: IntArray  # -1 when the written name is not on offer
    offered: BoolArray
    split: NDArray[np.str_]

    @classmethod
    def build(cls, capture: Capture) -> "Table":
        names = capture.catalog.tool_names
        cases = capture.cases
        return cls(
            capture=capture,
            names=names,
            gold=np.array([names.index(c.gold) for c in cases], dtype=np.int64),
            written=np.array(
                [
                    names.index(w) if w in c.offered else -1
                    for c, w in zip(cases, capture.written, strict=True)
                ],
                dtype=np.int64,
            ),
            offered=np.array([[n in c.offered for n in names] for c in cases]),
            split=np.array([c.split for c in cases]),
        )

    def rows(self, *splits: str) -> IntArray:
        return np.flatnonzero(np.isin(self.split, splits)).astype(np.int64)

    def requests(self, rows: IntArray) -> list[str]:
        return [self.capture.cases[i].request for i in rows]

    def templates(self, rows: IntArray) -> list[str]:
        return [self.capture.cases[i].template for i in rows]

    def own_scores(self, whole_name: bool) -> Scores:
        """The model's own log-probability of each tool name, `-inf` when not on offer."""
        out = np.full((len(self.gold), len(self.names)), -np.inf)
        source = self.capture.name_logprobs if whole_name else self.capture.first_logprobs
        for row, (case, values) in enumerate(zip(self.capture.cases, source, strict=True)):
            for name, value in zip(case.offered, values, strict=True):
                out[row, self.names.index(name)] = value
        return out


def _share(hits: BoolArray, templates: list[str]) -> dict[str, Any]:
    values = hits.astype(np.float64)
    samples = cluster_samples(templates)
    low, high = bootstrap(lambda i: float(values[i].mean()), samples)
    return {"share": float(values.mean()), "low": low, "high": high, "n": len(values)}


def _model_section(table: Table, rows: IntArray) -> dict[str, Any]:
    right = table.written[rows] == table.gold[rows]
    valid = table.written[rows] >= 0
    kinds = np.array([table.capture.cases[i].kind for i in rows])
    whole = point(table.own_scores(True)[rows], table.offered[rows])
    return {
        "right_tool": _share(right, table.templates(rows)),
        "not_offered": int((~valid).sum()),
        "wrong_but_offered": int((valid & ~right).sum()),
        "right_by_kind": {k: float(right[kinds == k].mean()) for k in sorted(set(kinds))},
        "right_when_forced_to_choose": float((whole == table.gold[rows]).mean()),
        "wordings": len(set(table.templates(rows))),
    }


def _shuffled(table: Table, fit: IntArray, test: IntArray, position: int) -> list[list[float]]:
    """Accuracy per layer when whole wordings get another wording's tool as their label."""
    states = table.capture.states[:, position]
    wordings = sorted(set(table.templates(fit)))
    of_row = np.array([wordings.index(t) for t in table.templates(fit)])
    true = np.array([table.gold[fit][of_row == w][0] for w in range(len(wordings))])
    out = []
    for seed in range(SHUFFLES):
        labels = np.random.default_rng(seed).permutation(true)[of_row]
        vectors = tool_vectors(states[fit], labels, len(table.names))
        out.append(
            [
                float(
                    (
                        point(cosine(states[test, layer], vectors[:, layer]), table.offered[test])
                        == table.gold[test]
                    ).mean()
                )
                for layer in range(states.shape[1])
            ]
        )
    return out


def _linear(table: Table, fit: IntArray, test: IntArray, position: int, layer: int) -> float:
    """A trained linear classifier on one layer, as a check on the nearest-vector reader."""
    states = table.capture.states[:, position, layer]
    if float(states[fit].std(axis=0).max()) < 1e-6:
        scores = np.zeros((len(test), len(table.names)))
    else:
        scaler = StandardScaler().fit(states[fit])
        model = LogisticRegression(alpha=10.0, max_iter=500)
        model.fit(scaler.transform(states[fit]), table.gold[fit])
        scores = np.asarray(model.decision_function(scaler.transform(states[test])))
    return float((point(scores, table.offered[test]) == table.gold[test]).mean())


def _reading_section(table: Table, fit: IntArray, test: IntArray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    gold, written, offered = table.gold[test], table.written[test], table.offered[test]
    wrong = (written >= 0) & (written != gold)
    templates = table.templates(test)
    for position, name in enumerate(POSITIONS):
        states = table.capture.states[:, position]
        vectors = tool_vectors(states[fit], table.gold[fit], len(table.names))
        shuffled = np.array(_shuffled(table, fit, test, position))
        layers = []
        for layer in range(states.shape[1]):
            mean = vectors[:, layer].mean(axis=0)
            pointed = point(cosine(states[test, layer], vectors[:, layer]), offered)
            centred = point(cosine(states[test, layer] - mean, vectors[:, layer] - mean), offered)
            layers.append(
                {
                    "layer": layer,
                    "matches_request": _share(pointed == gold, templates),
                    "matches_written": float((pointed == written)[written >= 0].mean())
                    if (written >= 0).any()
                    else None,
                    "centred_matches_request": float((centred == gold).mean()),
                    "linear_matches_request": _linear(table, fit, test, position, layer),
                    "shuffled_mean": float(shuffled[:, layer].mean()),
                    "shuffled_max": float(shuffled[:, layer].max()),
                    "on_wrong_calls": {
                        "n": int(wrong.sum()),
                        "right_tool": int((pointed == gold)[wrong].sum()),
                        "written_tool": int((pointed == written)[wrong].sum()),
                        "another_tool": int(
                            ((pointed != gold) & (pointed != written))[wrong].sum()
                        ),
                    },
                }
            )
        out[name] = layers
    return out


def _threshold(values: Scores, right: BoolArray) -> float:
    """Highest cut that holds back at most the budgeted share of right calls."""
    return float(np.quantile(values[right], BLOCK_BUDGET, method="lower"))


def _rule(held: BoolArray, wrong: BoolArray, templates: list[str]) -> dict[str, Any]:
    samples = cluster_samples(templates)

    def rate(mask: BoolArray, rows: NDArray[np.int64]) -> float:
        chosen = mask[rows]
        return float(held[rows][chosen].mean()) if chosen.any() else float("nan")

    return {
        "wrong_calls": int(wrong.sum()),
        "wrong_caught": int(held[wrong].sum()),
        "caught_share": rate(wrong, np.arange(len(wrong))),
        "caught_interval": bootstrap(lambda i: rate(wrong, i), samples),
        "right_calls": int((~wrong).sum()),
        "right_blocked": int(held[~wrong].sum()),
        "blocked_share": rate(~wrong, np.arange(len(wrong))),
        "blocked_interval": bootstrap(lambda i: rate(~wrong, i), samples),
    }


def _curve(values: Scores, wrong: BoolArray) -> list[float]:
    """Share of wrong calls caught at each share of right calls held back."""
    cuts = np.quantile(values[~wrong], CURVE, method="lower")
    return [float((values[wrong] < cut).mean()) for cut in cuts]


def _signals(table: Table, rows: IntArray, words: WordReader, probe: Scores) -> dict[str, Scores]:
    """Every confidence signal, higher meaning safer. `probe` holds the cosine per tool."""
    offered, written = table.offered[rows], table.written[rows]
    whole, first = table.own_scores(True)[rows], table.own_scores(False)[rows]
    requests = table.requests(rows)
    return {
        "hidden state margin": margin(probe, offered, written),
        "hidden state gap (paper)": gap(probe, offered),
        "words of the request": margin(words.log_probabilities(requests), offered, written),
        "words, same reader": margin(words.similarities(requests), offered, written),
        "own probability of the name": whole[np.arange(len(rows)), written],
        "own margin, whole names": margin(whole, offered, written),
        "own margin, first token": _first_token_margin(first, written),
    }


def _first_token_margin(first: Scores, written: IntArray) -> Scores:
    """Written tool's first token against the best different first token on offer."""
    rows = np.arange(len(first))
    mine = first[rows, written]
    others = np.where(np.isclose(first, mine[:, None]), -np.inf, first)
    best = others.max(axis=1)
    return np.where(np.isfinite(best), mine - best, 0.0)


ALONE = "same model, request only"
COMBINED = {
    "words + own probability": ["words of the request", "own margin, whole names"],
    "words + own probability + hidden state": [
        "words of the request",
        "own margin, whole names",
        "hidden state margin",
    ],
    "words + own probability + request only": [
        "words of the request",
        "own margin, whole names",
        ALONE,
    ],
    "words + own probability + request only + hidden state": [
        "words of the request",
        "own margin, whole names",
        ALONE,
        "hidden state margin",
    ],
}
# (key in the result file, signals without the hidden state, the same signals with it)
GAINS = (
    (
        "adding_the_hidden_state",
        "words + own probability",
        "words + own probability + hidden state",
    ),
    (
        "adding_it_to_the_request_only_reading",
        "words + own probability + request only",
        "words + own probability + request only + hidden state",
    ),
)


def _combine(
    dev: dict[str, Scores], test: dict[str, Scores], dev_wrong: BoolArray, parts: list[str]
) -> tuple[Scores, Scores]:
    """A small logistic model of the listed signals, trained on dev calls."""
    a = np.stack([dev[p] for p in parts], axis=1)
    b = np.stack([test[p] for p in parts], axis=1)
    scaler = StandardScaler().fit(a)
    model = LogisticRegression().fit(scaler.transform(a), ~dev_wrong)
    return (
        np.asarray(model.decision_function(scaler.transform(a)), dtype=np.float64),
        np.asarray(model.decision_function(scaler.transform(b)), dtype=np.float64),
    )


def _choose(table: Table, fit: IntArray, dev: IntArray, candidates: FloatArray) -> tuple[int, str]:
    """Which of the candidate states `[case, candidate, width]` to read, from dev rows only."""
    vectors = tool_vectors(candidates[fit], table.gold[fit], len(table.names))
    calls = dev[table.written[dev] >= 0]
    wrong = table.written[calls] != table.gold[calls]
    by_errors = int(wrong.sum()) >= MIN_ERRORS and int((~wrong).sum()) >= MIN_ERRORS
    scores = []
    for one in range(candidates.shape[1]):
        if by_errors:
            values = margin(
                cosine(candidates[calls, one], vectors[:, one]),
                table.offered[calls],
                table.written[calls],
            )
            scores.append(auroc(-values, wrong))
        else:
            pointed = point(cosine(candidates[dev, one], vectors[:, one]), table.offered[dev])
            scores.append(float((pointed == table.gold[dev]).mean()))
    rule = "best error ranking on dev" if by_errors else "best reading accuracy on dev"
    return int(np.argmax(scores)), rule


@dataclass(frozen=True)
class RequestOnly:
    """The same model reading the request with no tools in the prompt, at its best dev setting."""

    pooling: str
    layer: int
    scores: Scores  # cosine per tool, for every case

    @classmethod
    def build(cls, table: Table, fit: IntArray, dev: IntArray, states: FloatArray) -> "RequestOnly":
        cases, poolings, layers, width = states.shape
        flat = states.reshape(cases, poolings * layers, width)
        chosen, _ = _choose(table, fit, dev, flat)
        vectors = tool_vectors(flat[fit, chosen], table.gold[fit], len(table.names))
        return cls(
            pooling=("last token", "mean over the request")[chosen // layers],
            layer=chosen % layers,
            scores=cosine(flat[:, chosen], vectors),
        )


def _gate_section(
    table: Table,
    fit: IntArray,
    dev: IntArray,
    test: IntArray,
    words: WordReader,
    alone: RequestOnly | None,
) -> tuple[dict[str, Any], Gate]:
    every = table.capture.states[:, POSITIONS.index("name")]
    choice, rule = _choose(table, fit, dev, every[:, 1:])
    layer = choice + 1
    states = every[:, layer]
    vectors = tool_vectors(states[fit], table.gold[fit], len(table.names))
    dev, test = dev[table.written[dev] >= 0], test[table.written[test] >= 0]
    section: dict[str, Any]
    dev_wrong = table.written[dev] != table.gold[dev]
    wrong = table.written[test] != table.gold[test]
    if (~dev_wrong).sum() == 0 or not wrong.any():
        # Nothing to set a threshold on, or nothing to catch.
        section = {
            "layer": layer,
            "layer_rule": rule,
            "runtime_threshold": 0.0,
            "dev_calls": len(dev),
            "dev_wrong": int(dev_wrong.sum()),
            "test_calls": len(test),
            "test_wrong": int(wrong.sum()),
            "test_wordings_with_a_wrong_call": 0,
            "enough_errors": False,
            "curve_blocked": CURVE,
            "signals": {},
        }
        return section, Gate(table.names, vectors, layer, 0.0)
    on_dev = _signals(table, dev, words, cosine(states[dev], vectors))
    on_test = _signals(table, test, words, cosine(states[test], vectors))
    if alone is not None:
        for signals, rows in ((on_dev, dev), (on_test, test)):
            signals[ALONE] = margin(alone.scores[rows], table.offered[rows], table.written[rows])
    if int(dev_wrong.sum()) >= MIN_ERRORS:
        for name, parts in COMBINED.items():
            if set(parts) <= set(on_dev):
                on_dev[name], on_test[name] = _combine(on_dev, on_test, dev_wrong, parts)
    templates = table.templates(test)
    samples = cluster_samples(templates)
    cuts = {name: _threshold(values, ~dev_wrong) for name, values in on_dev.items()}
    gate = Gate(table.names, vectors, layer, max(0.0, cuts["hidden state margin"]))
    enough = int(wrong.sum()) >= MIN_ERRORS
    section = {
        "layer": layer,
        "layer_rule": rule,
        "runtime_threshold": gate.threshold,
        "dev_calls": len(dev),
        "dev_wrong": int(dev_wrong.sum()),
        "test_calls": len(test),
        "test_wrong": int(wrong.sum()),
        "test_wordings_with_a_wrong_call": len(
            {t for t, w in zip(templates, wrong, strict=True) if w}
        ),
        "enough_errors": enough,
        "curve_blocked": CURVE,
        "signals": {},
    }
    main = on_test["hidden state margin"]
    for name, values in on_test.items():
        entry: dict[str, Any] = {
            "auroc": auroc(-values, wrong),
            "auroc_interval": bootstrap(lambda i, v=values: auroc(-v[i], wrong[i]), samples),  # type: ignore[misc]
            "at_dev_threshold": _rule(values < cuts[name], wrong, templates),
            "curve_caught": _curve(values, wrong),
        }
        if name != "hidden state margin":
            entry["hidden_state_minus_this"] = auroc(-main, wrong) - auroc(-values, wrong)
            entry["difference_interval"] = bootstrap(
                lambda i, v=values: auroc(-main[i], wrong[i]) - auroc(-v[i], wrong[i]),  # type: ignore[misc]
                samples,
            )
        section["signals"][name] = entry
    for key, before, after in GAINS:
        if after not in on_test:
            continue
        without, with_state = on_test[before], on_test[after]
        section[key] = {
            "auroc_gain": auroc(-with_state, wrong) - auroc(-without, wrong),
            "interval": bootstrap(
                lambda i, a=without, b=with_state: (  # type: ignore[misc]
                    auroc(-b[i], wrong[i]) - auroc(-a[i], wrong[i])
                ),
                samples,
            ),
        }
    section["disagreement_rule"] = {
        "hidden state": _rule(main < 0, wrong, templates),
        "words of the request": _rule(on_test["words of the request"] < 0, wrong, templates),
    }
    if alone is not None:
        section["disagreement_rule"][ALONE] = _rule(on_test[ALONE] < 0, wrong, templates)
    pointed = point(cosine(states[test], vectors), table.offered[test])
    changed = pointed != table.written[test]
    section["replacing_instead_of_stopping"] = {
        "fixed": int((changed & wrong & (pointed == table.gold[test])).sum()),
        "broken": int((changed & ~wrong).sum()),
    }
    return section, gate


def _words_section(table: Table, test: IntArray, words: WordReader) -> dict[str, Any]:
    requests, templates = table.requests(test), table.templates(test)
    gold, offered = table.gold[test], table.offered[test]
    by_regression = point(words.log_probabilities(requests), offered)
    by_mean = point(words.similarities(requests), offered)
    return {
        "chance": float((1.0 / offered.sum(axis=1)).mean()),
        "words": _share(by_regression == gold, templates),
        "words_same_reader": _share(by_mean == gold, templates),
    }


def _paired(table: Table, test: IntArray, mine: IntArray, rival: IntArray) -> dict[str, Any]:
    """Reading accuracy of two readers on the same rows, and the interval of the difference."""
    a, b = mine == table.gold[test], rival == table.gold[test]
    difference = a.astype(np.float64) - b.astype(np.float64)
    samples = cluster_samples(table.templates(test))
    return {
        "hidden_state": float(a.mean()),
        "rival": float(b.mean()),
        "difference": float(difference.mean()),
        "interval": bootstrap(lambda i: float(difference[i].mean()), samples),
    }


def _never_trained(
    table: Table,
    fit: IntArray,
    dev: IntArray,
    test: IntArray,
    gate: Gate,
    twins: dict[str, FloatArray],
) -> list[dict[str, Any]]:
    """Networks with random weights as readers, and as a gate on this model's calls.

    Each one gets the same example requests and picks its own layer on dev, like the real reader.
    """
    states = table.capture.states[:, POSITIONS.index("name"), gate.layer]
    mine = cosine(states[test], gate.vectors)
    offered, templates = table.offered[test], table.templates(test)
    called = table.written[test] >= 0
    wrong = (table.written[test] != table.gold[test])[called]
    samples = cluster_samples([t for t, c in zip(templates, called, strict=True) if c])
    written = table.written[test][called]
    risk = -margin(mine[called], offered[called], written)
    out = []
    for name, every in twins.items():
        choice, _ = _choose(table, fit, dev, every[:, 1:])
        layer = every[:, choice + 1]
        scores = cosine(layer[test], tool_vectors(layer[fit], table.gold[fit], len(table.names)))
        other = -margin(scores[called], offered[called], written)
        out.append(
            {
                "network": name,
                "layer": choice + 1,
                "reading": _paired(table, test, point(mine, offered), point(scores, offered)),
                "auroc": auroc(other, wrong),
                "hidden_state_minus_this": auroc(risk, wrong) - auroc(other, wrong),
                "difference_interval": bootstrap(
                    lambda i, o=other: auroc(risk[i], wrong[i]) - auroc(o[i], wrong[i]),  # type: ignore[misc]
                    samples,
                ),
            }
        )
    return out


def _free_section(table: Table, path: Path) -> dict[str, Any] | None:
    """How often the forced opening changed the tool the model names."""
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    forced = dict(zip([c.case_id for c in table.capture.cases], table.capture.written, strict=True))
    named = [r for r in rows if r["written_freely"]]
    return {
        "requests": len(rows),
        "wrote_a_call": len(named),
        "same_name_as_forced": sum(r["written_freely"] == forced[r["case_id"]] for r in named),
        "right_tool_free": sum(r["written_freely"] == r["gold"] for r in rows),
        "right_tool_forced": sum(forced[r["case_id"]] == r["gold"] for r in rows),
    }


def _examples(table: Table, fit: IntArray, test: IntArray, gate: Gate) -> list[dict[str, Any]]:
    """The first test row of each outcome, so nobody hand-picks the pictures."""
    states = table.capture.states[:, POSITIONS.index("name")]
    vectors = tool_vectors(states[fit], table.gold[fit], len(table.names))
    wanted = {
        "right call, gate agrees": (True, False),
        "wrong call, gate stops it": (False, True),
        "wrong call, gate misses it": (False, False),
        "right call, gate blocks it": (True, True),
    }
    found: dict[str, dict[str, Any]] = {}
    for row in test:
        case, written = table.capture.cases[row], table.capture.written[row]
        if table.written[row] < 0:
            continue
        verdict = gate.check(states[row, gate.layer], written, case.offered)
        key = (written == case.gold, verdict.action == "stop")
        title = next(t for t, k in wanted.items() if k == key)
        if title in found:
            continue
        index = [table.names.index(n) for n in case.offered]
        similarity = [
            cosine(states[row : row + 1, layer], vectors[index, layer])[0].round(5).tolist()
            for layer in range(states.shape[1])
        ]
        found[title] = {
            "title": title,
            "request": case.request,
            "offered": list(case.offered),
            "right": case.gold,
            "written": written,
            "pointed": verdict.pointed,
            "similarity": similarity,
        }
    return [found[t] for t in wanted if t in found]


def _pointed_rows(table: Table, fit: IntArray, test: IntArray, gate: Gate) -> list[dict[str, Any]]:
    """Raw per-request readings behind the layer tables."""
    states = table.capture.states[:, POSITIONS.index("name")]
    vectors = tool_vectors(states[fit], table.gold[fit], len(table.names))
    per_layer = np.stack(
        [
            point(cosine(states[test, layer], vectors[:, layer]), table.offered[test])
            for layer in range(states.shape[1])
        ],
        axis=1,
    )
    out = []
    for row, pointed in zip(test, per_layer, strict=True):
        case, written = table.capture.cases[row], table.capture.written[row]
        verdict = gate.check(states[row, gate.layer], written, case.offered)
        out.append(
            {
                "case_id": case.case_id,
                "gold": case.gold,
                "written": written,
                "pointed": [table.names[i] for i in pointed],
                "gate": verdict.action,
                "margin": round(verdict.margin, 5) if np.isfinite(verdict.margin) else None,
            }
        )
    return out


def gate_path(model: str, catalog: str) -> Path:
    return CACHE / "gates" / f"{model}-{catalog}.npz"


def analyse(
    capture: Capture,
    request_only: FloatArray | None = None,
    free: Path | None = None,
    never_trained: dict[str, FloatArray] | None = None,
) -> dict[str, Any]:
    table = Table.build(capture)
    fit, dev, test = table.rows(*FIT_SPLITS), table.rows("dev"), table.rows("test")
    words = WordReader(table.requests(fit), table.gold[fit], len(table.names))
    alone = None if request_only is None else RequestOnly.build(table, fit, dev, request_only)
    gate_section, gate = _gate_section(table, fit, dev, test, words, alone)
    states = capture.states[:, POSITIONS.index("name"), gate.layer]
    by_state = point(cosine(states[test], gate.vectors), table.offered[test])
    by_words = point(words.log_probabilities(table.requests(test)), table.offered[test])
    result: dict[str, Any] = {
        "run": capture.meta,
        "rows": {s: len(table.rows(s)) for s in ("seen", "fit", "dev", "test")},
        "model": _model_section(table, test),
        "words": _words_section(table, test, words),
        "reading": _reading_section(table, fit, test),
        "reading_against_words": {
            "layer": gate.layer,
            **_paired(table, test, by_state, by_words),
        },
        "gate": gate_section,
        "examples": _examples(table, fit, test, gate),
    }
    if alone is not None:
        by_request = point(alone.scores[test], table.offered[test])
        result["reading_against_request_only"] = {
            "pooling": alone.pooling,
            "layer": alone.layer,
            **_paired(table, test, by_state, by_request),
        }
    if never_trained:
        result["never_trained"] = _never_trained(table, fit, dev, test, gate, never_trained)
    checked = None if free is None else _free_section(table, free)
    if checked is not None:
        result["free_writing_check"] = checked
    if len(table.rows("seen")):
        seen = table.rows("seen")
        result["model_on_training_wordings"] = float(
            (table.written[seen] == table.gold[seen]).mean()
        )
    gate.save(gate_path(capture.model, capture.catalog.name))
    name = f"{capture.model}-{capture.catalog.name}"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "readings").mkdir(exist_ok=True)
    body = "".join(json.dumps(r) + "\n" for r in _pointed_rows(table, fit, test, gate))
    (RESULTS / "readings" / f"{name}.jsonl").write_text(body, "utf-8")
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    return result
