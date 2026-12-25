import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from toolmri.stats import auroc, bootstrap, cluster_samples, wilson
from toolmri.text_reader import WordReader
from toolmri.vectors import cosine, gap, margin, point, tool_vectors

SCORES = np.array([[0.9, 0.5, 0.95], [0.1, 0.4, 0.3]])
OFFERED = np.array([[True, True, False], [True, True, True]])


def test_tool_vectors_are_means_per_tool() -> None:
    states = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 5.0]], dtype=np.float32)
    vectors = tool_vectors(states, np.array([0, 0, 1]), 2)
    np.testing.assert_allclose(vectors, [[2.0, 0.0], [0.0, 5.0]])


def test_a_tool_without_examples_is_an_error() -> None:
    with pytest.raises(ValueError, match="no example requests"):
        tool_vectors(np.zeros((1, 2), dtype=np.float32), np.array([0]), 2)


def test_cosine_ignores_length_and_survives_zero() -> None:
    states = np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(cosine(states, np.eye(2, dtype=np.float32)), [[1, 0], [0, 0]])


def test_only_offered_tools_can_win() -> None:
    assert point(SCORES, OFFERED).tolist() == [0, 1]


def test_margin_is_negative_on_disagreement_and_gap_never_is() -> None:
    np.testing.assert_allclose(margin(SCORES, OFFERED, np.array([1, 1])), [-0.4, 0.1])
    np.testing.assert_allclose(gap(SCORES, OFFERED), [0.4, 0.1])


def test_auroc_agrees_with_scikit_learn_including_ties() -> None:
    rng = np.random.default_rng(1)
    risk = rng.integers(0, 6, 300).astype(float)
    wrong = rng.random(300) < 0.3
    assert auroc(risk, wrong) == pytest.approx(roc_auc_score(wrong, risk))
    assert np.isnan(auroc(risk, np.zeros(300, dtype=bool)))


def test_wilson_matches_a_known_value() -> None:
    low, high = wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)
    assert wilson(0, 0) == (0.0, 1.0)


def test_clusters_are_drawn_whole_and_widen_the_interval() -> None:
    clusters = [f"w{i // 10}" for i in range(200)]
    values = np.repeat(np.random.default_rng(0).random(20) < 0.5, 10).astype(float)
    sample = cluster_samples(clusters, repeats=1)[0]
    counts = np.bincount(sample, minlength=200).reshape(20, 10)
    assert (counts == counts[:, :1]).all()
    by_wording = bootstrap(lambda i: float(values[i].mean()), cluster_samples(clusters))
    by_row = bootstrap(
        lambda i: float(values[i].mean()), cluster_samples([str(i) for i in range(200)])
    )
    assert by_wording[1] - by_wording[0] > 2 * (by_row[1] - by_row[0])


def test_word_reader_learns_words_but_not_digits() -> None:
    requests = ["play jazz at 5", "play rock at 9", "open notes", "open docs"] * 3
    reader = WordReader(requests, np.array([0, 0, 1, 1] * 3), 2)
    for scores in (reader.log_probabilities, reader.similarities):
        assert scores(["play blues at 77"]).argmax() == 0
        assert scores(["open plan"]).argmax() == 1
    np.testing.assert_allclose(
        reader.log_probabilities(["play jazz at 5"]), reader.log_probabilities(["play jazz at 81"])
    )
