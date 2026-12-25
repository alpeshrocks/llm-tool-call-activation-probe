"""The MLX back end on a tiny random model. These tests check mechanics, not tool calling."""

from pathlib import Path

import numpy as np
import pytest

from toolmri.backends.base import Edit
from toolmri.dataset import build_cases, load_catalog

pytestmark = pytest.mark.mlx

CATALOG = load_catalog("support12")
CASE = build_cases(CATALOG)[0]


@pytest.fixture(scope="module")
def backend(tiny_mlx_folder: Path):  # type: ignore[no-untyped-def]
    from toolmri.backends.mlx_qwen import MLXBackend

    return MLXBackend.load("tiny", tiny_mlx_folder)


def _full_pass(backend, ids):  # type: ignore[no-untyped-def]
    """Every state and logit from one pass with no cache."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    normed, states = backend._run(mx.array([list(ids)]), [KVCache() for _ in range(2)])
    logits = backend._logits(normed)
    return np.stack([np.array(s[0]) for s in states]), np.array(logits[0]).astype(np.float64)


def test_prompt_ends_with_the_opening_of_a_call(backend) -> None:  # type: ignore[no-untyped-def]
    prompt = backend.prompt(CATALOG, CASE)
    text = backend.tokenizer.decode(list(prompt.ids))
    assert text.endswith('<tool_call>\n{"name": "')
    before = backend.tokenizer.decode(list(prompt.ids[: prompt.call_position + 1]))
    assert before.rstrip().endswith("assistant")
    assert all(name in before for name in CASE.offered)


def test_cached_states_equal_a_full_pass(backend) -> None:  # type: ignore[no-untyped-def]
    prompt = backend.prompt(CATALOG, CASE)
    seen = backend.observe([prompt], [CASE.offered])[0]
    states, _ = _full_pass(backend, prompt.ids)
    assert seen.states.shape == (2, 3, 32)
    np.testing.assert_allclose(seen.states[0], states[:, prompt.call_position], atol=1e-3)
    np.testing.assert_allclose(seen.states[1], states[:, prompt.name_position], atol=1e-3)


def test_name_scores_equal_a_full_pass(backend) -> None:  # type: ignore[no-untyped-def]
    from toolmri.backends.mlx_qwen import CLOSING

    prompt = backend.prompt(CATALOG, CASE)
    seen = backend.observe([prompt], [CASE.offered])[0]
    for name, score, first in zip(
        CASE.offered, seen.name_logprobs, seen.first_logprobs, strict=True
    ):
        ids = backend._encode(name + CLOSING)
        _, logits = _full_pass(backend, [*prompt.ids, *ids])
        logprobs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
        start = len(prompt.ids) - 1
        each = [logprobs[start + i, token] for i, token in enumerate(ids)]
        assert score == pytest.approx(sum(each), abs=1e-2)
        assert first == pytest.approx(each[0], abs=1e-3)


def test_edits_in_one_batch_do_not_touch_each_other(backend) -> None:  # type: ignore[no-untyped-def]
    prompt = backend.prompt(CATALOG, CASE)
    zero = np.zeros(32, dtype=np.float32)
    # Push hard towards the output row of the quote mark: that row alone must close at once.
    quote = backend.first_token_rows(['"'])[0]
    names = backend.write_edited(prompt, [Edit(1, zero), Edit(2, quote * 1000), Edit(2, zero)])
    plain = backend.observe([prompt], [CASE.offered])[0].written
    assert names[0] == names[2] == plain


def test_request_only_states_hold_no_tool_and_pool_the_request(backend) -> None:  # type: ignore[no-untyped-def]
    backend.tokenizer.chat_template = backend.tokenizer.chat_template.replace("in tools", "in []")
    states = backend.read_request("Stop order 5.")
    text = backend.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Stop order 5."}], add_generation_prompt=True, tokenize=False
    )
    ids = backend._encode(text)
    full, _ = _full_pass(backend, ids)
    start = len(backend._encode(text.split("Stop")[0]))
    size = len(backend._encode("Stop order 5."))
    assert states.shape == (2, 3, 32)
    np.testing.assert_allclose(states[0], full[:, -1], atol=1e-3)
    np.testing.assert_allclose(states[1], full[:, start : start + size].mean(axis=1), atol=1e-3)


def test_a_missing_folder_is_an_error_not_a_download(tmp_path: Path) -> None:
    from toolmri.backends.mlx_qwen import MLXBackend

    with pytest.raises(FileNotFoundError, match="never downloads"):
        MLXBackend.load("tiny", tmp_path / "absent")
