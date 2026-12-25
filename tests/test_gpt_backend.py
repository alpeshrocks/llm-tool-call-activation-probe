import numpy as np
import pytest
import torch

from toolmri.backends.base import Edit, name_from_text, name_in_call
from toolmri.backends.gpt import CLOSING, GPTBackend
from toolmri.dataset import build_cases, load_catalog
from toolmri.scratch.model import GPTConfig

CATALOG = load_catalog("home12")
CASES = build_cases(CATALOG)[:200:40]


def test_name_from_text() -> None:
    assert name_from_text('set_timer","arguments"') == "set_timer"
    assert name_from_text("set_timer") == ""


def test_tokenizer_round_trip_and_special_text_stays_plain(tiny_gpt: GPTBackend) -> None:
    t = tiny_gpt.tokenizer
    text = "get the <|call|> file, 12 °C"
    assert t.decode(t.encode(text)) == text
    assert t.special_id("<|call|>") not in t.encode(text)


def test_batched_states_equal_single_states(tiny_gpt: GPTBackend) -> None:
    prompts = [tiny_gpt.prompt(CATALOG, c) for c in CASES]
    offered = [c.offered for c in CASES]
    together = tiny_gpt.observe(prompts, offered)
    for prompt, names, batched in zip(prompts, offered, together, strict=True):
        alone = tiny_gpt.observe([prompt], [names])[0]
        np.testing.assert_allclose(batched.states, alone.states, atol=1e-4)
        np.testing.assert_allclose(batched.name_logprobs, alone.name_logprobs, atol=1e-3)
        assert batched.written == alone.written


def test_read_positions_are_the_call_mark_and_the_open_quote(tiny_gpt: GPTBackend) -> None:
    prompt = tiny_gpt.prompt(CATALOG, CASES[0])
    t = tiny_gpt.tokenizer
    assert prompt.ids[prompt.call_position] == t.special_id("<|call|>")
    assert t.decode(prompt.ids[prompt.call_position + 1 :]) == '{"name":"'


def test_name_score_matches_a_direct_calculation(tiny_gpt: GPTBackend) -> None:
    case, model, t = CASES[0], tiny_gpt.model, tiny_gpt.tokenizer
    prompt = tiny_gpt.prompt(CATALOG, case)
    seen = tiny_gpt.observe([prompt], [case.offered])[0]
    name = t.encode(case.offered[0] + CLOSING)
    ids = torch.tensor([[*prompt.ids, *name]])
    with torch.inference_mode():
        logprobs = model.logits(model.states(ids)[-1])[0].log_softmax(-1)
    start = len(prompt.ids)
    direct = sum(float(logprobs[start - 1 + i, token]) for i, token in enumerate(name))
    assert seen.name_logprobs[0] == pytest.approx(direct, abs=1e-3)


def test_edit_changes_only_its_layer_position_and_later_ones(tiny_gpt: GPTBackend) -> None:
    from toolmri.scratch.model import StateEdit

    ids = torch.tensor([[5, 6, 7, 8, 9]])
    additions = torch.zeros(4, 1, 16)
    additions[2, 0] = 1.0
    with torch.inference_mode():
        plain = tiny_gpt.model.states(ids)
        edited = tiny_gpt.model.states(ids, StateEdit(2, additions))
    assert torch.equal(plain[1], edited[1])
    torch.testing.assert_close(edited[2][0, 2] - plain[2][0, 2], torch.ones(16))
    assert torch.equal(plain[2][0, :2], edited[2][0, :2])
    assert torch.equal(plain[3][0, :2], edited[3][0, :2])
    assert not torch.allclose(plain[3][0, 3:], edited[3][0, 3:])


def test_zero_edit_writes_the_same_name(tiny_gpt: GPTBackend) -> None:
    prompt = tiny_gpt.prompt(CATALOG, CASES[1])
    zero = Edit(1, np.zeros(tiny_gpt.width, dtype=np.float32))
    plain = tiny_gpt.observe([prompt], [CASES[1].offered])[0].written
    assert tiny_gpt.write_edited(prompt, [zero, zero]) == [plain, plain]


def test_request_only_states_ignore_the_tools(tiny_gpt: GPTBackend) -> None:
    states = tiny_gpt.read_request("Set a timer.")
    assert states.shape == (2, 4, 16)
    ids = [tiny_gpt.tokenizer.special_id("<|user|>"), *tiny_gpt.tokenizer.encode("Set a timer.")]
    with torch.inference_mode():
        alone = tiny_gpt.model.states(torch.tensor([ids]))
    np.testing.assert_allclose(states[1, 2], alone[2][0, 1:].mean(dim=0).numpy(), atol=1e-5)


def test_name_in_call_reads_free_text() -> None:
    assert name_in_call('Sure. {"name" : "read_file", "arguments": {}}') == "read_file"
    assert name_in_call("I cannot do that.") == ""


def test_other_model_shapes_are_refused() -> None:
    with pytest.raises(ValueError, match="rotary"):
        GPTConfig.from_checkpoint({"vocab_size": 10, "pos": "learned", "norm": "rmsnorm"})


@pytest.mark.checkpoint
def test_trained_gpt_picks_the_right_tool_on_its_own_wordings() -> None:
    backend = GPTBackend.load("gpt-full")
    cases = [c for c in build_cases(CATALOG) if c.split == "seen" and c.case_id.endswith("-0")]
    seen = backend.observe([backend.prompt(CATALOG, c) for c in cases], [c.offered for c in cases])
    right = sum(o.written == c.gold for o, c in zip(seen, cases, strict=True))
    assert right >= len(cases) - 2  # the sibling reports 100% on 200 such requests


@pytest.mark.checkpoint
def test_forcing_the_opening_does_not_change_the_name() -> None:
    backend = GPTBackend.load("gpt-full")
    prompts = [backend.prompt(CATALOG, c) for c in CASES]
    forced = [o.written for o in backend.observe(prompts, [c.offered for c in CASES])]
    assert [backend.write_freely(p) for p in prompts] == forced
