"""Small stand-ins: a tiny scratch GPT, a tiny MLX model on disk, and a planted capture."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from toolmri.backends.gpt import GPTBackend, runs_folder
from toolmri.capture import Capture
from toolmri.dataset import build_cases, load_catalog
from toolmri.scratch.model import GPTConfig, ScratchGPT
from toolmri.scratch.tokenizer import BPETokenizer

SPECIAL = ["<|endoftext|>", "<|pad|>", "<|tools|>", "<|user|>", "<|call|>", "<|end|>"]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    has_mlx = importlib.util.find_spec("mlx_lm") is not None
    has_checkpoint = (runs_folder() / "toolcall" / "full.pt").exists()
    for item in items:
        if item.get_closest_marker("mlx") and not has_mlx:
            item.add_marker(pytest.mark.skip(reason="the mlx extra is not installed"))
        if item.get_closest_marker("checkpoint") and not has_checkpoint:
            item.add_marker(pytest.mark.skip(reason="the trained GPT is not on this machine"))


@pytest.fixture(scope="session")
def tiny_gpt() -> GPTBackend:
    tokenizer = BPETokenizer([(103, 101), (256, 116)], SPECIAL)  # "ge", "get"
    torch.manual_seed(0)
    config = GPTConfig(len(tokenizer), block_size=512, n_layer=3, n_head=2, d_model=16)
    return GPTBackend("tiny", ScratchGPT(config).eval(), tokenizer)


@pytest.fixture(scope="session")
def planted() -> Capture:
    """Layer 0 is noise. Layer 1 knows the right tool. Layer 2 knows the tool that was written.

    One call in four is wrong, and the wrong tool is always the look-alike.
    """
    catalog = load_catalog("home12")
    cases = [c for c in build_cases(catalog) if int(c.case_id[-1]) < 4]
    names = catalog.tool_names
    rng = np.random.default_rng(0)
    axes = np.eye(16, dtype=np.float32)
    states = rng.normal(0, 0.05, (len(cases), 2, 3, 16)).astype(np.float32)
    written = []
    for i, case in enumerate(cases):
        wrong = case.split in ("dev", "test") and rng.random() < 0.25
        written.append(catalog.tool(case.gold).partner if wrong else case.gold)
        states[i, :, 1] += axes[names.index(case.gold)]
        states[i, :, 2] += axes[names.index(written[i])]
    scores = [
        tuple(-0.1 if n == w else -3.0 for n in c.offered)
        for c, w in zip(cases, written, strict=True)
    ]
    meta = {"model": "planted", "revision": "none", "rows_per_wording": 4, "blocks": 2, "width": 16}
    return Capture("planted", catalog, cases, states, written, scores, scores, meta)


@pytest.fixture(scope="session")
def tiny_mlx_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-block Qwen2-shaped model with random weights, saved the way mlx-lm saves models."""
    import json

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen2
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    folder = tmp_path_factory.mktemp("tiny-mlx")
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    tokenizer.chat_template = (
        "{% for t in tools %}{{ t | tojson }}\n{% endfor %}"
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "<|im_start|>assistant\n"
    )
    tokenizer.save_pretrained(folder)
    config = {
        "model_type": "qwen2",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 264,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "eos_token_id": tokenizer.eos_token_id,
    }
    (folder / "config.json").write_text(json.dumps(config))
    mx.random.seed(0)
    model = qwen2.Model(qwen2.ModelArgs.from_dict(config))
    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(model.parameters())))
    return folder
