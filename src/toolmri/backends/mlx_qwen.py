"""Back end for Qwen2-style models in MLX format, loaded from a folder on this machine.

It never downloads: the path must exist, and the Hugging Face libraries are put in offline mode.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from toolmri.backends.base import (
    FREE_TOKENS,
    MAX_NAME_TOKENS,
    Edit,
    FloatArray,
    Observation,
    Prompt,
    name_from_text,
    name_in_call,
)
from toolmri.dataset import Case, Catalog

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mlx.core as mx
from mlx_lm import generate
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.utils import load

OPENING = '<tool_call>\n{"name": "'
CLOSING = '",'

KNOWN = {
    "qwen2.5-0.5b": ("Qwen2.5-0.5B-Instruct-4bit", "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"),
    "qwen2.5-1.5b": ("Qwen2.5-1.5B-Instruct-4bit", "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"),
}


def known_path(name: str) -> Path:
    """Where the Hugging Face cache keeps the pinned revision of a known model."""
    repo, revision = KNOWN[name]
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    return hub / f"models--mlx-community--{repo}" / "snapshots" / revision


class MLXBackend:
    def __init__(self, name: str, model: Any, tokenizer: Any, revision: str = "") -> None:
        self.name = name
        self.revision = revision
        self.model = model
        self.tokenizer = tokenizer
        self.n_blocks = len(model.model.layers)
        self.width = int(model.args.hidden_size)

    @classmethod
    def load(cls, name: str, path: Path | None = None) -> "MLXBackend":
        folder = path or known_path(name)
        if not (folder / "config.json").exists():
            raise FileNotFoundError(f"no MLX model at {folder}; this program never downloads one")
        revision = f"mlx-community/{KNOWN[name][0]}@{KNOWN[name][1]}" if path is None else path.name
        model, tokenizer = load(str(folder))[:2]
        return cls(name, model, tokenizer, revision)

    # ------------------------------------------------------------------ prompts

    def prompt(self, catalog: Catalog, case: Case) -> Prompt:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": catalog.tool(name).description,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in case.offered
        ]
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": case.request}],
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
        )
        ids = self._encode(text)
        return Prompt((*ids, *self._encode(OPENING)), call_position=len(ids) - 1)

    def _encode(self, text: str) -> list[int]:
        return [int(i) for i in self.tokenizer.encode(text, add_special_tokens=False)]

    # ------------------------------------------------------------------ forward passes

    def _run(
        self, tokens: Any, cache: list[KVCache], additions: Any | None = None
    ) -> tuple[Any, list[Any]]:
        """Final normed state, and the residual stream after the embedding and every block."""
        inner = self.model.model
        h = inner.embed_tokens(tokens)
        mask = create_attention_mask(h, cache[0])
        states = [h]
        for index, (block, layer_cache) in enumerate(zip(inner.layers, cache, strict=True)):
            h = block(h, mask, layer_cache)
            if additions is not None:
                h = h + additions[index + 1].astype(h.dtype)
            states.append(h)
        return inner.norm(h), states

    def _logits(self, normed: Any) -> Any:
        if self.model.args.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(normed)
        return self.model.lm_head(normed)

    @staticmethod
    def _copies(cache: list[KVCache], batch: int) -> list[KVCache]:
        """Independent caches for `batch` continuations of one shared prefix."""
        out = []
        for layer in cache:
            keys, values = layer.keys_and_values()
            copy = KVCache()
            copy.keys = mx.broadcast_to(keys, (batch, *keys.shape[1:]))
            copy.values = mx.broadcast_to(values, (batch, *values.shape[1:]))
            copy.offset = layer.offset
            out.append(copy)
        return out

    def _prefill(self, prompt: Prompt) -> tuple[list[KVCache], Any]:
        """Run everything but the last token. Returns the cache and the `call` states."""
        cache = [KVCache() for _ in range(self.n_blocks)]
        _, states = self._run(mx.array([prompt.ids[:-1]]), cache)
        call = mx.stack([s[0, prompt.call_position] for s in states]).astype(mx.float32)
        mx.eval(call, [c.state[:2] for c in cache])
        return cache, call

    def _write(self, logits: Any, cache: list[KVCache]) -> list[str]:
        """Greedy names for each row, given the logits that follow the prompt."""
        batch = logits.shape[0]
        tokens: list[list[int]] = [[] for _ in range(batch)]
        written, closed = [""] * batch, [False] * batch
        for _ in range(MAX_NAME_TOKENS):
            step = mx.argmax(logits, axis=-1)
            chosen: Any = step.tolist()
            for row, token in enumerate(chosen):
                tokens[row].append(int(token))
                text = self.tokenizer.decode(tokens[row])
                if not closed[row] and '"' in text:
                    written[row], closed[row] = name_from_text(text), True
            if all(closed):
                break
            normed, _ = self._run(step[:, None], cache)
            logits = self._logits(normed[:, -1])
        return written

    # ------------------------------------------------------------------ interface

    def observe(
        self, prompts: Sequence[Prompt], offered: Sequence[Sequence[str]]
    ) -> list[Observation]:
        return [self._observe(p, names) for p, names in zip(prompts, offered, strict=True)]

    def _observe(self, prompt: Prompt, names: Sequence[str]) -> Observation:
        cache, call = self._prefill(prompt)
        normed, states = self._run(mx.array([[prompt.ids[-1]]]), cache)
        name_states = mx.stack([s[0, -1] for s in states]).astype(mx.float32)
        logits = self._logits(normed[:, -1])
        first, whole = self._score(names, logits, cache)
        written = self._write(logits, self._copies(cache, 1))[0]
        picked = np.stack([np.array(call), np.array(name_states)]).astype(np.float32)
        return Observation(picked, written, first, whole)

    def _score(
        self, names: Sequence[str], logits: Any, cache: list[KVCache]
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        ids = [self._encode(name + CLOSING) for name in names]
        longest = max(len(i) for i in ids)
        padded = mx.array([[*i, *([0] * (longest - len(i)))] for i in ids])
        normed, _ = self._run(padded, self._copies(cache, len(ids)))
        after = self._logits(normed).astype(mx.float32)
        before = mx.broadcast_to(logits[:, None], (len(ids), 1, logits.shape[-1]))
        scores = mx.concatenate([before.astype(mx.float32), after[:, :-1]], axis=1)
        scores = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
        each = np.array(mx.take_along_axis(scores, padded[..., None], axis=-1)[..., 0])
        whole = tuple(float(each[row, : len(i)].sum()) for row, i in enumerate(ids))
        return tuple(float(v) for v in each[:, 0]), whole

    def write_edited(self, prompt: Prompt, edits: Sequence[Edit]) -> list[str]:
        cache, _ = self._prefill(prompt)
        batch = self._copies(cache, len(edits))
        additions = np.zeros((self.n_blocks + 1, len(edits), 1, self.width), dtype=np.float32)
        for row, edit in enumerate(edits):
            additions[edit.layer, row, 0] = edit.vector
        last = mx.array([[prompt.ids[-1]]] * len(edits))
        normed, _ = self._run(last, batch, mx.array(additions))
        return self._write(self._logits(normed[:, -1]), batch)

    def read_request(self, request: str) -> FloatArray:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": request}], add_generation_prompt=True, tokenize=False
        )
        before, _, after = text.rpartition(request)
        head, words, tail = (self._encode(part) for part in (before, request, after))
        cache = [KVCache() for _ in range(self.n_blocks)]
        _, states = self._run(mx.array([[*head, *words, *tail]]), cache)
        stacked = mx.stack([s[0] for s in states]).astype(mx.float32)
        inside = stacked[:, len(head) : len(head) + len(words)].mean(axis=1)
        return np.array(mx.stack([stacked[:, -1], inside])).astype(np.float32)

    def write_freely(self, prompt: Prompt) -> str:
        # mlx-lm's own generator, so this also checks the cache handling in this file.
        opening = list(prompt.ids[: prompt.call_position + 1])
        text = generate(self.model, self.tokenizer, prompt=opening, max_tokens=FREE_TOKENS)
        return name_in_call(text)

    def first_token_rows(self, names: Sequence[str]) -> FloatArray:
        ids = mx.array([self._encode(name)[0] for name in names])
        if self.model.args.tie_word_embeddings:
            rows = self.model.model.embed_tokens(ids)
        else:
            head = self.model.lm_head
            weight = head.weight
            if hasattr(head, "scales"):
                weight = mx.dequantize(
                    weight, head.scales, head.biases, group_size=head.group_size, bits=head.bits
                )
            rows = weight[ids]
        return np.array(rows.astype(mx.float32)).astype(np.float32)
