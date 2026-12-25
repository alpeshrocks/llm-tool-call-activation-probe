"""Back end for the 3.4M-parameter scratch GPT from the sibling repository."""

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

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
from toolmri.scratch.model import ScratchGPT, StateEdit
from toolmri.scratch.tokenizer import BPETokenizer

OPENING = '{"name":"'
CLOSING = '","'

CHECKPOINTS = {
    "gpt-full": "toolcall/full.pt",
    "gpt-lora": "toolcall/lora_merged.pt",
    "gpt-pretrained": "pretrain/model.pt",
}


def runs_folder() -> Path:
    """The sibling's `runs/` folder, or the folder named in TOOLMRI_GPT_RUNS."""
    override = os.environ.get("TOOLMRI_GPT_RUNS")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[4] / "gpt-from-scratch-toolcalling" / "runs"


def _pad(rows: Sequence[Sequence[int]]) -> Tensor:
    """Right-pad with token 0. A causal model never looks right, so padding changes nothing."""
    width = max(len(row) for row in rows)
    return torch.tensor([[*row, *([0] * (width - len(row)))] for row in rows])


class GPTBackend:
    def __init__(
        self, name: str, model: ScratchGPT, tokenizer: BPETokenizer, revision: str = ""
    ) -> None:
        if len(tokenizer) != model.config.vocab_size:
            raise ValueError("tokenizer and model disagree about the vocabulary size")
        torch.set_num_threads(4)
        self.name = name
        self.revision = revision
        self.model = model
        self.tokenizer = tokenizer
        self.n_blocks = model.config.n_layer
        self.width = model.config.d_model

    @classmethod
    def load(cls, name: str) -> "GPTBackend":
        """`gpt-full`, `gpt-lora`, `gpt-pretrained`, or `gpt-random-<seed>` (never trained)."""
        runs = runs_folder()
        tokenizer = BPETokenizer.load(runs / "tokenizer.json")
        if name.startswith("gpt-random-"):
            seed = int(name.rsplit("-", 1)[1])
            shape = ScratchGPT.load(runs / CHECKPOINTS["gpt-full"]).config
            torch.manual_seed(seed)
            return cls(name, ScratchGPT(shape).eval(), tokenizer, f"random weights, seed {seed}")
        path = runs / CHECKPOINTS[name]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return cls(name, ScratchGPT.load(path), tokenizer, f"{CHECKPOINTS[name]} sha256 {digest}")

    def prompt(self, catalog: Catalog, case: Case) -> Prompt:
        # Same layout as the model's training data: names only, no descriptions.
        t = self.tokenizer
        ids = [t.special_id("<|tools|>"), *t.encode(" ".join(case.offered))]
        ids += [t.special_id("<|user|>"), *t.encode(case.request), t.special_id("<|call|>")]
        return Prompt((*ids, *t.encode(OPENING)), call_position=len(ids) - 1)

    @torch.inference_mode()
    def observe(
        self, prompts: Sequence[Prompt], offered: Sequence[Sequence[str]]
    ) -> list[Observation]:
        states = self.model.states(_pad([p.ids for p in prompts]))
        stacked = torch.stack(states, dim=1)  # [row, layer, token, width]
        rows = torch.arange(len(prompts))
        call = stacked[rows, :, torch.tensor([p.call_position for p in prompts])]
        name = stacked[rows, :, torch.tensor([p.name_position for p in prompts])]
        picked = torch.stack((call, name), dim=1).numpy().astype(np.float32)
        written = self._write_names(prompts)
        scores = self._score_names(prompts, offered)
        return [Observation(picked[i], written[i], *scores[i]) for i in range(len(prompts))]

    def _score_names(
        self, prompts: Sequence[Prompt], offered: Sequence[Sequence[str]]
    ) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
        sequences, starts = [], []
        for prompt, names in zip(prompts, offered, strict=True):
            for name in names:
                sequences.append([*prompt.ids, *self.tokenizer.encode(name + CLOSING)])
                starts.append(len(prompt.ids))
        last = self.model.states(_pad(sequences))[-1]
        flat: list[tuple[float, float]] = []
        for row, (ids, start) in enumerate(zip(sequences, starts, strict=True)):
            logprobs = self.model.logits(last[row, start - 1 : len(ids) - 1]).log_softmax(-1)
            each = logprobs[torch.arange(len(ids) - start), torch.tensor(ids[start:])]
            flat.append((float(each[0]), float(each.sum())))
        out = []
        for names in offered:
            mine, flat = flat[: len(names)], flat[len(names) :]
            out.append((tuple(f for f, _ in mine), tuple(s for _, s in mine)))
        return out

    @torch.inference_mode()
    def write_edited(self, prompt: Prompt, edits: Sequence[Edit]) -> list[str]:
        batch = [prompt] * len(edits)
        additions = torch.zeros(self.n_blocks + 1, len(edits), self.width)
        for row, edit in enumerate(edits):
            additions[edit.layer, row] = torch.from_numpy(edit.vector)
        return self._write_names(batch, StateEdit(prompt.name_position, additions))

    def _write_names(self, prompts: Sequence[Prompt], edit: StateEdit | None = None) -> list[str]:
        sequences = [list(p.ids) for p in prompts]
        written = [""] * len(prompts)
        open_rows = set(range(len(prompts)))
        rows = torch.arange(len(prompts))
        for _ in range(MAX_NAME_TOKENS):
            ends = torch.tensor([len(s) - 1 for s in sequences])
            last = self.model.states(_pad(sequences), edit)[-1]
            tokens = self.model.logits(last[rows, ends]).argmax(-1).tolist()
            for row, token in enumerate(tokens):
                sequences[row].append(int(token))
                text = self.tokenizer.decode(sequences[row][len(prompts[row].ids) :])
                if row in open_rows and '"' in text:
                    written[row] = name_from_text(text)
                    open_rows.discard(row)
            if not open_rows:
                break
        return written

    @torch.inference_mode()
    def read_request(self, request: str) -> FloatArray:
        t = self.tokenizer
        words = t.encode(request)
        ids = torch.tensor([[t.special_id("<|user|>"), *words, t.special_id("<|call|>")]])
        states = torch.stack(self.model.states(ids), dim=1)[0]  # [layer, token, width]
        pooled = torch.stack((states[:, -1], states[:, 1:-1].mean(dim=1)))
        return pooled.numpy().astype(np.float32)

    @torch.inference_mode()
    def write_freely(self, prompt: Prompt) -> str:
        ids = list(prompt.ids[: prompt.call_position + 1])
        start = len(ids)
        for _ in range(FREE_TOKENS):
            last = self.model.states(torch.tensor([ids]))[-1][0, -1]
            ids.append(int(self.model.logits(last).argmax()))
        return name_in_call(self.tokenizer.decode(ids[start:]))

    def first_token_rows(self, names: Sequence[str]) -> FloatArray:
        ids = torch.tensor([self.tokenizer.encode(name)[0] for name in names])
        return self.model.lm_head.weight.detach()[ids].numpy().astype(np.float32)
