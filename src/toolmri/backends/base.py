"""What the rest of the code needs from a model, and nothing more."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from toolmri.dataset import Case, Catalog

FloatArray = NDArray[np.float32]

POSITIONS = ("call", "name")
"""Where states are read. `call` is the last prompt token, before the model writes anything.
`name` is the token just before the tool name, after the fixed opening of the call."""

MAX_NAME_TOKENS = 16
FREE_TOKENS = 32


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int, ...]  # ends with the opening of the call, so the next token starts the name
    call_position: int

    @property
    def name_position(self) -> int:
        return len(self.ids) - 1


@dataclass(frozen=True)
class Observation:
    """One forward pass over a prompt, then greedy writing of the tool name."""

    states: FloatArray  # [position, layer, width]
    written: str  # greedy text up to the closing quote, "" when no name was closed
    first_logprobs: tuple[float, ...]  # first name token, per offered tool
    name_logprobs: tuple[float, ...]  # whole name and closing quote, per offered tool


@dataclass(frozen=True)
class Edit:
    """Add `vector` to the state that leaves block `layer`, at the token before the name."""

    layer: int
    vector: FloatArray


class Backend(Protocol):
    name: str
    revision: str
    n_blocks: int
    width: int

    def prompt(self, catalog: Catalog, case: Case) -> Prompt: ...

    def observe(
        self, prompts: Sequence[Prompt], offered: Sequence[Sequence[str]]
    ) -> list[Observation]: ...

    def write_edited(self, prompt: Prompt, edits: Sequence[Edit]) -> list[str]:
        """The greedy tool name for one prompt under each edit separately."""
        ...

    def read_request(self, request: str) -> FloatArray:
        """States for the request with no tools in the prompt: `[pooling, layer, width]`.

        Pooling 0 is the last prompt token, 1 the mean over the words of the request.
        """
        ...

    def write_freely(self, prompt: Prompt) -> str:
        """The tool name when the model writes the whole call itself, "" if there is none."""
        ...

    def first_token_rows(self, names: Sequence[str]) -> FloatArray:
        """Output-matrix rows of the first token of each name: the directions that raise it."""
        ...


def name_in_call(text: str) -> str:
    """The first `"name": "..."` in free text."""
    found = re.search(r'"name"\s*:\s*"([^"]*)"', text)
    return found.group(1) if found else ""


def name_from_text(text: str) -> str:
    """Text up to the closing quote. A name that is never closed does not count."""
    head, quote, _ = text.partition('"')
    return head if quote else ""
