"""The pre-execution gate: compare the tool the hidden state points to with the tool written."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from toolmri.backends.base import FloatArray
from toolmri.vectors import cosine

Action = Literal["run", "ask", "stop"]


@dataclass(frozen=True)
class Verdict:
    action: Action
    pointed: str
    margin: float
    reason: str


@dataclass(frozen=True)
class Gate:
    """Reads one layer, just before the name.

    `stop` when the state points to another offered tool, or when the written name is not on
    offer at all. `ask` when it points to the written tool but by less than `threshold`.
    """

    tools: tuple[str, ...]
    vectors: FloatArray  # [tool, width], at `layer`
    layer: int
    threshold: float

    def check(self, state: FloatArray, written: str, offered: tuple[str, ...]) -> Verdict:
        unknown = [name for name in offered if name not in self.tools]
        if unknown:
            raise ValueError(f"no tool vector for {unknown}")
        index = [self.tools.index(name) for name in offered]
        scores = cosine(state[None], self.vectors[index])[0]
        pointed = offered[int(scores.argmax())]
        if written not in offered:
            return Verdict("stop", pointed, float("-inf"), "the written tool is not on offer")
        mine = offered.index(written)
        margin = float(scores[mine] - max(s for i, s in enumerate(scores) if i != mine))
        if margin < 0:
            return Verdict("stop", pointed, margin, f"the hidden state points to {pointed}")
        if margin < self.threshold:
            return Verdict("ask", pointed, margin, "the hidden state is close to two tools")
        return Verdict("run", pointed, margin, "the hidden state and the call agree")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        about = json.dumps({"tools": self.tools, "layer": self.layer, "threshold": self.threshold})
        np.savez(path, vectors=self.vectors, about=np.array(about))

    @classmethod
    def load(cls, path: Path) -> "Gate":
        with np.load(path, allow_pickle=False) as data:
            about = json.loads(str(data["about"]))
            return cls(tuple(about["tools"]), data["vectors"], about["layer"], about["threshold"])
