"""Tool-selection cases built from the wording files.

A case is one request, the tools offered with it, and the tool a person would pick. Wordings are
split, not rows: every row made from one wording lands in one split, so a reader that only
remembers wordings cannot look good on the test split.
"""

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from importlib import resources
from typing import Any

SPLITS = ("seen", "fit", "dev", "test")
FIT_SPLITS = ("seen", "fit")
CATALOGS = ("home12", "support12")
ROWS_PER_TEMPLATE = 8


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    partner: str


@dataclass(frozen=True)
class Case:
    case_id: str
    split: str
    template: str
    kind: str
    request: str
    offered: tuple[str, ...]
    gold: str


@dataclass(frozen=True)
class SteerCase:
    """A request for `source`, with `target` also on offer."""

    case: Case
    source: str
    target: str


@dataclass(frozen=True)
class Catalog:
    name: str
    tools: tuple[Tool, ...]
    slots: dict[str, Any]
    templates: tuple[tuple[str, str, str, str], ...]  # (tool, split, kind, text)

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools)

    def tool(self, name: str) -> Tool:
        return next(tool for tool in self.tools if tool.name == name)


def load_catalog(name: str) -> Catalog:
    if name not in CATALOGS:
        raise ValueError(f"unknown catalog {name!r}, expected one of {CATALOGS}")
    text = resources.files("toolmri").joinpath("wordings", f"{name}.json").read_text("utf-8")
    raw = json.loads(text)
    templates = [
        (tool["name"], split, kind, wording)
        for tool in raw["tools"]
        for split in SPLITS
        for kind, wordings in tool[split].items()
        for wording in wordings
    ]
    tools = tuple(Tool(t["name"], t["description"], t["partner"]) for t in raw["tools"])
    return Catalog(raw["name"], tools, raw["slots"], tuple(templates))


def _fill(wording: str, slots: dict[str, Any], rng: random.Random) -> str:
    values: dict[str, str] = {}
    for name, pool in slots.items():
        if "{" + name + "}" not in wording:
            continue
        if isinstance(pool, str):
            _, low, high = pool.split(":")
            values[name] = str(rng.randint(int(low), int(high)))
        else:
            values[name] = str(rng.choice(pool))
    return wording.format(**values)


def _offer(catalog: Catalog, must: list[str], size: int, rng: random.Random) -> tuple[str, ...]:
    rest = [name for name in catalog.tool_names if name not in must]
    offered = [*must, *rng.sample(rest, size - len(must))]
    rng.shuffle(offered)
    return tuple(offered)


def build_cases(catalog: Catalog, rows: int = ROWS_PER_TEMPLATE, seed: int = 0) -> list[Case]:
    """Every wording filled `rows` times. The look-alike tool is always on offer."""
    cases: list[Case] = []
    for index, (tool, split, kind, wording) in enumerate(catalog.templates):
        rng = random.Random(f"{catalog.name}/{seed}/{wording}")  # noqa: S311
        for row in range(rows):
            offered = _offer(catalog, [tool, catalog.tool(tool).partner], rng.randint(3, 5), rng)
            cases.append(
                Case(
                    case_id=f"{catalog.name}-{index:03d}-{row}",
                    split=split,
                    template=f"{catalog.name}-{index:03d}",
                    kind=kind,
                    request=_fill(wording, catalog.slots, rng),
                    offered=offered,
                    gold=tool,
                )
            )
    return cases


def build_steer_cases(
    catalog: Catalog, split: str = "test", per_pair: int = 4, seed: int = 0
) -> list[SteerCase]:
    """Requests for every ordered pair of tools, each from a different wording of `split`."""
    out: list[SteerCase] = []
    for source in catalog.tool_names:
        wordings = [
            (i, t) for i, t in enumerate(catalog.templates) if t[0] == source and t[1] == split
        ]
        for target in catalog.tool_names:
            if target == source:
                continue
            rng = random.Random(f"steer/{catalog.name}/{split}/{seed}/{source}/{target}")  # noqa: S311
            chosen = rng.sample(wordings, min(per_pair, len(wordings)))
            for row, (index, (_, _, kind, wording)) in enumerate(chosen):
                case = Case(
                    case_id=f"steer-{split}-{source}-{target}-{row}",
                    split=split,
                    template=f"{catalog.name}-{index:03d}",
                    kind=kind,
                    request=_fill(wording, catalog.slots, rng),
                    offered=_offer(catalog, [source, target], 4, rng),
                    gold=source,
                )
                out.append(SteerCase(case, source, target))
    return out


def fingerprint(cases: list[Case]) -> str:
    """Hash of the exact rows, stored before any model runs so later edits are visible."""
    body = "\n".join(json.dumps(asdict(case), sort_keys=True) for case in cases)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()
