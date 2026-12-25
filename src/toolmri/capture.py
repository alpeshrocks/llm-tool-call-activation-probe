"""Run a model over the cases once and keep everything the analysis needs.

Hidden states go to the git-ignored cache in small shards. What the model wrote and how sure it
was goes to `results/raw/`. A stopped run continues from the last finished shard.
"""

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from toolmri.backends.base import Backend, FloatArray
from toolmri.dataset import Case, Catalog, build_cases, load_catalog
from toolmri.freeze import CACHE, RESULTS

SHARD = 32


@dataclass(frozen=True)
class Capture:
    """Everything stored about one model on one catalog."""

    model: str
    catalog: Catalog
    cases: list[Case]
    states: FloatArray  # [case, position, layer, width]
    written: list[str]
    first_logprobs: list[tuple[float, ...]]
    name_logprobs: list[tuple[float, ...]]
    meta: dict[str, Any]


def select_cases(catalog: Catalog, rows: int) -> list[Case]:
    """The first `rows` rows of every wording, so a smaller run is a subset of the frozen set."""
    return [c for c in build_cases(catalog) if int(c.case_id.rsplit("-", 1)[1]) < rows]


def _folder(model: str, catalog: str) -> Path:
    return CACHE / "states" / f"{model}-{catalog}"


def raw_path(model: str, catalog: str) -> Path:
    return RESULTS / "raw" / f"{model}-{catalog}.jsonl"


def run_capture(backend: Backend, catalog: Catalog, rows: int, max_seconds: float) -> bool:
    """True when every shard is done, False when time ran out first."""
    cases = select_cases(catalog, rows)
    folder = _folder(backend.name, catalog.name)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": backend.name,
        "revision": backend.revision,
        "blocks": backend.n_blocks,
        "width": backend.width,
        "catalog": catalog.name,
        "rows_per_wording": rows,
    }
    meta_file = folder / "meta.json"
    if meta_file.exists() and json.loads(meta_file.read_text("utf-8")) != meta:
        raise RuntimeError(f"{folder} holds a different run; delete it to start again")
    meta_file.write_text(json.dumps(meta), "utf-8")
    started = time.monotonic()
    for start in range(0, len(cases), SHARD):
        shard = folder / f"{start:05d}.npz"
        if shard.exists():
            continue
        if time.monotonic() - started > max_seconds:
            return False
        began = time.monotonic()
        batch = cases[start : start + SHARD]
        prompts = [backend.prompt(catalog, case) for case in batch]
        seen = backend.observe(prompts, [case.offered for case in batch])
        states = np.stack([o.states for o in seen]).astype(np.float16)
        if not np.isfinite(states).all():
            raise RuntimeError("a hidden state does not fit in 16-bit floats")
        rows_out = [
            {
                "case_id": case.case_id,
                "written": o.written,
                "first": [round(v, 5) for v in o.first_logprobs],
                "name": [round(v, 5) for v in o.name_logprobs],
            }
            for case, o in zip(batch, seen, strict=True)
        ]
        info = {
            "rows": rows_out,
            "seconds": time.monotonic() - began,
            "load": os.getloadavg()[0],
            "tokens": sum(len(p.ids) for p in prompts),
        }
        temporary = shard.with_suffix(".tmp.npz")
        np.savez(temporary, states=states, info=np.array(json.dumps(info)))
        temporary.replace(shard)
    _write_raw(backend.name, catalog.name, cases, meta)
    return True


def _unique_requests(cases: list[Case]) -> list[str]:
    return list(dict.fromkeys(case.request for case in cases))


def run_request_only(backend: Backend, catalog: Catalog, rows: int, max_seconds: float) -> bool:
    """Read each request with no tools in the prompt. What this knows is about the words."""
    requests = _unique_requests(select_cases(catalog, rows))
    folder = _folder(backend.name, catalog.name) / "request-only"
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for start in range(0, len(requests), SHARD):
        shard = folder / f"{start:05d}.npz"
        if shard.exists():
            continue
        if time.monotonic() - started > max_seconds:
            return False
        batch = requests[start : start + SHARD]
        states = np.stack([backend.read_request(r) for r in batch]).astype(np.float16)
        temporary = shard.with_suffix(".tmp.npz")
        np.savez(temporary, states=states, info=np.array(json.dumps({"requests": batch})))
        temporary.replace(shard)
    return True


def load_request_only(capture: Capture) -> FloatArray | None:
    """`[case, pooling, layer, width]`, or None when this was not run to the end."""
    folder = _folder(capture.model, capture.catalog.name) / "request-only"
    parts = [_read_shard(p) for p in sorted(folder.glob("0*.npz")) if ".tmp" not in p.name]
    order = {r: i for i, r in enumerate(r for _, info in parts for r in info["requests"])}
    if any(case.request not in order for case in capture.cases):
        return None
    states = np.concatenate([s for s, _ in parts])
    picked: FloatArray = states[[order[case.request] for case in capture.cases]]
    return picked


def free_path(model: str, catalog: str) -> Path:
    return raw_path(model, catalog).with_name(f"free-{model}-{catalog}.jsonl")


def run_free(backend: Backend, catalog: Catalog, rows: int, max_seconds: float) -> bool:
    """Let the model write the whole call itself, for the first rows of each test wording."""
    cases = [c for c in select_cases(catalog, rows) if c.split == "test"]
    path = free_path(backend.name, catalog.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = len(path.read_text("utf-8").splitlines()) if path.exists() else 0
    started = time.monotonic()
    with path.open("a", encoding="utf-8") as out:
        for case in cases[done:]:
            if time.monotonic() - started > max_seconds:
                return False
            name = backend.write_freely(backend.prompt(catalog, case))
            row = {"case_id": case.case_id, "gold": case.gold, "written_freely": name}
            out.write(json.dumps(row) + "\n")
    return True


def _write_raw(model: str, catalog: str, cases: list[Case], meta: dict[str, Any]) -> None:
    infos = [_read_shard(p)[1] for p in _shards(model, catalog)]
    rows = [row for info in infos for row in info["rows"]]
    if [r["case_id"] for r in rows] != [c.case_id for c in cases]:
        raise RuntimeError("the stored shards do not match the cases")
    path = raw_path(model, catalog)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                **{k: v for k, v in asdict(case).items() if k != "request"},
                **{k: v for k, v in row.items() if k != "case_id"},
            }
        )
        for case, row in zip(cases, rows, strict=True)
    ]
    path.write_text("\n".join(lines) + "\n", "utf-8")
    loads = [info["load"] for info in infos]
    summary = {
        **meta,
        "cases": len(cases),
        "prompt_tokens": sum(info["tokens"] for info in infos),
        "seconds": round(sum(info["seconds"] for info in infos), 1),
        "load_average_range": [round(min(loads), 1), round(max(loads), 1)],
        "machine": "Apple M3, 16 GB, shared with other builds",
    }
    path.with_suffix(".meta.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")


def _shards(model: str, catalog: str) -> list[Path]:
    folder = _folder(model, catalog)
    return sorted(p for p in folder.glob("*.npz") if ".tmp" not in p.name)


def _read_shard(path: Path) -> tuple[FloatArray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        return data["states"].astype(np.float32), json.loads(str(data["info"]))


def load_capture(model: str, catalog_name: str) -> Capture:
    catalog = load_catalog(catalog_name)
    meta_path = raw_path(model, catalog_name).with_suffix(".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"no finished capture for {model} on {catalog_name}")
    meta = json.loads(meta_path.read_text("utf-8"))
    parts = [_read_shard(p) for p in _shards(model, catalog_name)]
    if not parts:
        raise FileNotFoundError(f"the hidden states of {model} on {catalog_name} are not cached")
    rows = [row for _, info in parts for row in info["rows"]]
    return Capture(
        model=model,
        catalog=catalog,
        cases=select_cases(catalog, meta["rows_per_wording"]),
        states=np.concatenate([s for s, _ in parts]),
        written=[r["written"] for r in rows],
        first_logprobs=[tuple(r["first"]) for r in rows],
        name_logprobs=[tuple(r["name"]) for r in rows],
        meta=meta,
    )
