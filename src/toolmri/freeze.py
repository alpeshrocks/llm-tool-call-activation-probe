"""Write the dataset once and record its hash before any model sees it."""

import json
from dataclasses import asdict
from pathlib import Path

from toolmri.dataset import CATALOGS, build_cases, build_steer_cases, fingerprint, load_catalog

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache"


def frozen_hashes() -> dict[str, str]:
    hashes = {}
    for name in CATALOGS:
        catalog = load_catalog(name)
        hashes[f"{name} cases"] = fingerprint(build_cases(catalog))
        hashes[f"{name} steering"] = fingerprint([s.case for s in build_steer_cases(catalog)])
    return hashes


def freeze() -> Path:
    """Refuses to replace an existing record, so a changed test set cannot pass unnoticed."""
    record = RESULTS / "frozen.json"
    if record.exists() and json.loads(record.read_text("utf-8")) != frozen_hashes():
        raise RuntimeError("the dataset no longer matches results/frozen.json")
    DATA.mkdir(exist_ok=True)
    for name in CATALOGS:
        cases = build_cases(load_catalog(name))
        body = "".join(json.dumps(asdict(case)) + "\n" for case in cases)
        (DATA / f"{name}.jsonl").write_text(body, "utf-8")
    record.parent.mkdir(exist_ok=True)
    record.write_text(json.dumps(frozen_hashes(), indent=2) + "\n", "utf-8")
    return record
