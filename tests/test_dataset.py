import json

import pytest

from toolmri.dataset import (
    CATALOGS,
    build_cases,
    build_steer_cases,
    fingerprint,
    load_catalog,
)
from toolmri.freeze import DATA, RESULTS, frozen_hashes


@pytest.mark.parametrize("name", CATALOGS)
def test_no_wording_is_in_two_splits(name: str) -> None:
    split_of: dict[str, str] = {}
    for _, split, _, wording in load_catalog(name).templates:
        assert wording not in split_of
        split_of[wording] = split


@pytest.mark.parametrize("name", CATALOGS)
def test_the_right_tool_and_its_look_alike_are_always_offered(name: str) -> None:
    catalog = load_catalog(name)
    for case in build_cases(catalog):
        assert case.gold in case.offered
        assert catalog.tool(case.gold).partner in case.offered
        assert 3 <= len(case.offered) == len(set(case.offered)) <= 5
        assert "{" not in case.request


def test_rows_with_the_same_request_never_cross_from_fitting_to_test() -> None:
    cases = build_cases(load_catalog("home12"))
    fitting = {c.request for c in cases if c.split in ("seen", "fit")}
    assert not fitting & {c.request for c in cases if c.split == "test"}


def test_fewer_rows_are_a_subset_of_the_frozen_rows() -> None:
    catalog = load_catalog("support12")
    assert set(build_cases(catalog, rows=3)) <= set(build_cases(catalog, rows=8))


def test_steering_covers_every_ordered_pair_with_test_wordings() -> None:
    catalog = load_catalog("home12")
    cases = build_steer_cases(catalog)
    assert len({(c.source, c.target) for c in cases}) == 12 * 11
    assert {c.case.split for c in cases} == {"test"}
    assert all({c.source, c.target} <= set(c.case.offered) for c in cases)


def test_the_dataset_still_matches_the_record_made_before_any_model_ran() -> None:
    assert json.loads((RESULTS / "frozen.json").read_text()) == frozen_hashes()
    for name in CATALOGS:
        lines = (DATA / f"{name}.jsonl").read_text().splitlines()
        assert len(lines) == len(build_cases(load_catalog(name)))


def test_changing_one_word_changes_the_hash() -> None:
    cases = build_cases(load_catalog("home12"))
    changed = [*cases[:-1], type(cases[-1])(**{**cases[-1].__dict__, "request": "x"})]
    assert fingerprint(cases) != fingerprint(changed)


def test_unknown_catalog_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown catalog"):
        load_catalog("nope")
