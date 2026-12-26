import json
from pathlib import Path

import pytest

from sdcar.sim.rng import create_rng, hash_seed, random_int, shuffled

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "js_parity.json").read_text("utf-8")
)


@pytest.mark.parametrize("seed", list(FIXTURE["rng"]))
def test_matches_javascript_exactly(seed):
    expected = FIXTURE["rng"][seed]
    assert hash_seed(seed) == expected["hash"]
    rng = create_rng(seed)
    assert [rng() for _ in expected["values"]] == expected["values"]


def test_numbers_are_in_unit_interval():
    rng = create_rng("range")
    values = [rng() for _ in range(5000)]
    assert all(0 <= v < 1 for v in values)
    # Not a randomness test, just a sanity check that it isn't stuck.
    assert 0.45 < sum(values) / len(values) < 0.55


def test_integer_seed_hashes_like_its_js_string():
    assert hash_seed(7) == hash_seed("7")
    assert hash_seed(7.0) == hash_seed("7")


def test_random_int_hits_both_ends():
    rng = create_rng("ints")
    seen = {random_int(rng, 1, 3) for _ in range(200)}
    assert seen == {1, 2, 3}


def test_shuffled_keeps_items_and_leaves_input_alone():
    items = [0, 1, 2, 3, 4]
    out = shuffled(create_rng("s"), items)
    assert sorted(out) == items
    assert items == [0, 1, 2, 3, 4]
