from unittest.mock import Mock

import numpy as np
import pytest

from seleCte.utils import utils


@pytest.mark.parametrize(("depth", "expected"), [(101, "R"), (100, "A")])
def test_backtracking_limit(monkeypatch, depth, expected):
    # One successful step per iteration. Only depth 100 finishes at the limit.
    room = np.full((1, 104), ".")
    monkeypatch.setattr(utils, "extract_proba_from_tile", Mock(return_value={"A": 1}))

    def draw(proba_dist, all_symbols, exclude=None):
        return "A" if proba_dist else "R"

    monkeypatch.setattr(utils, "generate_new_tile", draw)
    utils.update_room_array(
        room, 0, 0, {}, bt_depth=depth, target=(0, 0), all_symbols=["A", "R"]
    )
    assert room[0, 0] == expected
    assert np.all(room[0, 1:] == ".")
