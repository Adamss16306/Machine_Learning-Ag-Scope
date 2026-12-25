"""Each removal is relative to Adam's compact_plus_return133 at c1f4250."""

import pytest

from src.feature_experiments.feature_set_runner import load_feature_sets


START = [
    "rsi_31", "distance_sma_36", "volatility_133",
    "volume_relative_31", "candle_body_1", "simple_return_93",
    "simple_return_133",
]


@pytest.mark.parametrize("removed", START)
def test_single_removal_preserves_feature_order(removed):
    sets = load_feature_sets()
    if removed == "simple_return_133":
        assert "backward_without_simple_return_133" not in sets
        name = "compact"
    else:
        name = f"backward_without_{removed}"
    assert sets[name]["features"] == [f for f in START if f != removed]
