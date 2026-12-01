"""
test_stats.py - the statistics in eval/stats.py on known values.

    uv run python -m pytest -q tests/test_stats.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from stats import p95, paired, wilson  # noqa: E402


def test_wilson_known_values():
    low, high = wilson(8, 10)              # textbook: 0.490 to 0.943
    assert round(low, 3) == 0.490 and round(high, 3) == 0.943
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_paired_counts_and_interval():
    a = {str(i): {"passed": i < 24} for i in range(30)}
    b = {str(i): {"passed": i < 15} for i in range(30)}
    p = paired(a, b)
    assert (p["both_pass"], p["a_only"], p["b_only"], p["both_fail"]) == (15, 9, 0, 6)
    assert abs(p["diff"] - 0.3) < 1e-9 and p["ci"][0] > 0 and p["conclusive"]
    # 3 discordant pairs of 10: about 2.8% of resamples contain none, so the
    # lower bound is exactly 0 and the result is (correctly) inconclusive.
    small = paired({str(i): {"passed": i < 8} for i in range(10)},
                   {str(i): {"passed": i < 5} for i in range(10)})
    assert small["ci"][0] == 0.0 and not small["conclusive"]
    same = paired(a, a)
    assert same["diff"] == 0 and not same["conclusive"]


def test_p95_nearest_rank():
    assert p95(list(range(1, 21))) == 19 and p95([5.0]) == 5.0
