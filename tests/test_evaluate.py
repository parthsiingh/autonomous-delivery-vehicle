"""Checks for outcome accounting and paired evaluation scenarios."""

from src.evaluate import compare, summarize


def test_summary_counts_and_means():
    records = [
        {"terminal_reason": "success", "steps": 10, "reward": 20},
        {"terminal_reason": "collision", "steps": 4, "reward": -10},
        {"terminal_reason": "timeout", "steps": 16, "reward": 0},
    ]
    summary = summarize(records)
    assert summary["success_rate"] == summary["collision_rate"] == summary["timeout_rate"] == 1 / 3
    assert summary["off_road_rate"] == summary["stagnation_rate"] == 0
    assert summary["average_steps"] == 10
    assert summary["average_reward"] == 10 / 3


def test_baseline_only_evaluation_is_repeatable():
    first = compare(2, 10000)
    second = compare(2, 10000)
    assert first == second
    assert first["seeds"] == [10000, 10001]
    assert set(first["metrics"]) == {"baseline"}
