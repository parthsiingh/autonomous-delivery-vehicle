# Autonomous Delivery Vehicle — Reinforcement Learning

**Project status:** Implemented simulation with published model artifacts.

A* computes a global route while a TD3 policy learns continuous steering and throttle in a custom Gymnasium simulation. A rule-based controller provides a baseline and Pygame provides interactive playback.

- Python, PyTorch, Stable-Baselines3, Gymnasium, NumPy, Pygame, TensorBoard and pytest.
- Demonstration-assisted TD3 completed **20/20 deliveries** with no collisions, off-road events, stagnation or timeouts.
- On identical seeded scenarios, TD3 averaged **187.75 steps** versus **198.05** for the baseline (approximately 5.2% fewer steps).

## Review

See the [README](README.md) for installation and playback, [published results](artifacts/comparison.json) for the comparison and [development report](DEVELOPMENT_REPORT.md) for implementation details.

[Other projects and technical portfolio](PORTFOLIO.md).
