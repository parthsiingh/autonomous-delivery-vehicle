"""Compare baseline and TD3 using identical, reproducible delivery episodes."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from .baseline import baseline_action
from .environment import DeliveryEnv

REASONS = ("success", "collision", "off_road", "stagnation", "timeout")


def evaluate_controller(controller, seeds: list[int]) -> list[dict]:
    """Run one controller on each seed, recording initial conditions and outcomes."""
    if not seeds:
        raise ValueError("At least one evaluation seed is required")
    env = DeliveryEnv()
    records = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            start = env.vehicle.position
            heading = env.vehicle.heading
            goal = env.goal
            total_reward = 0.0
            for step in range(1, env.max_steps + 1):
                action = controller(env, observation)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    records.append({"seed": seed, "start": start, "heading": heading,
                                    "goal": goal, "terminal_reason": info["terminal_reason"],
                                    "steps": step, "reward": total_reward})
                    break
            else:
                raise RuntimeError(f"Episode with seed {seed} did not end")
    finally:
        env.close()
    return records


def summarize(records: list[dict]) -> dict:
    """Compute rates and means from actual episode outcomes."""
    if not records:
        raise ValueError("Cannot summarize an empty evaluation")
    counts = Counter(record["terminal_reason"] for record in records)
    if set(counts) - set(REASONS):
        raise ValueError("Unknown terminal reason")
    n = len(records)
    return {"episodes": n, **{f"{reason}_rate": counts[reason] / n for reason in REASONS},
            "average_steps": mean(row["steps"] for row in records),
            "average_reward": mean(row["reward"] for row in records)}


def compare(episodes: int, seed: int, model_path: Path | None = None) -> dict:
    if episodes < 1 or seed < 0:
        raise ValueError("Episodes must be positive and seed nonnegative")
    seeds = list(range(seed, seed + episodes))
    model = None
    if model_path is not None:
        from stable_baselines3 import TD3
        model = TD3.load(model_path, device="cpu")
    records = {"baseline": evaluate_controller(lambda env, obs: baseline_action(env), seeds)}
    if model is not None:
        records["td3"] = evaluate_controller(lambda env, obs: model.predict(obs, deterministic=True)[0], seeds)
        for baseline, td3 in zip(records["baseline"], records["td3"]):
            for key in ("seed", "start", "heading", "goal"):
                if baseline[key] != td3[key]:
                    raise RuntimeError(f"Mismatched evaluation scenario: {key}")
    return {"seeds": seeds, "model": str(model_path) if model_path else None,
            "metrics": {name: summarize(rows) for name, rows in records.items()},
            "episode_results": records}


def save_results(report: dict, output: Path) -> None:
    """Save a detailed JSON report or paired per-episode CSV rows."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".csv":
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["controller", "seed", "start", "heading", "goal", "terminal_reason", "steps", "reward"])
            writer.writeheader()
            for name, rows in report["episode_results"].items():
                writer.writerows({"controller": name, **row} for row in rows)
    else:
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Saved TD3 model zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("results/comparison.json"))
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("--episodes must be positive and --seed nonnegative")
    if args.output.suffix.lower() not in (".json", ".csv"):
        parser.error("--output must end in .json or .csv")
    if args.model is not None and not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")
    report = compare(args.episodes, args.seed, args.model)
    metrics = report["metrics"]
    print(f"{'Metric':<24}" + "".join(f"{name:>15}" for name in metrics))
    for key in next(iter(metrics.values())):
        values = [m[key] for m in metrics.values()]
        formatted = [f"{value:.1%}" if key.endswith("_rate") else f"{value:.2f}" for value in values]
        print(f"{key:<24}" + "".join(f"{value:>15}" for value in formatted))
    if args.model is None:
        print("TD3 evaluation pending: no model supplied.")
    save_results(report, args.output)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
