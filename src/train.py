"""Reproducible, headless TD3 training with checkpoints and evaluation."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import gymnasium
import stable_baselines3
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .environment import DeliveryEnv
from .td3_agent import create_td3


def evaluate_model(model, episodes: int, seed: int) -> dict[str, float | int]:
    """Evaluate deterministically on fixed seeds outside the training stream."""
    env = DeliveryEnv()
    reasons = {name: 0 for name in ("success", "collision", "off_road", "stagnation", "timeout")}
    rewards: list[float] = []
    lengths: list[int] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            total = 0.0
            for step in range(1, env.max_steps + 1):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    reasons[info["terminal_reason"]] += 1
                    rewards.append(total)
                    lengths.append(step)
                    break
            else:
                raise RuntimeError("Evaluation episode did not terminate")
    finally:
        env.close()
    return {
        "episodes": episodes,
        "success_rate": reasons["success"] / episodes,
        "collisions": reasons["collision"],
        "off_road": reasons["off_road"],
        "stagnation": reasons["stagnation"],
        "timeout": reasons["timeout"],
        "mean_reward": sum(rewards) / episodes,
        "mean_steps": sum(lengths) / episodes,
    }


class TrainingLogger(BaseCallback):
    """Write episode events, checkpoints, and periodic evaluation results."""

    def __init__(self, root: Path, checkpoint_frequency: int, evaluation_frequency: int,
                 evaluation_episodes: int, evaluation_seed: int, total_timesteps: int):
        super().__init__()
        self.root = root
        self.checkpoint_frequency = checkpoint_frequency
        self.evaluation_frequency = evaluation_frequency
        self.evaluation_episodes = evaluation_episodes
        self.evaluation_seed = evaluation_seed
        self.total_timesteps = total_timesteps
        self.episode_reward = 0.0
        self.episode_steps = 0
        self.episode_number = 0
        self.best_score = (-1.0, -float("inf"))

    def _on_training_start(self) -> None:
        self.episodes_file = self.root / "logs" / "training" / "episodes.csv"
        self.evaluations_file = self.root / "logs" / "evaluation" / "evaluations.jsonl"
        with self.episodes_file.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(("episode", "timestep", "steps", "reward", "terminal_reason", "success", "collision", "off_road"))
        self.evaluations_file.write_text("", encoding="utf-8")

    def evaluate_and_save(self) -> dict[str, float | int]:
        result = evaluate_model(self.model, self.evaluation_episodes, self.evaluation_seed)
        entry = {"timestep": self.num_timesteps, **result}
        with self.evaluations_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        score = (result["success_rate"], result["mean_reward"])
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.root / "models" / "best_model" / "model")
        print(f"Evaluation at {self.num_timesteps}: success={result['success_rate']:.1%}, mean_reward={result['mean_reward']:.2f}")
        return result

    def _on_step(self) -> bool:
        self.episode_reward += float(self.locals["rewards"][0])
        self.episode_steps += 1
        if bool(self.locals["dones"][0]):
            reason = self.locals["infos"][0].get("terminal_reason", "unknown")
            self.episode_number += 1
            with self.episodes_file.open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow((
                    self.episode_number, self.num_timesteps, self.episode_steps,
                    round(self.episode_reward, 6), reason,
                    int(reason == "success"), int(reason == "collision"), int(reason == "off_road"),
                ))
            self.episode_reward = 0.0
            self.episode_steps = 0
        # The last gradient update happens after this callback. Save and
        # evaluate the final step once learn() has returned.
        if self.num_timesteps < self.total_timesteps and self.num_timesteps % self.checkpoint_frequency == 0:
            self.model.save(self.root / "models" / "checkpoints" / f"td3_{self.num_timesteps}_steps")
        if self.num_timesteps < self.total_timesteps and self.num_timesteps % self.evaluation_frequency == 0:
            self.evaluate_and_save()
        return True


def train(total_timesteps: int, seed: int, output: Path, checkpoint_frequency: int,
          evaluation_frequency: int, evaluation_episodes: int, evaluation_seed: int = 20000) -> dict:
    """Train TD3 and save a final model, best model, logs, and run metadata."""
    if min(total_timesteps, checkpoint_frequency, evaluation_frequency, evaluation_episodes) < 1:
        raise ValueError("Timesteps, frequencies, and evaluation episodes must be positive")
    if seed == evaluation_seed:
        raise ValueError("Training and evaluation seeds must differ")
    root = Path(output)
    for subdir in ("models/best_model", "models/checkpoints", "logs/training", "logs/evaluation"):
        (root / subdir).mkdir(parents=True, exist_ok=True)
    metadata = {
        "total_timesteps": total_timesteps, "seed": seed,
        "checkpoint_frequency": checkpoint_frequency,
        "evaluation_frequency": evaluation_frequency,
        "evaluation_episodes": evaluation_episodes,
        "evaluation_seed": evaluation_seed,
        "python": sys.version.split()[0], "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__,
    }
    (root / "logs" / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "configs" / "default.yaml",
                    root / "logs" / "config_snapshot.yaml")
    env = DeliveryEnv()
    try:
        model = create_td3(env, seed=seed, tensorboard_log=str(root / "logs" / "training" / "tensorboard"))
        callback = TrainingLogger(root, checkpoint_frequency, evaluation_frequency,
                                  evaluation_episodes, evaluation_seed, total_timesteps)
        model.learn(total_timesteps=total_timesteps, callback=callback, tb_log_name="TD3")
        model.save(root / "models" / "final_model")
        if model.num_timesteps % checkpoint_frequency == 0:
            model.save(root / "models" / "checkpoints" / f"td3_{model.num_timesteps}_steps")
        final_evaluation = callback.evaluate_and_save()
        summary = {"timesteps": model.num_timesteps, "episodes_completed": callback.episode_number,
                   "gradient_updates": model._n_updates,
                   "final_evaluation": final_evaluation,
                   "final_model": str(root / "models" / "final_model.zip"),
                   "best_model": str(root / "models" / "best_model" / "model.zip")}
        (root / "logs" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TD3 in the headless delivery environment")
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--checkpoint-frequency", type=int, default=10000)
    parser.add_argument("--evaluation-frequency", type=int, default=10000)
    parser.add_argument("--evaluation-episodes", type=int, default=20)
    parser.add_argument("--evaluation-seed", type=int, default=20000)
    args = parser.parse_args()
    result = train(args.timesteps, args.seed, args.output, args.checkpoint_frequency,
                   args.evaluation_frequency, args.evaluation_episodes, args.evaluation_seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
