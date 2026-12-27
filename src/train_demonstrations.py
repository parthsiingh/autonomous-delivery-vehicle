"""Warm-start TD3 with baseline demonstrations, then fine-tune with real RL."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .baseline import baseline_action
from .environment import DeliveryEnv
from .td3_agent import create_td3
from .train import evaluate_model


def train(output: Path, seed: int, demonstrations: int, epochs: int, timesteps: int,
          anchor: bool = True):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    env = DeliveryEnv()
    model = create_td3(env, seed=seed)
    observations, actions = [], []
    successes = 0
    # No evaluation seeds are used to generate demonstrations.
    for episode in range(demonstrations):
        obs, _ = env.reset(seed=seed + episode)
        for _ in range(env.max_steps):
            expert = baseline_action(env)
            # Collect recovery states as well as ideal driving trajectories.
            action = np.clip(expert + rng.normal(0, 0.06, size=2), -1, 1).astype(np.float32)
            next_obs, reward, done, truncated, info = env.step(action)
            observations.append(obs.copy())
            actions.append(expert.copy())
            model.replay_buffer.add(obs[None], next_obs[None], action[None],
                                    np.array([reward]), np.array([done or truncated]),
                                    [{"TimeLimit.truncated": truncated}])
            obs = next_obs
            if done or truncated:
                successes += int(info["terminal_reason"] == "success")
                break
    x = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=0.001)
    for epoch in range(epochs):
        for batch in torch.randperm(len(x)).split(256):
            loss = torch.nn.functional.mse_loss(model.actor(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"Imitation epoch {epoch + 1}: loss={loss.item():.5f}", flush=True)
    model.actor_target.load_state_dict(model.actor.state_dict())
    warm = evaluate_model(model, 12, 20000)
    model.save(output / "imitation_model")
    print("Warm-start evaluation:", warm, flush=True)

    class Evaluation(BaseCallback):
        def __init__(self):
            super().__init__()
            self.best = (-1.0, -float("inf"))
            self.history = []

        def record(self):
            result = evaluate_model(self.model, 12, 20000)
            self.history.append({"timesteps": self.num_timesteps, "updates": self.model._n_updates, **result})
            score = (result["success_rate"], result["mean_reward"])
            if score > self.best:
                self.best = score
                self.model.save(output / "best_model")
            print("TD3 evaluation:", self.history[-1], flush=True)

        def _on_step(self):
            if anchor and self.num_timesteps % 10 == 0:
                # Continue imitation during RL so noisy critic estimates do
                # not immediately erase the demonstrated route-following skill.
                batch = torch.randint(len(x), (256,))
                loss = torch.nn.functional.mse_loss(model.actor(x[batch]), y[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if self.num_timesteps % 1000 == 0 and self.num_timesteps < timesteps:
                self.record()
            return True

    # Keep updates conservative around the warm-start policy while critics
    # learn from demonstration and live transitions.
    model.learning_starts = 0
    model.learning_rate = 0.00003
    model.lr_schedule = lambda _: 0.00003
    from stable_baselines3.common.noise import NormalActionNoise
    model.action_noise = NormalActionNoise(np.zeros(2), np.full(2, 0.035))
    if anchor:
        model.policy_delay = 10
        for group in optimizer.param_groups:
            group["lr"] = 0.0003
    callback = Evaluation()
    model.learn(total_timesteps=timesteps, callback=callback)
    callback.record()
    model.save(output / "final_model")
    result = {"seed": seed, "demonstrations": demonstrations, "demonstration_successes": successes,
              "demonstration_transitions": len(x), "imitation_epochs": epochs, "warm_start": warm,
              "timesteps": model.num_timesteps, "gradient_updates": model._n_updates,
              "continued_imitation": anchor,
              "evaluations": callback.history}
    (output / "training_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/demonstration_td3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demonstrations", type=int, default=35)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--timesteps", type=int, default=6000)
    parser.add_argument("--no-anchor", action="store_true", help="Disable interleaved imitation updates")
    args = parser.parse_args()
    if min(args.demonstrations, args.epochs, args.timesteps) < 1:
        parser.error("Training counts must be positive")
    train(args.output, args.seed, args.demonstrations, args.epochs, args.timesteps, not args.no_anchor)


if __name__ == "__main__":
    main()
