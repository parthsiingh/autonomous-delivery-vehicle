"""Interactive manual, baseline, and TD3 replay modes."""

import argparse
from pathlib import Path
import numpy as np
import pygame

from .baseline import baseline_action
from .environment import DeliveryEnv
from .rendering import DeliveryRenderer


def manual_action(keys) -> np.ndarray:
    """Map held keys to continuous actions, with braking taking priority."""
    steering = int(bool(keys[pygame.K_d] or keys[pygame.K_RIGHT])) - int(bool(keys[pygame.K_a] or keys[pygame.K_LEFT]))
    braking = keys[pygame.K_SPACE] or keys[pygame.K_s] or keys[pygame.K_DOWN]
    throttle = -1 if braking else int(bool(keys[pygame.K_w] or keys[pygame.K_UP]))
    return np.array([steering, throttle], dtype=np.float32)


class WatchSession:
    """Manage a single interactive episode using the shared environment."""

    def __init__(self, mode, seed=10000, model=None):
        if mode not in ("manual", "baseline", "td3") or (mode == "td3" and model is None):
            raise ValueError("Choose manual, baseline, or td3 with a loaded model")
        self.mode, self.seed, self.model = mode, seed, model
        self.env = DeliveryEnv()
        self.running = True
        self.restart()

    def restart(self):
        self.observation, _ = self.env.reset(seed=self.seed)
        self.paused = False
        self.finished = False
        self.reward = 0.0
        self.total_reward = 0.0
        self.status = "Driving"

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_p:
                self.paused = not self.paused
            elif event.key == pygame.K_r:
                self.restart()

    def advance(self, keys):
        if not self.running or self.paused or self.finished:
            return
        if self.mode == "manual":
            action = manual_action(keys)
        elif self.mode == "baseline":
            action = baseline_action(self.env)
        else:
            action, _ = self.model.predict(self.observation, deterministic=True)
        self.observation, self.reward, terminated, truncated, info = self.env.step(action)
        self.total_reward += self.reward
        self.finished = terminated or truncated
        if self.finished:
            self.status = info["terminal_reason"].replace("_", " ").capitalize()

    def close(self):
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("manual", "baseline", "td3"), default="baseline")
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    model = None
    if args.mode == "td3":
        if args.model is None or not args.model.is_file():
            parser.error("TD3 replay requires an existing --model zip file")
        from stable_baselines3 import TD3
        model = TD3.load(args.model, device="cpu")
    session = WatchSession(args.mode, args.seed, model)
    renderer = DeliveryRenderer(session.env)
    clock = pygame.time.Clock()
    try:
        while session.running:
            for event in pygame.event.get():
                session.handle_event(event)
            session.advance(pygame.key.get_pressed())
            renderer.draw(session.mode, session.reward, session.total_reward, session.status, session.paused)
            clock.tick(round(1 / session.env.vehicle.physics.time_step))
    finally:
        renderer.close()
        session.close()


if __name__ == "__main__":
    main()
