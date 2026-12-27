"""Verify interactive controls and renderer against the real environment."""

from collections import defaultdict
from pathlib import Path

import pygame
import pytest
from stable_baselines3 import TD3

from src.rendering import DeliveryRenderer
from src.watch import WatchSession, manual_action
from src.td3_agent import create_td3


def held(*keys):
    return defaultdict(bool, {key: True for key in keys})


@pytest.mark.parametrize("keys,expected", [
    ((pygame.K_w,), [0, 1]), ((pygame.K_s,), [0, -1]),
    ((pygame.K_a,), [-1, 0]), ((pygame.K_d,), [1, 0]),
    ((pygame.K_SPACE, pygame.K_w), [0, -1]),
    ((pygame.K_UP, pygame.K_LEFT), [-1, 1]),
    ((pygame.K_DOWN, pygame.K_RIGHT), [1, -1]),
])
def test_manual_key_mapping(keys, expected):
    assert manual_action(held(*keys)).tolist() == expected


def test_manual_movement_and_events(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    session = WatchSession("manual", seed=42)
    renderer = DeliveryRenderer(session.env)
    try:
        start = session.env.vehicle.position
        for _ in range(4):
            session.advance(held(pygame.K_w))
        assert session.env.vehicle.position != start
        heading = session.env.vehicle.heading
        session.advance(held(pygame.K_a, pygame.K_w))
        assert session.env.vehicle.heading < heading
        heading = session.env.vehicle.heading
        session.advance(held(pygame.K_d, pygame.K_w))
        assert session.env.vehicle.heading > heading
        speed = session.env.vehicle.speed
        session.advance(held(pygame.K_s))
        assert session.env.vehicle.speed < speed
        for _ in range(10):
            session.advance(held(pygame.K_SPACE))
        assert session.env.vehicle.speed == 0
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))
        for event in pygame.event.get():
            session.handle_event(event)
        steps = session.env.steps
        session.advance(held(pygame.K_w))
        assert session.paused and session.env.steps == steps
        session.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))
        session.advance(held(pygame.K_w))
        assert session.env.steps == steps + 1
        session.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        assert session.env.steps == 0 and session.env.vehicle.position == start
        assert session.total_reward == 0 and not session.paused
        renderer.draw(session.mode, session.reward, session.total_reward, session.status)
        assert renderer.screen.get_size() == (800, 742)
        session.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        assert not session.running
        session.running = True
        session.handle_event(pygame.event.Event(pygame.QUIT))
        assert not session.running
    finally:
        renderer.close()
        session.close()


@pytest.mark.parametrize("mode", ["baseline", "td3"])
def test_replay_finishes_and_renders(monkeypatch, tmp_path, mode):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    model = None
    if mode == "td3":
        from src.environment import DeliveryEnv
        env = DeliveryEnv()
        path = Path(tmp_path) / "model.zip"
        create_td3(env, seed=42).save(path)
        model = TD3.load(path, device="cpu")
        env.close()
    session = WatchSession(mode, seed=42, model=model)
    renderer = DeliveryRenderer(session.env)
    try:
        for _ in range(session.env.max_steps):
            session.advance(held())
            renderer.draw(session.mode, session.reward, session.total_reward, session.status)
            if session.finished:
                break
        assert session.finished
        if mode == "baseline":
            assert session.status == "Success"
        steps = session.env.steps
        session.advance(held())
        assert session.env.steps == steps
    finally:
        renderer.close()
        session.close()
