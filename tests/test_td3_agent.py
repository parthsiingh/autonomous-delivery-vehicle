"""Phase 7 TD3 initialization, interaction, persistence, and headless checks."""

import numpy as np
from stable_baselines3 import TD3

from src.environment import DeliveryEnv
from src.td3_agent import create_td3


def test_td3_predict_step_save_and_load(tmp_path):
    env = DeliveryEnv()
    observation, _ = env.reset(seed=42)
    model = create_td3(env, seed=42)
    assert isinstance(model, TD3)
    assert model.actor is not None and model.critic is not None
    assert model.actor_target is not None and model.critic_target is not None
    assert model.replay_buffer is not None
    action, _ = model.predict(observation, deterministic=True)
    assert env.action_space.contains(action)
    next_observation, reward, terminated, truncated, info = env.step(action)
    assert env.observation_space.contains(next_observation)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert "reward_components" in info

    model_path = tmp_path / "td3_model"
    model.save(model_path)
    saved_file = tmp_path / "td3_model.zip"
    assert saved_file.is_file()
    loaded = TD3.load(saved_file, env=env, device="cpu")
    loaded_action, _ = loaded.predict(observation, deterministic=True)
    assert env.action_space.contains(loaded_action)
    np.testing.assert_allclose(loaded_action, action, atol=1e-6)
    env.close()


def test_td3_short_headless_interaction():
    import pygame

    env = DeliveryEnv()
    model = create_td3(env, seed=7)
    assert not pygame.display.get_init()
    model.learn(total_timesteps=4)
    assert model.num_timesteps == 4
    assert not pygame.display.get_init()
    env.close()
