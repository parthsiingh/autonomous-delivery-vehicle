"""TD3 agent factory for the continuous delivery environment."""

from pathlib import Path
import numpy as np
import yaml
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise

from .environment import DeliveryEnv


def create_td3(env: DeliveryEnv, seed: int | None = None, config_path: str | Path | None = None,
               tensorboard_log: str | None = None) -> TD3:
    """Build a standard MLP TD3 agent with configurable, reproducible settings.

    No learning or rendering occurs here. Phase 8 will use this factory for
    training, checkpoints, and periodic evaluation.
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    training = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["training"]
    if training["algorithm"] != "TD3":
        raise ValueError("The configured algorithm must be TD3")
    params = training["td3"]
    if seed is None:
        seed = int(training["seed"])
    if params["buffer_size"] < 1 or params["batch_size"] < 1 or params["learning_starts"] < 0:
        raise ValueError("Invalid replay buffer, batch size, or learning-start setting")
    action_dimensions = env.action_space.shape[0]
    noise = NormalActionNoise(
        mean=np.zeros(action_dimensions),
        sigma=np.ones(action_dimensions) * float(params["exploration_noise_sigma"]),
    )
    return TD3(
        policy="MlpPolicy",
        env=env,
        learning_rate=float(params["learning_rate"]),
        buffer_size=int(params["buffer_size"]),
        batch_size=int(params["batch_size"]),
        learning_starts=int(params["learning_starts"]),
        gamma=float(params["gamma"]),
        tau=float(params["tau"]),
        policy_delay=int(params["policy_delay"]),
        target_policy_noise=float(params["target_policy_noise"]),
        target_noise_clip=float(params["target_noise_clip"]),
        action_noise=noise,
        tensorboard_log=tensorboard_log,
        seed=seed,
        device="cpu",
        verbose=0,
    )
