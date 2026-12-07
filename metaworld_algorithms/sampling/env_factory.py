from collections.abc import Callable
from typing import Literal

import gymnasium as gym

from metaworld.sawyer_xyz_env import SawyerXYZEnv
from metaworld.types import Task
from metaworld.wrappers import (
    AutoTerminateOnSuccessWrapper,
    RNNBasedMetaRLWrapper,
    NormalizeRewardsExponential,
)


class EnvFactory():
    """Metaworld environment factory"""
    reward_func_version: str = "v2"
    reward_normalization_method: str | None = None
    normalize_observations: bool = False
    render_mode: Literal["rgb_array"] = "rgb_array"
    camera_name: str | None = "corner"
    camera_id: int | None = None
    
    max_episode_steps: int = 500
    terminate_on_success: bool = False
    recurrent_info_in_obs: bool = False


    def make_env(self, env_cls: type[SawyerXYZEnv], task: Task, seed: int) -> gym.Env:
        """Create a MetaWorld environment and assign its task."""
        # Underlying metaworld environment
        env = env_cls(reward_function_version=self.reward_func_version)
        env.set_task(task)
        # wrappers
        env = gym.wrappers.TimeLimit(env, self.max_episode_steps)
        env = AutoTerminateOnSuccessWrapper(env)
        env.toggle_terminate_on_success(self.terminate_on_success)
        if self.recurrent_info_in_obs:
            env = RNNBasedMetaRLWrapper(env)
        if self.reward_normalization_method == "gymnasium":
            env = gym.wrappers.NormalizeReward(env)
        elif self.reward_normalization_method == "exponential":
            env = NormalizeRewardsExponential(env=env, reward_alpha = 0.001)
        if self.normalize_observations:
            env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        # seed
        env.reset(seed=seed)
        env.action_space.seed(seed)

        return env

    @staticmethod
    def to_vec_env(envs: list[gym.Env]) -> gym.vector.SyncVectorEnv:
        """Wrap existing environments in a synchronous vector environment."""
        env_fns: list[Callable[[], gym.Env]] = [
            lambda env=env: env for env in envs
        ]
        return gym.vector.SyncVectorEnv(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)