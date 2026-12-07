
from abc import ABC, abstractmethod
from collections import defaultdict
import numpy as np

import gymnasium as gym
import metaworld

from metaworld_algorithms.rl.algorithms.utils import TrainState
from .env_factory import EnvFactory


class MetaSampler(ABC):
    """Base class for sampling MetaWorld training environments.

    Creates and stores all training environments from a MetaWorld
    benchmark. Subclasses implement `_select_training_envs` to define
    how environment classes are selected.

    Tasks within each environment class are selected sequentially,
    wrapping around when the end of the task list is reached.
    """
    meta_batch_size: int = 20

    total_goals_per_task_train: int = 50
    total_goals_per_task_test: int = 40

    evaluation_num_episodes: int = 3
    evaluation_adaptation_steps: int = 1
    evaluation_adaptation_episodes: int = 10

    _env_factory = EnvFactory()

    def __init__(self, benchmark: metaworld.Benchmark, seed: int) -> None:
        self.seed = seed
        self._envs_by_class: dict[str, list[gym.Env]] = (
            self._create_training_envs(benchmark)
        )
        self.classes: list[str] = list(self._envs_by_class.keys())
        self.num_env_classes: int = len(self._envs_by_class.keys())

        self._next_task_index_by_class = {
            class_name: 0 for class_name in self._envs_by_class
        }
        self.selected_classes: None | list[str] = None

    def _create_training_envs(self, benchmark: metaworld.Benchmark) -> dict[str, list[gym.Env]]:
        """Create all training environments grouped by environment class."""
        envs_by_class: dict[str, list[gym.Env]] = defaultdict(list)

        for task in benchmark.train_tasks:
            env_cls = benchmark.train_classes[task.env_name]
            env = self._env_factory.make_env(env_cls, task, self.seed)
            envs_by_class[task.env_name].append(env)

        return dict(envs_by_class)

    @abstractmethod
    def _select_training_envs(self, iteration: int) -> list[str]:
        """Select environment classes for the next training batch."""
        raise NotImplementedError

    def sample(self, iteration: int) -> gym.vector.SyncVectorEnv:
        """Sample a batch of training environments.

        Environment classes are selected by `_select_training_envs`.
        For each selected class, the next available task is used.
        Task selection wraps around when all tasks of a class have
        been selected.
        """
        self.selected_classes = self._select_training_envs(iteration)

        assert len(self.selected_classes) == self.meta_batch_size, (
            f"_select_training_envs returned {len(self.selected_classes)} "
            f"classes, but {self.meta_batch_size} were requested."
        )

        selected_envs = []
        for class_name in self.selected_classes:
            available_envs = self._envs_by_class[class_name]
            task_index = self._next_task_index_by_class[class_name]
            selected_envs.append(available_envs[task_index])
            self._next_task_index_by_class[class_name] = (task_index + 1) % len(available_envs)

        return self._env_factory.to_vec_env(selected_envs)

    @abstractmethod
    def feedback(self, train_state: TrainState, observations: np.ndarray,) -> None:
        """Update the selector state."""
        raise NotImplementedError