from abc import ABC, abstractmethod
from enum import Enum
from metaworld import Benchmark
import numpy as np
import jax

from metaworld_algorithms.monitoring.utils import log_distribution
from metaworld_algorithms.rl.algorithms.utils import TrainState

from .meta_sampler import MetaSampler

class SamplingType(Enum):
    RANDOM = 1
    SEQUENTIAL = 2

class DistributionType(Enum):
    SIMILARITY = 1
    DISSIMILARITY = 2

class DistributionSampler(MetaSampler, ABC):
    """Task selector based on the task class distribution matrix."""
    def __init__(
            self,
            benchmark: Benchmark,
            seed: int,
            sampling_type: SamplingType,
            distribution_type: DistributionType,
    ) -> None:
        super().__init__(benchmark, seed)

        self._sampling_type = sampling_type
        self._task_counter = 0
        self._distribution_type = distribution_type
        self._distribution_matrix = np.ones((self.num_env_classes, self.num_env_classes)) / self.num_env_classes

    @abstractmethod
    def _calculate_distribution_matrix(self, train_state: TrainState, observations: np.ndarray) -> np.ndarray:
        """Calculate the new distribution for task sampling."""
        raise NotImplementedError

    def feedback(self, train_state: TrainState, observations: np.ndarray) -> None:
        """Update the distribution matrix."""
        self._distribution_matrix = self._calculate_distribution_matrix(train_state, observations)

    def _get_distribution_from_matrix(self) -> np.ndarray:
        """Extract the task class distribution from the distribution matrix."""
        matrix = self._distribution_matrix.copy()
        if self._distribution_type == DistributionType.SIMILARITY:
            matrix *= -1
        distribution = np.array([np.mean(matrix[c]) for c in range(self.num_env_classes)])
        return np.asarray(jax.nn.softmax(distribution))

    def _sample_distribution(self, distribution: np.ndarray) -> np.ndarray:
        """Deterministically sample n indices according to a probability distribution."""
        distribution = np.asarray(distribution, dtype=np.float64)
        distribution = distribution / distribution.sum()

        # Generate equally spaced, deterministic positions.
        positions = (np.arange(self.meta_batch_size) + 0.5) / self.meta_batch_size

        # Map positions to indices using the cumulative distribution.
        cumulative = np.cumsum(distribution)
        samples = np.searchsorted(cumulative, positions, side="right")

        return samples
    
    def _select_training_envs(self, iteration: int) -> list[str]:
        """Randomly pick a tasks to train on depending on the task class distribution."""
        dist = self._get_distribution_from_matrix()
        log_distribution("task_distribution", dist, iteration)
        if self._sampling_type == SamplingType.RANDOM:
            sampled = np.random.choice(
                self.num_env_classes,
                size=self.meta_batch_size,
                replace=True,
                p=dist,
            )
        else:
            sampled = self._sample_distribution(dist)
            sampled += self._task_counter
            sampled %= self.meta_batch_size
        sampled = sampled.tolist()
        return [self.classes[s] for s in sampled]