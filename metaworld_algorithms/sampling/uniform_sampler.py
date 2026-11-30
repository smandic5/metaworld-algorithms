from metaworld import Benchmark
import numpy as np

from metaworld_algorithms.rl.algorithms.utils import TrainState
from metaworld_algorithms.sampling.distribution_sampler import DistributionType, SamplingType

from .distribution_sampler import DistributionSampler

class UniformSampler(DistributionSampler):
    """Uniform Task Sampler that randomly selects a task class
    from the pool of tasks.
    """
    def __init__(self, benchmark: Benchmark, seed: int, sampling_type: SamplingType, distribution_type: DistributionType) -> None:
        super().__init__(benchmark, seed, sampling_type, distribution_type)

    def _calculate_distribution_matrix(self, train_state: TrainState, observations: np.ndarray) -> np.ndarray:
        return np.ones(self.num_env_classes) / self.num_env_classes
