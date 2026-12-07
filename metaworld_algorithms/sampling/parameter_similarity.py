from metaworld import Benchmark
import numpy as np
import jax
import jax.numpy as jnp

from metaworld_algorithms.rl.algorithms.utils import TrainState
from metaworld_algorithms.sampling.distribution_sampler import DistributionType, SamplingType

from .distribution_sampler import DistributionSampler
from .ins import intrinsic_network_distance

class ParameterSimilaritySampler(DistributionSampler):
    """
    Task sampler that compares the actions diffferent agents would output for a 
    given observation batch and samples according to similarities in theese outputs.
    """
    def __init__(
        self,
        benchmark: Benchmark,
        seed: int,
        sampling_type: SamplingType,
        distribution_type: DistributionType,
    ) -> None:
        super().__init__(benchmark, seed, sampling_type, distribution_type)
        self.policies: dict | None = None

    @staticmethod
    def _update_class_policies(
        class_policies: dict | None,
        train_state: TrainState,
        selected_classes: list[str],
    ) -> dict:
        """
        Update individually stored policies for each selected task class.

        Repeated classes use their first occurrence.
        Previously stored policies for unselected classes remain unchanged.
        """

        if class_policies is None:
            class_policies = {}

        # Find the first occurrence of each class.
        selected_indices = {}
        for i, cls in enumerate(selected_classes):
            if cls not in selected_indices:
                selected_indices[cls] = i

        # Extract the ensemble parameters.
        ensemble = train_state.params["params"]["ensemble"]

        # Extract and store individual policies.
        for cls, batch_idx in selected_indices.items():
            class_policies[cls] = jax.tree_util.tree_map(
                lambda x: x[batch_idx],
                ensemble,
            )

        return class_policies

    def _calculate_distribution_matrix(self, train_state: TrainState, observations: np.ndarray) -> np.ndarray:
        assert self.selected_classes
        class_policies = self._update_class_policies(self.policies, train_state, self.selected_classes)
        distance_matrix = jnp.zeros(
            (self.num_env_classes, self.num_env_classes)
        )
        for i in range(self.num_env_classes):
            for j in range(i + 1, self.num_env_classes):
                distance = intrinsic_network_distance(
                    class_policies[self.classes[i]],
                    class_policies[self.classes[j]],
                )

                distance_matrix = distance_matrix.at[i, j].set(distance)
                distance_matrix = distance_matrix.at[j, i].set(distance)
        print(np.asarray(distance_matrix))
        return np.asarray(distance_matrix)