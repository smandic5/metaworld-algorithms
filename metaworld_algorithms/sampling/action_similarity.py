from typing import Any

from metaworld import Benchmark
import numpy as np
import jax
import jax.numpy as jnp
from flax.core import FrozenDict, freeze, unfreeze

from metaworld_algorithms.nn.distributions import TanhMultivariateNormalDiag
from metaworld_algorithms.rl.algorithms.utils import TrainState
from metaworld_algorithms.sampling.distribution_sampler import DistributionType, SamplingType

from .distribution_sampler import DistributionSampler

class ActionSimilaritySampler(DistributionSampler):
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
        self.policies: TrainState | None = None

    @staticmethod
    def _update_class_policies(
        policy: TrainState | None,
        train_state: TrainState,
        selected_classes: list[str],
        all_classes: list[str],
    ) -> TrainState:
        """
        Update the stored policy for each selected task class.

        For repeated classes within a batch, only the first occurrence
        is used. Policies for classes not selected remain unchanged.
        """

        # Get unique classes and their first occurrence in the batch.
        selected_indices = {}
        for i, cls in enumerate(selected_classes):
            if cls not in selected_indices:
                selected_indices[cls] = i

        if policy is None:
            was_frozen = isinstance(train_state.params, FrozenDict)
            params = unfreeze(train_state.params)
            params["params"]["ensemble"] = jax.tree_util.tree_map(
                lambda x: jnp.zeros(
                    (len(all_classes), *x.shape[1:]),
                    dtype=x.dtype,
                ),
                params["params"]["ensemble"],
            )
            if was_frozen:
                params = freeze(params)
            policy = train_state.replace(params=params)

        # Copy the stored parameters into a mutable dictionary.
        was_frozen = isinstance(policy.params, FrozenDict)
        params = unfreeze(policy.params)
        params["params"] = unfreeze(params["params"])

        # Get the current and stored ensemble parameters.
        current_ensemble = unfreeze(
            train_state.params["params"]["ensemble"]
        )
        stored_ensemble = unfreeze(
            params["params"]["ensemble"]
        )

        # Ensure both trees have identical structures.
        assert (
            jax.tree_util.tree_structure(stored_ensemble)
            == jax.tree_util.tree_structure(current_ensemble)
        ), "Stored and current ensemble structures differ!"

        # Update the policies for selected classes.
        for cls, batch_idx in selected_indices.items():
            class_idx = all_classes.index(cls)

            stored_ensemble = jax.tree_util.tree_map(
                lambda stored, current: stored.at[class_idx].set(
                    current[batch_idx]
                ),
                stored_ensemble,
                current_ensemble,
            )

        params["params"]["ensemble"] = stored_ensemble

        if was_frozen:
            params = freeze(params)

        return policy.replace(params=params)

    def _calculate_distribution_matrix(self, train_state: TrainState, observations: np.ndarray) -> np.ndarray:
        actions = self._get_policy_differences(train_state, observations)
        classes = list(self._envs_by_class.keys())
        num_classes = len(classes)
        ws: np.ndarray = np.zeros((num_classes, num_classes))
        for i, c1 in enumerate(classes):
            for j, c2 in enumerate(classes):
                if i == j:
                    continue
                ws[i,j] = (self._calculate_action_diff(actions[i], actions[j]))**2
        return ws

    def _calculate_action_diff(self, a: jax.Array, b: jax.Array):
        dot_products = jnp.sum(a * b, axis=1)
        norms = jnp.linalg.norm(a, axis=1) * jnp.linalg.norm(b, axis=1)
        cosine_similarity = dot_products / norms
        cosine_similarity = jnp.clip(cosine_similarity, -1.0, 1.0)
        angles = jnp.arccos(cosine_similarity)
        return np.mean(angles)

    def _get_policy_differences(self, train_state, observations):
        assert self.selected_classes
        class_train_state = self._update_class_policies(
            self.policies,
            train_state,
            self.selected_classes,
            self.classes,
        )
        batch = np.reshape(observations, (-1, observations.shape[-1]))
        dist = class_train_state.apply_fn(
            class_train_state.params,
            jax.lax.broadcast(jax.numpy.asarray(batch, dtype=jax.numpy.float32), (self.num_env_classes,))
        )
        if isinstance(dist, TanhMultivariateNormalDiag):
            mean = dist.pre_tanh_mean()
        else:
            mean = dist.mode()
        return mean
