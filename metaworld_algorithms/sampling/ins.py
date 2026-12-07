
import numpy as np
import jax
import jax.numpy as jnp

from flax.core import FrozenDict, unfreeze, freeze
from scipy.optimize import linear_sum_assignment


def _align_layer(reference_layer, candidate_layer, next_layer):
    """
    Align one hidden layer of the candidate network to the reference.

    Uses signed Euclidean distances and Hungarian matching.
    Assumes Flax Dense kernels with shape (input_dim, output_dim).
    """

    # Extract kernels and biases.
    ref_kernel = np.asarray(reference_layer["kernel"])
    ref_bias = np.asarray(reference_layer["bias"])

    cand_kernel = np.asarray(candidate_layer["kernel"])
    cand_bias = np.asarray(candidate_layer["bias"])

    # Each row represents one neuron's incoming weights + bias.
    ref_vectors = np.concatenate(
        [ref_kernel, ref_bias[None, :]], axis=0
    ).T

    cand_vectors = np.concatenate(
        [cand_kernel, cand_bias[None, :]], axis=0
    ).T

    # Calculate distances for positive and negative orientations.
    positive_dist = np.linalg.norm(
        ref_vectors[:, None, :] - cand_vectors[None, :, :],
        axis=-1,
    )

    negative_dist = np.linalg.norm(
        ref_vectors[:, None, :] + cand_vectors[None, :, :],
        axis=-1,
    )

    # Best signed distance for each possible neuron pairing.
    cost_matrix = np.minimum(positive_dist, negative_dist)

    # Find the optimal one-to-one assignment.
    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    # Map each reference neuron to its corresponding candidate neuron.
    permutation = col_indices[np.argsort(row_indices)]

    # Determine whether each matched neuron needs to be negated.
    signs = np.where(
        positive_dist[row_indices, col_indices]
        <= negative_dist[row_indices, col_indices],
        1.0,
        -1.0,
    )

    signs = signs[np.argsort(row_indices)]

    # Apply permutation and sign changes to the current layer.
    candidate_layer["kernel"] = (
        candidate_layer["kernel"][:, permutation]
        * jnp.asarray(signs)[None, :]
    )

    candidate_layer["bias"] = (
        candidate_layer["bias"][permutation]
        * jnp.asarray(signs)
    )

    # Apply corresponding transformations to the next layer.
    next_layer["kernel"] = (
        next_layer["kernel"][permutation, :]
        * jnp.asarray(signs)[:, None]
    )

    return candidate_layer, next_layer


def align_network(reference_policy, candidate_policy):
    """
    Align candidate_policy to reference_policy using FBA.
    """

    was_frozen = isinstance(candidate_policy, FrozenDict)
    candidate = unfreeze(candidate_policy)

    reference_mlp = reference_policy["VanillaNetwork_0"]["MLP_0"]
    candidate_mlp = candidate["VanillaNetwork_0"]["MLP_0"]

    # Determine the layers in their forward order.
    layer_names = sorted(
        [key for key in candidate_mlp if key.startswith("layer_")],
        key=lambda key: int(key.split("_")[-1]),
    )

    # Align all hidden layers, leaving the output layer unchanged.
    for i in range(len(layer_names) - 1):
        current_name = layer_names[i]
        next_name = layer_names[i + 1]

        candidate_mlp[current_name], candidate_mlp[next_name] = (
            _align_layer(
                reference_mlp[current_name],
                candidate_mlp[current_name],
                candidate_mlp[next_name],
            )
        )

    if was_frozen:
        candidate = freeze(candidate)

    return candidate

def intrinsic_network_distance(policy_a, policy_b):
    """
    Calculate the FBA-aligned parameter distance between two policies.
    """

    aligned_b = align_network(policy_a, policy_b)

    leaves_a = jax.tree_util.tree_leaves(policy_a)
    leaves_b = jax.tree_util.tree_leaves(aligned_b)

    squared_distance = sum(
        jnp.sum(jnp.square(a - b))
        for a, b in zip(leaves_a, leaves_b)
    )

    return jnp.sqrt(squared_distance)
