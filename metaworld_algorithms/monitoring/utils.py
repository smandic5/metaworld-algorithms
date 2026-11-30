from typing import Any, TYPE_CHECKING

import numpy as np
import flax.struct
import flax.traverse_util
import jax.numpy as jnp
import numpy.typing as npt
from tensorboardX import SummaryWriter
from jaxtyping import Array, Float, PyTree

if TYPE_CHECKING:
    from metaworld_algorithms.types import LogDict


_writer: SummaryWriter | None = None


def init_logger(log_dir: str) -> None:
    global _writer
    _writer = SummaryWriter(log_dir)


class Histogram(flax.struct.PyTreeNode):
    total_events: int
    data: Float[npt.NDArray | Array, "..."] | None = None
    np_histogram: tuple | None = None


def log_distribution(name: str, distribution: np.ndarray, step: int):
    if _writer is None:
        return
    for i, probability in enumerate(distribution):
        _writer.add_scalar(
            f"{name}/task_{i}",
            float(probability),
            step
        )


def log(logs: dict, step: int) -> None:
    if _writer is None:
        return

    for key, value in logs.items():
        if isinstance(value, Histogram):
            if value.data is not None:
                _writer.add_histogram(key, np.asarray(value.data), step)

            elif value.np_histogram is not None:
                counts, edges = value.np_histogram
                counts = np.asarray(counts)
                edges = np.asarray(edges)

                # Approximate distribution statistics from bin centers.
                centers = (edges[:-1] + edges[1:]) / 2
                num = counts.sum()

                if num > 0:
                    _writer.add_histogram_raw(
                        key,
                        min=float(edges[0]),
                        max=float(edges[-1]),
                        num=int(num),
                        sum=float(np.sum(counts * centers)),
                        sum_squares=float(np.sum(counts * centers**2)),
                        bucket_limits=edges[1:].tolist(),
                        bucket_counts=counts.tolist(),
                        global_step=step,
                    )

        else:
            _writer.add_scalar(
                key,
                float(np.asarray(value)),
                step,
            )

    _writer.flush()


def close_logger() -> None:
    global _writer
    if _writer is not None:
        _writer.close()
        _writer = None


def get_logs(
    name: str,
    data: Float[npt.NDArray | Array, "..."],
    axis: int | None = None,
    hist: bool = True,
    std: bool = True,
) -> "LogDict":
    ret: "LogDict" = {
        f"{name}_mean": jnp.mean(data, axis=axis),
        f"{name}_min": jnp.min(data, axis=axis),
        f"{name}_max": jnp.max(data, axis=axis),
    }
    if std:
        ret[f"{name}_std"] = jnp.std(data, axis=axis)
    if hist:
        ret[f"{name}"] = Histogram(data=data, total_events=data.shape[0])

    return ret


def prefix_dict(prefix: str, d: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}/{k}": v for k, v in d.items()}


def pytree_histogram(pytree: PyTree, bins: int = 64) -> dict[str, Histogram]:
    flat_dict = flax.traverse_util.flatten_dict(pytree, sep="/")
    ret = {}
    for k, v in flat_dict.items():
        if isinstance(v, tuple):  # For activations
            v = v[0]
        assert isinstance(v, Array) or isinstance(v, np.ndarray)
        ret[k] = Histogram(
            total_events=v.reshape(-1).shape[0], np_histogram=jnp.histogram(v, bins=bins)
        )  # pyright: ignore[reportArgumentType]
    return ret
