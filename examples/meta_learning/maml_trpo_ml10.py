from dataclasses import dataclass
from pathlib import Path

import tyro
import numpy as np
import metaworld

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig
from metaworld_algorithms.config.rl import (
    GradientBasedMetaLearningTrainingConfig,
)
from metaworld_algorithms.config.utils import Activation, Initializer, StdType
from metaworld_algorithms.envs import MetaworldMetaLearningConfig
from metaworld_algorithms.rl.algorithms import MAMLTRPOConfig
from metaworld_algorithms.run import Run
from metaworld_algorithms.sampling import ActionSimilaritySampler, UniformSampler, ParameterSimilaritySampler
from metaworld_algorithms.sampling import DistributionType, SamplingType


@dataclass(frozen=True)
class Args:
    seed: int = 1
    track: bool = False
    data_dir: Path = Path("./run_results")
    resume: bool = False
    evaluation_frequency: int = 1_000_000
    index: int | None = None


def main() -> None:
    args = tyro.cli(Args)

    meta_batch_size = 20
    num_tasks = 10

    seed = args.index % 5 if args.index is not None else args.seed
    selector = args.index // 5 if args.index is not None else 0
    if selector == 0:
        task_sampler=ParameterSimilaritySampler(
            metaworld.ML10(seed),
            seed=seed,
            sampling_type=SamplingType.SEQUENTIAL,
            distribution_type=DistributionType.DISSIMILARITY,
        )
    elif selector == 1:
        task_sampler=ParameterSimilaritySampler(
            metaworld.ML10(seed),
            seed=seed,
            sampling_type=SamplingType.SEQUENTIAL,
            distribution_type=DistributionType.SIMILARITY,
        )
    elif selector == 2:
        task_sampler=ActionSimilaritySampler(
            metaworld.ML10(seed),
            seed=seed,
            sampling_type=SamplingType.SEQUENTIAL,
            distribution_type=DistributionType.DISSIMILARITY,
        )
    elif selector == 3:
        task_sampler=ActionSimilaritySampler(
            metaworld.ML10(seed),
            seed=seed,
            sampling_type=SamplingType.SEQUENTIAL,
            distribution_type=DistributionType.SIMILARITY,
        )
    elif selector == 4:
        task_sampler=UniformSampler(
            metaworld.ML10(seed),
            seed=seed,
            sampling_type=SamplingType.SEQUENTIAL,
            distribution_type=DistributionType.DISSIMILARITY,
        )
    else:
        raise Exception(f"Unexpected argument index: {args.index}")

    sim_name = f" {task_sampler._distribution_type}" if not isinstance(task_sampler, UniformSampler) else ""
    run_name = f"ml10_mamltrpo_{task_sampler.__class__.__name__}{sim_name}"
    print(f"Running expariment: {run_name} with seed: {seed}.")
    run = Run(
        run_name=run_name,
        seed=seed,
        data_dir=args.data_dir,
        env=MetaworldMetaLearningConfig(
            env_id="ML10",
            meta_batch_size=meta_batch_size,
        ),
        algorithm=MAMLTRPOConfig(
            num_tasks=meta_batch_size,
            meta_batch_size=meta_batch_size,
            gamma=0.99,
            gae_lambda=1.0,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    depth=2,
                    width=512,
                    activation=Activation.Tanh,
                    kernel_init=Initializer.XAVIER_UNIFORM,
                    bias_init=Initializer.ZEROS,
                ),
                log_std_min=np.log(1e-6),
                log_std_max=None,
                std_type=StdType.PARAM,
                squash_tanh=False,
                head_kernel_init=Initializer.XAVIER_UNIFORM,
                head_bias_init=Initializer.ZEROS,
            ),
        ),
        training_config=GradientBasedMetaLearningTrainingConfig(
            meta_batch_size=meta_batch_size,
            evaluate_on_train=False,
            total_steps=int(10_000_000 * num_tasks),
            evaluation_frequency=args.evaluation_frequency,
        ),
        task_sampler=task_sampler,
        checkpoint=True,
        resume=args.resume,
    )

    if args.track:
        run.enable_logging()

    print("Starting Run.")
    run.start()


if __name__ == "__main__":
    main()
