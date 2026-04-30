import concurrent.futures
import math
import multiprocessing
from copy import copy, deepcopy

import numpy as np


def logsumexp(log_values):
    finite_values = [value for value in log_values if math.isfinite(value)]
    if not finite_values:
        return float("-inf")

    max_log_value = max(finite_values)
    shifted_sum = sum(math.exp(value - max_log_value) for value in finite_values)
    return max_log_value + math.log(shifted_sum)


_PARALLEL_DEPTH = 0
_WORKER_SAMPLING_PROGRAM = None
_WORKER_WEIGHTING_FORWARD_PROGRAM = None
_WORKER_CONTINGENCY_VARIABLES = None


def _parallel_worker_init():
    global _PARALLEL_DEPTH
    _PARALLEL_DEPTH = 1


def _chunk_sizes(total_items, num_workers):
    num_workers = max(1, min(num_workers, total_items))
    base = total_items // num_workers
    remainder = total_items % num_workers
    return [
        base + (1 if worker_index < remainder else 0)
        for worker_index in range(num_workers)
        if base + (1 if worker_index < remainder else 0) > 0
    ]


def _evaluate_naive_batch(sampling_program, weighting_forward_program, contingency_variables, num_samples):
    sample_batch = list(sampling_program.sample_batch(contingency_variables, num_samples))
    value_batch = list(weighting_forward_program.execute_forward_batch(sample_batch))
    log_weight_batch = list(
        weighting_forward_program.execute_log_weight_batch(sample_batch, contingency_variables)
    )
    return list(zip(value_batch, log_weight_batch))


def _execute_forward_batch(weighting_forward_program, sample_batch):
    return list(weighting_forward_program.execute_forward_batch(sample_batch))


def _run_naive_chunk_worker(num_samples):
    return _evaluate_naive_batch(
        _WORKER_SAMPLING_PROGRAM,
        _WORKER_WEIGHTING_FORWARD_PROGRAM,
        _WORKER_CONTINGENCY_VARIABLES,
        num_samples,
    )


def _run_forward_chunk_worker(sample_chunk):
    return _execute_forward_batch(_WORKER_WEIGHTING_FORWARD_PROGRAM, sample_chunk)

class DistributionType:
    """
    A class representing the type of a dataset. This is used for type checking in inference algorithms.
    """

    def __init__(self, dataset):
        self.dataset = copy(dataset) # shallow copy, we shouldn't be mutating values anyways

    def add_sample(self, value, log_weight):
        """
        Adds a sample to the dataset with the given log-weight.
        """
        self.dataset.append((value, log_weight))

    def normalize(self):
        """
        Normalizes the dataset in log space so that exp(log_weight) sums to 1.
        """
        if not self.dataset:
            raise ValueError("Cannot normalize an empty dataset.")

        log_total_weight = logsumexp([log_weight for _, log_weight in self.dataset])
        if not math.isfinite(log_total_weight):
            raise ValueError("Cannot normalize log-weights when all are non-finite.")

        self.dataset = [
            (value, log_weight - log_total_weight)
            for value, log_weight in self.dataset
        ]


class SamplingProgram:
    def get_log_density_batch(self, values, contingency_variables):
        """
        Returns the natural log density for each value, conditioned on contingency variables.

        Implementations should return `float("-inf")` for zero-density points.
        This is used by importance sampling inference and must agree with `sample_batch`.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def sample_batch(self, contingency_variables, num_samples):
        """
        Returns a batch of independent samples from a distribution, conditioned on contingency variables.

        Implementations are expected to produce independent draws with no side effects
        other than randomness itself.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def sample_with_log_density_batch(self, contingency_variables, num_samples):
        """
        Used when both samples and log densities are needed.
        """
        samples = self.sample_batch(contingency_variables, num_samples)
        log_densities = self.get_log_density_batch(samples, contingency_variables)
        return samples, log_densities

    def sample(self, contingency_variables):
        return self.sample_batch(contingency_variables, 1)[0]

    def get_log_density(self, value, contingency_variables):
        return self.get_log_density_batch([value], contingency_variables)[0]

    def sample_with_log_density(self, contingency_variables):
        samples, log_densities = self.sample_with_log_density_batch(contingency_variables, 1)
        return samples[0], log_densities[0]


class WeightingForwardProgram:
    """
        Runs a calculation with possible weighting observations and returns (return_value, log_weight). Takes in two classes of variables:
         - Direct observables: these variables are allowed to impact the return value of the program, in addition to the log weight.
       Notably, anything that is indirectly observable in a sub-inference (changing the weight of a sub-distribution) is directly
       observable in the parent inference since it changes the value of the returned distribution.
         - Indirect observables: these variables are only allowed to impact the log weight of the program, and not the return value.
    """

    def execute_forward_batch(self, direct_observables_batch):
        """
        Execute just the forward / return value for a batch of direct observables.

        Implementations are expected to be side-effect-free and parallelizable.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def execute_log_weight_batch(self, direct_observables_batch, indirect_observables):
        """
        Returns a batch of log weights (or `-inf` for zero weight).

        Implementations are expected to be side-effect-free and parallelizable.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def execute_forward(self, direct_observables):
        return self.execute_forward_batch([direct_observables])[0]

    def execute_log_weight(self, direct_observables, indirect_observables):
        return self.execute_log_weight_batch([direct_observables], indirect_observables)[0]


class SummaryStatistic:
    def compute(self, data):
        """
        Given a distribution (log-weighted normalized dataset) computes a summary statistic, such as mean or a more complex function.
        distr(X) --> Y
        """
        raise NotImplementedError("Subclasses must implement this method.")


class InferenceProgram:
    def __init__(
        self, sampling_program, weighting_forward_program, method, method_args
    ):
        self.sampling_program = sampling_program
        self.weighting_forward_program = weighting_forward_program
        self.method = method
        self.method_args = method_args
        self.initialized = False

    def _get_num_workers(self):
        return max(1, int(self.method_args.get("num_workers", 1)))

    def _parallelize_here(self, num_workers, work_items):
        return num_workers > 1 and work_items > 1 and _PARALLEL_DEPTH == 0

    def _run_in_process_pool(self, worker_fn, tasks, *, contingency_variables=None):
        global _WORKER_SAMPLING_PROGRAM
        global _WORKER_WEIGHTING_FORWARD_PROGRAM
        global _WORKER_CONTINGENCY_VARIABLES

        _WORKER_SAMPLING_PROGRAM = self.sampling_program
        _WORKER_WEIGHTING_FORWARD_PROGRAM = self.weighting_forward_program
        _WORKER_CONTINGENCY_VARIABLES = contingency_variables
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=len(tasks),
                mp_context=multiprocessing.get_context("fork"),
                initializer=_parallel_worker_init,
            ) as executor:
                return list(executor.map(worker_fn, tasks))
        finally:
            _WORKER_SAMPLING_PROGRAM = None
            _WORKER_WEIGHTING_FORWARD_PROGRAM = None
            _WORKER_CONTINGENCY_VARIABLES = None

    def _evaluate_naive_distribution(self, contingency_variables):
        num_samples = int(self.method_args["num_samples"])
        num_workers = self._get_num_workers()
        if self._parallelize_here(num_workers, num_samples):
            chunk_sizes = _chunk_sizes(num_samples, num_workers)
            chunk_results = self._run_in_process_pool(
                _run_naive_chunk_worker,
                chunk_sizes,
                contingency_variables=contingency_variables,
            )
            samples = []
            for chunk in chunk_results:
                samples.extend(chunk)
            distribution = DistributionType(samples)
            distribution.normalize()
            return distribution

        samples = _evaluate_naive_batch(
            self.sampling_program,
            self.weighting_forward_program,
            contingency_variables,
            num_samples,
        )
        distribution = DistributionType(samples)
        distribution.normalize()
        return distribution

    def _execute_forward_over_proxy_draws(self, proxy_draws):
        num_workers = self._get_num_workers()
        if self._parallelize_here(num_workers, len(proxy_draws)):
            chunk_sizes = _chunk_sizes(len(proxy_draws), num_workers)
            sample_chunks = []
            start_index = 0
            for chunk_size in chunk_sizes:
                sample_chunks.append(proxy_draws[start_index:start_index + chunk_size])
                start_index += chunk_size
            chunk_results = self._run_in_process_pool(
                _run_forward_chunk_worker,
                sample_chunks,
                contingency_variables=None,
            )
            values = []
            for chunk in chunk_results:
                values.extend(chunk)
            return values

        return _execute_forward_batch(self.weighting_forward_program, proxy_draws)

    def do_method_initialization(self, method, method_args):
        # TODO we can probably create a "method" abstraction but for now we can just hardcode our methdos
        if method == "naive_sampling":
            assert (
                "num_samples" in method_args
            ), "Naive sampling requires a number of samples"
        elif method == "importance_sampling":
            assert (
                "support_distribution" in method_args
            ), "Importance sampling requires a support distribution"
            assert isinstance(
                method_args["support_distribution"], SamplingProgram
            ), "Support distribution must be a SamplingProgram"
            assert (
                "num_basis_samples" in method_args
            ), "Importance sampling requires a number of basis samples"
            assert "num_samples" in method_args, "Importance sampling requires a number of samples"
            num_basis_samples = int(method_args["num_basis_samples"])
            proxy_draws, proxy_log_densities = method_args[
                "support_distribution"
            ].sample_with_log_density_batch(None, num_basis_samples)
            proxy_log_densities = np.asarray(proxy_log_densities, dtype=float)
            finite_mask = np.isfinite(proxy_log_densities)
            if not np.any(finite_mask):
                raise ValueError("Importance sampling support distribution produced no finite-density samples")

            proxy_draw_list = list(proxy_draws)
            self.proxy_draws = [proxy_draw_list[index] for index in np.flatnonzero(finite_mask)]
            self.proxy_log_densities = proxy_log_densities[finite_mask]
            self.proxy_return_values = self._execute_forward_over_proxy_draws(self.proxy_draws)
        else:
            raise ValueError(f"Unknown inference method: {method}")

    def run_inference(self, contingency_variables):
        if not self.initialized:
            self.do_method_initialization(self.method, self.method_args)
            self.initialized = True

        if self.method == "naive_sampling":
            return self._evaluate_naive_distribution(contingency_variables)
        elif self.method == "importance_sampling":
            # We already drew proxy samples from the support distribution during initialization.
            # Reweight that fixed proxy set once under the true contingent distribution.
            true_log_densities = np.asarray(
                self.sampling_program.get_log_density_batch(self.proxy_draws, contingency_variables),
                dtype=float,
            )
            log_scores = np.asarray(
                self.weighting_forward_program.execute_log_weight_batch(self.proxy_draws, contingency_variables),
                dtype=float,
            )

            combined_log_weights = log_scores + true_log_densities - self.proxy_log_densities
            valid_mask = np.isfinite(combined_log_weights)
            if not np.any(valid_mask):
                raise ValueError("Importance sampling produced no positive weights")

            valid_indices = np.flatnonzero(valid_mask)
            log_weighted_proxy = [
                (self.proxy_return_values[index], float(combined_log_weights[index]))
                for index in valid_indices
            ]

            distribution = DistributionType(log_weighted_proxy)
            distribution.normalize()
            return distribution
        else:
            raise ValueError(f"Unknown inference method: {self.method}")
