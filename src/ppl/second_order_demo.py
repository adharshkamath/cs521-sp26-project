

import math
import os
import random
import importlib
import importlib.util

import numpy as np

from src.ppl import language
from src.ppl.sampling_distributions import normal_log_density, student_t_with_mean_variance
from src.ppl.summary_statistics import Expectation, Variance


def construct_second_order_program(inner_method, inner_method_args, outer_method, outer_method_args):
    """
    Constructs a second-order program with the given inference method embedded.

    The problem in question:
    distr_over_var = infer {
        x ~ Normal(0, 1)
        subdistr = infer {
            y ~ Normal(0, 1 + x^2)
        }
        var = Var(subdistr)
        return var
    }
    // epxect distr_over_var to have expectation 2
    """
    # Construct the inner program first, which takes a contingency variable x
    class InnerSamplingProgram(language.SamplingProgram):
        def sample_batch(self, contingency_variables, num_samples):
            x = contingency_variables
            variance = 1 + x**2
            return np.random.normal(0, variance**0.5, size=num_samples)

        def get_log_density_batch(self, values, contingency_variables):
            x = contingency_variables
            y = np.asarray(values, dtype=float)
            variance = 1 + x**2
            return normal_log_density(y, 0, variance)
        
    class InnerWeightingForwardProgram(language.WeightingForwardProgram):
        def execute_forward_batch(self, sample_batch):
            # the forward just returns the sample, since we want to compute the variance of the distribution over y
            return list(sample_batch)

        def execute_log_weight_batch(self, sample_batch, contingency_variables):
            # The log score is 0 since we are sampling from the true distribution.
            return np.zeros(len(sample_batch), dtype=float)
    
    inner_program = language.InferenceProgram(InnerSamplingProgram(), InnerWeightingForwardProgram(), inner_method, inner_method_args)

    # Now construct the outer program, which has no contingency variables
    class OuterSamplingProgram(language.SamplingProgram):
        def sample_batch(self, contingency_variables, num_samples):
            # the outer program just samples x from a standard normal and then runs the inner program to get a sample of y, which is what we return
            return np.random.normal(0, 1, size=num_samples)

        def get_log_density_batch(self, values, contingency_variables):
            values = np.asarray(values, dtype=float)
            return normal_log_density(values, 0, 1)
        
    class OuterWeightingForwardProgram(language.WeightingForwardProgram):
        def execute_forward_batch(self, sample_batch):
            # the forward just returns the sample, since we want to compute the expectation of the distribution over y
            results = []
            for sample in sample_batch:
                subdistr = inner_program.run_inference(float(sample))
                results.append(Variance().compute(subdistr.dataset))
            return results

        def execute_log_weight_batch(self, sample_batch, contingency_variables):
            # The log score is 0 since we are sampling from the true distribution.
            return np.zeros(len(sample_batch), dtype=float)
        
    outer_program = language.InferenceProgram(OuterSamplingProgram(), OuterWeightingForwardProgram(), outer_method, outer_method_args)
    return outer_program

def test_second_order_program_naive(samples_range, num_workers=1):
    for num_samples in samples_range:
        print(f"Testing second-order program with naive sampling and {num_samples} samples...")
        program = construct_second_order_program(
            "naive_sampling",
            {"num_samples": num_samples, "num_workers": num_workers},
            "naive_sampling",
            {"num_samples": num_samples, "num_workers": num_workers},
        )
        distribution = program.run_inference(None)
        expectation = Expectation().compute(distribution.dataset)
        print(f"Expectation of variance: {expectation}, expected value is 2")

def test_second_order_program_importance(samples_range, num_workers=1):
    for num_samples in samples_range:
        print(f"Testing second-order program with importance sampling and {num_samples} samples...")
        num_basis_samples = num_samples
        support_distribution = student_t_with_mean_variance(mean=0, variance=2, degrees_of_freedom=4)
        program = construct_second_order_program(
            "naive_sampling",
            {"num_samples": num_basis_samples, "num_workers": num_workers},
            "importance_sampling",
            {
                "support_distribution": support_distribution,
                "num_basis_samples": num_basis_samples,
                "num_samples": num_samples,
                "num_workers": num_workers,
            },
        )
        distribution = program.run_inference(None)
        expectation = Expectation().compute(distribution.dataset)
        print(f"Expectation of variance: {expectation}, expected value is 2")


def confidence_interval_mean(values, confidence_z=1.96):
    if len(values) < 2:
        raise ValueError("Need at least 2 trials to compute a confidence interval")

    mean = sum(values) / len(values)
    sample_variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    standard_error = (sample_variance ** 0.5) / (len(values) ** 0.5)
    margin = confidence_z * standard_error
    return mean, mean - margin, mean + margin


def mean_squared_error(values, target):
    if not values:
        raise ValueError("Need at least 1 trial to compute MSE")
    return sum((x - target) ** 2 for x in values) / len(values)


def maybe_tqdm(iterable, desc, leave=False):
    tqdm_module = importlib.util.find_spec("tqdm")
    if tqdm_module is None:
        return iterable

    tqdm_fn = importlib.import_module("tqdm").tqdm
    return tqdm_fn(iterable, desc=desc, leave=leave)


def test_second_order_program_end_to_end(num_trials=100, sample_sizes=(100, 1000, 5000), num_workers=1):
    """
    End-to-end Monte Carlo test for the second-order program.

    For each sample size, runs `num_trials` independent estimates for both
    naive sampling and importance sampling, then reports side-by-side 95%
    confidence intervals around the mean estimate. The target value is 2.
    """
    expected_value = 2.0
    print(
        f"Running end-to-end test with {num_trials} trials for sample sizes: {sample_sizes}"
    )

    for num_samples in sample_sizes:
        naive_trial_estimates = []
        importance_trial_estimates = []
        num_basis_samples = num_samples
        trial_iterator = range(num_trials)
        trial_iterator = maybe_tqdm(
            trial_iterator,
            desc=f"samples={num_samples} trials",
            leave=False,
        )

        for _ in trial_iterator:
            naive_program = construct_second_order_program(
                "naive_sampling",
                {"num_samples": num_samples, "num_workers": num_workers},
                "naive_sampling",
                {"num_samples": num_samples, "num_workers": num_workers},
            )
            naive_distribution = naive_program.run_inference(None)
            naive_estimate = Expectation().compute(naive_distribution.dataset)
            naive_trial_estimates.append(naive_estimate)

            support_distribution = student_t_with_mean_variance(
                mean=0, variance=2, degrees_of_freedom=4
            )
            importance_program = construct_second_order_program(
                "naive_sampling",
                {"num_samples": num_basis_samples, "num_workers": num_workers},
                "importance_sampling",
                {
                    "support_distribution": support_distribution,
                    "num_basis_samples": num_basis_samples,
                    "num_samples": num_samples,
                    "num_workers": num_workers,
                },
            )
            importance_distribution = importance_program.run_inference(None)
            importance_estimate = Expectation().compute(importance_distribution.dataset)
            importance_trial_estimates.append(importance_estimate)

        naive_mean, naive_ci_lower, naive_ci_upper = confidence_interval_mean(naive_trial_estimates)
        importance_mean, importance_ci_lower, importance_ci_upper = confidence_interval_mean(importance_trial_estimates)
        naive_mse = mean_squared_error(naive_trial_estimates, expected_value)
        importance_mse = mean_squared_error(importance_trial_estimates, expected_value)
        naive_contains_expected = naive_ci_lower <= expected_value <= naive_ci_upper
        importance_contains_expected = importance_ci_lower <= expected_value <= importance_ci_upper

        print(f"samples={num_samples}")
        print(
            "  naive:      mean={mean:.6f}, 95% CI=({low:.6f}, {high:.6f}), "
            "contains 2? {contains}".format(
                mean=naive_mean,
                low=naive_ci_lower,
                high=naive_ci_upper,
                contains=naive_contains_expected,
            )
        )
        print(f"             MSE vs 2: {naive_mse:.6f}")
        print(
            "  importance: mean={mean:.6f}, 95% CI=({low:.6f}, {high:.6f}), "
            "contains 2? {contains}".format(
                mean=importance_mean,
                low=importance_ci_lower,
                high=importance_ci_upper,
                contains=importance_contains_expected,
            )
        )
        print(f"             MSE vs 2: {importance_mse:.6f}")


def main():
    num_workers = max(1, os.cpu_count() or 1)
    test_second_order_program_end_to_end(
        num_trials=100,
        sample_sizes=(100, 1000, 5000),
        num_workers=num_workers,
    )


if __name__ == "__main__":
    main()