

import math
import random
import importlib

from src.ppl import language
from src.ppl.sampling_distributions import student_t_with_mean_variance
from src.ppl.summary_statistics import Expectation, Variance

def normal_density(x, mean, variance):
    return (2 * math.pi * variance) ** -0.5 * math.exp(-(x - mean)**2 / (2 * variance))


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
        def sample(self, contingency_variables):
            x = contingency_variables
            y = random.gauss(0, (1 + x**2)**0.5)
            return y
        def get_density(self, value, contingency_variables):
            x = contingency_variables
            y = value
            variance = 1 + x**2
            # density of gaussian is 1/sqrt((2 * pi * variance)) * exp(-y^2 / (2 * variance))
            return normal_density(y, 0, variance)
        
    class InnerWeightingForwardProgram(language.WeightingForwardProgram):
        def execute_forward(self, sample):
            # the forward just returns the sample, since we want to compute the variance of the distribution over y
            return sample
        def execute_weight(self, sample, contingency_variables):
            # the weight is 1 since we are sampling from the true distribution
            return 1
    
    inner_program = language.InferenceProgram(InnerSamplingProgram(), InnerWeightingForwardProgram(), inner_method, inner_method_args)

    # Now construct the outer program, which has no contingency variables
    class OuterSamplingProgram(language.SamplingProgram):
        def sample(self, contingency_variables):
            # the outer program just samples x from a standard normal and then runs the inner program to get a sample of y, which is what we return
            x = random.gauss(0, 1)
            return x
        def get_density(self, value, contingency_variables):
            return normal_density(value, 0, 1)
        
    class OuterWeightingForwardProgram(language.WeightingForwardProgram):
        def execute_forward(self, sample):
            # the forward just returns the sample, since we want to compute the expectation of the distribution over y
            subdistr = inner_program.run_inference(sample)
            return Variance().compute(subdistr.dataset)

        def execute_weight(self, sample, contingency_variables):
            # the weight is 1 since we are sampling from the true distribution
            return 1
        
    outer_program = language.InferenceProgram(OuterSamplingProgram(), OuterWeightingForwardProgram(), outer_method, outer_method_args)
    return outer_program

def test_second_order_program_naive(samples_range):
    for num_samples in samples_range:
        print(f"Testing second-order program with naive sampling and {num_samples} samples...")
        program = construct_second_order_program("naive_sampling", {"num_samples": num_samples}, "naive_sampling", {"num_samples": num_samples})
        distribution = program.run_inference(None)
        expectation = Expectation().compute(distribution.dataset)
        print(f"Expectation of variance: {expectation}, expected value is 2")

def test_second_order_program_importance(samples_range, num_basis_samples):
    for num_samples in samples_range:
        print(f"Testing second-order program with importance sampling and {num_samples} samples...")
        support_distribution = student_t_with_mean_variance(mean=0, variance=2, degrees_of_freedom=4)
        program = construct_second_order_program("naive_sampling", {"num_samples": num_basis_samples}, "importance_sampling", {"support_distribution": support_distribution, "num_basis_samples": num_basis_samples, "num_samples": num_samples})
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


def test_second_order_program_end_to_end(num_trials=100, sample_sizes=(100, 1000, 5000), num_basis_samples=500):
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
        trial_iterator = range(num_trials)
        trial_iterator = maybe_tqdm(
            trial_iterator,
            desc=f"samples={num_samples} trials",
            leave=False,
        )

        for _ in trial_iterator:
            naive_program = construct_second_order_program(
                "naive_sampling",
                {"num_samples": num_samples},
                "naive_sampling",
                {"num_samples": num_samples},
            )
            naive_distribution = naive_program.run_inference(None)
            naive_estimate = Expectation().compute(naive_distribution.dataset)
            naive_trial_estimates.append(naive_estimate)

            support_distribution = student_t_with_mean_variance(
                mean=0, variance=2, degrees_of_freedom=4
            )
            importance_program = construct_second_order_program(
                "naive_sampling",
                {"num_samples": num_basis_samples},
                "importance_sampling",
                {
                    "support_distribution": support_distribution,
                    "num_basis_samples": num_basis_samples,
                    "num_samples": num_samples,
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
    test_second_order_program_end_to_end(
        num_trials=30,
        sample_sizes=(100,),
        num_basis_samples=500,
    )


if __name__ == "__main__":
    main()