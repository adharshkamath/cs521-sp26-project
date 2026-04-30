import math
from copy import copy, deepcopy


def logsumexp(log_values):
    finite_values = [value for value in log_values if math.isfinite(value)]
    if not finite_values:
        return float("-inf")

    max_log_value = max(finite_values)
    shifted_sum = sum(math.exp(value - max_log_value) for value in finite_values)
    return max_log_value + math.log(shifted_sum)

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
    def get_log_density(self, x, contingency_variables):
        """
        Returns the natural log density at x, conditioned on contingency variables.

        Implementations should return `float("-inf")` for zero-density points.
        This is used by importance sampling inference and must agree with `sample`.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def sample(self, contingency_variables):
        """
        Semantics: a program that returns a sample from a distribution, conditioned on some contingency variables.

        This is used by naive sampling inference. It must agree with `get_log_density`.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def sample_with_log_density(self, contingency_variables):
        """
        Used when both sample and log density are needed. Can be re-implemented for efficiency.
        """
        sample = self.sample(contingency_variables)
        log_density = self.get_log_density(sample, contingency_variables)
        return sample, log_density


class WeightingForwardProgram:
    """
        Runs a calculation with possible weighting observations and returns (return_value, log_weight). Takes in two classes of variables:
         - Direct observables: these variables are allowed to impact the return value of the program, in addition to the log weight.
       Notably, anything that is indirectly observable in a sub-inference (changing the weight of a sub-distribution) is directly
       observable in the parent inference since it changes the value of the returned distribution.
         - Indirect observables: these variables are only allowed to impact the log weight of the program, and not the return value.
    """

    def execute_forward(self, direct_observables):
        """
        Execute just the forward / return value. This may draw random variables.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def execute_log_weight(self, direct_observables, indirect_observables):
        """
        Returns just the log weight (or `-inf` for zero weight). This may draw random variables.
        """
        raise NotImplementedError("Subclasses must implement this method.")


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
            self.proxy_samples = []
            for _ in range(num_basis_samples):
                # Draw a contingency variable from the support distribution.
                proxy_draw, proxy_log_density = method_args[
                    "support_distribution"
                ].sample_with_log_density(None)
                if not math.isfinite(proxy_log_density):
                    continue
                return_value = self.weighting_forward_program.execute_forward(proxy_draw)
                self.proxy_samples.append((proxy_draw, proxy_log_density, return_value))
            if not self.proxy_samples:
                raise ValueError("Importance sampling support distribution produced no finite-density samples")
        else:
            raise ValueError(f"Unknown inference method: {method}")

    def run_inference(self, contingency_variables):
        if not self.initialized:
            self.do_method_initialization(self.method, self.method_args)
            self.initialized = True

        if self.method == "naive_sampling":
            # From the true distribution, draw samples and execute their forward and log weight.
            samples = []
            for _ in range(self.method_args["num_samples"]):
                sample = self.sampling_program.sample(contingency_variables)
                value = self.weighting_forward_program.execute_forward(sample)
                log_weight = self.weighting_forward_program.execute_log_weight(sample, contingency_variables)
                samples.append((value, log_weight))
            distribution = DistributionType(samples)
            distribution.normalize()
            return distribution
        elif self.method == "importance_sampling":
            for _ in range(self.method_args["num_samples"]):
                # We already drew samples based on values drawn from the support distribution.
                # Those samples have a certain odds of occuring under the true contingent distribution.
                # We can transform the proxy distribution into the true distribution by reweighting the samples
                # according to importance sampling.
                log_weighted_proxy = []
                for proxy_draw, proxy_log_density, return_value in self.proxy_samples:
                    # Importance sampling reweighting in log space:
                    # log w = log p_true(proxy_draw) - log p_proxy(proxy_draw) + log score(proxy_draw)
                    true_log_density = self.sampling_program.get_log_density(proxy_draw, contingency_variables)
                    log_score = self.weighting_forward_program.execute_log_weight(proxy_draw, contingency_variables)

                    # Perform reweighting in log space for numerical stability.
                    if not math.isfinite(true_log_density) or not math.isfinite(proxy_log_density):
                        continue
                    if not math.isfinite(log_score):
                        continue

                    log_reweighting = true_log_density - proxy_log_density
                    combined_log_weight = log_score + log_reweighting
                    if not math.isfinite(combined_log_weight):
                        continue
                    log_weighted_proxy.append((return_value, combined_log_weight))

                if not log_weighted_proxy:
                    raise ValueError("Importance sampling produced no positive weights")

            distribution = DistributionType(log_weighted_proxy)
            distribution.normalize()
            return distribution
        else:
            raise ValueError(f"Unknown inference method: {self.method}")
