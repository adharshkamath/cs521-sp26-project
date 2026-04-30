from copy import copy, deepcopy

class DistributionType:
    """
    A class representing the type of a dataset. This is used for type checking in inference algorithms.
    """

    def __init__(self, dataset):
        self.dataset = copy(dataset) # shallow copy, we shouldn't be mutating values anyways

    def add_sample(self, value, weight):
        """
        Adds a sample to the dataset with the given value and weight. This is used for importance sampling inference.
        """
        self.dataset.append((value, weight))

    def normalize(self):
        """
        Normalizes the dataset so that the weights sum to 1. This is used for importance sampling inference.
        """
        total_weight = sum(weight for _, weight in self.dataset)
        if total_weight <= 0:
            raise ValueError("Total weight cannot be zero or negative when normalizing.")
        self.dataset = [(value, weight / total_weight) for value, weight in self.dataset]


class SamplingProgram:
    def get_density(self, x, contingency_variables):
        """
        Returns the density of a distribution at a given point x, conditioned on some contingency variables.
        Mass semantics are TBD.

        This is used by importance sampling inference. It must agree with `sample`.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def sample(self, contingency_variables):
        """
        Semantics: a program that returns a sample from a distribution, conditioned on some contingency variables.

        This is used by naive sampling inference. It must agree with `get_density`.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def sample_with_density(self, contingency_variables):
        """
        Used when both are needed. Can be re-implemented for efficiency, but by default is correct.
        """
        sample = self.sample(contingency_variables)
        density = self.get_density(sample, contingency_variables)
        return sample, density


class WeightingForwardProgram:
    """
    Runs a calculation with possible weighting obesrvations and returns (return_value, weight). Takes in two classes of variables:
     - Direct observables: these variables are allowed to impact the return value of the program, in addition to the weight.
       Notably, anything that is indirectly observable in a sub-inference (changing the weight of a sub-distribution) is directly
       observable in the parent inference since it changes the value of the returned distribution.
     - Indirect observables: these variables are only allowed to impact the weight of the program, and not the return value.
    """

    def execute_forward(self, direct_observables):
        """
        Execute just the forward / return value. This may draw random variables.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def execute_weight(self, direct_observables, indirect_observables):
        """
        Returns just the weight. This may draw random variables.
        """
        raise NotImplementedError("Subclasses must implement this method.")


class SummaryStatistic:
    def compute(self, data):
        """
        Given a distribution (weighted normalized dataset) computes a summary statistic, such as mean or a more complex function.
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
                # draw a contingency variable from the support distribution.
                proxy_draw, proxy_density = method_args[
                    "support_distribution"
                ].sample_with_density(None)
                return_value = self.weighting_forward_program.execute_forward(proxy_draw)
                self.proxy_samples.append((proxy_draw, proxy_density, return_value))
        else:
            raise ValueError(f"Unknown inference method: {method}")

    def run_inference(self, contingency_variables):
        if not self.initialized:
            self.do_method_initialization(self.method, self.method_args)
            self.initialized = True

        if self.method == "naive_sampling":
            # From the true distribution, draw samples and execute their forward and weight.
            samples = []
            for _ in range(self.method_args["num_samples"]):
                sample = self.sampling_program.sample(contingency_variables)
                value = self.weighting_forward_program.execute_forward(sample)
                weight = self.weighting_forward_program.execute_weight(sample, contingency_variables)
                samples.append((value, weight))
            distribution = DistributionType(samples)
            distribution.normalize()
            return distribution
        elif self.method == "importance_sampling":
            for _ in range(self.method_args["num_samples"]):
                # We already drew samples based on values drawn from the support distribution.
                # Those samples have a certain odds of occuring under the true contingent distribution.
                # We can transform the proxy distribution into the true distribution by reweighting the samples
                # according to importance sampling.
                reweighted_proxy = []
                for proxy_draw, proxy_density, return_value in self.proxy_samples:
                    # To do importance sampling, we need a reweighting factor based on the density under the 
                    # proxy draw vs the density under the true contingent distribution.
                    true_density = self.sampling_program.get_density(proxy_draw, contingency_variables)
                    reweighting_factor = true_density / proxy_density # TODO change everything to log space eventually
                    weight = self.weighting_forward_program.execute_weight(proxy_draw, contingency_variables)
                    reweighted_proxy.append((return_value, weight * reweighting_factor))
            distribution = DistributionType(reweighted_proxy)
            distribution.normalize()
            return distribution
        else:
            raise ValueError(f"Unknown inference method: {self.method}")
