import math

import numpy as np

from src.ppl import language
from src.ppl import sampling_language


def normal_log_density(x, mean, variance):
    if variance <= 0:
        raise ValueError("Normal variance must be positive")
    return -0.5 * math.log(2 * math.pi * variance) - ((x - mean) ** 2) / (2 * variance)


def student_t_log_density(x, mean, scale, degrees_of_freedom):
    if scale <= 0:
        raise ValueError("Student-t scale must be positive")
    if degrees_of_freedom <= 0:
        raise ValueError("Student-t degrees_of_freedom must be positive")

    z = (x - mean) / scale
    nu = degrees_of_freedom
    return (
        math.lgamma((nu + 1) / 2)
        - math.lgamma(nu / 2)
        - 0.5 * math.log(nu * math.pi)
        - math.log(scale)
        - ((nu + 1) / 2) * np.log(1 + (z * z) / nu)
    )


def lift_distribution_to_sampling_program(distribution_or_factory):
    """
    Lifts a sampling-language Distribution into a language.SamplingProgram.

    `distribution_or_factory` can be either:
    - a Distribution instance (for non-contingent distributions), or
    - a callable(contingency_variables) -> Distribution.
    """

    class LiftedSamplingProgram(language.SamplingProgram):
        def _resolve_distribution(self, contingency_variables):
            distribution = distribution_or_factory
            if callable(distribution_or_factory):
                distribution = distribution_or_factory(contingency_variables)

            if not isinstance(distribution, sampling_language.Distribution):
                raise TypeError(
                    "lift_distribution_to_sampling_program expects a Distribution "
                    "instance or callable returning one"
                )
            return distribution

        def sample_batch(self, contingency_variables, num_samples):
            distribution = self._resolve_distribution(contingency_variables)
            return distribution.sample(num_samples).values

        def get_log_density_batch(self, values, contingency_variables):
            distribution = self._resolve_distribution(contingency_variables)
            return distribution.get_log_density_batch(values)

    return LiftedSamplingProgram()


class NormalDistribution(sampling_language.Distribution):
    def __init__(self, mean, variance):
        if variance <= 0:
            raise ValueError("Normal variance must be positive")
        self.mean = mean
        self.variance = variance
        self.stddev = math.sqrt(variance)

    def sample(self, num_samples):
        values = np.random.normal(self.mean, self.stddev, size=num_samples)
        log_densities = self.get_log_density_batch(values)
        return sampling_language.ValueWithDensity(values, log_densities)

    def get_log_density_batch(self, values):
        values = np.asarray(values, dtype=float)
        return normal_log_density(values, self.mean, self.variance)


class StudentTDistribution(sampling_language.Distribution):
    def __init__(self, mean, scale, degrees_of_freedom):
        if scale <= 0:
            raise ValueError("Student-t scale must be positive")
        if degrees_of_freedom <= 0:
            raise ValueError("Student-t degrees_of_freedom must be positive")
        self.mean = mean
        self.scale = scale
        self.degrees_of_freedom = degrees_of_freedom

    def sample(self, num_samples):
        t_samples = np.random.standard_t(self.degrees_of_freedom, size=num_samples)
        values = self.mean + self.scale * t_samples
        log_densities = self.get_log_density_batch(values)
        return sampling_language.ValueWithDensity(values, log_densities)

    def get_log_density_batch(self, values):
        values = np.asarray(values, dtype=float)
        return student_t_log_density(
            x=values,
            mean=self.mean,
            scale=self.scale,
            degrees_of_freedom=self.degrees_of_freedom,
        )

    def variance(self):
        nu = self.degrees_of_freedom
        if nu <= 2:
            raise ValueError("Student-t variance is undefined for degrees_of_freedom <= 2")
        return (self.scale ** 2) * nu / (nu - 2)


def student_t_distribution_with_mean_variance(mean, variance, degrees_of_freedom=4):
    """
    Builds a Student-t Distribution parameterized by target mean and variance.

    For Student-t with location mean, scale s, and dof nu, variance is:
      variance = s^2 * nu / (nu - 2), for nu > 2.
    """
    if variance <= 0:
        raise ValueError("Target variance must be positive")
    if degrees_of_freedom <= 2:
        raise ValueError("degrees_of_freedom must be > 2 to match a finite variance")

    scale = math.sqrt(variance * (degrees_of_freedom - 2) / degrees_of_freedom)
    return StudentTDistribution(mean=mean, scale=scale, degrees_of_freedom=degrees_of_freedom)


def student_t_with_mean_variance(mean, variance, degrees_of_freedom=4):
    distribution = student_t_distribution_with_mean_variance(
        mean=mean,
        variance=variance,
        degrees_of_freedom=degrees_of_freedom,
    )
    return lift_distribution_to_sampling_program(distribution)
