import math
import random

import numpy as np

from src.ppl import language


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
        - ((nu + 1) / 2) * math.log(1 + (z * z) / nu)
    )


class NormalSamplingProgram(language.SamplingProgram):
    def __init__(self, mean, variance):
        if variance <= 0:
            raise ValueError("Normal variance must be positive")
        self.mean = mean
        self.variance = variance
        self.stddev = math.sqrt(variance)

    def sample_batch(self, contingency_variables, num_samples):
        return np.random.normal(self.mean, self.stddev, size=num_samples)

    def get_log_density_batch(self, values, contingency_variables):
        values = np.asarray(values, dtype=float)
        return -0.5 * np.log(2 * math.pi * self.variance) - ((values - self.mean) ** 2) / (2 * self.variance)


class StudentTSamplingProgram(language.SamplingProgram):
    def __init__(self, mean, scale, degrees_of_freedom):
        if scale <= 0:
            raise ValueError("Student-t scale must be positive")
        if degrees_of_freedom <= 0:
            raise ValueError("Student-t degrees_of_freedom must be positive")
        self.mean = mean
        self.scale = scale
        self.degrees_of_freedom = degrees_of_freedom

    def sample_batch(self, contingency_variables, num_samples):
        t_samples = np.random.standard_t(self.degrees_of_freedom, size=num_samples)
        return self.mean + self.scale * t_samples

    def get_log_density_batch(self, values, contingency_variables):
        values = np.asarray(values, dtype=float)
        z = (values - self.mean) / self.scale
        nu = self.degrees_of_freedom
        return (
            math.lgamma((nu + 1) / 2)
            - math.lgamma(nu / 2)
            - 0.5 * math.log(nu * math.pi)
            - math.log(self.scale)
            - ((nu + 1) / 2) * np.log(1 + (z * z) / nu)
        )

    def variance(self):
        nu = self.degrees_of_freedom
        if nu <= 2:
            raise ValueError("Student-t variance is undefined for degrees_of_freedom <= 2")
        return (self.scale ** 2) * nu / (nu - 2)


def student_t_with_mean_variance(mean, variance, degrees_of_freedom=4):
    """
    Builds a Student-t sampling program parameterized by target mean and variance.

    For Student-t with location mean, scale s, and dof nu, variance is:
      variance = s^2 * nu / (nu - 2), for nu > 2.
    """
    if variance <= 0:
        raise ValueError("Target variance must be positive")
    if degrees_of_freedom <= 2:
        raise ValueError("degrees_of_freedom must be > 2 to match a finite variance")

    scale = math.sqrt(variance * (degrees_of_freedom - 2) / degrees_of_freedom)
    return StudentTSamplingProgram(mean=mean, scale=scale, degrees_of_freedom=degrees_of_freedom)
