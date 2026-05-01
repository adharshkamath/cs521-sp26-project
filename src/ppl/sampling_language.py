"""
Defines a language for defining sampling programs. Essentially a systematic way for composing
sampling with density and forward functions, which adjust the density according to their derivative.
"""

import numpy as np

class ValueWithDensity:
    def __init__(self, values, log_densities):
        self.values = values
        self.log_densities = log_densities
    
    def apply(self, function):
        assert isinstance(function, InvertableFunction)
        new_values, log_abs_derivative = function.forward_with_log_abs_derivative(self.values)
        new_log_densities = self.log_densities - log_abs_derivative
        return ValueWithDensity(new_values, new_log_densities)

class Distribution:
    def sample(self, num_samples):
        # return a ValueWithDensity whose values and log_densities are numpy arrays of length num_samples
        raise NotImplementedError
class InvertableFunction:
    def forward_with_log_abs_derivative(self, values):
        # return h(x) and log|h'(x)| as a tuple of numpy arrays
        raise NotImplementedError
    
def _zip_to_tuples(numpy_arrays):
    # zip together multiple numpy arrays into a single numpy array of tuples
    return np.array(list(zip(*numpy_arrays)))


def tuple_with_density(values):
    for value in values:
        assert isinstance(value, ValueWithDensity)
    # We tuple the values together and sum the log densities.
    # Numpy array of tuples
    zipped_values = _zip_to_tuples([value.values for value in values])
    # Sum the log densities
    log_densities = sum(value.log_densities for value in values)
    return ValueWithDensity(zipped_values, log_densities)