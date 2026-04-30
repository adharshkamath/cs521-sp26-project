import math

from src.ppl import language


def validate_log_weighted_dataset(data):
    if not data:
        raise ValueError("Expected a non-empty log-weighted dataset.")

    finite_log_weights = [log_weight for _, log_weight in data if math.isfinite(log_weight)]
    if not finite_log_weights:
        raise ValueError("At least one log weight must be finite.")
    return language.logsumexp(finite_log_weights)


def normalized_probabilities(data):
    log_total_weight = validate_log_weighted_dataset(data)
    probabilities = []
    for value, log_weight in data:
        if not math.isfinite(log_weight):
            probabilities.append((value, 0.0))
            continue
        probabilities.append((value, math.exp(log_weight - log_total_weight)))
    return probabilities


class Expectation(language.SummaryStatistic):
    def __init__(self, function = lambda x: x):
        self.function = function

    def compute(self, data):
        probabilities = normalized_probabilities(data)
        return sum(self.function(value) * probability for value, probability in probabilities)


class Variance(language.SummaryStatistic):
    def __init__(self):
        pass

    def compute(self, data):
        mean = Expectation().compute(data)
        variance = Expectation(lambda x: (x - mean)**2).compute(data)
        return variance