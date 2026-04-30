from src.ppl import language

class Expectation(language.SummaryStatistic):
    def __init__(self, function = lambda x: x):
        self.function = function
    def compute(self, data):
        total_weight = sum(weight for _, weight in data)
        assert total_weight > 0, "Total weight must be positive to compute expectation."
        total = sum(self.function(value) * weight for value, weight in data)
        return total / total_weight

class Variance(language.SummaryStatistic):
    def __init__(self):
        pass

    def compute(self, data):
        mean = Expectation().compute(data)
        variance = Expectation(lambda x: (x - mean)**2).compute(data)
        return variance