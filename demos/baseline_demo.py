# Define this below program in our language
# def main(){
# 	p := gauss(0,1);
# 	k := infer(()=>flip(p));
# 	return expectation(k); // expected: [-1+r≤0]·[-r≤0]·⅟e^(1/2·r²)·⅟√2̅·⅟√π̅
# }

import math

import numpy as np

from src.ppl import language
from src.ppl.sampling_distributions import (
    NormalDistribution,
    lift_distribution_to_sampling_program,
)
from src.ppl.summary_statistics import Expectation


class BernoulliSamplingProgram(language.SamplingProgram):
    """Bernoulli(p) distribution; p is passed as contingency_variables."""

    def sample_batch(self, contingency_variables, num_samples):
        p = float(contingency_variables)
        return list(np.random.binomial(1, p, num_samples).astype(float))

    def get_log_density_batch(self, values, contingency_variables):
        p = float(contingency_variables)
        log_p = math.log(p) if p > 0 else float("-inf")
        log_1mp = math.log(1 - p) if p < 1 else float("-inf")
        return [log_p if float(v) == 1.0 else log_1mp for v in values]


def construct_baseline_program(inner_method_args, outer_method_args):
    """
    p := gauss(0,1);
    k := infer(()=>flip(p));
    return expectation(k);

    The return value has density N(0,1) restricted to [0,1]:
      [-1+r≤0]·[-r≤0]·(1/√(2π))·exp(-r²/2)
    """
    class FlipForwardProgram(language.WeightingForwardProgram):
        def execute_forward_batch(self, direct_observables_batch):
            return list(direct_observables_batch)

        def execute_log_weight_batch(self, direct_observables_batch, indirect_observables):
            return np.zeros(len(direct_observables_batch), dtype=float)

    inner_program = language.InferenceProgram(
        BernoulliSamplingProgram(),
        FlipForwardProgram(),
        "naive_sampling",
        inner_method_args,
    )

    outer_sampling = lift_distribution_to_sampling_program(NormalDistribution(mean=0, variance=1))

    class OuterForwardProgram(language.WeightingForwardProgram):
        def execute_forward_batch(self, direct_observables_batch):
            results = []
            for p in direct_observables_batch:
                if 0.0 <= float(p) <= 1.0:
                    k = inner_program.run_inference(float(p))
                    results.append(Expectation().compute(k.dataset))
                else:
                    results.append(0.0)  # weight is -inf; value is unused
            return results

        def execute_log_weight_batch(self, direct_observables_batch, indirect_observables):
            return np.array(
                [0.0 if 0.0 <= float(p) <= 1.0 else float("-inf")
                 for p in direct_observables_batch]
            )

    return language.InferenceProgram(
        outer_sampling,
        OuterForwardProgram(),
        "naive_sampling",
        outer_method_args,
    )


def truncated_normal_mean(lo, hi):
    """Analytic mean of N(0,1) truncated to [lo, hi]."""
    phi = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return (phi(lo) - phi(hi)) / (Phi(hi) - Phi(lo))


def main():
    expected = truncated_normal_mean(0.0, 1.0)
    print(f"Analytic E[return value] = {expected:.6f}  (N(0,1) truncated to [0,1])")

    for num_outer in (500, 2000):
        program = construct_baseline_program(
            inner_method_args={"num_samples": 200, "num_workers": 1},
            outer_method_args={"num_samples": num_outer, "num_workers": 1},
        )
        distribution = program.run_inference(None)
        estimate = Expectation().compute(distribution.dataset)
        print(f"outer_samples={num_outer:5d}  estimate={estimate:.6f}  error={estimate - expected:+.6f}")


if __name__ == "__main__":
    main()
