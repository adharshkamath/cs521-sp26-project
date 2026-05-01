import importlib
import importlib.util
import math
import os
import signal
import time

import matplotlib.pyplot as plt
import numpy as np

from src.ppl import language
from src.ppl.sampling_distributions import (
	NormalDistribution,
	lift_distribution_to_sampling_program,
	student_t_distribution_with_mean_variance,
)
from src.ppl.summary_statistics import Expectation, Variance


def maybe_tqdm(iterable, desc, leave=False):
	tqdm_module = importlib.util.find_spec("tqdm")
	if tqdm_module is None:
		return iterable

	tqdm_fn = importlib.import_module("tqdm").tqdm
	return tqdm_fn(iterable, desc=desc, leave=leave)


def construct_third_order_program(
	level_num_samples,
	outer_method,
	outer_method_args,
	num_workers,
):
	"""
	Third-order toy model with three nested inference levels.

	Pseudocode:
    outer = infer {
	  x ~ Normal(0, 1)
	  middle = infer {
		  y ~ Normal(0, 1 + x^2)
		  inner = infer {
			  z ~ Normal(0, 1 + y^2)
		  }
		  return Var(inner)
	  }
	  return E(middle)
    }

		This demo is intended for relative comparison of inference methods rather than
		validating against a closed-form ground-truth value.
	"""

	inner_sampling_program = lift_distribution_to_sampling_program(
		lambda y: NormalDistribution(mean=0, variance=1 + y**2)
	)

	class InnerWeightingForwardProgram(language.WeightingForwardProgram):
		def execute_forward_batch(self, sample_batch):
			return list(sample_batch)

		def execute_log_weight_batch(self, sample_batch, contingency_variables):
			return np.zeros(len(sample_batch), dtype=float)

	inner_program = language.InferenceProgram(
		inner_sampling_program,
		InnerWeightingForwardProgram(),
		outer_method,
		build_method_args(outer_method, level_num_samples, num_workers),
	)

	middle_sampling_program = lift_distribution_to_sampling_program(
		lambda x: NormalDistribution(mean=0, variance=1 + x**2)
	)

	class MiddleWeightingForwardProgram(language.WeightingForwardProgram):
		def execute_forward_batch(self, sample_batch):
			results = []
			for y in sample_batch:
				inner_distribution = inner_program.run_inference(float(y))
				results.append(Variance().compute(inner_distribution.dataset))
			return results

		def execute_log_weight_batch(self, sample_batch, contingency_variables):
			return np.zeros(len(sample_batch), dtype=float)

	middle_program = language.InferenceProgram(
		middle_sampling_program,
		MiddleWeightingForwardProgram(),
		outer_method,
		build_method_args(outer_method, level_num_samples, num_workers),
	)

	outer_sampling_program = lift_distribution_to_sampling_program(
		NormalDistribution(mean=0, variance=1)
	)

	class OuterWeightingForwardProgram(language.WeightingForwardProgram):
		def execute_forward_batch(self, sample_batch):
			results = []
			for x in sample_batch:
				middle_distribution = middle_program.run_inference(float(x))
				results.append(Expectation().compute(middle_distribution.dataset))
			return results

		def execute_log_weight_batch(self, sample_batch, contingency_variables):
			return np.zeros(len(sample_batch), dtype=float)

	return language.InferenceProgram(
		outer_sampling_program,
		OuterWeightingForwardProgram(),
		outer_method,
		outer_method_args,
	)


def build_method_args(method_name, level_num_samples, num_workers):
	if method_name == "naive_sampling":
		return {"num_samples": level_num_samples, "num_workers": num_workers}
	if method_name == "importance_sampling":
		support_distribution = lift_distribution_to_sampling_program(
			student_t_distribution_with_mean_variance(
				mean=0,
				variance=3,
				degrees_of_freedom=4,
			)
		)
		return {
			"support_distribution": support_distribution,
			"num_basis_samples": level_num_samples,
			"num_samples": level_num_samples,
			"num_workers": num_workers,
		}
	raise ValueError(f"Unknown method_name: {method_name}")


def evaluate_method(method_name, sample_size, num_workers=1):
	level_num_samples = sample_size

	if method_name == "naive":
		outer_method = "naive_sampling"
	elif method_name == "importance":
		outer_method = "importance_sampling"
	else:
		raise ValueError(f"Unknown method: {method_name}")

	outer_args = build_method_args(outer_method, level_num_samples, num_workers)

	start = time.perf_counter()
	program = construct_third_order_program(
		level_num_samples,
		outer_method,
		outer_args,
		num_workers,
	)
	distribution = program.run_inference(None)
	elapsed = time.perf_counter() - start
	estimate = Expectation().compute(distribution.dataset)
	return estimate, elapsed


def run_third_order_experiment(
	num_trials=10,
	sample_sizes=(50, 125, 250, 375, 500, 625, 750, 875, 1000, 2500, 5000, 7500, 10000),
	num_workers=1,
):
	methods = ("naive", "importance")
	results = {
		method: {
			"mean_value": [],
			"mean_runtime": [],
		}
		for method in methods
	}

	print(
		f"Running third-order demo: trials={num_trials}, sample_sizes={sample_sizes}, workers={num_workers}"
	)

	timed_out = {}
	for sample_size in sample_sizes:
		print(f"sample_size={sample_size}")
		for method in methods:
			if timed_out.get(method, False):
				results[method]["mean_value"].append(float("nan"))
				results[method]["mean_runtime"].append(float("nan"))
				continue
			trial_values = []
			trial_runtimes = []
			iterator = maybe_tqdm(
				range(num_trials),
				desc=f"{method} n={sample_size}",
				leave=False,
			)
			for _ in iterator:
				def _handle_timeout(signum, frame):
					raise TimeoutError()
				signal.signal(signal.SIGALRM, _handle_timeout)
				signal.alarm(20)
				try:
					value, runtime_s = evaluate_method(method, sample_size, num_workers=num_workers)
					signal.alarm(0)
				except TimeoutError:
					print(f"  {method} n={sample_size}: timeout — skipping remaining sample sizes")
					timed_out[method] = True
					break
				if timed_out.get(method, False):
					break
				trial_values.append(value)
				trial_runtimes.append(runtime_s)

			if timed_out.get(method, False):
				results[method]["mean_value"].append(float("nan"))
				results[method]["mean_runtime"].append(float("nan"))
				continue

			mean_value = float(np.mean(trial_values))
			mean_runtime = float(np.mean(trial_runtimes))
			results[method]["mean_value"].append(mean_value)
			results[method]["mean_runtime"].append(mean_runtime)
			print(
				f"  {method}: mean_value={mean_value:.6f}, mean_runtime_s={mean_runtime:.4f}"
			)

	return results


def plot_results(sample_sizes, results, output_dir):
	os.makedirs(output_dir, exist_ok=True)

	value_plot_path = os.path.join(output_dir, "third_order_value_vs_samples.png")
	runtime_plot_path = os.path.join(output_dir, "third_order_runtime_vs_samples.png")

	plt.figure(figsize=(8, 5))
	plt.plot(sample_sizes, results["naive"]["mean_value"], marker="o", label="naive")
	plt.plot(sample_sizes, results["importance"]["mean_value"], marker="s", label="importance")
	plt.xlabel("samples")
	plt.ylabel("estimated value")
	plt.title("Third-Order Program: Value vs Samples")
	plt.legend()
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.savefig(value_plot_path, dpi=150)
	plt.close()

	plt.figure(figsize=(8, 5))
	plt.plot(sample_sizes, results["naive"]["mean_runtime"], marker="o", label="naive")
	plt.plot(sample_sizes, results["importance"]["mean_runtime"], marker="s", label="importance")
	plt.xlabel("samples")
	plt.ylabel("runtime (seconds)")
	plt.title("Third-Order Program: Runtime vs Samples")
	plt.legend()
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.savefig(runtime_plot_path, dpi=150)
	plt.close()

	print(f"Saved value plot: {value_plot_path}")
	print(f"Saved runtime plot: {runtime_plot_path}")


def main():
	num_workers = max(1, os.cpu_count() or 1)
	sample_sizes = (50, 125, 250, 375, 500, 625, 750, 875, 1000, 2500, 5000, 7500, 10000)
	results = run_third_order_experiment(
		num_trials=10,
		sample_sizes=sample_sizes,
		num_workers=num_workers,
	)
	plot_results(sample_sizes, results, output_dir=os.path.join(os.path.dirname(__file__), "figures"))


if __name__ == "__main__":
	main()
