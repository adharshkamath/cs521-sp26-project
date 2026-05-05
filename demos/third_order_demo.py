import importlib
import importlib.util
import csv
import json
import math
import multiprocessing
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


def effective_sample_size_from_distribution(distribution):
	"""Compute ESS from a normalized log-weighted distribution."""
	log_weights = np.asarray([log_weight for _, log_weight in distribution.dataset], dtype=float)
	finite_mask = np.isfinite(log_weights)
	if not np.any(finite_mask):
		return float("nan")

	weights = np.exp(log_weights[finite_mask])
	weight_sum = float(np.sum(weights))
	if weight_sum <= 0:
		return float("nan")
	weights = weights / weight_sum
	denominator = float(np.sum(weights**2))
	if denominator <= 0:
		return float("nan")
	return 1.0 / denominator


def summarize_ess_values(values):
	"""Return summary statistics for a list of ESS values."""
	array = np.asarray([float(value) for value in values if math.isfinite(value)], dtype=float)
	if array.size == 0:
		return {
			"count": 0,
			"mean": float("nan"),
			"std": float("nan"),
			"min": float("nan"),
			"q1": float("nan"),
			"median": float("nan"),
			"q3": float("nan"),
			"max": float("nan"),
		}

	return {
		"count": int(array.size),
		"mean": float(np.mean(array)),
		"std": float(np.std(array)),
		"min": float(np.min(array)),
		"q1": float(np.percentile(array, 25)),
		"median": float(np.median(array)),
		"q3": float(np.percentile(array, 75)),
		"max": float(np.max(array)),
	}


def maybe_tqdm(iterable, desc, leave=False):
	tqdm_module = importlib.util.find_spec("tqdm")
	if tqdm_module is None:
		return iterable

	tqdm_fn = importlib.import_module("tqdm").tqdm
	return tqdm_fn(iterable, desc=desc, leave=leave)


def construct_third_order_program(
	level_num_samples,
	nested_method,
	outer_method_args,
	num_workers,
	collect_ess=False,
	ess_store=None,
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

	ess_records = None
	if collect_ess:
		if ess_store is not None:
			ess_records = ess_store
		else:
			ess_records = {"middle": [], "inner": []}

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
		nested_method,
		build_method_args(
			nested_method,
			level_num_samples,
			num_workers,
			support_variance=4,
		),
	)

	middle_sampling_program = lift_distribution_to_sampling_program(
		lambda x: NormalDistribution(mean=0, variance=1 + x**2)
	)

	class MiddleWeightingForwardProgram(language.WeightingForwardProgram):
		def execute_forward_batch(self, sample_batch):
			results = []
			inner_ess_batch = []
			for y in sample_batch:
				inner_distribution = inner_program.run_inference(float(y))
				if collect_ess and nested_method == "importance_sampling":
					inner_ess_batch.append(effective_sample_size_from_distribution(inner_distribution))
				results.append(Variance().compute(inner_distribution.dataset))
			if collect_ess and nested_method == "importance_sampling" and inner_ess_batch:
				ess_records["inner"].extend(inner_ess_batch)
			return results

		def execute_log_weight_batch(self, sample_batch, contingency_variables):
			return np.zeros(len(sample_batch), dtype=float)

	middle_program = language.InferenceProgram(
		middle_sampling_program,
		MiddleWeightingForwardProgram(),
		nested_method,
		build_method_args(
			nested_method,
			level_num_samples,
			num_workers,
			support_variance=3,
		),
	)

	outer_sampling_program = lift_distribution_to_sampling_program(
		NormalDistribution(mean=0, variance=1)
	)

	class OuterWeightingForwardProgram(language.WeightingForwardProgram):
		def execute_forward_batch(self, sample_batch):
			results = []
			middle_ess_batch = []
			for x in sample_batch:
				middle_distribution = middle_program.run_inference(float(x))
				if collect_ess and nested_method == "importance_sampling":
					middle_ess_batch.append(effective_sample_size_from_distribution(middle_distribution))
				results.append(Expectation().compute(middle_distribution.dataset))
			if collect_ess and nested_method == "importance_sampling" and middle_ess_batch:
				ess_records["middle"].extend(middle_ess_batch)
			return results

		def execute_log_weight_batch(self, sample_batch, contingency_variables):
			return np.zeros(len(sample_batch), dtype=float)

	program = language.InferenceProgram(
		outer_sampling_program,
		OuterWeightingForwardProgram(),
		"naive_sampling",
		outer_method_args,
	)
	return program, ess_records


def build_method_args(method_name, level_num_samples, num_workers, support_variance=3):
	if method_name == "naive_sampling":
		return {"num_samples": level_num_samples, "num_workers": num_workers}
	if method_name == "importance_sampling":
		support_distribution = lift_distribution_to_sampling_program(
			student_t_distribution_with_mean_variance(
				mean=0,
				variance=support_variance,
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


def evaluate_method(method_name, sample_size, num_workers=1, collect_ess=False):
	level_num_samples = sample_size
	effective_num_workers = num_workers

	if method_name == "naive":
		nested_method = "naive_sampling"
	elif method_name == "importance":
		nested_method = "importance_sampling"
	else:
		raise ValueError(f"Unknown method: {method_name}")

	outer_args = build_method_args("naive_sampling", level_num_samples, effective_num_workers)
	manager = None
	ess_store = None
	if collect_ess and nested_method == "importance_sampling":
		manager = multiprocessing.Manager()
		ess_store = {
			"middle": manager.list(),
			"inner": manager.list(),
		}

	start = time.perf_counter()
	try:
		program, ess_records = construct_third_order_program(
			level_num_samples,
			nested_method,
			outer_args,
			effective_num_workers,
			collect_ess=collect_ess,
			ess_store=ess_store,
		)
		distribution = program.run_inference(None)
		elapsed = time.perf_counter() - start
		estimate = Expectation().compute(distribution.dataset)

		if collect_ess and nested_method == "importance_sampling":
			materialized_ess = {
				"middle": list(ess_records["middle"]),
				"inner": list(ess_records["inner"]),
			}
		else:
			materialized_ess = ess_records

		return estimate, elapsed, materialized_ess
	finally:
		if manager is not None:
			manager.shutdown()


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
	largest_importance_ess = None
	mean_ess_scaling = {
		"sample_sizes": [],
		"overall": [],
		"middle": [],
		"inner": [],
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
				signal.alarm(30)
				try:
					value, runtime_s, ess_records = evaluate_method(
						method,
						sample_size,
						num_workers=num_workers,
						collect_ess=False,
					)
					signal.alarm(0)
				except TimeoutError:
					print(f"  {method} n={sample_size}: timeout — skipping remaining sample sizes")
					timed_out[method] = True
					break
				finally:
					signal.alarm(0)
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
			if method == "importance":
				# Run one extra ESS-only trial that does not contribute to timing/value means.
				ess_trial_by_level = {"middle": [], "inner": []}
				try:
					def _handle_timeout(signum, frame):
						raise TimeoutError()
					signal.signal(signal.SIGALRM, _handle_timeout)
					signal.alarm(30)
					_, _, ess_records = evaluate_method(
						method,
						sample_size,
						num_workers=num_workers,
						collect_ess=True,
					)
					for level in ess_trial_by_level:
						ess_trial_by_level[level].extend(ess_records[level])
				except TimeoutError:
					print(f"  {method} n={sample_size}: ESS-only trial timed out; skipping ESS capture")
				finally:
					signal.alarm(0)

				middle_values = [value for value in ess_trial_by_level["middle"] if math.isfinite(value)]
				inner_values = [value for value in ess_trial_by_level["inner"] if math.isfinite(value)]
				all_values = middle_values + inner_values

				mean_ess_scaling["sample_sizes"].append(int(sample_size))
				mean_ess_scaling["overall"].append(
					float(np.mean(all_values)) if all_values else float("nan")
				)
				mean_ess_scaling["middle"].append(
					float(np.mean(middle_values)) if middle_values else float("nan")
				)
				mean_ess_scaling["inner"].append(
					float(np.mean(inner_values)) if inner_values else float("nan")
				)

				if all_values:
					largest_importance_ess = {
						"sample_size": int(sample_size),
						"num_trials": 1,
						"by_level": ess_trial_by_level,
					}

	return results, largest_importance_ess, mean_ess_scaling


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


def plot_importance_ess_histogram(importance_ess_data, output_dir):
	os.makedirs(output_dir, exist_ok=True)
	if importance_ess_data is None:
		print("No successful importance-sampling runs to report ESS histogram.")
		return

	levels = ("middle", "inner")
	all_ess_values = []
	for level in levels:
		all_ess_values.extend(
			float(value)
			for value in importance_ess_data["by_level"].get(level, [])
			if math.isfinite(value)
		)

	if not all_ess_values:
		print("ESS data was empty; skipping ESS histogram.")
		return

	bins = np.linspace(0.0, float(max(all_ess_values)), 31)
	fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(9, 6.5), sharex=True)
	level_titles = {"middle": "Middle Level", "inner": "Inner Level"}

	for axis, level in zip(axes, levels):
		level_values = [
			float(value)
			for value in importance_ess_data["by_level"].get(level, [])
			if math.isfinite(value)
		]
		axis.hist(level_values, bins=bins, alpha=0.85)
		axis.set_ylabel("count")
		axis.set_title(level_titles[level])
		axis.grid(True, alpha=0.25)

	axes[-1].set_xlabel("effective sample size (ESS)")
	fig.suptitle(
		"Importance Sampling ESS Histograms (largest successful sample size)\n"
		f"sample_size={importance_ess_data['sample_size']}"
	)
	fig.tight_layout()

	hist_path = os.path.join(output_dir, "third_order_importance_ess_hist_largest_success.png")
	fig.savefig(hist_path, dpi=150)
	plt.close(fig)

	json_path = os.path.join(output_dir, "third_order_importance_ess_largest_success.json")
	with open(json_path, "w", encoding="utf-8") as file:
		json.dump(importance_ess_data, file, indent=2)

	level_values = {
		level: [
			float(value)
			for value in importance_ess_data["by_level"].get(level, [])
			if math.isfinite(value)
		]
		for level in levels
	}

	summary = {
		"sample_size": int(importance_ess_data["sample_size"]),
		"num_trials": int(importance_ess_data.get("num_trials", 0)),
		"overall": summarize_ess_values(all_ess_values),
		"by_level": {
			level: summarize_ess_values(level_values[level])
			for level in levels
		},
	}

	summary_json_path = os.path.join(
		output_dir,
		"third_order_importance_ess_summary_largest_success.json",
	)
	with open(summary_json_path, "w", encoding="utf-8") as file:
		json.dump(summary, file, indent=2)

	summary_csv_path = os.path.join(
		output_dir,
		"third_order_importance_ess_summary_largest_success.csv",
	)
	with open(summary_csv_path, "w", encoding="utf-8", newline="") as file:
		writer = csv.DictWriter(
			file,
			fieldnames=["level", "count", "mean", "std", "min", "q1", "median", "q3", "max"],
		)
		writer.writeheader()
		writer.writerow({"level": "overall", **summary["overall"]})
		for level in levels:
			writer.writerow({"level": level.title(), **summary["by_level"][level]})

	print(f"Saved importance ESS histogram: {hist_path}")
	print(f"Saved importance ESS data: {json_path}")
	print(f"Saved importance ESS summary JSON: {summary_json_path}")
	print(f"Saved importance ESS summary CSV: {summary_csv_path}")


def dump_and_plot_mean_ess_scaling(mean_ess_scaling, output_dir):
	os.makedirs(output_dir, exist_ok=True)
	if not mean_ess_scaling["sample_sizes"]:
		print("No successful importance-sampling runs to report ESS scaling series.")
		return

	json_path = os.path.join(output_dir, "third_order_importance_mean_ess_scaling.json")
	with open(json_path, "w", encoding="utf-8") as file:
		json.dump(mean_ess_scaling, file, indent=2)

	csv_path = os.path.join(output_dir, "third_order_importance_mean_ess_scaling.csv")
	with open(csv_path, "w", encoding="utf-8", newline="") as file:
		writer = csv.DictWriter(
			file,
			fieldnames=["sample_size", "overall_mean_ess", "middle_mean_ess", "inner_mean_ess"],
		)
		writer.writeheader()
		for index, sample_size in enumerate(mean_ess_scaling["sample_sizes"]):
			writer.writerow(
				{
					"sample_size": int(sample_size),
					"overall_mean_ess": mean_ess_scaling["overall"][index],
					"middle_mean_ess": mean_ess_scaling["middle"][index],
					"inner_mean_ess": mean_ess_scaling["inner"][index],
				}
			)

	plot_path = os.path.join(output_dir, "third_order_importance_mean_ess_scaling.png")
	plt.figure(figsize=(9, 5))
	x_values = mean_ess_scaling["sample_sizes"]
	plt.plot(x_values, mean_ess_scaling["overall"], marker="o", linewidth=2.0, label="overall")
	plt.plot(x_values, mean_ess_scaling["middle"], marker="^", label="middle")
	plt.plot(x_values, mean_ess_scaling["inner"], marker="d", label="inner")
	plt.xlabel("sample size")
	plt.ylabel("mean ESS")
	plt.title("Importance Sampling Mean ESS Scaling by Sample Size")
	plt.grid(True, alpha=0.3)
	plt.legend()
	plt.tight_layout()
	plt.savefig(plot_path, dpi=150)
	plt.close()

	print(f"Saved mean ESS scaling JSON: {json_path}")
	print(f"Saved mean ESS scaling CSV: {csv_path}")
	print(f"Saved mean ESS scaling plot: {plot_path}")


def main():
	num_workers = max(1, os.cpu_count() or 1)
	sample_sizes = (50, 125, 250, 375, 500, 625, 750, 875, 1000, 2500, 5000, 7500, 10000)
	results, largest_importance_ess, mean_ess_scaling = run_third_order_experiment(
		num_trials=10,
		sample_sizes=sample_sizes,
		num_workers=num_workers,
	)
	plot_results(sample_sizes, results, output_dir=os.path.join(os.path.dirname(__file__), "figures"))
	plot_importance_ess_histogram(
		largest_importance_ess,
		output_dir=os.path.join(os.path.dirname(__file__), "figures"),
	)
	dump_and_plot_mean_ess_scaling(
		mean_ess_scaling,
		output_dir=os.path.join(os.path.dirname(__file__), "figures"),
	)


if __name__ == "__main__":
	main()
