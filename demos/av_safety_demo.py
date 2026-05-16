"""
Third-order AV safety monitor evaluation.

Sensor noise is modelled only on the features the oracle actually uses
(precipitation and npc_speed for tree_3).  Non-oracle features are observed
exactly, so their noise cannot dilute the importance weights.

Program structure:

    outer = infer {
        true_gt ~ Tree3UnsafeRegionSampler()     # always unsafe by construction
        middle = infer {
            measured ~ SensingModel(true_gt)      # noise on oracle features only
            inner = infer {
                gt ~ UniformGroundTruthPrior()
                observe measured ~ SensingModel(gt)
                return SafetyOracle(gt)
            }
            return E[inner] > threshold           # monitor decision
        }
        return E[middle]                          # P(monitor says safe | true_gt)
    }
    false_safe_rate = E[outer]

Heatmap: sweep sigma_precipitation x sigma_npc_speed.
"""

import json
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from src.config_sampler import ConfigSampler
from src.ppl import language
from src.ppl.summary_statistics import Expectation

# ---------------------------------------------------------------------------
# Feature space
# ---------------------------------------------------------------------------

FEATURES = list(ConfigSampler.CONFIG_VARS.keys())
BOUNDS = ConfigSampler.CONFIG_VARS  # {feature: (lo, hi)}

# Features tree_3 uses for its safety decision.
ORACLE_FEATURES = ["precipitation", "npc_speed"]


# ---------------------------------------------------------------------------
# Safety oracle
# ---------------------------------------------------------------------------

def load_tree(path):
    with open(path) as f:
        return json.load(f)


def safety_oracle(node, config):
    """Traverse the decision tree. Returns True = safe, False = unsafe."""
    while node.get("children") is not None:
        node = node["children"][0 if config[node["attribute"]] < node["cut"] else 1]
    return bool(node["classification"])


# ---------------------------------------------------------------------------
# PPL components
# ---------------------------------------------------------------------------

class UniformGroundTruthPrior(language.SamplingProgram):
    """Uniform prior over the full CONFIG_VARS operational domain."""

    _log_vol = -sum(math.log(hi - lo) for lo, hi in BOUNDS.values())

    def sample_batch(self, contingency_variables, num_samples):
        return [
            {f: np.random.uniform(lo, hi) for f, (lo, hi) in BOUNDS.items()}
            for _ in range(num_samples)
        ]

    def get_log_density_batch(self, values, contingency_variables):
        return [
            self._log_vol
            if all(BOUNDS[f][0] <= v[f] <= BOUNDS[f][1] for f in FEATURES)
            else float("-inf")
            for v in values
        ]


# Unsafe subspace for tree_3: precipitation >= 65 AND npc_speed < 2.9.
_UNSAFE_BOUNDS = {
    **BOUNDS,
    "precipitation": (65.0, 100.0),
    "npc_speed":     (BOUNDS["npc_speed"][0], 2.9),
}


class Tree3UnsafeRegionSampler(language.SamplingProgram):
    """Samples uniformly from the unsafe region of tree_3."""

    _log_vol = -sum(math.log(hi - lo) for lo, hi in _UNSAFE_BOUNDS.values())

    def sample_batch(self, contingency_variables, num_samples):
        return [
            {f: np.random.uniform(lo, hi) for f, (lo, hi) in _UNSAFE_BOUNDS.items()}
            for _ in range(num_samples)
        ]

    def get_log_density_batch(self, values, contingency_variables):
        return [
            self._log_vol
            if all(_UNSAFE_BOUNDS[f][0] <= v[f] <= _UNSAFE_BOUNDS[f][1] for f in FEATURES)
            else float("-inf")
            for v in values
        ]


class MeasurementSampler(language.SamplingProgram):
    """
    Sensor model: adds Gaussian noise only to oracle features.
    Non-oracle features are copied exactly from true_gt.
    noise_stds: {feature: sigma} for oracle features only.
    """

    def __init__(self, noise_stds):
        self.noise_stds = noise_stds  # only oracle features

    def sample_batch(self, contingency_variables, num_samples):
        true_gt = contingency_variables
        return [
            {
                f: true_gt[f] + np.random.normal(0.0, self.noise_stds[f])
                if f in self.noise_stds else true_gt[f]
                for f in FEATURES
            }
            for _ in range(num_samples)
        ]

    def get_log_density_batch(self, values, contingency_variables):
        true_gt = contingency_variables
        return [
            sum(
                -0.5 * ((v[f] - true_gt[f]) / self.noise_stds[f]) ** 2
                - math.log(self.noise_stds[f])
                - 0.5 * math.log(2 * math.pi)
                for f in self.noise_stds
            )
            for v in values
        ]


class InnerForwardProgram(language.WeightingForwardProgram):
    """
    1st-order: observe measurement, weight by likelihood over oracle features only.
    """

    def __init__(self, tree, noise_stds):
        self.tree = tree
        self.noise_stds = noise_stds

    def execute_forward_batch(self, sample_batch):
        return [1.0 if safety_oracle(self.tree, gt) else 0.0 for gt in sample_batch]

    def execute_log_weight_batch(self, sample_batch, contingency_variables):
        measured = contingency_variables
        log_w = np.zeros(len(sample_batch))
        for i, gt in enumerate(sample_batch):
            for f, sigma in self.noise_stds.items():
                log_w[i] -= 0.5 * ((measured[f] - gt[f]) / sigma) ** 2
        return log_w


class MiddleForwardProgram(language.WeightingForwardProgram):
    """2nd-order: run inner inference per measurement, return monitor decision."""

    def __init__(self, inner_program, threshold=0.5):
        self.inner_program = inner_program
        self.threshold = threshold

    def execute_forward_batch(self, sample_batch):
        results = []
        for measured in sample_batch:
            inner_dist = self.inner_program.run_inference(measured)
            p_safe = Expectation().compute(inner_dist.dataset)
            results.append(1.0 if p_safe > self.threshold else 0.0)
        return results

    def execute_log_weight_batch(self, sample_batch, contingency_variables):
        return np.zeros(len(sample_batch))


class OuterForwardProgram(language.WeightingForwardProgram):
    """3rd-order: run middle inference per true_gt, return P(monitor says safe)."""

    def __init__(self, middle_program):
        self.middle_program = middle_program

    def execute_forward_batch(self, sample_batch):
        results = []
        for true_gt in sample_batch:
            middle_dist = self.middle_program.run_inference(true_gt)
            p_monitor_safe = Expectation().compute(middle_dist.dataset)
            results.append(p_monitor_safe)
        return results

    def execute_log_weight_batch(self, sample_batch, contingency_variables):
        return np.zeros(len(sample_batch))


# ---------------------------------------------------------------------------
# Program construction
# ---------------------------------------------------------------------------

def build_third_order_program(noise_stds, tree, inner_n, middle_n, outer_n, threshold=0.5):
    """
    noise_stds: {feature: sigma} for oracle features only.
    Returns an InferenceProgram whose expectation is the false-safe rate.
    """
    inner_program = language.InferenceProgram(
        UniformGroundTruthPrior(),
        InnerForwardProgram(tree, noise_stds),
        "naive_sampling",
        {"num_samples": inner_n, "num_workers": 1},
    )

    middle_program = language.InferenceProgram(
        MeasurementSampler(noise_stds),
        MiddleForwardProgram(inner_program, threshold),
        "naive_sampling",
        {"num_samples": middle_n, "num_workers": 1},
    )

    outer_program = language.InferenceProgram(
        Tree3UnsafeRegionSampler(),
        OuterForwardProgram(middle_program),
        "naive_sampling",
        {"num_samples": outer_n, "num_workers": 1},
    )

    return outer_program


# ---------------------------------------------------------------------------
# Heatmap experiment
# ---------------------------------------------------------------------------

def run_heatmap(feature_x, sigma_x_vals, feature_y, sigma_y_vals,
                tree, inner_n, middle_n, outer_n):
    """
    Sweeps sigma_{feature_x} x sigma_{feature_y} and measures the false-safe rate.
    Returns grid[i, j] for sigma_y=sigma_y_vals[i], sigma_x=sigma_x_vals[j].
    """
    grid = np.zeros((len(sigma_y_vals), len(sigma_x_vals)))
    total = len(sigma_y_vals) * len(sigma_x_vals)
    done = 0
    t0 = time.perf_counter()

    for i, s_y in enumerate(sigma_y_vals):
        for j, s_x in enumerate(sigma_x_vals):
            noise_stds = {feature_x: s_x, feature_y: s_y}

            prog = build_third_order_program(noise_stds, tree, inner_n, middle_n, outer_n)
            dist = prog.run_inference(None)
            fpr = Expectation().compute(dist.dataset)
            grid[i, j] = fpr

            done += 1
            elapsed = time.perf_counter() - t0
            eta = (elapsed / done) * (total - done)
            print(
                f"  [{done:2d}/{total}]  σ_{feature_x}={s_x:5.1f}  "
                f"σ_{feature_y}={s_y:5.1f}  false_safe_rate={fpr:.3f}  "
                f"(elapsed={elapsed:.0f}s  eta={eta:.0f}s)"
            )

    return grid


def plot_heatmap(grid, sigma_x_vals, sigma_y_vals, xlabel, ylabel, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        extent=[
            sigma_x_vals[0], sigma_x_vals[-1],
            sigma_y_vals[0], sigma_y_vals[-1],
        ],
        cmap="RdYlGn_r",
    )
    plt.colorbar(im, ax=ax, label="False negative rate  P(monitor = safe | oracle = unsafe)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def main():
    tree = load_tree("safe_regions/tree_3.json")
    # tree_3: UNSAFE iff precipitation >= 65.0 AND npc_speed < 2.9

    sigma_precip_vals = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    sigma_speed_vals  = [0.2, 0.5,  1.0,  1.5,  2.0,  3.0]

    os.makedirs("demos/figures", exist_ok=True)

    inner_n  = 200
    middle_n = 60
    outer_n  = 40

    # Dump outer ground-truth points for visualisation
    outer_sampler = Tree3UnsafeRegionSampler()
    outer_pts = outer_sampler.sample_batch(None, outer_n)
    import json as _json
    with open("demos/figures/outer_points.json", "w") as _f:
        _json.dump(outer_pts, _f)
    print(f"Dumped {outer_n} outer points to demos/figures/outer_points.json")

    print("\n── Heatmap: oracle features (precipitation × npc_speed) ──")
    grid = run_heatmap(
        "precipitation", sigma_precip_vals,
        "npc_speed",     sigma_speed_vals,
        tree, inner_n, middle_n, outer_n,
    )
    plot_heatmap(
        grid,
        sigma_precip_vals, sigma_speed_vals,
        xlabel=r"$\sigma_\mathrm{precipitation}$",
        ylabel=r"$\sigma_\mathrm{npc\_speed}$  (m/s)",
        path="demos/figures/av_fpr_oracle_features.png",
    )

    print(
        "\nFigure caption:\n"
        "False-safe rate of the Bayesian safety monitor as a function of sensor noise. Each cell shows the rate of misclassifying unsafe configurations as safe by the monitor getting noisy sensor value as input estimated through a third-order probabilistic program. The false negative rate increases with noise on both oracle features, reflecting that higher sensor uncertainty increases the false-safe rate."
    )


if __name__ == "__main__":
    main()
